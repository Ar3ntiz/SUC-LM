"""LittleBit L2 QAT engine on tiny Qwen3: block-streamed KD, e2e KL, VQ/TCQ trainables, kill -9 resume."""
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from suc.quant.qat_engine import BlockQat, QatEngineConfig, run_e2e, set_decoded
from suc.quant.qat_store import load_encodings
from tests.unit.tiny_models import tiny_qwen3

ROOT = Path(__file__).resolve().parents[2]


def _names(model):
    def names_of(i):
        p = f"model.layers.{i}"
        return [f"{p}.self_attn.{k}_proj.weight" for k in "qkvo"] + [f"{p}.mlp.{k}_proj.weight"
                                                                    for k in ("gate", "up", "down")]
    return names_of


def _lrb_factory(bpw=2.0, paths=1):
    from suc.quant.latent_qat import TrainableLowRankBinaryLinear
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    codec = LowRankBinaryCodec(bpw=bpw, paths=paths, itq_iters=5)

    def f(name, w, bias):
        return TrainableLowRankBinaryLinear.from_weight(w, codec, seed=len(name), bias=bias, k=20.0)
    return f


def _tokens(n=12, t=16, seed=0):
    return np.random.default_rng(seed).integers(0, 128, (n, t)).astype(np.int32)


def _block_rel(model, ref, tokens):
    a, b = model(mx.array(tokens)), ref(mx.array(tokens))
    return float(mx.mean((a - b) ** 2).item())


@pytest.mark.parametrize("group_size", [1, 2])
def test_block_qat_lowers_loss_and_exports(tmp_path, group_size):
    model = tiny_qwen3()
    toks = _tokens(40)
    cfg = QatEngineConfig(group_size=group_size, epochs=4, micro_batch=2, lr=1e-3, ckpt_every=7, eval_rows=4,
                          log_every=0)
    q = BlockQat(model, _names(model), _lrb_factory(), toks, cfg, tmp_path, log=lambda s: None)
    stats = q.run()
    for g in stats["groups"].values():
        assert np.mean(g["loss_final"]) < np.mean(g["loss_init"])
        assert g["tokens_per_s"] > 0
    enc, lat = q.encodings()
    assert len(enc) == 14 and set(lat) == set(enc)
    from suc.quant.qat_engine import load_block_results
    enc2, lat2 = load_block_results(q.res_dir, q.n_blocks)     # what `qat.init_blocks` reads
    assert set(enc2) == set(enc) and all(set(lat2[n][0]) == set(lat[n][0]) for n in lat)
    # caches and checkpoints removed after success
    assert not list((tmp_path / "cache").glob("*.bin")) and not list((tmp_path / "ckpt").glob("*.json"))
    # decoded student is closer to the teacher than the untrained lrb init
    ref = tiny_qwen3()
    stu = tiny_qwen3()
    set_decoded(stu, enc)
    init = tiny_qwen3()
    f = _lrb_factory()
    from suc.quant.qat_engine import _parent
    for n in enc:
        parent, attr = _parent(init, n)
        parent[attr].weight = f(n, parent[attr].weight, None).weight()
    assert _block_rel(stu, ref, toks) < _block_rel(init, ref, toks)


def test_engine_accepts_vq_and_tcq_trainables(tmp_path):
    from suc.quant.codecs import make_codec
    from suc.quant.latent_qat import trainable_from_encoded
    vq = make_codec({"kind": "vq", "k": 16, "block_size": 4, "rotate": False})
    tcq = make_codec({"kind": "tcq", "k": 2, "L": 8, "Q": 5, "T": 64, "rotate": False})

    def factory(name, w, bias):
        c = tcq if "mlp" in name else vq
        return trainable_from_encoded(c.encode(w.astype(mx.float32), seed=0), bias)
    model = tiny_qwen3()
    cfg = QatEngineConfig(epochs=2, micro_batch=2, lr=1e-3, eval_rows=2, log_every=0)
    q = BlockQat(model, _names(model), factory, _tokens(), cfg, tmp_path, log=lambda s: None)
    q.run()
    enc, _ = q.encodings()
    assert {e.codec.split("_")[0] for e in enc.values()} >= {"tcq"}
    for n, e in enc.items():      # indices / states unchanged
        ref = (tcq if "mlp" in n else vq).encode(_w_of(n), seed=0)
        k = "chunks" if "mlp" in n else "indices"
        assert np.array_equal(np.array(ref.arrays[k]), np.array(e.arrays[k]))


def _w_of(name):
    from suc.quant.qat_engine import _parent
    m = tiny_qwen3()
    parent, attr = _parent(m, name)
    return parent[attr].weight.astype(mx.float32)


@pytest.mark.parametrize("window", [0, 1])
def test_e2e_lowers_kl(tmp_path, window):
    model = tiny_qwen3()
    toks = _tokens(16)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=3e-3, eval_rows=4, log_every=0, e2e_steps=10, e2e_lr=1e-3,
                          e2e_micro_batch=2, e2e_window=window, e2e_window_steps=3)
    q = BlockQat(model, _names(model), _lrb_factory(), toks, cfg, tmp_path, log=lambda s: None)
    q.run()
    _, states = q.encodings()
    enc, _, log = run_e2e(tiny_qwen3(), tiny_qwen3(), states, toks, cfg, tmp_path, trainable_kw={"k": 20.0},
                          log=lambda s: None)
    assert log["eval_after"]["kl"] < log["eval_before"]["kl"]
    assert len(enc) == 14


def test_snap_latents_keeps_the_encoding(tmp_path):
    from suc.quant.qat_engine import install_trainables, snap_latents
    model = tiny_qwen3()
    toks = _tokens(12)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=3e-3, eval_rows=2, log_every=0)
    q = BlockQat(model, _names(model), _lrb_factory(), toks, cfg, tmp_path, log=lambda s: None)
    q.run()
    enc, states = q.encodings()
    stu = tiny_qwen3()
    inst = install_trainables(stu, states, {"k": 20.0})
    moved = snap_latents(inst, 0.15)
    assert max(moved.values()) > 0
    for n, (*_, t) in inst.items():
        assert float(mx.min(mx.abs(t.u))) >= 0.15 - 1e-7
        e2 = t.to_encoded()
        for k in ("u_sign", "vt_sign"):
            assert np.array_equal(np.array(e2.arrays[k]), np.array(enc[n].arrays[k]))


_SCRIPT = textwrap.dedent("""
    import os, sys, time
    sys.path.insert(0, {root!r})
    import numpy as np
    from pathlib import Path
    from suc.quant.qat_engine import BlockQat, QatEngineConfig, run_e2e
    from suc.quant.qat_store import save_encodings
    from tests.unit.tiny_models import tiny_qwen3
    from tests.unit.test_qat_engine import _names, _lrb_factory, _tokens
    work = Path(sys.argv[1]); kill = os.environ.get("KILL_AT")
    def hook(info):
        if kill == f"{{info['tag']}}:{{info['step']}}":
            print("CKPT", flush=True); time.sleep(600)
    toks = _tokens(16)
    cfg = QatEngineConfig(epochs=3, micro_batch=2, lr=3e-3, ckpt_every=2, eval_rows=2, log_every=0,
                          e2e_steps=6, e2e_lr=1e-3, e2e_micro_batch=2, e2e_window=1, e2e_window_steps=2)
    q = BlockQat(tiny_qwen3(), _names(None), _lrb_factory(), toks, cfg, work, on_checkpoint=hook,
                 log=lambda s: None)
    q.run()
    _, states = q.encodings()
    enc, _, _ = run_e2e(tiny_qwen3(), tiny_qwen3(), states, toks, cfg, work, trainable_kw={{"k": 20.0}},
                        on_checkpoint=hook, log=lambda s: None)
    save_encodings(work / "final", enc)
    print("DONE", flush=True)
""")


def _run(script, work, kill_at=None):
    env = dict(os.environ, KILL_AT=kill_at or "", PYTHONPATH=str(ROOT))
    p = subprocess.Popen([sys.executable, str(script), str(work)], stdout=subprocess.PIPE, text=True, env=env,
                         cwd=str(ROOT))
    if kill_at is None:
        out, _ = p.communicate(timeout=600)
        assert p.returncode == 0 and "DONE" in out
        return
    for line in p.stdout:
        if line.startswith("CKPT"):
            os.kill(p.pid, signal.SIGKILL)
            break
    p.wait(timeout=60)
    assert p.returncode == -signal.SIGKILL


def test_kill9_resume_reproduces_uninterrupted_run(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(_SCRIPT.format(root=str(ROOT)))
    _run(script, tmp_path / "ref")
    work = tmp_path / "killed"
    _run(script, work, "group_001:2")          # kill -9 inside block-stage training of block 1
    _run(script, work, "e2e:2")                # resume, then kill -9 inside the e2e stage (window switch)
    _run(script, work, "e2e:4")                # resume, kill again at the next window switch
    _run(script, work)                         # resume to the end
    a, _, _ = load_encodings(tmp_path / "ref" / "final")
    b, _, _ = load_encodings(work / "final")
    assert set(a) == set(b)
    for n in a:
        for k in a[n].arrays:
            np.testing.assert_array_equal(np.array(a[n].arrays[k]), np.array(b[n].arrays[k]), err_msg=f"{n} {k}")


def test_latent_qat_config_and_cost_helpers(tmp_path):
    from suc.config import latent_qat_config_from_dict
    from suc.data.paper_corpus import load_corpus_rows
    from suc.quant.qat_run import active_linear_params
    c = latent_qat_config_from_dict({"name": "x", "model": {"id": "m"},
                                     "qat": {"codec": {"kind": "lrb", "bpw": 1.0}, "corpus_dir": "d",
                                             "corpus_rows": 8, "work_dir": "w", "engine": {"epochs": 2}}})
    assert c.qat.stages == ("block", "e2e")
    with pytest.raises(ValueError):          # init_blocks replaces the block stage
        latent_qat_config_from_dict({"name": "x", "model": {"id": "m"},
                                     "qat": {"codec": {"kind": "lrb"}, "corpus_dir": "d", "corpus_rows": 8,
                                             "work_dir": "w", "init_blocks": "b"}})
    with pytest.raises(ValueError):
        latent_qat_config_from_dict({"name": "x", "model": {"id": "m"},
                                     "qat": {"codec": {"kind": "lrb"}, "corpus_dir": "d", "corpus_rows": 8,
                                             "work_dir": "w", "bogus": 1}})
    dense = active_linear_params({"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
                                  "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 16})
    assert dense["per_layer_total"] == 8 * 8 * 2 + 2 * 8 * 4 + 3 * 8 * 16 and dense["active"] == dense["total"]
    moe = active_linear_params({"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
                                "head_dim": 4, "num_experts": 4, "num_experts_per_tok": 2,
                                "moe_intermediate_size": 4})
    assert moe["active"] < moe["total"] and moe["moe"]
    # corpus loader across shard boundaries
    import json
    (tmp_path / "shards").mkdir()
    a = np.arange(5 * 4, dtype=np.int32).reshape(5, 4)
    np.save(tmp_path / "shards" / "s0.npy", a[:3])
    np.save(tmp_path / "shards" / "s1.npy", a[3:])
    (tmp_path / "manifest.json").write_text(json.dumps({"rows": 5, "dataset_hash": "h", "shards": [
        {"file": "s0.npy", "rows": 3}, {"file": "s1.npy", "rows": 2}]}))
    rows, man = load_corpus_rows(tmp_path, 3, 1, 2)
    assert np.array_equal(rows, a[1:4, :2]) and man["dataset_hash"] == "h"


def test_channel_loss_balances_massive_channels():
    from suc.quant.qat_engine import _rel_mse
    y = mx.ones((1, 4, 3)) * mx.array([1000.0, 1.0, 1.0])
    out = y + mx.array([0.0, 0.5, 0.0])                       # 50 % error on a small channel
    assert _rel_mse(out, y).item() < 1e-6                     # invisible to the plain relative MSE
    np.testing.assert_allclose(_rel_mse(out, y, "channel").item(), 0.25 / 3, rtol=1e-5)


def test_block_qat_moe_experts_coverage_and_export(tmp_path):
    """Routed experts trained through TrainableSwitch (router frozen): loss falls, coverage counts every routed
    token-slot of training, all experts exported as lrb encodings."""
    from tests.unit.tiny_models import tiny_qwen3_moe
    from suc.quant.latent_qat import TrainableSwitch
    model = tiny_qwen3_moe(experts=4, top_k=2, moe_intermediate=32)
    E = 4

    def names_of(i):
        p = f"model.layers.{i}"
        return [f"{p}.self_attn.{k}_proj.weight" for k in "qkvo"] + [
            f"{p}.mlp.experts.{e}.{k}_proj.weight" for e in range(E) for k in ("gate", "up", "down")]
    toks = _tokens(20)
    cfg = QatEngineConfig(epochs=2, micro_batch=2, grad_accum=2, lr=1e-3, eval_rows=4, log_every=0,
                          grad_checkpoint=False)
    q = BlockQat(model, names_of, _lrb_factory(bpw=8.0), toks, cfg, tmp_path, log=lambda s: None)
    stats = q.run()
    for g in stats["groups"].values():
        assert np.mean(g["loss_final"]) < np.mean(g["loss_init"])
        cov = g["expert_coverage"]
        assert set(cov) == {f"model.layers.{g['blocks'][0]}.mlp.switch_mlp.{k}_proj" for k in ("gate", "up", "down")}
        slots = g["train_tokens"] * 2                       # top-2
        for c in cov.values():
            assert c["total"] == slots and len(c["per_expert"]) == E
    enc, lat = q.encodings()
    assert len(enc) == 2 * (4 + 3 * E) and set(lat) == set(enc)
    e0 = enc["model.layers.0.mlp.experts.3.down_proj.weight"]
    assert str(e0.codec).startswith("lrb") and tuple(e0.shape) == (64, 32)
    # the original SwitchLinear stacks are back in place
    assert not isinstance(model.model.layers[0].mlp.switch_mlp.gate_proj, TrainableSwitch)


def test_block_qat_qwen4_moe_stream_width(tmp_path):
    """qwen4_moe tiny checkpoint (hc streams + n-gram pass-through rows): block QAT of linear-attention, attention
    and expert tensors; loss restricted to the streams."""
    from suc.models.adapters import get_adapter
    from suc.io.safetensors_store import SafetensorsStore
    from suc.models.streaming import load_lazy
    from tests.unit.tiny_models import write_tiny_qwen4_exp
    import json
    d = write_tiny_qwen4_exp(tmp_path / "m", seed=3, family="qwen4_moe")
    hf = json.loads((d / "config.json").read_text())
    adapter = get_adapter(hf)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    by = {}
    for s in adapter.linears(store.names()):
        if s.eligible and s.layer is not None and s.role not in ("embed", "lm_head"):
            by.setdefault(s.layer, []).append(s.name)
    model, _ = load_lazy(d)
    t = model.text
    toks = np.random.default_rng(0).integers(0, t.vocab_size, (12, 16)).astype(np.int32)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=1e-3, eval_rows=2, log_every=0, grad_checkpoint=False)
    q = BlockQat(model, lambda i: by.get(i, []), _lrb_factory(bpw=8.0), toks, cfg, tmp_path / "w", log=lambda s: None)
    assert q._width == t.stream_width
    stats = q.run()
    assert len(stats["groups"]) == t.num_hidden_layers
    assert all("expert_coverage" in g for g in stats["groups"].values())
    enc, _ = q.encodings()
    assert set(enc) == {n for v in by.values() for n in v}


def _kl_full(stu, ref, toks):
    import mlx.nn as nn
    lp = nn.log_softmax(ref(mx.array(toks)).astype(mx.float32), axis=-1)
    lq = nn.log_softmax(stu(mx.array(toks)).astype(mx.float32), axis=-1)
    return float(mx.mean(mx.sum(mx.exp(lp) * (lp - lq), axis=-1)).item())


def test_topk_kl_is_exact_with_full_vocabulary():
    import mlx.nn as nn
    from suc.quant.qat_engine import _kl_topk
    rng = np.random.default_rng(0)
    a, b = mx.array(rng.normal(size=(2, 5, 32)).astype(np.float32)), mx.array(rng.normal(size=(2, 5, 32)).astype(np.float32))
    lp = nn.log_softmax(a, axis=-1)
    full = mx.mean(mx.sum(mx.exp(lp) * (lp - nn.log_softmax(b, axis=-1)), axis=-1)).item()
    idx = mx.broadcast_to(mx.arange(32), (2, 5, 32))
    assert abs(_kl_topk(b, lp, idx, mx.full((2, 5), -30.0)).item() - full) < 1e-4
    # truncated: still >= 0 and a lower bound of the full KL (data processing inequality)
    order = mx.argsort(-lp, axis=-1)[..., :8]
    v = mx.take_along_axis(lp, order, axis=-1)
    tail = mx.log(1.0 - mx.sum(mx.exp(v), axis=-1))
    t = _kl_topk(b, v, order, tail).item()
    assert 0.0 <= t <= full + 1e-5


@pytest.mark.parametrize("hidden", [(), (0, 1)])
def test_e2e_targets_scales_only_lowers_kl(tmp_path, hidden):
    """Scales-only e2e (lrb signs fixed) against stored teacher targets: top-k KL falls, the true full KL of the
    exported student falls, signs unchanged, only the teacher-free student is needed at training time."""
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    from suc.quant.qat_engine import build_teacher_targets, install_encoded, run_e2e_targets
    codec = LowRankBinaryCodec(bpw=2.0, paths=1, itq_iters=5)
    toks = _tokens(16)
    ref = tiny_qwen3()
    enc0 = {}
    for i in range(len(ref.model.layers)):
        for n in _names(ref)(i):
            enc0[n] = codec.encode(_w_of(n), seed=len(n))
    info = build_teacher_targets(tiny_qwen3(), toks, tmp_path / "tgt", top_k=32, hidden_blocks=hidden,
                                 micro_batch=4, log=lambda s: None)
    assert info["top_k"] == 32 and (tmp_path / "tgt" / "topk_idx.npy").exists()
    stu0 = tiny_qwen3()
    set_decoded(stu0, enc0)
    kl0 = _kl_full(stu0, ref, toks[-4:])
    student = tiny_qwen3()
    installed = install_encoded(student, enc0)
    from suc.quant.latent_qat import ScalesLrbLinear
    assert all(isinstance(t, ScalesLrbLinear) for *_, t in installed.values())
    cfg = QatEngineConfig(eval_rows=4, log_every=0, e2e_steps=15, e2e_lr=3e-3, e2e_micro_batch=2,
                          e2e_hidden_weight=0.1)
    enc, log = run_e2e_targets(student, installed, tmp_path / "tgt", toks, cfg, tmp_path / "w", log=lambda s: None)
    assert log["eval_after"]["kl_topk"] < log["eval_before"]["kl_topk"]
    if hidden:
        assert log["eval_before"]["hidden_rel_mse"] > 0
    stu = tiny_qwen3()
    set_decoded(stu, enc)
    assert _kl_full(stu, ref, toks[-4:]) < kl0
    for n, e in enc.items():
        for k, v in enc0[n].arrays.items():
            if v.dtype in (mx.uint8, mx.uint32, mx.int32):
                assert np.array_equal(np.array(v), np.array(e.arrays[k])), (n, k)
    assert not list((tmp_path / "w" / "ckpt").glob("*.json"))


def test_e2e_targets_extra_buckets(tmp_path):
    """Corpus-v2 buckets: rows of another length (cut into windows) trained with bucket 0 in one shuffled schedule;
    every row of every bucket appears once per pass, bucket b's batch keeps the tokens per step, KL still falls, and
    mismatched targets are refused."""
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    from suc.quant.qat_engine import build_teacher_targets, install_encoded, run_e2e_targets
    codec = LowRankBinaryCodec(bpw=2.0, paths=1, itq_iters=5)
    ref = tiny_qwen3()
    enc0 = {n: codec.encode(_w_of(n), seed=len(n)) for i in range(len(ref.model.layers)) for n in _names(ref)(i)}
    t0 = _tokens(10)                                     # (10, T0)
    T0 = t0.shape[1]
    long = np.concatenate([_tokens(3), _tokens(3)[::-1]], axis=1)       # (3, 2 T0) -> 3 rows of 2 T0
    for d, t in (("t0", t0), ("t1", long)):
        build_teacher_targets(tiny_qwen3(), t, tmp_path / d, top_k=32, hidden_blocks=(1,), micro_batch=2,
                              log=lambda s: None)
    student = tiny_qwen3()
    installed = install_encoded(student, enc0)
    cfg = QatEngineConfig(eval_rows=2, log_every=0, e2e_steps=12, e2e_lr=3e-3, e2e_micro_batch=2,
                          e2e_hidden_weight=0.1, e2e_grad_accum=1)
    enc, log = run_e2e_targets(student, installed, tmp_path / "t0", t0, cfg, tmp_path / "w",
                               extra=((tmp_path / "t1", long),), log=lambda s: None)
    assert log["buckets"][0]["batches"] == 4 and log["buckets"][1]["batches"] == 3     # 8 rows / 2, 3 rows / 1
    assert log["schedule_len"] == 7 and log["train_tokens"] > 8 * T0 + 3 * 2 * T0      # 12 steps > one pass
    assert log["eval_after"]["kl_topk"] < log["eval_before"]["kl_topk"]
    with pytest.raises(ValueError):
        run_e2e_targets(tiny_qwen3(), install_encoded(tiny_qwen3(), enc0), tmp_path / "t0", t0, cfg, tmp_path / "w2",
                        extra=((tmp_path / "t1", long[:2]),), log=lambda s: None)
    bad = QatEngineConfig(eval_rows=2, log_every=0, e2e_steps=2, e2e_micro_batch=2, e2e_grad_accum=2)
    with pytest.raises(ValueError):
        run_e2e_targets(tiny_qwen3(), install_encoded(tiny_qwen3(), enc0), tmp_path / "t0", t0, bad, tmp_path / "w3",
                        extra=((tmp_path / "t1", long),), log=lambda s: None)


@pytest.mark.parametrize("chunk", [256, 5])
def test_e2e_targets_blockwise_gradient_matches_autodiff(tmp_path, monkeypatch, chunk):
    """The block-wise backprop of run_e2e_targets equals nn.value_and_grad of the whole loss (one step of SGD from
    the same start gives the same parameters)."""
    import mlx.nn as nn
    import mlx.optimizers as optim
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    from suc.quant.qat_engine import build_teacher_targets, install_encoded, run_e2e_targets
    import suc.quant.qat_engine as qe
    monkeypatch.setattr(qe, "E2E_HEAD_CHUNK", chunk)          # 5: several uneven head chunks of 16 tokens
    codec = LowRankBinaryCodec(bpw=2.0, paths=1, itq_iters=5)
    toks = _tokens(8)
    enc0 = {n: codec.encode(_w_of(n), seed=len(n)) for i in range(2) for n in _names(tiny_qwen3())(i)}
    build_teacher_targets(tiny_qwen3(), toks, tmp_path / "tgt", top_k=128, hidden_blocks=(0,), micro_batch=4,
                          log=lambda s: None)
    cfg = QatEngineConfig(eval_rows=4, log_every=0, e2e_steps=1, e2e_lr=1e-2, e2e_micro_batch=2,
                          e2e_hidden_weight=3.0, warmup_frac=0.0, e2e_grad_accum=1)
    s1 = tiny_qwen3()
    inst1 = install_encoded(s1, enc0)
    enc1, _ = run_e2e_targets(s1, inst1, tmp_path / "tgt", toks, cfg, tmp_path / "w1", log=lambda s: None)
    # reference: whole-graph autodiff of the same loss, same optimizer, same rows
    from suc.quant.qat_engine import _kl_topk, _rel_mse, make_optimizer, _set_step
    from suc.models.streaming import embed, head, model_blocks
    from mlx_lm.models.base import create_attention_mask
    from suc.quant.qat_store import ActivationCache
    s2 = tiny_qwen3()
    inst2 = install_encoded(s2, enc0)
    s2.freeze()
    for *_, t in inst2.values():
        t.activate()
    rows = sorted(np.random.default_rng(cfg.seed + 7).permutation(4).tolist()[:2])
    lp = np.load(tmp_path / "tgt" / "topk_logp.npy")
    ix = np.load(tmp_path / "tgt" / "topk_idx.npy")
    tl = np.load(tmp_path / "tgt" / "tail_logp.npy")
    y0 = ActivationCache.open(tmp_path / "tgt" / "hid_000.bin").read(rows)

    def loss(m):
        h = embed(m, mx.array(toks[rows]))
        mask = create_attention_mask(h, None)
        hv = 0.0
        for k, b in enumerate(model_blocks(m)):
            h = b(h, mask)
            if k == 0:
                hv = _rel_mse(h[..., : y0.shape[-1]], y0, cfg.hidden_loss)
        return _kl_topk(head(m, h), mx.array(lp[rows]), mx.array(ix[rows]), mx.array(tl[rows])) + 3.0 * hv
    opt = make_optimizer(cfg.e2e_lr, cfg.lr_scales_mult, 1, cfg)
    _set_step(opt, 0)
    _, g = nn.value_and_grad(s2, loss)(s2)
    opt.update(s2, g)
    for n, (*_, t) in inst2.items():
        a, b = t.to_encoded(), enc1[n]
        for k in ("h", "g", "l"):
            np.testing.assert_allclose(np.array(a.arrays[k].astype(mx.float32)), np.array(b.arrays[k].astype(mx.float32)),
                                       rtol=2e-3, atol=1e-4, err_msg=f"{n}.{k}")
    moved = max(float(np.max(np.abs(np.array(enc1[n].arrays["h"].astype(mx.float32))
                                    - np.array(enc0[n].arrays["h"].astype(mx.float32))))) for n in enc1)
    assert moved > 1e-3          # the step actually changed the scales (the comparison is not trivial)


def test_e2e_targets_moe_stacked_scales(tmp_path):
    """MoE student: routed experts installed as one ScalesLrbSwitch per stack; the targets e2e trains and exports
    every expert."""
    from suc.quant.latent_qat import ScalesLrbSwitch
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    from suc.quant.qat_engine import _parent, build_teacher_targets, install_encoded, run_e2e_targets
    from tests.unit.tiny_models import tiny_qwen3_moe

    def mk():
        return tiny_qwen3_moe(experts=4, top_k=2, moe_intermediate=32)
    ref = mk()
    codec = LowRankBinaryCodec(bpw=4.0, paths=1, itq_iters=3)
    enc0 = {}
    for i in range(len(ref.model.layers)):
        p = f"model.layers.{i}"
        for n in [f"{p}.self_attn.{k}_proj.weight" for k in "qkvo"]:
            parent, attr = _parent(ref, n)
            enc0[n] = codec.encode(parent[attr].weight.astype(mx.float32), seed=len(n))
        for k in ("gate", "up", "down"):
            stack = ref.model.layers[i].mlp.switch_mlp[f"{k}_proj"].weight
            for e in range(4):
                enc0[f"{p}.mlp.experts.{e}.{k}_proj.weight"] = codec.encode(stack[e].astype(mx.float32), seed=e)
    toks = _tokens(12)
    build_teacher_targets(mk(), toks, tmp_path / "tgt", top_k=64, micro_batch=4, log=lambda s: None)
    st = mk()
    installed = install_encoded(st, enc0)
    assert isinstance(st.model.layers[0].mlp.switch_mlp.gate_proj, ScalesLrbSwitch)
    cfg = QatEngineConfig(eval_rows=4, log_every=0, e2e_steps=10, e2e_lr=3e-3, e2e_micro_batch=2)
    enc, log = run_e2e_targets(st, installed, tmp_path / "tgt", toks, cfg, tmp_path / "w", log=lambda s: None)
    assert log["eval_after"]["kl_topk"] < log["eval_before"]["kl_topk"]
    assert set(enc) == set(enc0)


def test_k_ramp_schedule_and_effect(tmp_path, monkeypatch):
    """k_ramp sets the SmoothSign k of every lrb trainable per optimizer step (linear, first -> last step) and the
    run differs from fixed k (the backward uses it)."""
    from suc.quant import qat_engine as qe
    assert qe.ramp_k((20, 100), 0, 9) == 20 and qe.ramp_k((20, 100), 8, 9) == 100
    seen = []
    orig = qe.TrainableLowRankBinaryLinear.__call__

    def spy(self, x):
        seen.append(self._k)
        return orig(self, x)
    monkeypatch.setattr(qe.TrainableLowRankBinaryLinear, "__call__", spy)
    toks = _tokens(20)
    out = {}
    for name, ramp in (("fixed", ()), ("ramp", (20.0, 100.0))):
        seen.clear()
        cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=1e-3, eval_rows=4, log_every=0, grad_checkpoint=False,
                              k_ramp=ramp)
        q = BlockQat(tiny_qwen3(), _names(tiny_qwen3()), _lrb_factory(), toks, cfg, tmp_path / name,
                     log=lambda s: None)
        stats = q.run()
        out[name] = stats["groups"]
        ks = sorted(set(seen))
        if ramp:
            assert ks[0] == 20.0 and ks[-1] == 100.0 and len(ks) >= 2
        else:
            assert ks == [20.0]                      # _lrb_factory's fixed k
    g0 = sorted(out["fixed"])[0]
    assert out["fixed"][g0]["loss_final"] != out["ramp"][g0]["loss_final"]


def test_blockwise_forward_equals_model_call(tmp_path):
    """Evaluation forward with one mx.eval per block == model(x) (qwen3 and the qwen4_moe stream model)."""
    import json
    from suc.models.streaming import BlockwiseForward, load_lazy
    from tests.unit.tiny_models import write_tiny_qwen4_exp
    m = tiny_qwen3()
    x = mx.array(_tokens(2, 24))
    np.testing.assert_allclose(np.array(BlockwiseForward(m)(x).astype(mx.float32)),
                               np.array(m(x).astype(mx.float32)), rtol=1e-4, atol=1e-4)
    d = write_tiny_qwen4_exp(tmp_path / "m", seed=3, family="qwen4_moe")
    q4, _ = load_lazy(d)
    x = mx.array(np.random.default_rng(0).integers(0, q4.text.vocab_size, (2, 24)).astype(np.int32))
    np.testing.assert_allclose(np.array(BlockwiseForward(q4)(x).astype(mx.float32)),
                               np.array(q4(x).astype(mx.float32)), rtol=1e-4, atol=1e-4)


def test_blockwise_forward_row_cap_split_mlp_and_timeout_retry(tmp_path):
    """Row cap + separate attention / MoE evaluation give the same logits; a GPU-timeout RuntimeError is retried
    once with half the rows (logged, max_rows halved), other errors and a second timeout propagate; the block's
    mlp is restored afterwards."""
    from suc.models.streaming import BlockwiseForward, load_lazy, model_blocks
    from tests.unit.tiny_models import write_tiny_qwen4_exp
    d = write_tiny_qwen4_exp(tmp_path / "m", seed=3, family="qwen4_moe")
    q4, _ = load_lazy(d)
    x = mx.array(np.random.default_rng(0).integers(0, q4.text.vocab_size, (4, 24)).astype(np.int32))
    ref = np.array(q4(x).astype(mx.float32))
    mlp0 = model_blocks(q4)[0].mlp
    np.testing.assert_allclose(np.array(BlockwiseForward(q4, max_rows=1)(x).astype(mx.float32)), ref,
                               rtol=1e-4, atol=1e-4)
    assert model_blocks(q4)[0].mlp is mlp0

    logs = []
    fwd = BlockwiseForward(q4, log=logs.append)
    real, calls = fwd._rows, []

    def flaky(t):
        calls.append(t.shape[0])
        if t.shape[0] > 2:
            raise RuntimeError("[METAL] Command buffer execution failed: Caused GPU Timeout Error")
        return real(t)
    fwd._rows = flaky
    np.testing.assert_allclose(np.array(fwd(x).astype(mx.float32)), ref, rtol=1e-4, atol=1e-4)
    assert calls == [4, 2, 2] and fwd.max_rows == 2 and fwd.retries == 1 and "GPU timeout" in logs[0]

    always = BlockwiseForward(q4, log=logs.append)
    always._rows = lambda t: (_ for _ in ()).throw(RuntimeError("Command buffer execution failed: GPU Timeout"))
    with pytest.raises(RuntimeError):
        always(x)
    other = BlockwiseForward(q4, log=logs.append)
    other._rows = lambda t: (_ for _ in ()).throw(RuntimeError("shape mismatch"))
    with pytest.raises(RuntimeError, match="shape"):
        other(x)
    assert other.retries == 0


def test_block_stage_rerun_after_completion_does_not_retrain(tmp_path):
    """A rerun of a finished block stage (inputs caches deleted by the groups) reuses every block result."""
    toks = _tokens(12)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=1e-3, eval_rows=4, log_every=0, grad_checkpoint=False)
    q = BlockQat(tiny_qwen3(), _names(tiny_qwen3()), _lrb_factory(), toks, cfg, tmp_path, log=lambda s: None)
    q.run()
    stamp = {f.name: f.stat().st_mtime_ns for f in (tmp_path / "blocks").iterdir()}
    logs = []
    q2 = BlockQat(tiny_qwen3(), _names(tiny_qwen3()), _lrb_factory(), toks, cfg, tmp_path, log=logs.append)
    q2.run()
    assert not [s for s in logs if "group" in s and "blocks" in s]
    assert {f.name: f.stat().st_mtime_ns for f in (tmp_path / "blocks").iterdir()} == stamp


def test_build_teacher_targets_head_chunks_equal_whole_rows(tmp_path, monkeypatch):
    """The teacher targets' LM head runs in token chunks (long rows on a 16 GB Mac): same top-k / tail as whole rows."""
    import suc.quant.qat_engine as qe
    toks = _tokens(4)
    qe.build_teacher_targets(tiny_qwen3(), toks, tmp_path / "a", top_k=16, micro_batch=2, log=lambda s: None)
    monkeypatch.setattr(qe, "TARGETS_HEAD_CHUNK", 5)
    qe.build_teacher_targets(tiny_qwen3(), toks, tmp_path / "b", top_k=16, micro_batch=2, log=lambda s: None)
    for f in ("topk_logp.npy", "tail_logp.npy"):
        np.testing.assert_allclose(np.load(tmp_path / "a" / f), np.load(tmp_path / "b" / f), rtol=1e-5, atol=1e-5)
    ia = np.sort(np.load(tmp_path / "a" / "topk_idx.npy"), -1)
    ib = np.sort(np.load(tmp_path / "b" / "topk_idx.npy"), -1)
    assert (ia == ib).mean() > 0.999

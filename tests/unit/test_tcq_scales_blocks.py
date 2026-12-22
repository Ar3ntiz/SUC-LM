"""Block-streamed scales-only KD from a SUC1 file (qat.init_suc1) on tiny deepseek_v4 (MLA + CSA / HCA compressor +
indexer, hash-routed layer, hyper-connection streams) and glm5_next (KDA linear attention + DSA, dense layer 0)
checkpoints: files whose expert stacks mix tcq k 2 (+ int8 columns, per-expert column counts) / tcq k 3 / VQ (and
native MXFP4 on deepseek_v4) experts and whose attention projections are tcq where the width allows it, else VQ.

Checks: every encoded block tensor of the file is selected (none left to the checkpoint); at init every module
decodes to the file's weight bit for bit; the block loss falls in every group; block results hold the tcq tensors
only; the export keeps the payload size, changes only row scales and decodes to the trained encodings."""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from suc.io.safetensors_store import SafetensorsStore
from suc.io.suc1 import SucModel, write_suc1
from suc.models.adapters import get_adapter
from suc.models.streaming import load_lazy
from suc.quant.codecs import AffineRTN, MXFP4Native, VectorCodebook
from suc.quant.qat_engine import BlockQat, QatEngineConfig, decode_encoding
from suc.quant.qat_run import _select_suc1, suc1_scales_trainable
from suc.quant.qat_store import save_encodings
from suc.quant.residual import ResidualCodec
from suc.quant.tcq_scales import FrozenLinear, ScalesTcqLinear, split_tcq
from suc.quant.trellis import TrellisCodec
from tests.unit.tiny_models import write_tiny_deepseek_v4, write_tiny_glm5_next

REPO = Path(__file__).resolve().parents[2]


def _tcq(k=2, L=10):
    return TrellisCodec(k=k, L=L, code="3inst", V=2, T=128, rotate=True, rotate_out=False)


def _vq():
    return VectorCodebook(16, block_size=2, rotate=True, rotate_out=False, kmeans_iters=2)


def _cols(base, fraction):
    return ResidualCodec(base, fraction, "int8", "magnitude", structure="columns")


def _file(kind: str, tmp: Path) -> tuple[Path, Path]:
    if kind == "deepseek_v4":
        d = write_tiny_deepseek_v4(tmp / "ckpt", seed=2, mtp=False, index_n_heads=8)
    else:
        d = write_tiny_glm5_next(tmp / "ckpt", seed=2, extras=False)
    cfg = json.loads((d / "config.json").read_text())
    adapter = get_adapter(cfg)
    st = adapter.source_store(SafetensorsStore.from_dir(d))
    lin = {s.name for s in adapter.linears(st.names()) if s.eligible}      # as `suc compress`: routers stay raw
    t, s = {}, 1
    for n in st.names():
        s += 1
        if n not in lin:
            t[n] = st.load(n)
            continue
        if n in ("model.embed_tokens.weight", "lm_head.weight"):
            t[n] = AffineRTN(8, 64).encode(st.load(n).astype(mx.float32), seed=s)
            continue
        w = st.load(n).astype(mx.float32)
        if ".mlp.experts." in n:
            e = int(n.split(".experts.")[1].split(".")[0])
            if kind == "deepseek_v4" and e % 4 == 3:
                kind_, w8, s8 = st.load_source(n)
                assert kind_ == "mxfp4"
                t[n] = MXFP4Native().encode_source(w8, s8)
                continue
            # per-expert residual column fractions: column counts differ inside a stack
            codec = [_cols(_tcq(), 0.01 + 0.01 * (e % 2)), _tcq(k=3, L=12), _vq()][e % 3]
        else:
            codec = _cols(_tcq(), 0.02) if w.shape[1] % 128 == 0 else _vq()
        if w.ndim != 2 or w.shape[1] % 2:
            t[n] = st.load(n)
            continue
        t[n] = codec.encode(w, seed=s)
    path = tmp / "model.suc1"
    write_suc1(path, architecture=cfg, tokenizer_id="none", tensors=t)
    return d, path


@pytest.mark.parametrize("kind", ["deepseek_v4", "glm5_next"])
def test_block_scales_from_suc1_and_export(kind, tmp_path):
    d, path = _file(kind, tmp_path)
    sm = SucModel.load(path)
    hf = json.loads((d / "config.json").read_text())
    adapter = get_adapter(hf)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    by = _select_suc1(adapter, store, sm)
    selected = {n for v in by.values() for n in v}
    encoded = {n for n in sm.names() if sm.descriptor(n)["representation_type"] != "raw"
               and n not in ("model.embed_tokens.weight", "lm_head.weight")}
    assert selected == encoded
    reps = {sm.descriptor(n)["representation_type"] for n in selected if ".experts." in n}
    assert "tcq" in reps and "vq" in reps and (kind != "deepseek_v4" or "mxfp4" in reps)
    tcq_names = {n for n in selected if sm.descriptor(n)["representation_type"] == "tcq"}
    assert any(".experts." not in n for n in tcq_names)              # attention / shared projections too

    # init: every module decodes to the file's weight
    model, _ = load_lazy(d)
    for n in sorted(selected)[:: max(1, len(selected) // 40)]:
        m = suc1_scales_trainable(sm, n, mx.zeros((1,), mx.float32), None, precompute=False)
        assert isinstance(m, ScalesTcqLinear if n in tcq_names else FrozenLinear)
        ref = np.array(sm.decode_tensor(n))
        assert np.array_equal(np.array(m.weight().astype(mx.float32)), ref), n
        mp = suc1_scales_trainable(sm, n, mx.zeros((1,), mx.float32), None)        # precomputed U: rounding only
        np.testing.assert_allclose(np.array(mp.weight().astype(mx.float32)), ref, rtol=1e-5, atol=1e-6)

    vocab = int(hf.get("text_config", hf)["vocab_size"])
    toks = np.random.default_rng(0).integers(2, vocab, (34, 24)).astype(np.int32)
    cfg = QatEngineConfig(epochs=2, micro_batch=2, lr=2e-3, eval_rows=4, log_every=0, grad_checkpoint=False)
    q = BlockQat(model, lambda i: by.get(i, []), lambda n, w, b: suc1_scales_trainable(sm, n, w, b), toks, cfg,
                 tmp_path / "w", log=lambda s: None)
    stats = q.run()
    assert len(stats["groups"]) == len(by)
    for g in stats["groups"].values():
        assert np.mean(g["loss_final"]) < np.mean(g["loss_init"]), g
    enc, lat = q.encodings()
    assert set(enc) == tcq_names and set(lat) == tcq_names

    final = tmp_path / "final"
    save_encodings(final, enc)
    out = tmp_path / "trained.suc1"
    argv = sys.argv
    sys.argv = ["x", "--base", str(path), "--encodings", str(final), "--out", str(out), "--verify-tensors", "6"]
    try:
        runpy.run_path(str(REPO / "scripts" / "qat_tcq_scales_to_suc1.py"), run_name="__main__")
    finally:
        sys.argv = argv
    sm2 = SucModel.load(out, verify=True)
    assert sm2.names() == sm.names()
    changed = 0
    for n in sm.names():
        a, b = sm.descriptor(n), sm2.descriptor(n)
        assert a["compressed_size"] == b["compressed_size"], n
        if n in tcq_names:
            w = np.array(sm2.decode_tensor(n))
            assert np.allclose(w, np.array(decode_encoding(enc[n])), atol=1e-6), n
            changed += int(not np.array_equal(w, np.array(sm.decode_tensor(n))))
        else:
            assert np.array_equal(np.array(sm2.decode_tensor(n)), np.array(sm.decode_tensor(n))), n
    assert changed > len(tcq_names) // 2

    # --revert-worse: the blocks of a group whose held-out loss rose keep the base file's scales
    g0 = min(stats["groups"])
    groups = {k: dict(v) for k, v in stats["groups"].items()}
    groups[g0]["loss_final"] = [2 * x for x in groups[g0]["loss_init"]]
    res = tmp_path / "result.json"
    res.write_text(json.dumps({"results": {"stages": {"block": {"groups": groups}}}}, default=float))
    out2 = tmp_path / "trained_rw.suc1"
    sys.argv = ["x", "--base", str(path), "--encodings", str(final), "--out", str(out2), "--revert-worse", str(res)]
    try:
        runpy.run_path(str(REPO / "scripts" / "qat_tcq_scales_to_suc1.py"), run_name="__main__")
    finally:
        sys.argv = argv
    sm3 = SucModel.load(out2, verify=True)
    blocks = range(*stats["groups"][g0]["blocks"])
    assert sm3.metadata["qat_scales"][-1]["reverted_blocks"] == list(blocks)
    for n in tcq_names:
        ref = sm if int(n.split("layers.")[1].split(".")[0]) in blocks else sm2
        assert np.array_equal(np.array(sm3.decode_tensor(n)), np.array(ref.decode_tensor(n))), n


def test_precompute_matches_trellis_decode():
    """W = diag(s) U + R (U decoded once) == the per-call trellis decode: weights, row-scale gradients and the
    exported encoding given the same scales."""
    rng = np.random.default_rng(1)
    w = mx.array(rng.standard_normal((64, 256)).astype(np.float32) / 16)
    for codec in (_tcq(), _cols(_tcq(k=3, L=12), 0.03)):
        e = codec.encode(w, seed=5)
        a = ScalesTcqLinear(e)
        b = ScalesTcqLinear(e, precompute=True)
        assert b._u is not None
        s = mx.array(rng.uniform(0.8, 1.2, (64,)).astype(np.float32))
        a.row_scales = s
        b.row_scales = s
        np.testing.assert_allclose(np.array(a.weight()), np.array(b.weight()), rtol=1e-5, atol=1e-6)
        x = mx.array(rng.standard_normal((3, 256)).astype(np.float32))

        def loss(m, x):
            return mx.sum(m(x) ** 2)
        import mlx.nn as nn
        ga = nn.value_and_grad(a, loss)(a, x)[1]["row_scales"]
        gb = nn.value_and_grad(b, loss)(b, x)[1]["row_scales"]
        np.testing.assert_allclose(np.array(ga), np.array(gb), rtol=1e-4, atol=1e-5)
        ea, eb = a.to_encoded(), b.to_encoded()
        assert set(ea.arrays) == set(eb.arrays)
        for k in ea.arrays:
            assert np.array_equal(np.array(ea.arrays[k]), np.array(eb.arrays[k])), k


def test_block_stage_precompute_and_layer_probe(tmp_path):
    """Same tiny deepseek_v4 block stage with and without the precompute: held-out losses within numerical noise.
    A probe on the last layer only: earlier groups are not trained (student = teacher state), the loss falls."""
    d, path = _file("deepseek_v4", tmp_path)
    sm = SucModel.load(path)
    hf = json.loads((d / "config.json").read_text())
    adapter = get_adapter(hf)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    by = _select_suc1(adapter, store, sm)
    toks = np.random.default_rng(0).integers(2, int(hf["vocab_size"]), (18, 24)).astype(np.int32)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=2e-3, eval_rows=4, log_every=0, grad_checkpoint=False)
    out = {}
    for pre in (False, True):
        model, _ = load_lazy(d)
        q = BlockQat(model, lambda i: by.get(i, []), lambda n, w, b, pre=pre: suc1_scales_trainable(sm, n, w, b,
                     precompute=pre), toks, cfg, tmp_path / f"w{int(pre)}", log=lambda s: None)
        out[pre] = q.run()
    g0 = min(out[False]["groups"])
    for g in out[False]["groups"]:
        a, b = out[False]["groups"][g], out[True]["groups"][g]
        # group 0: same input, init weights within rounding; later groups also see the (slightly different) trained
        # student states of the groups before them, through bf16 hidden states
        np.testing.assert_allclose(a["loss_init"], b["loss_init"], rtol=1e-3 if g == g0 else 5e-2)
        np.testing.assert_allclose(a["loss_final"], b["loss_final"], rtol=5e-2)
    last = max(by)
    model, _ = load_lazy(d)
    logs = []
    q = BlockQat(model, lambda i: by.get(i, []) if i == last else [],
                 lambda n, w, b: suc1_scales_trainable(sm, n, w, b), toks, cfg, tmp_path / "probe", log=logs.append)
    st = q.run()
    assert list(st["groups"]) == [last]
    g = st["groups"][last]
    assert np.mean(g["loss_final"]) < np.mean(g["loss_init"])
    # the probe's block input is the teacher state: its initial loss equals the full run's only for block 0
    enc, _ = q.encodings()
    assert enc and all(n.startswith(f"model.layers.{last}.") for n in enc)
    assert not any("student pass" in s for s in logs)


def test_block_stage_group_without_trainables(tmp_path):
    """A block whose selected tensors are all frozen (GLM dense layers in the scales-only stage: VQ attention, no
    tcq tensor) is not trained, but its student output still goes through the frozen modules."""
    d, path = _file("glm5_next", tmp_path)
    sm = SucModel.load(path)
    hf = json.loads((d / "config.json").read_text())
    adapter = get_adapter(hf)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    by = _select_suc1(adapter, store, sm)
    first = min(by)
    by[first] = [n for n in by[first] if sm.descriptor(n)["representation_type"] != "tcq"]
    assert by[first] and len(by) > 1
    toks = np.random.default_rng(0).integers(2, int(hf.get("text_config", hf)["vocab_size"]), (18, 24)).astype(np.int32)
    cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=2e-3, eval_rows=4, log_every=0, grad_checkpoint=False)
    model, _ = load_lazy(d)
    q = BlockQat(model, lambda i: by.get(i, []), lambda n, w, b: suc1_scales_trainable(sm, n, w, b),
                 toks, cfg, tmp_path / "w", log=lambda s: None)
    st = q.run()
    g0 = st["groups"][first]
    assert g0["no_trainables"] and g0["steps"] == 0
    assert g0["loss_init"] == g0["loss_final"] and g0["loss_init"][0] > 0      # frozen VQ: student != teacher
    later = [g for g in st["groups"] if g != first]
    assert later and all(not st["groups"][g].get("no_trainables") for g in later)
    enc, _ = q.encodings()
    assert enc and not any(n.startswith(f"model.layers.{first}.") for n in enc)


def test_block_stage_revert_worse_keeps_initial_scales(tmp_path):
    """revert_worse: a group whose held-out loss rises (here forced by a huge lr) keeps its initial scales, so its
    exported encodings equal the file's and its final held-out loss equals the initial one."""
    d, path = _file("deepseek_v4", tmp_path)
    sm = SucModel.load(path)
    hf = json.loads((d / "config.json").read_text())
    adapter = get_adapter(hf)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    by = _select_suc1(adapter, store, sm)
    toks = np.random.default_rng(0).integers(2, int(hf.get("text_config", hf)["vocab_size"]), (18, 24)).astype(np.int32)
    out = {}
    for rw in (False, True):
        cfg = QatEngineConfig(epochs=1, micro_batch=2, lr=5.0, eval_rows=4, log_every=0, grad_checkpoint=False,
                              revert_worse=rw)
        model, _ = load_lazy(d)
        q = BlockQat(model, lambda i: by.get(i, []), lambda n, w, b: suc1_scales_trainable(sm, n, w, b),
                     toks, cfg, tmp_path / f"r{int(rw)}", log=lambda s: None)
        out[rw] = (q.run(), q.encodings()[0])
    g0 = min(by)
    plain, kept = out[False][0]["groups"][g0], out[True][0]["groups"][g0]
    assert sum(plain["loss_final"]) > sum(plain["loss_init"])          # the forced worsening
    assert kept["reverted"] and kept["loss_trained"] == plain["loss_final"]
    np.testing.assert_allclose(kept["loss_final"], kept["loss_init"], rtol=1e-6)
    for n in by[g0]:
        if sm.descriptor(n)["representation_type"] != "tcq":
            continue
        key = "base.row_scales" if sm.descriptor(n)["residual_type"] != "none" else "row_scales"
        got = np.array(split_tcq(out[True][1][n])[1]["row_scales"].astype(mx.float16)).view(np.uint16)
        np.testing.assert_array_equal(got, np.asarray(sm.encoded_packed(n).arrays[key]).view(np.uint16))
    assert not list((tmp_path / "r1").rglob("*_init.json"))             # the initial-state checkpoints are gone

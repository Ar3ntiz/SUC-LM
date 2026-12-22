"""qwen4_moe (Qwen/Qwen4-35B-A3B, docs/arch/qwen4_moe.md): the released Qwen4 family has the qwen4_exp structure, so
the adapter is a subclass of Qwen4ExpAdapter and the MLX model is suc.models.mlx_qwen4_exp. Checked here: the adapter
on the REAL checkpoint layout (all 33 safetensors headers + the I64 hash buffers, fixture read by HTTP range requests),
the hash constants, the MLX parameter shapes of the real config, and a tiny random qwen4_moe through load_lazy /
stream_blocks / `suc compress`. The torch reference check of the real blocks is scripts/qwen4_exp_reference_check.py
(Mac Studio, transformers >= 5.27)."""
import json
import math
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml
from mlx.utils import tree_flatten

from suc.io.safetensors_store import SafetensorsStore, TensorInfo
from suc.models import mlx_qwen4_exp as q4
from suc.models.adapters import Qwen4ExpAdapter, Qwen4MoeAdapter, get_adapter
from suc.models.streaming import LOCAL_MODELS, load_lazy, stream_blocks
from tiny_models import write_tiny_qwen4_exp

FIX = Path(__file__).parent / "fixtures"
REAL_CFG = json.loads((FIX / "qwen4_35b_a3b_config.json").read_text())
REAL = json.loads((FIX / "qwen4_35b_a3b_tensors.json").read_text())
_ITEM = {"BF16": 2, "I64": 8, "F32": 4}
H, HC = 2048, 4 * 2048
# docs/arch/qwen4_moe.md §5: experts 40*256*(1024*2048 + 2048*512), shared 40*3*512*2048, linear attention
# 30*(8192*2048 + 4096*2048 + 2048*4096), full attention 10*(8192*2048 + 2*512*2048 + 2048*4096), PLE 8192*2048 + 2048^2
ELIGIBLE = 32_212_254_720 + 125_829_120 + 1_006_632_960 + 272_629_760 + 20_971_520


def _fake_store(tensors: dict) -> SafetensorsStore:
    infos, off = {}, 0
    for n, (dt, shape) in sorted(tensors.items()):
        nb = math.prod(shape) * _ITEM[dt]
        infos[n] = TensorInfo(n, dt, tuple(shape), Path("/nonexistent"), off, nb)
        off += nb
    return SafetensorsStore(infos)


# ------------------------------------------------------------------ real checkpoint layout (no weights)

def test_registry_and_local_model():
    ad = get_adapter(REAL_CFG)
    assert type(ad) is Qwen4MoeAdapter and isinstance(ad, Qwen4ExpAdapter) and ad.family == "qwen4_moe"
    assert LOCAL_MODELS["qwen4_moe"] == LOCAL_MODELS["qwen4_exp"] == "suc.models.mlx_qwen4_exp"
    assert ad.num_layers == 40 and ad.num_experts == 256
    assert ad.residual_width == HC + H                        # 4 streams + the n-gram rows of the one PLE layer
    assert [ad.layer_type(i) for i in range(4)] == ["linear_attention"] * 3 + ["full_attention"]
    assert [i for i in range(40) if ad.has_ple(i)] == [1]


def test_hash_constants_equal_the_real_checkpoint_buffers():
    a = q4.TextArgs.from_dict(REAL_CFG["text_config"])
    buf = REAL["i64_buffers"]
    p = "model.language_model.layers.1.ple.ple_embedding."
    assert q4.layer_multipliers(a.vocab_size, a.ngram_size, 0, a.seed) == buf[p + "layer_multipliers"]
    sizes, offsets, rows = q4.ngram_head_sizes(a, 0)
    assert sizes == buf[p + "ngram_heads_vocab_sizes"] and offsets == buf[p + "ngram_heads_offsets"]
    shard = REAL["tensors"][p + "ngram_embedding.shard_0.weight"][1]
    assert rows == a.split_ngram_parts * shard[0] == 160_003_584 and shard[1] * a.ngram_heads == a.ple_embed_dim


def test_adapter_on_the_real_checkpoint():
    names = list(REAL["tensors"])
    assert len(names) == 1466
    total = sum(math.prod(s) * _ITEM[d] for d, s in REAL["tensors"].values())
    assert total == REAL["index_total_size"]
    ad = get_adapter(REAL_CFG)
    ad.validate(names)
    hf = _fake_store(REAL["tensors"])
    st = ad.source_store(hf)
    ad.validate(st.names())
    assert not [n for n in st.names() if n.startswith(("model.visual.", "mtp.", "model.language_model."))]
    dropped = sum(hf.info(n).nbytes for n in hf.names() if ad.is_dropped(n))
    assert st.total_bytes() == hf.total_bytes() - dropped
    specs = ad.linears(st.names())
    elig = [s for s in specs if s.eligible]
    assert sum(math.prod(st.info(s.name).shape) for s in elig) == ELIGIBLE
    roles = {}
    for s in elig:
        roles[s.role] = roles.get(s.role, 0) + 1
    assert roles["expert_gate"] == roles["expert_up"] == roles["expert_down"] == 40 * 256
    assert roles["linattn_qkv"] == 30 and roles["attn_q"] == 10 and roles["ple_key"] == roles["ple_value"] == 1
    assert roles["shared_expert_down"] == 40
    # same eligible / kept split as qwen4_exp (docs/arch/qwen4_exp.md §6)
    kept = {s.role for s in specs if not s.eligible}
    assert kept == {"embed", "lm_head", "router", "shared_expert_router", "linattn_a", "linattn_b", "indexer_qk",
                    "hc_down", "hc_up", "hc_inject"}
    assert len(ad.table_tensors(st.names())) == 128
    g = st.info("model.layers.0.mlp.experts.7.gate_proj.weight")
    u = st.info("model.layers.0.mlp.experts.7.up_proj.weight")
    f = hf.info("model.language_model.layers.0.mlp.experts.gate_up_proj")
    per_expert = 1024 * 2048 * 2
    assert g.shape == u.shape == (512, 2048) and g.offset == f.offset + 7 * per_expert
    assert u.offset == g.offset + g.nbytes
    with pytest.raises(ValueError, match="unclassified"):
        ad.validate(names + ["model.language_model.layers.0.mystery.weight"])
    with pytest.raises(ValueError):                           # a missing layer tensor is reported
        ad.validate([n for n in names if n != "model.language_model.layers.5.linear_attn.in_proj_z.weight"])


def test_mlx_parameters_map_one_to_one_onto_the_real_tensors():
    ad = get_adapter(REAL_CFG)
    st = ad.source_store(_fake_store(REAL["tensors"]))
    model = q4.Model(q4.ModelArgs.from_dict(REAL_CFG))       # lazy: never materialized
    params = {k: tuple(v.shape) for k, v in tree_flatten(model.parameters())}
    want = {}
    for n in st.names():
        if model.is_table_tensor(n):
            continue
        if m := re.match(r"^(.*)\.experts\.(\d+)\.(\w+)\.weight$", n):
            want[f"{m.group(1)}.switch_mlp.{m.group(3)}.weight"] = (ad.num_experts, *st.info(n).shape)
        else:
            want[n] = st.info(n).shape
    assert params == want


# ------------------------------------------------------------------ tiny random qwen4_moe

@pytest.fixture(scope="module")
def tiny_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("q4m")
    return (write_tiny_qwen4_exp(root / "moe", seed=4, family="qwen4_moe"),
            write_tiny_qwen4_exp(root / "exp", seed=4, family="qwen4_exp"))


def test_tiny_qwen4_moe_loads_and_equals_qwen4_exp(tiny_dirs):
    moe_dir, exp_dir = tiny_dirs
    cfg = json.loads((moe_dir / "config.json").read_text())
    assert cfg["model_type"] == "qwen4_moe" and isinstance(get_adapter(cfg), Qwen4MoeAdapter)
    hf = SafetensorsStore.from_dir(moe_dir)
    get_adapter(cfg).validate(hf.names())
    model, _ = load_lazy(moe_dir)
    ref, _ = load_lazy(exp_dir)                               # same seed -> same weights under the qwen4_exp name
    assert model.model_type == "qwen4_moe"
    x = mx.random.randint(2, 128, (2, 40))
    x[:, 17] = 1                                              # EOS inside: n-gram context reset
    full = model(x)
    assert mx.array_equal(full, ref(x))
    r = stream_blocks(model, x, return_logits=True, release=False, micro_batch=1)
    assert mx.array_equal(r["logits"], full)
    cache = model.make_cache()
    steps = [model(x[:, :13], cache=cache)] + [model(x[:, t:t + 1], cache=cache) for t in range(13, 40)]
    assert mx.abs(mx.concatenate(steps, axis=1) - full).max().item() < 1e-4


def test_compress_uniform_tiny_qwen4_moe(tmp_path, monkeypatch):
    import suc.pipeline.compress as comp
    from test_calibrate_run import FakeTokenizer, _docs

    mx.random.seed(0)
    tokens = mx.random.randint(2, 128, (2048,), dtype=mx.int32)
    monkeypatch.setattr(comp, "load_wikitext2", lambda split: ("unused", "wikihash"))
    monkeypatch.setattr(comp, "tokenize", lambda tok, text: tokens)
    docs, ood = _docs()
    model_dir = write_tiny_qwen4_exp(tmp_path / "model", seed=2, dtype=mx.bfloat16, family="qwen4_moe")
    xs = {"kind": "vq", "k": 16, "block_size": 2, "rotate_out": False, "kmeans_iters": 3, "residual_fraction": 0.02,
          "residual_structure": "columns", "codebook_scope": "expert_stack"}
    name = "vq_k16_g2_rot1s_xs+res0.02_activation_cols"
    cfg = {"name": "c_q4m", "seed": 7, "output_dir": str(tmp_path / "results"), "run_dir": str(tmp_path / "run"),
           "model": {"id": "tiny/qwen4_moe", "local_path": str(model_dir)},
           "calibration": {"seq_len": 32, "n_calibration": 16, "n_validation": 8, "n_ood": 4, "micro_batch": 4},
           "plan": {"mode": "uniform", "codec": name, "allocation_unit": "expert_stack", "candidates": [xs],
                    "embedding_codec": {"kind": "affine", "bits": 4}},
           "eval": {"seq_len": 64, "max_tokens": 1024, "kl_sequences": 4, "chunk": 2},
           "ngram_codec": {"kind": "row_affine", "bits": 4},
           "finetune": None, "rotation_groups": True, "verify_tensors": 8}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    r = json.loads(comp.run_compress(p, tokenizer=FakeTokenizer(), docs=docs, ood_docs=ood).read_text())
    assert r["architecture"]["family"] == "qwen4_moe" and np.isfinite(r["quality"]["perplexity"]["ppl"])
    assert r["plan"]["by_codec"] == {name: 3 * 3 + 4 + 2 + 4 * (3 + 3 * 8)}
    from suc.runtime.suc1_model import greedy, load_suc1_model
    model, _, _ = load_suc1_model(r["container"]["path"], group=False)
    out = greedy(model, [5, 6, 7, 8], 4)
    assert len(out) == 4 and all(0 <= t < 128 for t in out)


def test_tokenizer_dir_prefers_the_compat_fast_tokenizer(tmp_path):
    """Qwen4 checkpoints: remote-code tokenizer_config.json at the top, fast tokenizer in tokenizer-compat/."""
    from suc.models.streaming import tokenizer_dir

    q = tmp_path / "qwen4"
    (q / "tokenizer-compat").mkdir(parents=True)
    (q / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))
    (q / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    assert tokenizer_dir(q) == q / "tokenizer-compat"
    (q / "tokenizer.json").write_text("{}")                  # a top-level fast tokenizer wins
    assert tokenizer_dir(q) == q
    assert tokenizer_dir(tmp_path / "none") is None

"""Cross-check of the C++/Metal qwen4_exp graph (cpp/src/metal/qwen4.cpp, `suc1-generate` on a qwen4_exp file) with the
Python/MLX SUC1 runtime of the same file (suc.runtime.suc1_model.load_suc1_model(group=False, affine_modules=False):
one SucLinear per projection, decoded embedding / LM head = the C++ execution plan).

Tiny random qwen4_exp checkpoints (tests/unit/tiny_models.py) compressed with `suc compress` (VQ K=16 G=2, one-sided
input rotation, column residuals, expert-stack codebooks, affine 4-bit embedding / LM head), then optionally
`suc repack`ed (row-affine 4-bit n-gram tables). Per position (token-by-token decode, teacher-forced on the C++ token
sequence, prompt + generated tokens well into the QSA sparse regime): logits and every stream after the embedding and
after every block are compared (max / mean abs error, KL, bit-identical fraction), the free-running greedy tokens must
be identical. Two shapes: the tiny one (hidden 64, head_dim 16: MLX's unfused attention fallback) and one at
Qwen3.8-Flash-Next widths where it matters (hidden 2560 = 10240-wide streams, head_dim 256 with sdpa_vector and the
QSA bool-mask branch, linear key dim 128, 16 n-gram heads of 160 = the real row width).

Skipped unless suc1-generate is built (cpp/build.sh) into $SUC_CPP_BUILD (default ~/suc-local/cpp-build).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml

from suc.io.repack import repack_suc1
from suc.runtime.suc1_model import greedy, kl_rows, load_suc1_model, run_tokens
from tiny_models import write_tiny_qwen4_exp

BUILD = Path(os.environ.get("SUC_CPP_BUILD", Path.home() / "suc-local" / "cpp-build"))
GENERATE = BUILD / "suc1-generate"
HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
QWEN38 = HUB / "models--Qwen--Qwen3.8-Flash-Next" / "snapshots" / "de4b8e4d43b917e7706784d8bb445c9af86a3540"
_Q4REL = Path("models--Qwen--Qwen4-35B-A3B") / "snapshots" / "c93e56b88723044caa5fb44d752795e41f7a0cc8"
# Qwen4-35B-A3B snapshot (encoding_qwen4.py + tokenizer-compat/): $SUC_QWEN4_SNAPSHOT, the HF cache, or the Studio's
# ~/Models/hf-hub (where the 35B checkpoint lives)
QWEN4 = next((d for d in ([Path(os.environ["SUC_QWEN4_SNAPSHOT"])] if os.environ.get("SUC_QWEN4_SNAPSHOT") else [])
              + [HUB / _Q4REL, Path.home() / "Models" / "hf-hub" / _Q4REL] if (d / "encoding_qwen4.py").exists()),
             HUB / _Q4REL)

pytestmark = pytest.mark.skipif(not GENERATE.exists(), reason=f"suc1-generate not built in {BUILD} (run cpp/build.sh)")

XS = {"kind": "vq", "k": 16, "block_size": 2, "rotate_out": False, "kmeans_iters": 3, "residual_fraction": 0.02,
      "residual_structure": "columns", "codebook_scope": "expert_stack"}
XS_NAME = "vq_k16_g2_rot1s_xs+res0.02_activation_cols"
# Qwen3.8-Flash-Next widths where the kernels branch (fewer heads / experts / layers to stay small)
WIDE = {"hidden_size": 2560, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
        "linear_num_key_heads": 2, "linear_num_value_heads": 6, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "ple_embed_dim": 2560, "heads_per_ngram": 8, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
        "hc_lowrank": 32, "indexer_n_heads": 2, "indexer_head_dim": 128, "num_experts": 4, "num_experts_per_tok": 2}
PROMPT = [5, 6, 7, 8]
STEPS = 30          # 33 positions: the QSA selection is sparse from 12 visible tokens on (budget 8, ratio 4)


A8 = {"kind": "affine", "bits": 8, "group_size": 32}   # 32: the tiny shared-expert widths
# the projections the real Qwen3.8-Flash-Next SUC1 files store as affine 8-bit codes
A8_ROLES = ["attn_q", "attn_k", "attn_v", "attn_o", "linattn_qkv", "linattn_z", "linattn_out", "shared_expert_gate",
            "shared_expert_up", "shared_expert_down", "ple_key", "ple_value"]


def _compress(tmp: Path, affine: bool = False, plan: dict | None = None, **over) -> Path:
    """SUC1 file of a tiny qwen4_exp (raw n-gram tables), as tests/unit/test_qwen4_exp_runtime.py builds it.
    affine: the attention / linear-attention / shared-expert / PLE projections as affine 8-bit codes (real files).
    plan: replaces the plan section."""
    import suc.pipeline.compress as comp
    from test_calibrate_run import FakeTokenizer, _docs

    mx.random.seed(0)
    tokens = mx.random.randint(2, 128, (2048,), dtype=mx.int32)
    model_dir = write_tiny_qwen4_exp(tmp / "model", seed=2, dtype=mx.bfloat16, **over)
    cfg = {"name": "c_q4cpp", "seed": 7, "output_dir": str(tmp / "results"), "run_dir": str(tmp / "run"),
           "model": {"id": "tiny/qwen4_exp", "local_path": str(model_dir)},
           "calibration": {"seq_len": 32, "n_calibration": 16, "n_validation": 8, "n_ood": 4, "micro_batch": 4},
           "plan": {"mode": "uniform", "codec": XS_NAME, "allocation_unit": "expert_stack",
                    "candidates": [XS, A8] if affine else [XS],
                    **({"role_codecs": {"affine_b8_g32": A8_ROLES}} if affine else {}),
                    "embedding_codec": {"kind": "affine", "bits": 4}} if plan is None else plan,
           "eval": {"seq_len": 64, "max_tokens": 1024, "kl_sequences": 4, "chunk": 2},
           "finetune": None, "rotation_groups": True, "verify_tensors": 8}
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    docs, ood = _docs()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comp, "load_wikitext2", lambda split: ("unused", "wikihash"))
        mp.setattr(comp, "tokenize", lambda tok, text: tokens)
        r = json.loads(comp.run_compress(p, tokenizer=FakeTokenizer(), docs=docs, ood_docs=ood).read_text())
    return Path(r["container"]["path"])


@pytest.fixture(scope="module", params=["tiny", "wide"])
def q4_files(request, tmp_path_factory):
    """{"raw": SUC1 path, "row4": the same file after `suc repack`} for the tiny and the wide shape."""
    tmp = tmp_path_factory.mktemp(f"q4cpp_{request.param}")
    raw = _compress(tmp, **(WIDE if request.param == "wide" else {}))
    row4 = tmp / "row4.suc1"
    rec = repack_suc1(raw, row4)
    assert rec["tables"]["converted"] == 2
    aff = _compress(tmp / "affine", affine=True, **(WIDE if request.param == "wide" else {}))
    return {"raw": raw, "row4": row4, "affine": aff}


def q4_kind(path: Path) -> str:
    """"tiny" / "wide" fixture of a SUC1 path (tmp dir q4cpp_<kind>N)."""
    return "wide" if any(part.startswith("q4cpp_wide") for part in path.parts) else "tiny"


def _cpp(path: Path, tmp: Path, *args: str, tokens=PROMPT, steps=STEPS) -> tuple[list[int], dict]:
    j = tmp / "out.json"
    r = subprocess.run([str(GENERATE), str(path), "--tokens", ",".join(map(str, tokens)), "--steps", str(steps),
                        "--json", str(j), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    gen = [int(x) for x in r.stdout.split("generated:")[1].split()[0].split(",")]
    return gen, json.loads(j.read_text())


@pytest.mark.parametrize("tables", ["raw", "row4"])
def test_graph_matches_python_runtime(q4_files, tables, tmp_path):
    _graph_vs_python(q4_files[tables], tables, tmp_path, "qwen4_exp")


def _graph_vs_python(path: Path, tables: str, tmp_path: Path, model_type: str) -> None:
    gen, rec = _cpp(path, tmp_path, "--logits-out", str(tmp_path / "l.npy"), "--hidden-out", str(tmp_path / "h.npy"))
    assert rec["model_type"] == model_type and rec["ngram_quantized"] == (tables == "row4")
    m = rec["memory"]
    assert m["ngram_tables"] > 0
    if m["ngram_tables"] > (1 << 20):           # the GPU views leave the tables out (all but shared edge pages)
        assert m["excluded_from_gpu_views"] >= 0.5 * m["ngram_tables"]
        assert m["mapped_file"] <= m["file_size"] - m["excluded_from_gpu_views"] + (1 << 16)
    lc, hc = np.load(tmp_path / "l.npy"), np.load(tmp_path / "h.npy")
    seq = PROMPT + gen[:-1]
    assert lc.shape[0] == hc.shape[0] == len(seq)
    model, _, _ = load_suc1_model(path, group=False, affine_modules=False)
    lp, hp = run_tokens(model, seq)
    hp = hp[:, :, : hc.shape[2]]                     # the streams (Python also carries the n-gram rows behind them)
    kl = kl_rows(lp, lc)
    err_l, err_h = np.abs(lp - lc), np.abs(hp - hc)
    same_l, same_h = (lp == lc).mean(), (hp == hc).mean()
    print(f"\n[{tables}] positions {len(seq)}: logits max {err_l.max():.3g} mean {err_l.mean():.3g} bit-identical "
          f"{same_l:.4f}; KL max {kl.max():.3g} mean {kl.mean():.3g}; streams max {err_h.max():.3g} mean "
          f"{err_h.mean():.3g} bit-identical {same_h:.4f}")
    # The wide shape is not bit-identical (different bf16 kernels / reduction orders): a 1-ulp difference can flip a
    # NEAR-TIED discrete choice downstream (measured: the wide raw file diverges at one position whose QSA indexer
    # 2nd/3rd block scores are 0.696 / 0.684; wide raw or row4 failed before and after the l2norm-eps fix).
    # Tolerated at <= 1 position (KL < 1e-2); every other position must agree to KL < 1e-4.
    tol_h = 0.05 * max(1.0, float(np.abs(hp).max()))
    bad = (kl >= 1e-4) | (err_l.max(-1) > 0.0625) | (err_h.reshape(err_h.shape[0], -1).max(-1) > tol_h)
    assert bad.sum() <= (1 if q4_kind(path) == "wide" else 0), np.flatnonzero(bad)
    assert kl.max() < 1e-2
    assert (lp.argmax(-1) == lc.argmax(-1)).all()
    assert greedy(model, PROMPT, STEPS) == gen


def test_chunked_prefill_and_sync_steps_agree(q4_files, tmp_path):
    """The prompt as decode steps several per command buffer (--chunk) = one per command buffer = Python greedy."""
    path = q4_files["raw"]
    prompt = [3, 9, 1, 4, 4, 17, 2, 1, 1, 30, 5, 6, 7, 8, 11, 12]   # EOS (1) inside: the n-gram context resets
    a, rec = _cpp(path, tmp_path, "--chunk", "5", tokens=prompt, steps=12)
    b, _ = _cpp(path, tmp_path, "--prefill", "token", tokens=prompt, steps=12)
    assert rec["chunk"] == 5 and a == b
    model, _, _ = load_suc1_model(path, group=False, affine_modules=False)
    assert greedy(model, prompt, 12) == a


LONG_PROMPT = [int(x) for x in np.random.default_rng(7).integers(2, 127, size=45)] + [1, 3, 9, 4]   # EOS inside


@pytest.mark.parametrize("variant", ["raw", "row4", "affine"])
def test_batched_prefill_bit_identical(q4_files, variant, tmp_path, monkeypatch):
    """Row-exact batched (layer-major) prefill (--prefill exact) = token-by-token prefill: the last prompt token's logits and streams (sha256) and
    the greedy continuation, for several chunk sizes and forced expert-tile heights (padding rows); streamed experts
    with few slots (several fetch groups per chunk)."""
    path = q4_files[variant]
    ref, rr = _cpp(path, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=6)
    assert rr["prefill"] == "token"
    for chunk, bt in [("7", None), ("64", None), ("64", "16"), ("5", "2")]:
        if bt:
            monkeypatch.setenv("SUC_TILE_BT", bt)
        else:
            monkeypatch.delenv("SUC_TILE_BT", raising=False)
        gen, rec = _cpp(path, tmp_path, "--prefill", "exact", "--chunk", chunk, tokens=LONG_PROMPT, steps=6)
        assert rec["prefill"] == "batch" and rec["chunk"] == int(chunk)
        assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], (chunk, bt)
        assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], (chunk, bt)
        assert gen == ref
    monkeypatch.delenv("SUC_TILE_BT", raising=False)
    _, rec = _cpp(path, tmp_path, "--expert-budget", str(1 << 34), steps=2)
    st = rec["expert_streaming"]
    budget = st["layers"] * 3 * st["slot_bytes_max"]
    gen, rec = _cpp(path, tmp_path, "--prefill", "exact", "--chunk", "16", "--expert-budget", str(budget),
                    tokens=LONG_PROMPT, steps=6)
    assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"]
    assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"]
    assert gen == ref and rec["prefill_chunk_fetches"] > st["layers"] * 3


def _row_kl(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    def ls(x):
        x = x.astype(np.float64)
        m = x.max(-1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
    a, b = ls(ref), ls(got)
    return (np.exp(a) * (a - b)).sum(-1)


def _fast_vs_token(path, tmp_path, monkeypatch, prompt, runs, extra=()):
    """Default batched prefill (simdgroup-matrix GEMMs, MMA expert tiles; not bit-identical) vs token prefill: logits
    of every prompt position (--prefill batch --logits-out) and of the teacher-forced continuation."""
    ref, _ = _cpp(path, tmp_path, "--prefill", "token", "--logits-out", str(tmp_path / "t.npy"), *extra, tokens=prompt,
                  steps=6)
    lt = np.load(tmp_path / "t.npy")
    for chunk, bt in runs:
        if bt:
            monkeypatch.setenv("SUC_TILE_BT", bt)
        else:
            monkeypatch.delenv("SUC_TILE_BT", raising=False)
        _, rec = _cpp(path, tmp_path, "--prefill", "batch", "--chunk", chunk, "--logits-out", str(tmp_path / "b.npy"),
                      "--force", ",".join(map(str, ref)), *extra, tokens=prompt, steps=6)
        lb = np.load(tmp_path / "b.npy")
        assert rec["prefill"] == "batch" and lb.shape == lt.shape, (lb.shape, lt.shape)
        kl = _row_kl(lt, lb)
        top1 = (lt.argmax(-1) == lb.argmax(-1)).mean()
        # tiny random models: bf16 roundings of GEMM vs gemv accumulation orders, amplified by near-tie routing;
        # real-model sizes: scripts/prefill_batch_vs_token.py (report §1c)
        assert kl.mean() < 2e-2 and kl.max() < 0.3, (chunk, bt, kl.mean(), kl.max(), int(kl.argmax()))
        assert top1 >= 0.85, (chunk, bt, top1)
    monkeypatch.delenv("SUC_TILE_BT", raising=False)


@pytest.mark.parametrize("variant", ["raw", "row4", "affine"])
def test_fast_batched_prefill_close_to_token(q4_files, variant, tmp_path, monkeypatch):
    path = q4_files[variant]
    _fast_vs_token(path, tmp_path, monkeypatch, LONG_PROMPT, [("7", None), ("48", None), ("48", "16"), ("16", "8")])
    _, rec = _cpp(path, tmp_path, "--expert-budget", str(1 << 34), steps=2)
    st = rec["expert_streaming"]
    budget = st["layers"] * 3 * st["slot_bytes_max"]
    _fast_vs_token(path, tmp_path, monkeypatch, LONG_PROMPT, [("16", None)], ("--expert-budget", str(budget)))


@pytest.mark.parametrize("variant", ["raw", "affine"])
def test_fast_attention_rows_close_to_token(q4_files, variant, tmp_path, monkeypatch):
    """Row-batched full attention of the fast prefill (SUC_FAST_OFF=pt: projections / expert tiles row-exact, only
    the attention core batched): q / k norms and RoPE over the chunk rows, block keys, QSA scores and selection of
    every row past the budget (the tiny file selects from 12 tokens on), one sdpa_vector launch over (heads, rows) =
    the token-by-token prefill to rounding level (single-pass kernel; decode switches to two passes on long contexts);
    the row-batched hyper-connection / inject / routing launches are bit-identical to their per-row form."""
    path = q4_files[variant]
    ref, _ = _cpp(path, tmp_path, "--prefill", "token", "--logits-out", str(tmp_path / "t.npy"), tokens=LONG_PROMPT,
                  steps=2)
    lt = np.load(tmp_path / "t.npy")
    monkeypatch.setenv("SUC_FAST_OFF", "pt")
    for chunk in ("16", "48"):
        _cpp(path, tmp_path, "--prefill", "batch", "--chunk", chunk, "--logits-out", str(tmp_path / "b.npy"),
             "--force", ",".join(map(str, ref)), tokens=LONG_PROMPT, steps=2)
        lb = np.load(tmp_path / "b.npy")
        kl = _row_kl(lt, lb)
        # rounding level (device-dependent key grouping vs the decode sdpa kernels; near-tie routing can amplify it
        # at single positions)
        assert kl.mean() < 5e-3 and kl.max() < 0.1, (chunk, kl.mean(), kl.max(), int(kl.argmax()))
        assert (lt.argmax(-1) == lb.argmax(-1)).mean() >= 0.95, chunk
        # the row-batched hyper-connection / inject / routing launches = their per-row launches bit for bit
        monkeypatch.setenv("SUC_FAST_OFF", "pth")
        _cpp(path, tmp_path, "--prefill", "batch", "--chunk", chunk, "--logits-out", str(tmp_path / "h.npy"),
             "--force", ",".join(map(str, ref)), tokens=LONG_PROMPT, steps=2)
        assert (np.load(tmp_path / "h.npy") == lb).all(), chunk
        monkeypatch.setenv("SUC_FAST_OFF", "pt")


def test_teacher_forcing_and_vocab_check(q4_files, tmp_path):
    path = q4_files["row4"]
    gen, rec = _cpp(path, tmp_path, "--force", "1,2,3,4,5", steps=5)
    assert rec["teacher_forced"] and len(gen) == 5
    r = subprocess.run([str(GENERATE), str(path), "--tokens", "5,999"], capture_output=True, text=True)
    assert r.returncode != 0 and "vocab" in r.stderr


@pytest.mark.skipif(not (QWEN38 / "chat_template.jinja").exists(), reason="Qwen3.8-Flash-Next tokenizer not cached")
def test_qwen38_chat_template(q4_files):
    """--chat on a qwen4_exp file renders the Qwen3.8-Flash-Next chat_template.jinja (ids = HF tokenizers on the
    jinja2 rendering, transformers' environment settings)."""
    jinja2 = pytest.importorskip("jinja2")
    tk = pytest.importorskip("tokenizers")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(m):
        raise ValueError(m)

    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string((QWEN38 / "chat_template.jinja").read_text())
    tok = tk.Tokenizer.from_file(str(QWEN38 / "tokenizer.json"))
    cases = [("Ciao, come stai?", None, True, None), ("  Hello world \n", "You are helpful. ", True, "low"),
             ("Hi", None, False, None), ("Hi", "Sys", False, None), ("x", None, True, "medium")]
    for prompt, system, think, effort in cases:
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
        kw = {"add_generation_prompt": True, **({} if think else {"enable_thinking": False}),
              **({"reasoning_effort": effort} if effort else {})}
        ref = tok.encode(tpl.render(messages=msgs, **kw), add_special_tokens=False).ids
        args = [str(GENERATE), str(q4_files["raw"]), "--prompt", prompt, "--chat", "--tokenizer",
                str(QWEN38 / "tokenizer.json"), "--print-prompt", "--quiet"]
        args += (["--system", system] if system is not None else []) + ([] if think else ["--no-think"])
        args += ["--reasoning-effort", effort] if effort else []
        r = subprocess.run(args, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert [int(x) for x in r.stdout.split("prompt:")[1].split()[0].split(",")] == ref


# ------------------------------------------------------------------ qwen4_moe (Qwen/Qwen4-35B-A3B): the same graph

# n-gram table rows 128 wide as in Qwen4-35B-A3B (ple_embed_dim 2048 / 16 n-gram heads): 512 / (2 · 2)
MOE128 = {"ple_embed_dim": 512, "heads_per_ngram": 2}


@pytest.fixture(scope="module")
def q4moe_files(tmp_path_factory):
    """Tiny qwen4_moe through `suc compress` (raw n-gram tables) and `suc repack` (row-affine 4-bit, 128-wide rows)."""
    tmp = tmp_path_factory.mktemp("q4cpp_moe")
    raw = _compress(tmp, family="qwen4_moe", **MOE128)
    row4 = tmp / "row4.suc1"
    assert repack_suc1(raw, row4)["tables"]["converted"] == 2
    return {"raw": raw, "row4": row4}


@pytest.mark.parametrize("tables", ["raw", "row4"])
def test_qwen4_moe_graph_matches_python_runtime(q4moe_files, tables, tmp_path):
    """qwen4_moe runs the qwen4_exp graph: decode bit-identical to the Python runtime, model_type reported as is."""
    _graph_vs_python(q4moe_files[tables], tables, tmp_path, "qwen4_moe")


@pytest.mark.parametrize("tables", ["raw", "row4"])
def test_qwen4_moe_prefill(q4moe_files, tables, tmp_path, monkeypatch):
    """Row-exact batched prefill = token prefill (sha256 of the last row's logits / streams); fast batched prefill
    within the qwen4_exp KL bounds."""
    path = q4moe_files[tables]
    ref, rr = _cpp(path, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=6)
    for chunk in ("7", "64"):
        gen, rec = _cpp(path, tmp_path, "--prefill", "exact", "--chunk", chunk, tokens=LONG_PROMPT, steps=6)
        assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], chunk
        assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], chunk
        assert gen == ref
    _fast_vs_token(path, tmp_path, monkeypatch, LONG_PROMPT, [("7", None), ("48", None)])


def _qwen4_encoder():
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("encoding_qwen4_ref", QWEN4 / "encoding_qwen4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod             # its dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(tokenizer=None)


@pytest.mark.skipif(not (QWEN4 / "encoding_qwen4.py").exists(), reason=f"Qwen4-35B-A3B snapshot not found ({QWEN4})")
def test_qwen4_chat_template(q4moe_files):
    """--chat on a qwen4_moe file renders Qwen4ChatEncoder.encode (the snapshot's encoding_qwen4.py, no tools):
    the separate "Reasoning effort is set to <effort>." system turn (default high, --no-think = off), contents
    verbatim, "<think>" (+ "</think>" when off). Ids = the compat fast tokenizer on the rendered string (data text has
    no control-token strings here, so the encoder's allow_special=False segments tokenize identically)."""
    tk = pytest.importorskip("tokenizers")
    enc = _qwen4_encoder()
    tok = tk.Tokenizer.from_file(str(QWEN4 / "tokenizer-compat" / "tokenizer.json"))
    cases = [("Ciao, come stai?", None, True, None), ("  Hello world \n", "You are helpful. ", True, "low"),
             ("Hi", None, False, None), ("Hi", "Sys", False, "off"), ("x", None, True, "xhigh"),
             ("What is 17 * 23?", "Be brief.", True, "high"), ("Hi", None, True, "off")]
    for prompt, system, think, effort in cases:
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
        # this CLI has no enable_thinking=None: think = None (True in the encoder conflicts with "off"), --no-think = False
        text = enc.render_string(msgs, add_generation_prompt=True, enable_thinking=None if think else False,
                                 reasoning_effort=effort)
        ref = tok.encode(text, add_special_tokens=False).ids
        args = [str(GENERATE), str(q4moe_files["raw"]), "--prompt", prompt, "--chat", "--tokenizer",
                str(QWEN4 / "tokenizer-compat" / "tokenizer.json"), "--print-prompt", "--quiet"]
        args += (["--system", system] if system is not None else []) + ([] if think else ["--no-think"])
        args += ["--reasoning-effort", effort] if effort else []
        r = subprocess.run(args, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert [int(x) for x in r.stdout.split("prompt:")[1].split()[0].split(",")] == ref, (prompt, system, effort, text)
    for bad in (["--reasoning-effort", "medium"], ["--no-think", "--reasoning-effort", "low"]):
        r = subprocess.run([str(GENERATE), str(q4moe_files["raw"]), "--prompt", "x", "--chat", "--tokenizer",
                            str(QWEN4 / "tokenizer-compat" / "tokenizer.json"), "--print-prompt", "--quiet", *bad],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "qwen4_moe" in r.stderr, bad


# ------------------------------------------------------------------ qwen4_moe 1-bpw mix (LittleBit L2 layout)
# attn_q and linattn_z: dense TCQ 2-bit (3inst, V 2, L 16, rotate_out false); every other eligible linear lrb
# (1 bpw, 2 paths, no rotate_in; rank 8 where the tiny widths leave no 1-bpw rank), the routed expert stacks and the shared experts included. One SUC1 file, so
# HAS_LOWRANK_BINARY is set and the reader / graph see tcq, lrb, affine (embedding / LM head) and raw tensors side by side.
# "tiny": the test model's widths (hidden 128: tcq needs in % 128 == 0); "q4": Qwen4-35B-A3B's projection widths (hidden 2048, routed / shared expert
# 512, 16 n-gram heads of 128) with few heads / experts / layers, so the lrb kernels see the real (in, out, rank).
MIX_TCQ = ("self_attn.q_proj.weight", "linear_attn.in_proj_z.weight")
Q4_WIDTHS = {"hidden_size": 2048, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
             "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 128,
             "linear_value_head_dim": 128, "ple_embed_dim": 2048, "heads_per_ngram": 8, "moe_intermediate_size": 512,
             "shared_expert_intermediate_size": 512, "hc_lowrank": 32, "indexer_n_heads": 2, "indexer_head_dim": 128,
             "num_experts": 8, "num_experts_per_tok": 2}


def _remix_lrb_tcq(src: Path, dst: Path) -> dict:
    """Rewrite a compressed qwen4_moe file into the L2 layout: every encoded 2-D projection (not the embedding / LM
    head) is decoded and re-encoded, attn_q / linattn_z as TCQ (q_proj with an input rotation, in_proj_z without: both
    tcq variants), the rest as lrb; every other tensor is copied byte for byte. Returns {representation: count}."""
    from suc.io.suc1 import SucModel, stored, write_suc1
    from suc.quant.lowrank_binary import LowRankBinaryCodec
    from suc.quant.trellis import TrellisCodec

    sm = SucModel.load(src)
    lrb = LowRankBinaryCodec(bpw=1.0, paths=2, rotation="itq", itq_iters=3)
    lrb_tiny = LowRankBinaryCodec(rank=8, paths=2, rotation="itq", itq_iters=3)
    tensors, counts = {}, {}
    for i, n in enumerate(sm.names()):
        d = sm.descriptor(n)
        if d["representation_type"] in ("raw", "bf16") or len(d["shape"]) != 2 or "embed" in n or "lm_head" in n \
                or "ngram" in n:
            tensors[n] = stored(sm, n)
            continue
        w = sm.decode_tensor(n).astype(mx.float32)
        if n.endswith(MIX_TCQ):
            rot = n.endswith(MIX_TCQ[0])
            T = 256 if w.shape[1] % 256 == 0 else 128   # the C++ tcq kernels: T multiple of 128, in % T == 0
            c = TrellisCodec(k=2, L=16, code="3inst", V=2, T=T, rotate=rot, rotate_in=rot, rotate_out=False)
            tensors[n] = c.encode(w, seed=100 + i, **({"seed_in": 5000 + i} if rot else {}))
        else:
            try:
                lrb.rank_of(w.shape)
                c = lrb
            except ValueError:          # the tiny widths: 1 bpw leaves no rank after the scale vectors
                c = lrb_tiny
            tensors[n] = c.encode(w, seed=100 + i)
        rep = tensors[n].codec.split("_")[0]
        counts[rep] = counts.get(rep, 0) + 1
    write_suc1(dst, architecture=sm.architecture, tokenizer_id=sm.tokenizer_id, tensors=tensors,
               metadata=dict(sm.metadata or {}, remix="lrb + tcq (tests/unit/test_cpp_qwen4.py)"))
    return counts


@pytest.fixture(scope="module", params=["tiny", "q4"])
def q4moe_mix(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"q4cpp_mix_{request.param}")
    src = _compress(tmp, family="qwen4_moe", **(Q4_WIDTHS if request.param == "q4" else dict(MOE128, hidden_size=128)))
    dst = tmp / "mix.suc1"
    counts = _remix_lrb_tcq(src, dst)
    return {"path": dst, "counts": counts, "kind": request.param}


def test_qwen4_moe_lrb_tcq_mix_file(q4moe_mix):
    """The mix is in ONE file: HAS_LOWRANK_BINARY set, format_version 1, tcq only on attn_q / linattn_z, lrb on every
    other projection including every routed and shared expert; the Python runtime builds LrbSwitchLinear stacks."""
    from suc.io.suc1 import FLAG_LOWRANK_BINARY, SucModel
    from suc.kernels.lrb_matmul import LrbLinear, LrbSwitchLinear

    sm = SucModel.load(q4moe_mix["path"])
    assert sm.global_flags & FLAG_LOWRANK_BINARY
    reps = {n: sm.descriptor(n)["representation_type"] for n in sm.names()}
    tcq = {n for n, r in reps.items() if r == "tcq"}
    lrb = {n for n, r in reps.items() if r == "lrb"}
    assert tcq and all(n.endswith(MIX_TCQ) for n in tcq)
    assert any(".mlp.experts." in n for n in lrb) and any(".shared_expert." in n for n in lrb)
    assert not any(".mlp.experts." in n and r != "lrb" for n, r in reps.items())
    model, _, _ = load_suc1_model(q4moe_mix["path"], group=False, affine_modules=False)
    mods = [m for _, m in model.named_modules()]
    assert any(isinstance(m, LrbSwitchLinear) for m in mods) and any(isinstance(m, LrbLinear) for m in mods)


def test_qwen4_moe_lrb_tcq_mix_matches_python(q4moe_mix, tmp_path):
    """C++ decode of the mixed file bit-identical to the Python runtime: every stream after every block and the
    logits at every position (prompt + 30 greedy steps), and the free-running greedy tokens."""
    path = q4moe_mix["path"]
    gen, rec = _cpp(path, tmp_path, "--logits-out", str(tmp_path / "l.npy"), "--hidden-out", str(tmp_path / "h.npy"))
    assert rec["model_type"] == "qwen4_moe"
    lc, hc = np.load(tmp_path / "l.npy"), np.load(tmp_path / "h.npy")
    model, _, _ = load_suc1_model(path, group=False, affine_modules=False)
    lp, hp = run_tokens(model, PROMPT + gen[:-1])
    hp = hp[:, :, : hc.shape[2]]
    assert (hp == hc).all(), f"streams bit-identical {(hp == hc).mean():.4f}, max {np.abs(hp - hc).max():.3g}"
    assert (lp == lc).all(), f"logits bit-identical {(lp == lc).mean():.4f}, max {np.abs(lp - lc).max():.3g}"
    assert greedy(model, PROMPT, STEPS) == gen


def test_qwen4_moe_lrb_tcq_mix_prefill(q4moe_mix, tmp_path, monkeypatch):
    """Row-exact batched prefill = token prefill on the mix (lrb rows one at a time, tcq rows exact); the default
    fast batched prefill (lrb mma / mma2 GEMMs, expert tiles) within the qwen4_exp KL bounds."""
    path = q4moe_mix["path"]
    ref, rr = _cpp(path, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=6)
    for chunk in ("7", "64"):
        gen, rec = _cpp(path, tmp_path, "--prefill", "exact", "--chunk", chunk, tokens=LONG_PROMPT, steps=6)
        assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], chunk
        assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], chunk
        assert gen == ref
    _fast_vs_token(path, tmp_path, monkeypatch, LONG_PROMPT, [("7", None), ("48", None)])


def test_qwen4_moe_lrb_stacks_refuse_streaming(q4moe_mix, tmp_path):
    """lrb expert stacks have no SSD-streamed layout: --expert-budget fails loudly instead of silently mis-running."""
    r = subprocess.run([str(GENERATE), str(q4moe_mix["path"]), "--tokens", "5,6", "--steps", "2", "--expert-budget",
                        "1M", "--quiet"], capture_output=True, text=True)
    assert r.returncode != 0 and "lrb" in r.stderr, (r.returncode, r.stderr[-400:])


# ------------------------------------------------------------ qwen4_moe, uniform affine 4-bit (the MLX 4-bit reference)
# Every projection, expert and table as affine 4-bit codes (compress_qwen4_35b_a3b_a4.yaml at tiny widths, group 32:
# the tiny shared-expert widths): the expert stacks run suc_switch_affine_tab (metal::SwitchLinear, affine experts).
A4 = {"kind": "affine", "bits": 4, "group_size": 32}
A4_PLAN = {"mode": "uniform", "codec": "affine_b4_g32", "allocation_unit": "expert_stack", "candidates": [A4],
           "embedding_codec": {"kind": "affine", "bits": 4, "group_size": 32}}


@pytest.fixture(scope="module")
def q4moe_a4(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("q4cpp_moe_a4")
    return _compress(tmp, plan=A4_PLAN, family="qwen4_moe", **MOE128)


def test_qwen4_moe_affine_experts_file(q4moe_a4):
    from suc.io.suc1 import SucModel

    sm = SucModel.load(q4moe_a4)
    reps = {n: sm.descriptor(n)["representation_type"] for n in sm.names()}
    experts = [n for n in reps if ".experts." in n]
    assert experts and all(reps[n] == "affine" for n in experts)


def test_qwen4_moe_affine_experts_match_python(q4moe_a4, tmp_path):
    """Affine expert stacks: decode bit-identical to the Python runtime (decoded weights through mlx-lm SwitchGLU)."""
    _graph_vs_python(q4moe_a4, "raw", tmp_path, "qwen4_moe")


def test_qwen4_moe_affine_experts_prefill(q4moe_a4, tmp_path, monkeypatch):
    """Row-exact batched prefill = token prefill for every tile height (any NB of suc_switch_affine_tab is row-exact);
    fast batched prefill within the qwen4_exp KL bounds."""
    ref, rr = _cpp(q4moe_a4, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=6)
    for chunk, bt in [("7", None), ("64", None), ("64", "16"), ("5", "2"), ("16", "4")]:
        if bt:
            monkeypatch.setenv("SUC_TILE_BT", bt)
        else:
            monkeypatch.delenv("SUC_TILE_BT", raising=False)
        gen, rec = _cpp(q4moe_a4, tmp_path, "--prefill", "exact", "--chunk", chunk, tokens=LONG_PROMPT, steps=6)
        assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], (chunk, bt)
        assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], (chunk, bt)
        assert gen == ref
    monkeypatch.delenv("SUC_TILE_BT", raising=False)
    _fast_vs_token(q4moe_a4, tmp_path, monkeypatch, LONG_PROMPT, [("7", None), ("48", None), ("48", "16")])


def test_qwen4_moe_affine_experts_refuse_streaming(q4moe_a4, tmp_path):
    r = subprocess.run([str(GENERATE), str(q4moe_a4), "--tokens", "5,6", "--steps", "1", "--expert-budget",
                        str(1 << 30)], capture_output=True, text=True)
    assert r.returncode != 0 and "cannot be streamed" in r.stderr


@pytest.mark.parametrize("which", ["qwen4_exp", "qwen4_moe"])
def test_streamed_decode_pipelined_bit_identical(q4_files, q4moe_files, which, tmp_path, monkeypatch):
    """Streamed decode with pipelined host syncs (PipelinedSync, SUC_STREAM_PIPELINE=1) = the same with plain syncs
    (the default) = resident experts: greedy tokens, and the last prompt token's logits / streams (token prefill
    runs the decode-step path), with few slots (misses and evictions at most layers), also with expert prefetch."""
    path = (q4_files if which == "qwen4_exp" else q4moe_files)["raw"]
    ref, rr = _cpp(path, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=8)
    _, rec = _cpp(path, tmp_path, "--expert-budget", str(1 << 34), steps=2)
    st = rec["expert_streaming"]
    budget = str(st["layers"] * 3 * st["slot_bytes_max"])
    monkeypatch.setenv("SUC_STREAM_OPTIMISTIC", "0")   # plain syncs (the optimistic default has its own test)
    for pipe, spin in (("1", "1"), ("1", "0"), ("0", "1")):
        monkeypatch.setenv("SUC_STREAM_PIPELINE", pipe)
        monkeypatch.setenv("SUC_STREAM_SPIN", spin)   # spin-polled end-of-routing signal vs waitUntilCompleted
        for extra in ([], ["--expert-prefetch"]):
            gen, rec = _cpp(path, tmp_path, "--prefill", "token", "--expert-budget", budget, *extra, tokens=LONG_PROMPT,
                            steps=8)
            assert gen == ref, (pipe, extra)
            assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], (pipe, extra)
            assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], (pipe, extra)
            xs = rec["expert_streaming"]
            assert xs["misses"] > 0 and xs["evictions"] > 0 and xs["split_calls"] > 0
    monkeypatch.delenv("SUC_STREAM_PIPELINE", raising=False)
    monkeypatch.delenv("SUC_STREAM_SPIN", raising=False)
    monkeypatch.delenv("SUC_STREAM_OPTIMISTIC", raising=False)


@pytest.mark.parametrize("which", ["qwen4_exp", "qwen4_moe"])
def test_streamed_decode_optimistic_bit_identical(q4_files, q4moe_files, which, tmp_path, monkeypatch):
    """Optimistic streamed decode (SUC_STREAM_OPTIMISTIC: segments of layers without host syncs, residency checked on
    the GPU, re-run from the first missed layer with restored layer states) = plain streamed = resident: greedy tokens
    and the last prompt token's logits / streams (token prefill runs the decode-step path), with few slots; also with
    every streamed layer forced to miss once per step (SUC_STREAM_FORCE_MISS=1: every state restore path runs)."""
    path = (q4_files if which == "qwen4_exp" else q4moe_files)["raw"]
    ref, rr = _cpp(path, tmp_path, "--prefill", "token", tokens=LONG_PROMPT, steps=8)
    _, rec = _cpp(path, tmp_path, "--expert-budget", str(1 << 34), steps=2)
    st = rec["expert_streaming"]
    budget = str(st["layers"] * 3 * st["slot_bytes_max"])
    for seg, force in (("1", "0"), ("4", "0"), ("auto", "0"), ("4", "1"), ("1", "1")):
        monkeypatch.setenv("SUC_STREAM_OPTIMISTIC", seg)
        monkeypatch.setenv("SUC_STREAM_FORCE_MISS", force)
        gen, rec = _cpp(path, tmp_path, "--prefill", "token", "--expert-budget", budget, tokens=LONG_PROMPT, steps=8)
        assert gen == ref, (seg, force)
        assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], (seg, force)
        assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], (seg, force)
        # auto: 16 plain warm-up calls, then an ABBA comparison round (12 optimistic calls): only some steps run it
        assert rec["optimistic_steps"] >= (12 if seg == "auto" else len(LONG_PROMPT) + 7), (seg, force)
        assert rec["optimistic_replays"] > 0 and rec["expert_streaming"]["misses"] > 0, (seg, force)
        if force == "1":
            assert rec["optimistic_replays"] >= rec["optimistic_steps"], (seg, force)
    monkeypatch.delenv("SUC_STREAM_OPTIMISTIC", raising=False)
    monkeypatch.setenv("SUC_STREAM_FORCE_MISS", "0")
    # default: auto when SUC_STREAM_OPTIMISTIC is unset; "0" and SUC_STREAM_PIPELINE=1 run plain / pipelined syncs
    for env, opt_on in (({}, True), ({"SUC_STREAM_OPTIMISTIC": "0"}, False), ({"SUC_STREAM_PIPELINE": "1"}, False)):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        gen, rec = _cpp(path, tmp_path, "--prefill", "token", "--expert-budget", budget, tokens=LONG_PROMPT, steps=8)
        assert gen == ref and rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], env
        assert (rec["optimistic_steps"] >= 12) if opt_on else (rec["optimistic_steps"] == 0), (env, rec["optimistic_steps"])
        for k in env:
            monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("SUC_STREAM_FORCE_MISS", raising=False)


@pytest.mark.parametrize("which", ["qwen4_exp", "qwen4_moe"])
def test_streamed_fast_prefill_expert_groups_match_resident(q4_files, q4moe_files, which, tmp_path):
    """Streamed batched prefill (expert-grouped fetches, the CLI's default chunk as resident) = resident batched
    prefill bit for bit (same chunk, same tiles), from empty slots (--expert-cold-start) and with few slots (many fetch
    groups per layer, prefetch of the next group)."""
    path = (q4_files if which == "qwen4_exp" else q4moe_files)["raw"]
    _, rec = _cpp(path, tmp_path, "--expert-budget", str(1 << 34), steps=2)
    st = rec["expert_streaming"]
    long300 = [int(x) for x in np.random.default_rng(11).integers(2, 127, size=300)]
    # 49 tokens: small-chunk groups (as large as the slots); 300 tokens: half-slot groups with the next one prefetched
    for prompt in (LONG_PROMPT, long300):
        ref, rr = _cpp(path, tmp_path, tokens=prompt, steps=6)
        assert rr["prefill"] == "batch" and rr["chunk"] == len(prompt)
        for slots in (3, 2 * st["slots"] // st["layers"]):
            budget = str(st["layers"] * slots * st["slot_bytes_max"])
            gen, rec = _cpp(path, tmp_path, "--expert-budget", budget, "--expert-cold-start", tokens=prompt, steps=6)
            assert rec["chunk"] == rr["chunk"]
            assert rec["prefill_logits_sha256"] == rr["prefill_logits_sha256"], (len(prompt), slots)
            assert rec["prefill_streams_sha256"] == rr["prefill_streams_sha256"], (len(prompt), slots)
            assert gen == ref
            p = rec["expert_streaming_prefill"]
            assert p["misses"] > 0 and p["requests"] == p["hits"] + p["misses"]
            if slots == 3:
                assert rec["prefill_chunk_fetches"] > st["layers"]
                assert (p["prefetch_issued"] > 0) == (len(prompt) >= 256)


@pytest.mark.parametrize("variant", ["raw", "affine"])
def test_f32_activations_close_to_bf16(q4_files, variant, tmp_path, monkeypatch):
    """--dtype f32 = the bf16 graph at higher precision: logits within rounding of the bf16 run, and every launch within
    its pipeline's threadgroup limit (Metal API validation in assert mode). Regression: q4_sdpa_vector_sel<float, 256,
    256> compiled to an 832-thread limit on M1 Ultra (1,024 for bfloat; M3: 1,024 for both) and ran at 1,024 threads:
    undefined results, Qwen4-35B-A3B 2k-token NLL 3.84 vs bf16 3.30 (Qwen3.8-27B 4.06 vs 3.26). The wide file showed
    it only as KL mean 2.7e-3 / max 0.021 (fixed: 1.5e-4 / 2.3e-3); the validation layer catches the launch itself."""
    path = q4_files[variant]
    ref, _ = _cpp(path, tmp_path, "--logits-out", str(tmp_path / "b.npy"), "--dtype", "bf16", tokens=LONG_PROMPT,
                  steps=2)
    monkeypatch.setenv("MTL_DEBUG_LAYER", "1")
    monkeypatch.setenv("MTL_DEBUG_LAYER_ERROR_MODE", "assert")
    for prefill in ("batch", "token"):
        _cpp(path, tmp_path, "--logits-out", str(tmp_path / "f.npy"), "--dtype", "f32", "--prefill", prefill,
             "--force", ",".join(map(str, ref)), tokens=LONG_PROMPT, steps=2)
        kl = _row_kl(np.load(tmp_path / "f.npy"), np.load(tmp_path / "b.npy"))
        print(f"\n[{q4_kind(path)} {variant} {prefill}] f32 vs bf16 KL mean {kl.mean():.3g} max {kl.max():.3g}")
        assert kl.mean() < 1e-3 and kl.max() < 0.01, (prefill, kl.mean(), kl.max(), int(kl.argmax()))

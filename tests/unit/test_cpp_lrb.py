"""Low-rank binary (lrb) tensors in SUC1 and the C++/Metal runtime (decode.cpp, metal::Linear, the qwen3 graph) against
the Python side of the same files.

1. SUC1: write / load round trip (global_flags bit 3, representation lrb, u_sign / vt_sign u32 words); files without
   lrb keep their flags (old files load unchanged).
2. Reference decoder: suc1-decode vs SucModel.decode_tensor. Both accumulate in float64 and round once to float32,
   in different summation orders: equal up to one float32 rounding step.
3. One linear (suc1-linear): GPU vs the CPU reference decoder (tolerance), and bit-exact vs
   suc.kernels.lrb_matmul.LrbLinear (= module_from_encoded of the file's tensor) for f32 / f16 / bf16 on every path of
   lrb_matmul_metal "auto" (rec at one row, tg in chunks of 8 rows, mma2 / mma from the tuned mma_min_batch) and the
   forced paths; the row-exact batch equals the one-row launches row for row.
4. Model graph (suc1-generate, teacher-forced decode): a tiny qwen3 with every projection lrb, separate and fused
   projection plans: hidden states and logits bit-identical to the Python runtime; batched prefill within rounding.

Skipped unless the C++ tools are built (cpp/build.sh) into $SUC_CPP_BUILD (default ~/suc-local/cpp-build).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from suc.io.suc1 import FLAG_LOWRANK_BINARY, SucModel, write_suc1
from suc.quant.codecs import VectorCodebook
from suc.quant.lowrank_binary import LowRankBinaryCodec

BUILD = Path(os.environ.get("SUC_CPP_BUILD", Path.home() / "suc-local" / "cpp-build"))
DECODE, LINEAR, GENERATE = (BUILD / n for n in ("suc1-decode", "suc1-linear", "suc1-generate"))

REL_L2 = {"f32": 2e-5, "f16": 3e-3, "bf16": 2e-2}


def lrb(rank: int, paths: int) -> LowRankBinaryCodec:
    return LowRankBinaryCodec(rank=rank, paths=paths, rotation="itq", itq_iters=3)


# (codec, shape): ranks below / at / above a 32-bit word, one and two paths, partial row groups
DENSE = {
    "lrb_r17_p1": (lrb(17, 1), (72, 256)),
    "lrb_r32_p1": (lrb(32, 1), (64, 128)),
    "lrb_r45_p2": (lrb(45, 2), (96, 256)),
    "lrb_r70_p2": (lrb(70, 2), (40, 512)),
    "lrb_r96_p2_wide": (lrb(96, 2), (4608, 512)),   # out > 4096: rec with 2 threadgroups
}


def _w(shape, seed) -> mx.array:
    return mx.array((np.random.default_rng(seed).standard_normal(shape) / np.sqrt(shape[1])).astype(np.float32))


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def _run(tool: Path, *args: str) -> subprocess.CompletedProcess:
    r = subprocess.run([str(tool), *args], capture_output=True, text=True)
    if r.returncode != 0 and "no Metal device" in r.stderr:
        pytest.skip("no Metal device")
    assert r.returncode == 0, r.stderr
    return r


needs_cpp = pytest.mark.skipif(not (LINEAR.exists() and GENERATE.exists() and DECODE.exists()),
                               reason=f"C++ Metal tools not built in {BUILD} (run cpp/build.sh)")


@pytest.fixture(scope="module")
def dense(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("lrb_dense") / "dense.suc1"
    tensors = {f"t.{k}.weight": c.encode(_w(shape, i + 1), seed=i + 3) for i, (k, (c, shape)) in enumerate(DENSE.items())}
    tensors["t.vq.weight"] = VectorCodebook(16, block_size=8, kmeans_iters=2).encode(_w((32, 64), 9), seed=1)
    write_suc1(p, architecture={"model_type": "qwen3"}, tokenizer_id="tok", tensors=tensors)
    return p


# ------------------------------------------------------------------------------------------------ SUC1 container

def test_suc1_lrb_round_trip(dense: Path, tmp_path: Path) -> None:
    from suc.quant.lowrank_binary import decode_lrb

    sm = SucModel.load(dense)
    assert sm.global_flags & FLAG_LOWRANK_BINARY
    for k, (c, shape) in DENSE.items():
        d = sm.descriptor(f"t.{k}.weight")
        assert d["representation_type"] == "lrb" and d["index_bits"] == 1
        assert d["block_size"] == d["params"]["rank"] and d["residual_type"] == "none"
        e = sm.encoded(f"t.{k}.weight")
        ref = c.encode(_w(shape, list(DENSE).index(k) + 1), seed=list(DENSE).index(k) + 3)
        for a in ("u_sign", "vt_sign", "h", "g", "l"):
            assert np.array_equal(np.array(e.arrays[a]), np.array(ref.arrays[a])), (k, a)
        w = np.array(sm.decode_tensor(f"t.{k}.weight"))
        dec = np.array(decode_lrb(ref).astype(mx.float32))
        assert np.allclose(w, dec, rtol=1e-4, atol=1e-5)
    # a file without lrb tensors keeps bit 3 clear
    p = tmp_path / "vq.suc1"
    write_suc1(p, architecture={"model_type": "qwen3"}, tokenizer_id="tok",
               tensors={"t.vq.weight": VectorCodebook(16, block_size=8, kmeans_iters=2).encode(_w((32, 64), 9), seed=1)})
    assert not SucModel.load(p).global_flags & FLAG_LOWRANK_BINARY


# ------------------------------------------------------------------------------------------------ C++ decoder

@needs_cpp
def test_cpp_decode_matches_python(dense: Path, tmp_path: Path) -> None:
    out = tmp_path / "cpp"
    _run(DECODE, str(dense), "--all", "--out", str(out))
    sm = SucModel.load(dense)
    for n in sm.names():
        ref, got = np.array(sm.decode_tensor(n)), np.load(out / f"{n}.npy")
        assert got.shape == ref.shape, n
        if sm.descriptor(n)["representation_type"] != "lrb":
            assert np.array_equal(_bits(got), _bits(ref)), n
            continue
        # float64 sums in two orders, one float32 rounding each: at most one ulp apart, almost always equal
        ulp = np.abs(_bits(got).astype(np.int64) - _bits(ref).astype(np.int64))
        assert ulp.max() <= 1 and (ulp == 0).mean() > 0.99, (n, int(ulp.max()), float((ulp == 0).mean()))


# ------------------------------------------------------------------------------------------------ one linear

def _rows(r: subprocess.CompletedProcess) -> list[dict]:
    return [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]


@needs_cpp
@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_gpu_matches_cpu_reference(dense: Path, dtype: str) -> None:
    rows = [r for r in _rows(_run(LINEAR, str(dense), "--all", "--json", "--dtype", dtype, "--batches", "1,3,8,9,70"))
            if r["tensor"] != "t.vq.weight"]
    assert {r["tensor"] for r in rows} == {f"t.{k}.weight" for k in DENSE}
    bad = [(r["tensor"], r["batch"], r["rel_l2"]) for r in rows if not r["finite"] or r["rel_l2"] > REL_L2[dtype]]
    assert not bad, bad
    assert all(r["copied_bytes"] == 0 and r["zero_copy_bytes"] > 0 for r in rows)   # read in place


def _python(name: str, sm: SucModel, x: np.ndarray, dtype, path: str) -> np.ndarray:
    from suc.kernels.lrb_matmul import LrbLinear, lrb_arrays, lrb_matmul_metal
    from suc.runtime.compressed_model import module_from_encoded

    e = sm.encoded(name)
    xm = mx.array(x).astype(dtype)
    if path == "auto":
        mod = module_from_encoded(e)
        assert isinstance(mod, LrbLinear)
        y = mod(xm)
    else:
        y = lrb_matmul_metal(xm, *lrb_arrays(e), rank=int(e.params["rank"]), path={"vec": "tg", "mma": "mma"}[path],
                             out_dtype=dtype)
    return np.array(y.astype(mx.float32))


@needs_cpp
@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_bit_exact_vs_python(dense: Path, tmp_path: Path, dtype: str) -> None:
    from suc.kernels.lrb_matmul import mma_min_batch

    mdt = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16}[dtype]
    sm = SucModel.load(dense)
    xp, yp = tmp_path / "x.npy", tmp_path / "y.npy"
    mmb = mma_min_batch()
    runs = [(b, "auto") for b in (1, 2, 3, 8, 9, 17, mmb - 1, mmb, mmb + 6)] + \
           [(1, "vec"), (5, "vec"), (12, "vec"), (3, "mma"), (40, "mma")]
    bad = []
    for k, (_, shape) in DENSE.items():
        name = f"t.{k}.weight"
        for b, path in runs:
            if shape[0] > 4096 and b > 9:
                continue
            x = np.random.default_rng(b).standard_normal((b, shape[1])).astype(np.float32)
            np.save(xp, x)
            _run(LINEAR, str(dense), "--tensor", name, "--x", str(xp), "--y-out", str(yp), "--dtype", dtype,
                 "--path", path, "--json")
            ref, got = _python(name, sm, x, mdt, path), np.load(yp)
            if not np.array_equal(_bits(got), _bits(ref)):
                bad.append((name, b, path, int((got != ref).sum()), float(np.abs(got - ref).max())))
    assert not bad, f"C++ GPU output differs from the MLX LrbLinear: {bad}"


@needs_cpp
def test_rows_exact_equals_single_rows(dense: Path, tmp_path: Path) -> None:
    sm = SucModel.load(dense)
    xp, yp = tmp_path / "x.npy", tmp_path / "y.npy"
    for k in ("lrb_r17_p1", "lrb_r70_p2"):
        name = f"t.{k}.weight"
        x = np.random.default_rng(7).standard_normal((11, DENSE[k][1][1])).astype(np.float32)
        np.save(xp, x)
        _run(LINEAR, str(dense), "--tensor", name, "--x", str(xp), "--y-out", str(yp), "--dtype", "bf16", "--rows-exact")
        got = np.load(yp)
        for r in range(x.shape[0]):
            ref = _python(name, sm, x[r:r + 1], mx.bfloat16, "auto")
            assert np.array_equal(_bits(got[r:r + 1]), _bits(ref)), (name, r)


# ------------------------------------------------------------------------------------------------ model graph

QWEN3 = {r: lrb(rank, paths) for r, rank, paths in (
    ("self_attn.q_proj", 40, 2), ("self_attn.k_proj", 24, 1), ("self_attn.v_proj", 24, 2),
    ("self_attn.o_proj", 40, 1), ("mlp.gate_proj", 48, 2), ("mlp.up_proj", 48, 2), ("mlp.down_proj", 64, 1))}
PROMPT = [5, 17, 300, 42, 7, 99]


@needs_cpp
@pytest.mark.parametrize("fused", [False, True])
def test_qwen3_graph(tmp_path, fused) -> None:
    import test_cpp_generate as g

    f = g._tiny_file(tmp_path / "tiny.suc1", True, codecs=QWEN3, shared_seeds=True)
    sm = SucModel.load(f, verify=False)
    assert sum(sm.descriptor(n)["representation_type"] == "lrb" for n in sm.names()) == 2 * 7
    r = g._compare(f, PROMPT, 12, tmp_path, 1e-4, fused=fused)
    assert r["agree"] == 1.0


@needs_cpp
def test_qwen3_batch_prefill(tmp_path) -> None:
    """Chunked prefill vs token by token: chunks run the tg kernel on several rows (another accumulation blocking than
    the one-row rec launch of decode): rounding-level spread only; the greedy tokens agree."""
    import test_cpp_generate as g
    from suc.runtime.suc1_model import kl_rows

    f = g._tiny_file(tmp_path / "tiny.suc1", True, codecs=QWEN3, shared_seeds=True)
    prompt = [5, 17, 300, 42, 7, 99, 11, 250, 3, 64, 128]
    gt = g._cpp(f, prompt, 8, tmp_path, "--prefill", "token")
    lt, ht = np.load(tmp_path / "logits.npy"), np.load(tmp_path / "hidden.npy")
    for chunk in ("4", "8"):
        gb = g._cpp(f, prompt, 8, tmp_path, "--prefill", "batch", "--chunk", chunk)
        lb, hb = np.load(tmp_path / "logits.npy"), np.load(tmp_path / "hidden.npy")
        assert np.linalg.norm(hb - ht) / np.linalg.norm(ht) < 2e-2
        assert kl_rows(lt, lb).max() < 1e-3 and gb == gt


# ------------------------------------------------------------------------------------------------ expert stacks

MOE = BUILD / "suc1-moe"
EXPERTS = {"gate_proj": lrb(24, 2), "up_proj": lrb(40, 1), "down_proj": lrb(33, 2)}


@pytest.fixture(scope="module")
def moe(tmp_path_factory):
    import test_cpp_generate as g
    from suc.runtime.suc1_model import load_suc1_model

    path = g._moe_file(tmp_path_factory.mktemp("lrb_moe") / "moe.suc1", g.ARCH_MOE, codecs=QWEN3,
                       expert_codecs=EXPERTS)
    model, _, _ = load_suc1_model(path, group=False)
    return {"path": path, "model": model, "E": g.ARCH_MOE["num_experts"]}


def _moe_layer(moe):
    for i, layer in enumerate(moe["model"].model.layers):
        if hasattr(layer.mlp, "switch_mlp"):
            return i, layer.mlp
    raise AssertionError("no MoE layer")


@needs_cpp
@pytest.mark.parametrize("dtype", ["bf16", "f16"])
def test_switch_matches_python(moe, tmp_path, dtype) -> None:
    """SwitchLinear (offset-table lrb kernels, every routed row its own tile) == LrbSwitchLinear.rows bit for bit, for
    every requested stack layout and expert tiling (the tiles only reorder rows)."""
    from suc.kernels.lrb_matmul import LrbSwitchLinear

    mdt = {"bf16": mx.bfloat16, "f16": mx.float16}[dtype]
    rng = np.random.default_rng(3)
    li, mlp = _moe_layer(moe)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(mlp.switch_mlp, proj)
        assert isinstance(mod, LrbSwitchLinear)
        for n in (1, 3, 8, 40):
            x = mx.array(rng.standard_normal((n, mod.in_features)).astype(np.float32)).astype(mdt)
            eidx = rng.integers(0, moe["E"], n).astype(np.uint32)
            if n >= 3:
                eidx[1] = eidx[0]
            ref = np.array(mod.rows(x, mx.array(eidx)).astype(mx.float32))
            np.save(tmp_path / "x.npy", np.array(x.astype(mx.float32)))
            np.save(tmp_path / "e.npy", eidx.astype(np.float32))
            base = [str(moe["path"]), "--layer", str(li), "--stack", proj, "--x", str(tmp_path / "x.npy"), "--eidx",
                    str(tmp_path / "e.npy"), "--y-out", str(tmp_path / "y.npy"), "--dtype", dtype, "--no-verify"]
            for extra in (["--layout", "auto"], ["--layout", "table"], ["--tiles", "4"]):
                env = {"SUC_TILE_BT": "4"} if "--tiles" in extra else None
                r = subprocess.run([str(MOE), *base, *extra], capture_output=True, text=True,
                                   env={**os.environ, **(env or {})})
                assert r.returncode == 0, r.stderr
                y = np.load(tmp_path / "y.npy")
                assert y.shape == ref.shape and np.array_equal(_bits(y), _bits(ref)), \
                    (proj, n, extra, int((y != ref).sum()), float(np.abs(y - ref).max()))


@needs_cpp
@pytest.mark.parametrize("fused", [False, True])
def test_qwen3_moe_graph(moe, tmp_path, fused) -> None:
    import test_cpp_generate as g
    from suc.runtime.suc1_model import greedy

    r = g._compare(moe["path"], PROMPT, 12, tmp_path, 1e-4, fused=fused)
    assert r["agree"] == 1.0
    assert greedy(r["model"], PROMPT, 12) == r["gen"]

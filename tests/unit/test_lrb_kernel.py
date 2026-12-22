"""lrb Metal kernels (suc.kernels.lrb_matmul) vs the Python reference decoder: max / mean abs and relative error."""
import mlx.core as mx
import numpy as np
import pytest

from suc.kernels.lrb_matmul import (lrb_arrays, lrb_gather_matmul_metal, lrb_matmul_metal,
                                    lrb_matmul_reference)
from suc.quant.lowrank_binary import LowRankBinaryCodec


def _enc(out, inn, rank, paths, seed=0, rotate_in=False):
    w = mx.random.normal((out, inn), key=mx.random.key(seed))
    return LowRankBinaryCodec(rank=rank, paths=paths, rotation="itq", itq_iters=3,
                              rotate_in=rotate_in).encode(w, seed=seed)


def _rel(y, ref):
    err = mx.abs(y.astype(mx.float32) - ref)
    return float(mx.sqrt(mx.sum(err ** 2) / mx.sum(ref ** 2))), float(err.max()), float(err.mean())


@pytest.mark.parametrize("rank,paths", [(1, 1), (17, 1), (32, 1), (45, 2), (70, 2)])
@pytest.mark.parametrize("batch,path,rows", [(1, "vec", 1), (1, "vec", 4), (3, "vec", 2), (8, "vec", 8),
                                             (11, "vec", None), (1, "tg", 1), (1, "tg", 4), (3, "tg", 8),
                                             (8, "tg", 2), (13, "tg", None), (1, "mma", None), (9, "mma", None),
                                             (40, "mma", None)])
def test_lrb_kernel_matches_reference_f32(rank, paths, batch, path, rows):
    e = _enc(72, 256, rank, paths)
    x = mx.random.normal((batch, 256), key=mx.random.key(3))
    ref = lrb_matmul_reference(x, e)
    y = lrb_matmul_metal(x, *lrb_arrays(e), rank=e.params["rank"], path=path, rows=rows)
    rel, mx_, mean = _rel(y, ref)
    assert y.shape == ref.shape and y.dtype == mx.float32
    # float32 x: vec is exact up to summation order; mma tiles are float32 too
    assert rel < 1e-5, (rel, mx_, mean)


@pytest.mark.parametrize("path,mode", [("vec", 0), ("vec", 1), ("tg", 0), ("tg", 1), ("mma", None)])
@pytest.mark.parametrize("batch", [1, 5])
def test_lrb_kernel_fp16(path, mode, batch):
    e = _enc(96, 512, 80, 2, seed=1)
    x = mx.random.normal((batch if path != "mma" else 33, 512), key=mx.random.key(4)).astype(mx.float16)
    ref = lrb_matmul_reference(x, e)
    y = lrb_matmul_metal(x, *lrb_arrays(e), rank=80, path=path, mode=mode)
    rel, mx_, mean = _rel(y, ref)
    assert y.dtype == mx.float16 and rel < 2e-3, (rel, mx_, mean)


def test_lrb_kernel_bf16_auto():
    e = _enc(64, 128, 20, 1, seed=2)
    for b in (1, 20):
        x = mx.random.normal((b, 128), key=mx.random.key(b)).astype(mx.bfloat16)
        rel, *_ = _rel(lrb_matmul_metal(x, *lrb_arrays(e), rank=20), lrb_matmul_reference(x, e))
        assert rel < 1e-2


def test_lrb_rotate_in_matches_decoded_weight():
    from suc.quant.hadamard import rht
    from suc.quant.lowrank_binary import decode_lrb
    e = _enc(48, 256, 24, 1, seed=5, rotate_in=True)
    x = mx.random.normal((2, 256), key=mx.random.key(6))
    xr = rht(x, e.params["seed_in"])
    y = lrb_matmul_metal(xr, *lrb_arrays(e), rank=24, path="vec")
    rel, *_ = _rel(y, x @ decode_lrb(e).T)
    assert rel < 1e-4


@pytest.mark.parametrize("tile,path", [(1, "vec"), (3, "vec"), (8, "vec"), (1, "tg"), (5, "tg"), (12, "mma"), (70, "mma")])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_lrb_switch_matches_per_expert(tile, path, dtype):
    n_e, rank = 4, 40
    encs = [_enc(64, 128, rank, 2, seed=10 + i) for i in range(n_e)]
    stack = [mx.stack([lrb_arrays(e)[j] for e in encs]) for j in range(5)]
    tiles = mx.array(np.array([2, 0, 3, 2, 1], np.uint32))
    x = mx.random.normal((tiles.shape[0] * tile, 128), key=mx.random.key(7)).astype(getattr(mx, dtype))
    y = lrb_gather_matmul_metal(x, *stack, tiles, rank=rank, tile=tile, path=path)
    for t, ei in enumerate(tiles.tolist()):
        ref = lrb_matmul_reference(x[t * tile:(t + 1) * tile], encs[ei])
        rel, *_ = _rel(y[t * tile:(t + 1) * tile], ref)
        assert rel < (1e-5 if dtype == "float32" else 3e-3), (t, rel)


def test_lrb_bad_shapes():
    e = _enc(32, 64, 8, 1)
    with pytest.raises(ValueError):
        lrb_matmul_metal(mx.zeros((1, 64)), *lrb_arrays(e), rank=9)
    with pytest.raises(ValueError):
        lrb_matmul_metal(mx.zeros((1, 64)), *lrb_arrays(e), rank=8, path="x")


def test_tune_lrb_writes_section(tmp_path, monkeypatch):
    from suc.kernels import autotune
    monkeypatch.setenv("SUC_TUNING_CACHE", str(tmp_path / "t.json"))
    autotune.clear_memory_cache()
    try:
        sec = autotune.tune_lrb(shapes=((64, 128),), target_mb=0.01, reps=1, modes=(1,))
        assert set(sec["choice"]["vec_rows"]["1"]) == {"1", "2", "4", "8"}
        assert autotune.lrb_choice("mma_min_batch") == sec["choice"]["mma_min_batch"]
        e = _enc(64, 128, 20, 1)
        x = mx.random.normal((2, 128), key=mx.random.key(0))
        rel, *_ = _rel(lrb_matmul_metal(x, *lrb_arrays(e), rank=20), lrb_matmul_reference(x, e))
        assert rel < 1e-5
    finally:
        autotune.clear_memory_cache()


@pytest.mark.parametrize("ks", [1, 2, 4, 8])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("nwl", [1, 2, 4])
def test_lrb_vec_split_k(ks, batch, nwl):
    import suc.kernels.lrb_matmul as K
    e = _enc(64, 1024, 60, 2, seed=3)
    x = mx.random.normal((batch, 1024), key=mx.random.key(9))
    a = lrb_arrays(e)
    rp = 64
    t = K._stage("vec", 1, x, a[1], a[3], a[4], np_=2, rank=60, rp=rp, inn=1024, out=64, out_dtype=mx.float32,
                 rows=2, mode=0, ks=ks, nwl=nwl)
    y = K._stage("vec", 2, t, a[0], a[2], a[2], np_=2, rank=60, rp=rp, inn=1024, out=64, out_dtype=mx.float32,
                 rows=2, mode=0, ks=1)
    rel, *_ = _rel(y, lrb_matmul_reference(x, e))
    assert rel < 1e-5


@pytest.mark.parametrize("rank,paths", [(17, 1), (70, 2), (128, 1)])
@pytest.mark.parametrize("batch,dtype", [(1, "float32"), (2, "float32"), (1, "float16"), (2, "float16")])
@pytest.mark.parametrize("ntg", [1, 4, 32])
@pytest.mark.skip(reason="grid barrier hangs when the GPU is shared (docs/littlebit_L3.md §7)")
def test_lrb_one_launch(rank, paths, batch, dtype, ntg):
    from suc.kernels.lrb_matmul import lrb_one_metal, new_counter
    e = _enc(128, 256, rank, paths, seed=4)
    cnt = new_counter()
    x = mx.random.normal((batch, 256), key=mx.random.key(11)).astype(getattr(mx, dtype))
    ref = lrb_matmul_reference(x, e)
    for _ in range(3):      # the counter keeps increasing across calls
        y = lrb_one_metal(x, *lrb_arrays(e), cnt, rank=e.params["rank"], ntg=ntg)
        rel, *_ = _rel(y, ref)
        assert rel < (1e-5 if dtype == "float32" else 3e-3), rel


@pytest.mark.parametrize("rank,paths", [(17, 1), (45, 2), (70, 2), (200, 1)])
@pytest.mark.parametrize("batch", [5, 64, 100])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_lrb_mma2(rank, paths, batch, dtype):
    e = _enc(200, 256, rank, paths, seed=6)
    x = mx.random.normal((batch, 256), key=mx.random.key(12)).astype(getattr(mx, dtype))
    ref = lrb_matmul_reference(x, e)
    y = lrb_matmul_metal(x, *lrb_arrays(e), rank=e.params["rank"], path="mma2")
    rel, *_ = _rel(y, ref)
    assert y.shape == ref.shape and rel < (3e-3 if dtype == "float16" else 1e-2), rel


@pytest.mark.parametrize("rank,paths", [(17, 1), (70, 2), (128, 1)])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("ntg,sg", [(1, 4), (3, 16), (8, 16)])
def test_lrb_rec(rank, paths, batch, ntg, sg):
    from suc.kernels.lrb_matmul import lrb_rec_metal
    e = _enc(120, 256, rank, paths, seed=7)
    x = mx.random.normal((batch, 256), key=mx.random.key(13)).astype(mx.float16)
    y = lrb_rec_metal(x, *lrb_arrays(e), rank=e.params["rank"], ntg=ntg, sg=sg)
    rel, *_ = _rel(y, lrb_matmul_reference(x, e))
    assert y.shape == (batch, 120) and rel < 3e-3, rel


def test_lrb_auto_uses_rec_small_decode():
    import suc.kernels.lrb_matmul as K
    e = _enc(128, 256, 40, 1, seed=8)
    x = mx.random.normal((1, 256), key=mx.random.key(14)).astype(mx.float16)
    assert K.rec_choice(1, 1, 64, 256, 128, mx.float16) == (1, 24)
    assert K.rec_choice(2, 1, 64, 256, 128, mx.float16) is None
    rel, *_ = _rel(lrb_matmul_metal(x, *lrb_arrays(e), rank=40), lrb_matmul_reference(x, e))
    assert rel < 3e-3

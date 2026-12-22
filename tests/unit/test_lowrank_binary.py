"""Low-rank binary codec lrb (suc.quant.lowrank_binary, docs/littlebit_plan.md §3 L1)."""
import mlx.core as mx
import numpy as np
import pytest

from suc.allocation.greedy import build_candidates
from suc.config import CodecConfig
from suc.quant.codecs import make_codec
from suc.quant.lowrank_binary import (LowRankBinaryCodec, decode_lrb, fit_path, lrb_bits, pack_signs, rank_for,
                                      unpack_signs)
from suc.quant.packing import pack_indices
from suc.quant.residual import ResidualCodec
from tests.unit.tiny_models import tiny_qwen3, tiny_qwen3_moe


def _lowrankish(out=96, inn=128, seed=0, decay=0.6) -> mx.array:
    """Gaussian factors with a power-law spectrum (sigma_k ~ k^-decay), like trained weights."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((out, out)))
    v, _ = np.linalg.qr(rng.standard_normal((inn, inn)))
    s = np.arange(1, min(out, inn) + 1, dtype=np.float64) ** -decay
    w = (u[:, :s.size] * s) @ v[:, :s.size].T
    return mx.array((0.02 * w / np.sqrt((w ** 2).mean())).astype(np.float32))


def _rel(w, w_hat) -> float:
    w = w.astype(mx.float32)
    return float(mx.sum((w - w_hat) ** 2) / mx.sum(w * w))


def test_pack_signs_matches_rows_u32le_bitstream() -> None:
    rng = np.random.default_rng(1)
    for n in (1, 31, 32, 33, 100):
        s = rng.standard_normal((7, n)).astype(np.float32)
        ref = np.array(pack_indices(mx.array((s >= 0).astype(np.int64)), 1))
        assert np.array_equal(pack_signs(s), ref)
        assert np.array_equal(np.array(unpack_signs(mx.array(ref), n)), np.where(s >= 0, 1.0, -1.0))


def test_fp_rotation_invariance() -> None:
    """(U_hat R)(V_hat R)^T == U_hat V_hat^T for the rotations the codec uses (random and Joint-ITQ)."""
    from suc.quant.lowrank_binary import latent_rotation, truncated_svd
    w = np.array(_lowrankish())
    rng = np.random.default_rng(0)
    u, s, vt = truncated_svd(w, 24, "exact", rng)
    uh, vh = u * np.sqrt(s), vt.T * np.sqrt(s)
    for rot in ("random", "itq"):
        r, _ = latent_rotation(uh, vh, rot, 20, rng)
        np.testing.assert_allclose(r @ r.T, np.eye(24), atol=2e-5)
        np.testing.assert_allclose((uh @ r) @ (vh @ r).T, uh @ vh.T, atol=2e-6)


def test_joint_itq_objective_non_increasing_and_beats_dual_svid() -> None:
    w = _lowrankish(seed=3)
    e = LowRankBinaryCodec(rank=32, itq_iters=30).encode(w, seed=5, track=True)
    tr = np.array(e.params["itq_trace"][0])
    assert np.all(np.diff(tr) <= 1e-3 * tr[0])
    assert tr[-1] < tr[0]
    raw = LowRankBinaryCodec(rank=32, rotation="none")
    itq = LowRankBinaryCodec(rank=32, itq_iters=30)
    assert _rel(w, itq.decode(itq.encode(w, seed=5))) < _rel(w, raw.decode(raw.encode(w, seed=5)))


def test_decode_encode_bit_exact_repeatable() -> None:
    w = _lowrankish(256, 384, seed=4)
    c = LowRankBinaryCodec(bpw=1.0, paths=2, itq_iters=10)
    e1, e2 = c.encode(w, seed=9), c.encode(w, seed=9)
    for k in e1.arrays:
        assert mx.array_equal(e1.arrays[k], e2.arrays[k]).item(), k
    assert mx.array_equal(c.decode(e1), c.decode(e2)).item()
    assert mx.array_equal(c.decode(e1), decode_lrb(e1)).item()


@pytest.mark.parametrize("shape,bpw,paths", [((256, 384), 1.0, 1), ((256, 384), 2.0, 2), ((192, 512), 0.8, 1),
                                             ((384, 256), 1.5, 2), ((96, 128), 6.0, 2)])
def test_bits_accounting_equals_bytes(shape, bpw, paths) -> None:
    w = _lowrankish(*shape)
    c = LowRankBinaryCodec(bpw=bpw, paths=paths, itq_iters=3)
    e = c.encode(w, seed=0)
    bits = e.bits()
    stored = sum(a.size * a.itemsize * 8 for a in e.arrays.values())
    assert bits["total"] == stored + 512 == c.bits_for(shape) == lrb_bits(*shape, e.params["rank"], paths)
    assert bits["total"] <= bpw * shape[0] * shape[1]
    r = e.params["rank"]
    if r < min(shape):
        assert lrb_bits(*shape, r + 1, paths) > bpw * shape[0] * shape[1]   # largest rank within the budget
    assert rank_for(*shape, bpw, paths) == r


def test_residual_path_reduces_error() -> None:
    w = _lowrankish(seed=6)
    one = LowRankBinaryCodec(rank=24, paths=1, itq_iters=10)
    two = LowRankBinaryCodec(rank=24, paths=2, itq_iters=10)
    assert _rel(w, two.decode(two.encode(w, seed=1))) < 0.9 * _rel(w, one.decode(one.encode(w, seed=1)))


def test_error_decreases_with_rank_and_refit_helps() -> None:
    w = _lowrankish(seed=7)
    errs = [_rel(w, (c := LowRankBinaryCodec(rank=r, itq_iters=10)).decode(c.encode(w, seed=0))) for r in (8, 32, 96)]
    assert errs[0] > errs[1] > errs[2]
    ref = LowRankBinaryCodec(rank=32, itq_iters=10, refit_l=True)
    assert _rel(w, ref.decode(ref.encode(w, seed=0))) <= errs[1] + 1e-6


def test_rotate_in_roundtrip_and_seed_in() -> None:
    w = _lowrankish(64, 128, seed=8)
    c = LowRankBinaryCodec(rank=64, rotate_in=True, itq_iters=5)
    e = c.encode(w, seed=0, seed_in=1234)
    assert e.params["seed_in"] == 1234
    full = LowRankBinaryCodec(rank=64, rotate_in=False, itq_iters=5)
    # full-rank binary approximations have comparable error with or without the input rotation; both decode finitely
    assert np.isfinite(_rel(w, c.decode(e))) and _rel(w, c.decode(e)) < 1.0
    assert _rel(w, full.decode(full.encode(w, seed=0))) < 1.0


def test_activation_weighted_lowers_weighted_error() -> None:
    w = _lowrankish(seed=10)
    c2 = mx.array(np.random.default_rng(0).lognormal(0, 1.5, size=w.shape[1]).astype(np.float32))
    c = LowRankBinaryCodec(rank=16, itq_iters=10)
    plain, weighted = c.decode(c.encode(w, seed=0)), c.decode(c.encode(w, seed=0, col_weights=c2))
    werr = lambda wh: float(mx.sum(((w - wh) ** 2) * c2[None, :]))                       # noqa: E731
    assert werr(weighted) < werr(plain)


def test_residual_codec_composition() -> None:
    w = _lowrankish(256, 384, seed=11)
    base = LowRankBinaryCodec(bpw=1.0, itq_iters=5)
    rc = ResidualCodec(base, 0.02, "int8", structure="columns")
    e = rc.encode(w, seed=0)
    assert e.bits()["total"] == base.bits_for(w.shape) + rc.residual_bits_for(w.shape)
    assert _rel(w, rc.decode(e)) < _rel(w, base.decode(base.encode(w, seed=0)))


def test_codec_config_and_make_codec_names_agree() -> None:
    cfg = CodecConfig(kind="lrb", lrb_bpw=0.8, lrb_paths=2, rotate=False)
    codec = make_codec(cfg.codec_dict())
    assert isinstance(codec, LowRankBinaryCodec) and codec.name == cfg.name == "lrb_b0.8_p2_itq50"
    assert CodecConfig(kind="lrb", lrb_rank=16, lrb_rotation="none").name == make_codec(
        CodecConfig(kind="lrb", lrb_rank=16, lrb_rotation="none").codec_dict()).name
    with pytest.raises(ValueError):
        CodecConfig(kind="lrb")
    with pytest.raises(ValueError):
        LowRankBinaryCodec(bpw=0.001).encode(_lowrankish(), seed=0)


def test_build_candidates_one_tensor_at_a_time() -> None:
    """D8: candidates of several lrb budgets are built from lazily loaded tensors, one tensor in flight at a time;
    bits are the exact codec accounting and error shrinks with bpw (dense Qwen3 and MoE experts)."""
    for model in (tiny_qwen3(), tiny_qwen3_moe()):
        flat = dict(__import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))
        names = [n for n in flat if flat[n].ndim == 2 and (n.endswith("mlp.down_proj.weight") or ".v_proj." in n)][:3]
        if any(n.endswith("switch_mlp.down_proj.weight") for n in flat):
            names = []
        if not names:   # MoE: stacked experts -> split into per-expert tensors as the checkpoint stores them
            st = [n for n in flat if n.endswith("switch_mlp.down_proj.weight")][0]
            per = {f"{st[:-len('switch_mlp.down_proj.weight')]}experts.{e}.down_proj.weight": flat[st][e] for e in range(2)}
            flat, names = per, list(per)
        live = []

        def get(n):
            assert not live, "a second tensor was loaded before the previous one was released"
            live.append(n)
            return flat[n]

        def loss(n, w, w_hat):
            live.clear()
            return float(mx.sum((w - w_hat) ** 2))

        codecs = {f"r{r}": LowRankBinaryCodec(rank=r, itq_iters=3) for r in (2, 6, 16)}
        cands = build_candidates(get, names, codecs, loss, seed=0)
        for n in names:
            cs = cands[n]
            assert [c.bits for c in cs] == [codecs[k].bits_for(flat[n].shape) for k in codecs]
            assert cs[0].loss > cs[2].loss


def test_fit_path_signs_match_decoded() -> None:
    w = np.array(_lowrankish(seed=12))
    p = fit_path(w, 16, svd="randomized", rotation="itq", itq_iters=5, refit_l=False, rng=np.random.default_rng(0))
    assert set(np.unique(p["su"])) <= {-1.0, 1.0} and p["decoded"].shape == w.shape

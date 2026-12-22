"""LittleBit L2 trainables: SmoothSign, TrainableLowRankBinaryLinear (exact to_encoded), TrainableTcqLinear."""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from suc.quant.latent_qat import (TrainableLowRankBinaryLinear, TrainableTcqLinear, init_lrb_latents, smooth_sign,
                                  trainable_from_encoded)
from suc.quant.lowrank_binary import LowRankBinaryCodec, decode_lrb, unpack_signs


def _w(out=48, inn=64, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((out, 8)) @ rng.standard_normal((8, inn)) + 0.3 * rng.standard_normal((out, inn))
    return mx.array((a * 0.05).astype(np.float32))


def test_smooth_sign_forward_and_gradient():
    x = mx.array([-0.5, -0.001, 0.0, 0.002, 0.3])
    assert smooth_sign(x).tolist() == [-1.0, -1.0, 1.0, 1.0, 1.0]
    g = mx.grad(lambda z: mx.sum(smooth_sign(z, 100.0) * mx.arange(5).astype(mx.float32)))(x)
    t = np.tanh(100 * np.array(x))
    np.testing.assert_allclose(np.array(g), 100 * (1 - t * t) * np.arange(5), rtol=1e-5)
    g_ste = mx.grad(lambda z: mx.sum(smooth_sign(z, estimator="ste")))(mx.array([-2.0, 0.5]))
    assert g_ste.tolist() == [0.0, 1.0]


@pytest.mark.parametrize("paths,rotation", [(1, "itq"), (2, "itq"), (1, "none"), (2, "random")])
def test_init_matches_codec_encode(paths, rotation):
    w = _w()
    codec = LowRankBinaryCodec(bpw=4.0, paths=paths, rotation=rotation, itq_iters=10)
    e = codec.encode(w, seed=7)
    t = TrainableLowRankBinaryLinear.from_weight(w, codec, seed=7)
    e2 = t.to_encoded()
    assert e2.codec == e.codec and e2.shape == e.shape and e2.bits() == e.bits()
    for k in ("u_sign", "vt_sign", "h", "g", "l"):
        assert np.array_equal(np.array(e.arrays[k]), np.array(e2.arrays[k])), k
    np.testing.assert_allclose(np.array(t.weight()), np.array(decode_lrb(e)), rtol=1e-5, atol=1e-6)


def test_roundtrip_after_training_is_exact():
    mx.random.seed(0)
    w = _w()
    codec = LowRankBinaryCodec(bpw=3.0, paths=2, itq_iters=5)
    t = TrainableLowRankBinaryLinear.from_weight(w, codec, seed=1, k=20.0)
    x = mx.random.normal((32, 64))
    y = x @ w.T
    opt = optim.Adam(learning_rate=3e-3)

    def loss(m, a, b):
        return mx.mean((m(a) - b) ** 2)

    vg = nn.value_and_grad(t, loss)
    l0 = None
    signs0 = np.array(t.u) >= 0
    for _ in range(40):
        lv, g = vg(t, x, y)
        opt.update(t, g)
        mx.eval(t.parameters(), opt.state)
        l0 = lv.item() if l0 is None else l0
    assert loss(t, x, y).item() < l0
    assert (np.array(t.u) >= 0).mean() != signs0.mean() or not np.array_equal(np.array(t.u) >= 0, signs0)
    e = t.to_encoded()
    r = e.params["rank"]
    # stored signs == sign of the latents
    for p in range(2):
        assert np.array_equal(np.array(unpack_signs(e.arrays["u_sign"][p], r)), np.where(np.array(t.u[p]) >= 0, 1, -1))
        assert np.array_equal(np.array(unpack_signs(e.arrays["vt_sign"][p], 64)),
                              np.where(np.array(t.v[p]).T >= 0, 1, -1))
    w_dec = np.array(decode_lrb(e))
    np.testing.assert_allclose(w_dec, np.array(t.weight()), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(t(x)), np.array(x @ mx.array(w_dec).T), rtol=1e-4, atol=1e-5)
    # resume from a latent checkpoint: identical forward
    t2 = TrainableLowRankBinaryLinear.from_latents(t.latent_state(), k=20.0)
    np.testing.assert_array_equal(np.array(t2(x)), np.array(t(x)))
    assert t2.to_encoded().arrays["l"].tolist() == e.arrays["l"].tolist()


def test_trainable_dispatch_and_freeze():
    w = _w()
    codec = LowRankBinaryCodec(bpw=4.0, itq_iters=3)
    e = codec.encode(w, seed=0)
    from suc.quant.latent_qat import ScalesLrbLinear
    assert isinstance(trainable_from_encoded(e), ScalesLrbLinear)       # no latents: signs fixed, scales only
    t = trainable_from_encoded(e, latents=init_lrb_latents(w, codec, seed=0), tune=("scales",))
    names = {k for k, _ in nn.utils.tree_flatten(t.trainable_parameters())} if hasattr(nn, "utils") else None
    from mlx.utils import tree_flatten
    assert {k for k, _ in tree_flatten(t.trainable_parameters())} == {"h", "g", "l"}
    del names


def test_tcq_trainable_matches_decode_and_roundtrips():
    from suc.quant.trellis import TrellisCodec
    w = _w(16, 64)
    c = TrellisCodec(k=2, L=8, code="hyb", Q=5, T=64, rotate=False)
    e = c.encode(w, seed=0)
    t = TrainableTcqLinear(e)
    np.testing.assert_allclose(np.array(t.weight()), np.array(c.decode(e)), rtol=1e-6, atol=1e-7)
    x = mx.random.normal((8, 64))
    y = x @ w.T
    opt = optim.Adam(learning_rate=1e-2)
    vg = nn.value_and_grad(t, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    for _ in range(10):
        _, g = vg(t, x, y)
        opt.update(t, g)
        mx.eval(t.parameters(), opt.state)
    e2 = t.to_encoded()
    assert e2.bits() == e.bits()
    np.testing.assert_array_equal(np.array(e2.arrays["chunks"]), np.array(e.arrays["chunks"]))
    np.testing.assert_allclose(np.array(c.decode(e2)), np.array(t.weight()), rtol=1e-6, atol=1e-7)


def test_scales_lrb_matches_decode_trains_and_roundtrips():
    """Signs-fixed lrb: forward == decode_lrb, weight() == decode, only h / g / l train, export keeps the signs."""
    from mlx.utils import tree_flatten
    from suc.quant.latent_qat import ScalesLrbLinear, decode_lrb
    w = _w()
    codec = LowRankBinaryCodec(bpw=4.0, paths=2, itq_iters=3)
    e = codec.encode(w, seed=0)
    t = ScalesLrbLinear(e)
    x = mx.random.normal((5, w.shape[1]))
    ref = decode_lrb(e)
    np.testing.assert_allclose(np.array(t.weight()), np.array(ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(t(x)), np.array(x @ ref.T), rtol=1e-4, atol=1e-4)
    assert {k for k, _ in tree_flatten(t.trainable_parameters())} == {"h", "g", "l"}
    e0 = t.to_encoded()
    for k in ("u_sign", "vt_sign", "h", "g", "l"):
        np.testing.assert_array_equal(np.array(e0.arrays[k]), np.array(e.arrays[k]))
    import mlx.optimizers as optim
    opt = optim.Adam(1e-2)
    y = x @ w.T

    def loss(m):
        return mx.mean((m(x) - y) ** 2)
    l0 = loss(t).item()
    vg = nn.value_and_grad(t, loss)
    for _ in range(20):
        _, g = vg(t)
        opt.update(t, g)
        mx.eval(t.parameters(), opt.state)
    assert loss(t).item() < l0
    e1 = t.to_encoded()
    for k in ("u_sign", "vt_sign"):
        np.testing.assert_array_equal(np.array(e1.arrays[k]), np.array(e.arrays[k]))
    assert not np.array_equal(np.array(e1.arrays["h"]), np.array(e.arrays["h"]))


def test_tcq_3inst_trainable_stays_inside_suc1(tmp_path):
    """Qwen4 L6 layout (tcq 3inst, input RHT): only the row scales train (no LUT for compute codes); after training,
    the SUC1 file decodes to exactly the weight the trainable used (f16 row scales, fixed gain)."""
    import mlx.nn as nn
    from suc.io.suc1 import SucModel, write_suc1
    from suc.quant.codecs import make_codec
    from mlx.utils import tree_flatten
    rng = np.random.default_rng(0)
    w = mx.array(rng.standard_normal((16, 256)).astype(np.float32) * 0.02)
    e = make_codec({"kind": "tcq", "k": 2, "code": "3inst", "V": 2, "L": 16, "T": 256, "rotate_out": False}).encode(
        w, seed=3)
    t = trainable_from_encoded(e)
    assert [k for k, _ in tree_flatten(t.trainable_parameters())] == ["row_scales"]
    x = mx.array(rng.standard_normal((4, 256)).astype(np.float32))
    y = x @ w.T
    import mlx.optimizers as optim
    opt = optim.Adam(1e-2)
    vg = nn.value_and_grad(t, lambda xx: mx.mean((t(xx) - y) ** 2))
    for _ in range(5):
        _, g = vg(x)
        opt.update(t, g)
        mx.eval(t.parameters())
    assert float(mx.max(mx.abs(t.row_scales - 1)).item()) > 0          # actually trained
    enc = t.to_encoded()
    write_suc1(tmp_path / "t.suc1", architecture={"model_type": "qwen3"}, tokenizer_id="t", tensors={"w": enc})
    got = np.array(SucModel.load(tmp_path / "t.suc1").decode_tensor("w").astype(mx.float32))
    ref = np.array(t.weight())
    assert np.max(np.abs(got - ref)) <= 1e-6 * np.max(np.abs(ref))


def test_scales_lrb_switch_factored_equals_dense():
    """Factored expert path (A then B gather_mm) == dense reconstruction: factors multiply to weights(), forward and
    the h / g / l gradients match, unrouted experts get zero gradient."""
    from mlx.utils import tree_flatten
    from suc.quant.latent_qat import ScalesLrbSwitch
    rng = np.random.default_rng(2)
    codec = LowRankBinaryCodec(bpw=8.0, paths=2, itq_iters=3)
    encs = [codec.encode(mx.array(rng.standard_normal((48, 64)).astype(np.float32) * 0.05), seed=e) for e in range(4)]
    names = [f"e{e}" for e in range(4)]
    d, f = ScalesLrbSwitch(encs, names), ScalesLrbSwitch(encs, names, factored=True)
    used = mx.array(np.array([0, 2, 3], np.int32))
    a, b = f.factors(used)
    np.testing.assert_allclose(np.array(b @ a), np.array(d.weights(used)), rtol=1e-4, atol=1e-6)
    x = mx.array(rng.standard_normal((2, 5, 1, 1, 64)).astype(np.float32))
    idx = mx.array(rng.integers(0, 4, (2, 5, 2)).astype(np.uint32))
    idx = mx.array(np.where(np.array(idx) == 1, 0, np.array(idx)).astype(np.uint32))   # expert 1 never routed
    np.testing.assert_allclose(np.array(f(x, idx)), np.array(d(x, idx)), rtol=1e-4, atol=1e-5)
    gd = dict(tree_flatten(nn.value_and_grad(d, lambda xx: mx.sum(d(xx, idx) ** 2))(x)[1]))
    gf = dict(tree_flatten(nn.value_and_grad(f, lambda xx: mx.sum(f(xx, idx) ** 2))(x)[1]))
    for k in ("h", "g", "l"):
        np.testing.assert_allclose(np.array(gf[k]), np.array(gd[k]), rtol=1e-3, atol=1e-6)
    assert float(mx.max(mx.abs(gf["h"][1])).item()) == 0.0


def test_scales_lrb_switch_equals_per_expert_switch():
    """Stacked-scales expert stack == TrainableSwitch of ScalesLrbLinear experts (forward, scale gradients, export)."""
    from mlx.utils import tree_flatten
    from suc.quant.latent_qat import ScalesLrbLinear, ScalesLrbSwitch, TrainableSwitch
    rng = np.random.default_rng(1)
    codec = LowRankBinaryCodec(bpw=8.0, paths=2, itq_iters=3)
    encs = [codec.encode(mx.array(rng.standard_normal((48, 64)).astype(np.float32) * 0.05), seed=e) for e in range(4)]
    names = [f"e{e}" for e in range(4)]
    a = ScalesLrbSwitch(encs, names)
    b = TrainableSwitch([ScalesLrbLinear(e) for e in encs], names)
    assert [k for k, _ in tree_flatten(a.trainable_parameters())] == ["h", "g", "l"]
    x = mx.array(rng.standard_normal((2, 5, 1, 1, 64)).astype(np.float32))      # SwitchGLU layout
    idx = mx.array(np.array([[[0, 2]] * 5, [[3, 2]] * 5], np.uint32))
    np.testing.assert_allclose(np.array(a(x, idx)), np.array(b(x, idx)), rtol=1e-4, atol=1e-5)
    ga = nn.value_and_grad(a, lambda xx: mx.sum(a(xx, idx) ** 2))(x)[1]
    gb = nn.value_and_grad(b, lambda xx: mx.sum(b(xx, idx) ** 2))(x)[1]
    for e in range(4):
        for k in ("h", "g", "l"):
            np.testing.assert_allclose(np.array(ga[k][e]), np.array(gb["experts"][e][k]), rtol=1e-3, atol=1e-6)
    assert float(mx.max(mx.abs(ga["h"][1])).item()) == 0.0         # expert 1 never routed
    for e in range(4):
        for k in ("u_sign", "vt_sign", "h", "g", "l"):
            np.testing.assert_array_equal(np.array(a.to_encoded(e).arrays[k]), np.array(encs[e].arrays[k]))

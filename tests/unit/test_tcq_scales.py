"""Scales-only tcq trainables (suc.quant.tcq_scales): decode bit-identical to the codec reference, gradients only into
the row scales, expert stacks, install_encoded / frozen tensors and the targets e2e on a tiny MoE."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from suc.quant.codecs import Encoded, make_codec
from suc.quant.tcq_scales import ScalesTcqLinear, ScalesTcqSwitch, split_tcq


def _tcq(rotate=True, rotate_out=False, code="3inst"):
    return make_codec({"kind": "tcq", "k": 2, "L": 8, "code": code, "V": 2, "T": 64, "rotate": rotate,
                       "rotate_out": rotate_out})


def _res(base, structure):
    from suc.quant.residual import ResidualCodec
    return ResidualCodec(base, 0.02, value_dtype="int8", selection="magnitude", structure=structure)


def _packed(e: Encoded) -> Encoded:
    """The SUC1 runtime form: streams as packed words (suc.io.suc1.SucModel.encoded_packed)."""
    from suc.kernels.tcq_matmul import pack_encoded
    p, a, pre = split_tcq(e)
    arrays = {k: v for k, v in e.arrays.items() if k != pre + "chunks"}
    arrays[pre + "packed_words"] = pack_encoded(Encoded(e.codec, e.shape, p, a))
    return type(e)(e.codec, e.shape, e.params, arrays)


def _w(out=32, inn=128, seed=0):
    return mx.random.normal((out, inn), key=mx.random.key(seed)) * 0.05


@pytest.mark.parametrize("rot", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("res", [None, "columns", "csr"])
def test_untouched_decode_is_bit_identical(rot, res):
    codec = _tcq(*rot)
    if res:
        codec = _res(codec, res)
    e = codec.encode(_w(), seed=3)
    ref = np.array(codec.decode(e))
    for form in (e, _packed(e)):
        t = ScalesTcqLinear(form)
        assert np.array_equal(np.array(t.weight()), ref)
        assert np.array_equal(np.array(codec.decode(t.to_encoded()) if form is e else ref), ref)


def test_grads_only_into_row_scales_and_export_roundtrip():
    codec = _res(_tcq(), "columns")
    e = codec.encode(_w(), seed=1)
    t = ScalesTcqLinear(_packed(e))
    assert [k for k, _ in tree_flatten(t.trainable_parameters())] == ["row_scales"]
    x = mx.random.normal((5, 128), key=mx.random.key(2))
    g = nn.value_and_grad(t, lambda m, x: mx.sum(m(x) ** 2))(t, x)[1]
    assert [k for k, _ in tree_flatten(g)] == ["row_scales"]
    assert float(mx.max(mx.abs(g["row_scales"]))) > 0
    t.row_scales = t.row_scales * (1 + 0.1 * mx.random.normal(t.row_scales.shape, key=mx.random.key(3)))
    e2 = t.to_encoded()                         # packed form: decode through a fresh trainable == trained weight()
    assert np.array_equal(np.array(ScalesTcqLinear(e2).weight()), np.array(t.weight()))
    assert "base.packed_words" in e2.arrays and "base.chunks" not in e2.arrays
    # chunks form: the codec reference decode of the exported encoding equals the trained layer
    tc = ScalesTcqLinear(e)
    tc.row_scales = t.row_scales
    assert np.array_equal(np.array(codec.decode(tc.to_encoded())), np.array(tc.weight()))
    y = t(x)
    assert np.allclose(np.array(y), np.array(x @ t.weight().T), atol=1e-5)


@pytest.mark.parametrize("res", [None, "columns"])
def test_switch_matches_per_expert_decode_and_routes_grads(res):
    codec = _tcq()
    if res:
        codec = _res(codec, res)
    E = 4
    encs = [_packed(codec.encode(_w(seed=10 + i), seed=i)) for i in range(E)]
    sw = ScalesTcqSwitch(encs, [f"e{i}" for i in range(E)])
    ws = sw.weights(mx.arange(E))
    for i in range(E):
        assert np.array_equal(np.array(ws[i]), np.array(codec.decode(_unpacked(encs[i], codec))))
    assert [k for k, _ in tree_flatten(sw.trainable_parameters())] == ["row_scales"]
    x = mx.random.normal((6, 1, 1, 128), key=mx.random.key(5))      # as mlx-lm SwitchGLU calls a SwitchLinear
    idx = mx.array([[0, 2]] * 6, dtype=mx.uint32)                    # experts 1 and 3 never routed
    y = sw(x, idx)
    ref = mx.stack([x[:, 0, 0] @ ws[0].T, x[:, 0, 0] @ ws[2].T], axis=1)
    assert np.allclose(np.array(y.reshape(6, 2, -1)), np.array(ref), atol=1e-5)
    g = nn.value_and_grad(sw, lambda m, x: mx.sum(m(x, idx) ** 2))(sw, x)[1]["row_scales"]
    gn = np.abs(np.array(g)).sum(axis=1)
    assert gn[0] > 0 and gn[2] > 0 and gn[1] == 0 and gn[3] == 0
    sw.row_scales = sw.row_scales * 1.01
    e1 = sw.to_encoded(1)
    assert np.array_equal(np.array(ScalesTcqLinear(e1).weight()), np.array(sw.weights(mx.array([1]))[0]))


def _unpacked(e, codec):
    """Back to the chunks form for the codec reference decode."""
    from suc.quant.trellis import stream_states, states_to_chunks
    p, a, pre = split_tcq(e)
    w = np.array(a["packed_words"]).reshape(-1, int(round(p["T"] * p["k"])) // 32)
    ch = states_to_chunks(stream_states(w, p["L"], p["kv"]), p["L"], p["kv"])
    arrays = {k: v for k, v in e.arrays.items() if k != pre + "packed_words"}
    arrays[pre + "chunks"] = mx.array(ch.astype(np.uint32))
    return type(e)(e.codec, e.shape, e.params, arrays)


def test_install_encoded_tcq_moe_and_frozen_and_e2e(tmp_path):
    """Tiny MoE: experts as one ScalesTcqSwitch per stack, attention q/k/v tcq (+ residual) trainable, o_proj FROZEN
    at a decoded weight; the installed student equals set_decoded of the same encodings; the targets e2e lowers the KL
    and exports every trainable with unchanged streams."""
    from suc.quant.qat_engine import (QatEngineConfig, _parent, build_teacher_targets, decode_encoding,
                                      frozen_encoding, install_encoded, is_frozen, run_e2e_targets, set_decoded)
    from tests.unit.tiny_models import tiny_qwen3_moe

    def mk():
        return tiny_qwen3_moe(experts=4, top_k=2, moe_intermediate=64)
    ref = mk()
    codec, rcodec = _tcq(), _res(_tcq(), "columns")
    vq = make_codec({"kind": "vq", "k": 16, "block_size": 4, "rotate": False})
    enc0 = {}
    for i in range(len(ref.model.layers)):
        p = f"model.layers.{i}"
        for k in "qkvo":
            n = f"{p}.self_attn.{k}_proj.weight"
            parent, attr = _parent(ref, n)
            w = parent[attr].weight.astype(mx.float32)
            if k == "o":
                enc0[n] = frozen_encoding(vq.decode(vq.encode(w, seed=0)), stored_bits=1234)
            else:
                enc0[n] = _packed((rcodec if k == "q" else codec).encode(w, seed=len(n)))
        for k in ("gate", "up", "down"):
            stack = ref.model.layers[i].mlp.switch_mlp[f"{k}_proj"].weight
            for e in range(4):
                enc0[f"{p}.mlp.experts.{e}.{k}_proj.weight"] = _packed(codec.encode(stack[e].astype(mx.float32),
                                                                                    seed=e))
    assert enc0["model.layers.0.self_attn.o_proj.weight"].bits()["total"] > 1234
    toks = mx.array(np.random.default_rng(0).integers(0, 128, (12, 16)).astype(np.int32))
    st, dec = mk(), mk()
    installed = install_encoded(st, enc0)
    set_decoded(dec, enc0, dtype=mx.float32)
    assert isinstance(st.model.layers[0].mlp.switch_mlp.gate_proj, ScalesTcqSwitch)
    assert isinstance(st.model.layers[0].self_attn.q_proj, ScalesTcqLinear)
    assert not any(is_frozen(enc0[n]) for n in installed)
    assert np.allclose(np.array(st(toks[:2])), np.array(dec(toks[:2])), atol=2e-3)
    build_teacher_targets(mk(), toks, tmp_path / "tgt", top_k=64, micro_batch=4, log=lambda s: None)
    cfg = QatEngineConfig(eval_rows=4, log_every=0, e2e_steps=10, e2e_lr=3e-3, e2e_micro_batch=2, e2e_eval_every=4)
    enc, log = run_e2e_targets(st, installed, tmp_path / "tgt", toks, cfg, tmp_path / "w", log=lambda s: None)
    assert log["eval_after"]["kl_topk"] < log["eval_before"]["kl_topk"]
    assert [s for s, _ in log["eval_mid"]] == [4, 8] and "kl_topk" in log["eval_mid"][0][1]
    assert set(enc) == set(installed)
    moved = 0.0
    for n, e in enc.items():
        _, a1, pre = split_tcq(e)
        _, a0, _ = split_tcq(enc0[n])
        assert np.array_equal(np.array(a1["packed_words"]), np.array(a0["packed_words"]))
        moved = max(moved, float(mx.max(mx.abs(a1["row_scales"].astype(mx.float32)
                                               - a0["row_scales"].astype(mx.float32)))))
        assert decode_encoding(e).shape == tuple(e.shape)
    assert moved > 0


@pytest.mark.parametrize("k", [1.5, 2, 3])
@pytest.mark.parametrize("res", [None, "columns"])
def test_mixed_rate_files_decode_bit_identical(k, res):
    """The rates of a mixed TCQ file (tcq22: k 1.5 / 2 / 3, L 12; kv = 2k bits per V=2 step, odd for k 1.5)."""
    codec = make_codec({"kind": "tcq", "k": k, "L": 12, "code": "3inst", "V": 2, "T": 64, "rotate": True})
    if res:
        codec = _res(codec, res)
    e = codec.encode(_w(seed=int(k * 2)), seed=5)
    ref = np.array(codec.decode(e))
    assert np.array_equal(np.array(ScalesTcqLinear(_packed(e)).weight()), ref)
    t = ScalesTcqLinear(e)
    t.row_scales = t.row_scales * 1.25
    assert np.allclose(np.array(codec.decode(t.to_encoded())), np.array(t.weight()), atol=1e-6)

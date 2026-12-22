"""Scales-only training of trellis-coded (tcq) tensors: the trellis streams stay FIXED and packed (as stored in a
SUC1 file, ~k/8 bytes per weight); the fp16 row scales are trained (fp32 multiplicative masters, init 1, fp16-rounded
in the forward pass by a straight-through estimator), so the trained layer decodes to exactly what its encoding with
the new row scales decodes to and the result exports into the SAME SUC1 layout (only the row_scales payloads change).

The analogue of ScalesLrbLinear / ScalesLrbSwitch (suc.quant.latent_qat) for tcq: used by the targets e2e
(suc.quant.qat_engine.install_encoded) to push a `suc compress` TCQ file towards its teacher with knowledge
distillation, without the 4-byte-per-weight state arrays of TrainableTcqLinear.

Decode (bit-identical to TrellisCodec.decode / ResidualCodec.decode): the state of step i of a sequence is the L-bit
window of its circular little-endian stream ending at bit (i+1)*kv, read here with MLX integer ops from the packed
words (no unpacking to chunks); the value table (2^L, V) is TrellisCodec._decode_values of the tensor's params; rows
are scaled, then the inverse rotation (input / output randomized Hadamard) is applied, then a frozen residual (column
block and / or CSR tail, suc.quant.residual) is added in the original weight space.

A per-tensor gain needs no parameter of its own: it is a common factor of the row scales.
"""
from __future__ import annotations

import json
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from suc.quant.codecs import Encoded
from suc.quant.hadamard import _transform, random_signs

_PRE = "base."


def _ste16(x: mx.array) -> mx.array:
    return x + mx.stop_gradient(x.astype(mx.float16).astype(mx.float32) - x)


def split_tcq(e: Encoded) -> tuple[dict, dict, str]:
    """(base params, base arrays, key prefix) of a tcq encoding, plain or with a residual ('base.' keys)."""
    if e.codec.startswith("tcq") and "base" not in e.params:
        return e.params, e.arrays, ""
    if e.params.get("base_codec", "").startswith("tcq"):
        return e.params["base"], {k[len(_PRE):]: v for k, v in e.arrays.items() if k.startswith(_PRE)}, _PRE
    raise ValueError(f"not a tcq encoding: {e.codec!r}")


def is_tcq(e: Encoded) -> bool:
    try:
        split_tcq(e)
        return True
    except ValueError:
        return False


def packed_words(e: Encoded) -> mx.array:
    """(out, n_seq_per_row * NW) uint32 streams of a tcq encoding (stored 'packed_words', or packed from 'chunks')."""
    from suc.quant.trellis import pack_stream
    p, a, _ = split_tcq(e)
    if "packed_words" in a:
        return a["packed_words"].astype(mx.uint32).reshape(e.shape[0], -1)
    return mx.array(pack_stream(np.array(a["chunks"]), int(p["kv"])).reshape(e.shape[0], -1))


def _table_key(p: dict) -> str:
    return json.dumps({k: p.get(k) for k in ("code", "L", "V", "Q", "gain", "code_mu", "code_sd")}, sort_keys=True)


@lru_cache(maxsize=64)
def _table(key: str) -> mx.array:
    from suc.quant.trellis import TrellisCodec
    p = json.loads(key)
    if p["code"] == "hyb":
        raise ValueError("scales-only tcq: the hyb code (trained LUT) is not supported")
    return mx.array(np.asarray(TrellisCodec._decode_values(p), np.float32))


def value_table(p: dict) -> mx.array:
    """(2^L, V) float32 reconstruction values of every state (TrellisCodec._decode_values)."""
    return _table(_table_key(p))


@lru_cache(maxsize=64)
def _windows(L: int, kv: int, T: int, V: int, nw: int) -> tuple[mx.array, mx.array, mx.array]:
    steps = T // V
    n = nw * 32
    pos = (np.arange(1, steps + 1, dtype=np.int64) * kv - L) % n
    w0 = (pos >> 5).astype(np.int32)
    off = (pos & 31).astype(np.uint32)
    return mx.array(w0), mx.array(((w0 + 1) % nw).astype(np.int32)), mx.array(off)


def states(words: mx.array, p: dict, inn: int) -> mx.array:
    """(..., out, in / V) int32 trellis states read from packed streams words (..., out, in / T * NW)."""
    L, kv, T, V = int(p["L"]), int(p["kv"]), int(p["T"]), int(p["V"])
    nw = int(round(T * float(p["k"]))) // 32
    lead = words.shape[:-1]
    w = words.reshape(*lead, inn // T, nw)
    i0, i1, off = _windows(L, kv, T, V, nw)
    lo = mx.right_shift(mx.take(w, i0, axis=-1), off)
    hi = mx.left_shift(mx.take(w, i1, axis=-1), mx.array(32, mx.uint32) - off)
    hi = mx.where(off == 0, mx.array(0, mx.uint32), hi)
    st = mx.bitwise_and(mx.bitwise_or(lo, hi), mx.array((1 << L) - 1, mx.uint32))
    return st.astype(mx.int32).reshape(*lead, inn // V)


def unit_values(words: mx.array, p: dict, inn: int, table: mx.array | None = None,
                offset: mx.array | None = None) -> mx.array:
    """(..., out, in) float32 code values (rotated basis, row scales NOT applied). table / offset: a concatenation
    of several tensors' tables and the per-leading-index row offset into it (expert stacks with differing params)."""
    st = states(words, p, inn)
    if offset is not None:
        st = st + offset.reshape(*offset.shape, *([1] * (st.ndim - offset.ndim)))
    tab = value_table(p) if table is None else table
    v = mx.take(tab, st, axis=0)                               # (..., out, in/V, V)
    return v.reshape(*st.shape[:-1], inn)


def _rot_signs(p: dict, shape) -> tuple[mx.array | None, mx.array | None]:
    out, inn = int(shape[0]), int(shape[1])
    if not p.get("rotate"):
        return None, None
    rin, rout = p.get("rotate_in", True), p.get("rotate_out", False)
    return (random_signs(inn, p["seed_in"]) if rin else None,
            random_signs(out, p["seed_out"]) if rout else None)


def unrotate(x: mx.array, s_in: mx.array | None, s_out: mx.array | None) -> mx.array:
    """Inverse rotation of x (..., out, in) as TrellisCodec.decode (rht_inverse on the in axis, then on the out
    axis); s_in (in,) or (..., 1, in), s_out (out,) or (..., 1, out)."""
    if s_in is not None:
        x = _transform(x, transpose=True) * s_in
    if s_out is not None:
        x = (_transform(x.swapaxes(-1, -2), transpose=True) * s_out).swapaxes(-1, -2)
    return x


def residual_parts(e: Encoded) -> dict:
    """Frozen residual of a tcq+residual encoding: column block (cols (c,) int32, values (c, out) float32) and CSR
    tail (flat positions int32, values float32); {} without one."""
    from suc.quant.residual import column_residual
    if not e.params.get("base_codec"):
        return {}
    out = int(e.shape[0])
    a = e.arrays
    r = {}
    cr = column_residual(a, out)
    if cr is not None:
        r["cols"], r["colvals"] = cr
    if "res_pos" in a and a["res_pos"].size:
        v = a["res_val"].astype(mx.float32)
        if "res_scale" in a:
            v = v * a["res_scale"].astype(mx.float32)
        r["pos"], r["vals"] = a["res_pos"].astype(mx.int32).reshape(-1), v.reshape(-1)
    return r


def add_residual(w: mx.array, r: dict) -> mx.array:
    """w (out, in) + the dequantized residual r (residual_parts), as ResidualCodec.decode."""
    if not r:
        return w
    out, inn = w.shape
    if "cols" in r:
        oh = (r["cols"][:, None] == mx.arange(inn)[None, :]).astype(mx.float32)     # (c, in)
        w = w + r["colvals"].T @ oh
    if "pos" in r:
        flat = w.reshape(-1)
        flat = flat.at[r["pos"]].add(r["vals"])
        w = flat.reshape(out, inn)
    return w


def _with_scales(e: Encoded, scales: mx.array) -> Encoded:
    _, _, pre = split_tcq(e)
    arrays = dict(e.arrays)
    arrays[pre + "row_scales"] = scales.astype(mx.float16)
    params = dict(e.params)
    params["qat"] = True
    return type(e)(e.codec, tuple(e.shape), params, arrays)


class ScalesTcqLinear(nn.Module):
    """tcq linear (optionally + frozen residual) with the streams FIXED and the row scales trainable: effective scale
    fp16(s0 * row_scales), s0 the stored fp16 scales, row_scales an fp32 master initialised to 1 (so an untouched layer
    is bit-identical to the reference decode). Memory: the packed streams plus O(out) floats; weight() decodes on the
    fly (with gradient checkpointing a block's weights are decoded again in its backward pass)."""

    def __init__(self, e: Encoded, bias: mx.array | None = None, compute_dtype: mx.Dtype = mx.float32,
                 precompute: bool = False) -> None:
        super().__init__()
        p, a, pre = split_tcq(e)
        self._enc = e
        self._p = p
        self._cdt = compute_dtype
        self._shape = tuple(int(x) for x in e.shape)
        self._words = packed_words(e)
        self._s0 = a["row_scales"].astype(mx.float32)
        self._sin, self._sout = _rot_signs(p, self._shape)
        self._res = residual_parts(e)
        self.row_scales = mx.ones_like(self._s0)
        if bias is not None:
            self.bias = bias
        # precompute (input rotation only): the inverse input rotation acts within rows, so
        # unrotate(diag(s) V) = diag(s) unrotate(V); U = unrotate(V) (float32, out x in) is decoded ONCE and every
        # forward is W = diag(s) U + R instead of a trellis decode (same math, float32 rounding of a different order)
        self._u = None
        if precompute and self._sout is None:
            self._u = unrotate(unit_values(self._words, p, self._shape[1]), self._sin, None)
            mx.eval(self._u)
        self.activate()

    def activate(self) -> None:
        self.freeze()
        self.unfreeze(keys=["row_scales"], recurse=False)

    def scales(self) -> mx.array:
        return _ste16(self._s0 * self.row_scales)

    def weight(self) -> mx.array:
        if self._u is not None:
            return add_residual(self._u * self.scales()[:, None], self._res)
        v = unit_values(self._words, self._p, self._shape[1]) * self.scales()[:, None]
        return add_residual(unrotate(v, self._sin, self._sout), self._res)

    def __call__(self, x: mx.array) -> mx.array:
        y = (x.astype(self._cdt) @ self.weight().astype(self._cdt).T).astype(x.dtype)
        return y + self.bias if "bias" in self else y

    def to_encoded(self) -> Encoded:
        """The input encoding with the trained fp16 row scales (every other array unchanged)."""
        return _with_scales(self._enc, mx.stop_gradient(self.scales()))


class ScalesTcqSwitch(nn.Module):
    """Expert stack of tcq experts (one shape / code layout; the stack's tables, rotation signs and residual column
    counts may differ per expert only where noted) trained on the row scales only, with the per-expert arrays
    STACKED: streams (E, out, W) uint32, s0 / row_scales (E, out). Routed experts only are decoded per call (as
    ScalesLrbSwitch without the factored path: a trellis stream has no low-rank factorisation)."""

    def __init__(self, encs: list, names: list[str], bias: mx.array | None = None,
                 compute_dtype: mx.Dtype = mx.float32) -> None:
        super().__init__()
        p0, _, _ = split_tcq(encs[0])
        lay = ("L", "kv", "T", "V", "k", "code", "rotate", "rotate_in", "rotate_out")
        shape = tuple(int(x) for x in encs[0].shape)
        for e in encs:
            p, _, _ = split_tcq(e)
            if tuple(e.shape) != shape or any(p.get(k) != p0.get(k) for k in lay):
                raise ValueError("ScalesTcqSwitch needs experts of one shape and trellis layout")
        self._names = tuple(names)
        self._cdt = compute_dtype
        self._shape = shape
        self._p = p0
        self._encs = list(encs)
        self._words = mx.stack([packed_words(e) for e in encs])                         # (E, out, W)
        self._s0 = mx.stack([split_tcq(e)[1]["row_scales"] for e in encs]).astype(mx.float32)
        keys = [_table_key(split_tcq(e)[0]) for e in encs]
        uniq = sorted(set(keys))
        if len(uniq) == 1:
            self._table, self._toff = _table(uniq[0]), None
        else:
            self._table = mx.concatenate([_table(k) for k in uniq])
            size = 1 << int(p0["L"])
            self._toff = mx.array(np.array([uniq.index(k) * size for k in keys], np.int32))
        sig = [_rot_signs(split_tcq(e)[0], shape) for e in encs]
        self._sin = mx.stack([s[0] for s in sig])[:, None, :] if sig[0][0] is not None else None
        self._sout = mx.stack([s[1] for s in sig])[:, None, :] if sig[0][1] is not None else None
        res = [residual_parts(e) for e in encs]
        if any(r.get("pos") is not None for r in res):
            raise ValueError("ScalesTcqSwitch: CSR residual tails are not supported in expert stacks")
        if any(res):
            c = {int(r["cols"].shape[0]) if r else 0 for r in res}
            if len(c) != 1:
                raise ValueError(f"ScalesTcqSwitch: experts with different residual column counts {sorted(c)}")
            self._rcols = mx.stack([r["cols"] for r in res])                            # (E, c)
            self._rvals = mx.stack([r["colvals"] for r in res])                         # (E, c, out)
        else:
            self._rcols = self._rvals = None
        self.row_scales = mx.ones_like(self._s0)
        self.counts = np.zeros(len(encs), np.int64)
        self.counting = False
        if bias is not None:
            self.bias = bias
        self.activate()

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def activate(self) -> None:
        self.freeze()
        self.unfreeze(keys=["row_scales"], recurse=False)

    def scales(self) -> mx.array:
        return _ste16(self._s0 * self.row_scales)

    def weights(self, used: mx.array) -> mx.array:
        """(U, out, in) float32 weights of the experts `used`."""
        out, inn = self._shape
        off = None if self._toff is None else self._toff[used]
        v = unit_values(self._words[used], self._p, inn, self._table, off) * self.scales()[used][..., None]
        w = unrotate(v, None if self._sin is None else self._sin[used], None if self._sout is None else self._sout[used])
        if self._rcols is not None:
            oh = (self._rcols[used][..., None] == mx.arange(inn)).astype(mx.float32)    # (U, c, in)
            w = w + self._rvals[used].swapaxes(-1, -2) @ oh
        return w

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        idx = mx.stop_gradient(indices)
        idx_np = np.asarray(idx)
        if self.counting:
            self.counts += np.bincount(idx_np.reshape(-1), minlength=len(self._encs)).astype(np.int64)
        used = np.unique(idx_np).astype(np.int64)
        remap = np.zeros(len(self._encs), np.uint32)
        remap[used] = np.arange(used.size, dtype=np.uint32)
        ri = mx.array(remap)[idx.astype(mx.uint32)]
        w = self.weights(mx.array(used.astype(np.int32))).astype(self._cdt)
        y = mx.gather_mm(x.astype(self._cdt), w.swapaxes(-1, -2), rhs_indices=ri,
                         sorted_indices=sorted_indices).astype(x.dtype)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[idx], -2)
        return y

    def expert(self, e: int) -> "_TcqStackedExpert":
        return _TcqStackedExpert(self, e)

    def to_encoded(self, e: int) -> Encoded:
        return _with_scales(self._encs[e], mx.stop_gradient(self.scales()[e]))


class FrozenLinear(nn.Module):
    """A non-tcq tensor of a SUC1 student (VQ, affine, mxfp4, ...) in the block-streamed scales-only stage: FIXED at
    its decoded weight (the dtype the model runs it in), never trained, not saved (block results and checkpoints skip
    modules with `frozen`; a resumed run rebuilds it from the file). Also an expert of a mixed TrainableSwitch stack
    (weight())."""

    frozen = True

    def __init__(self, w: mx.array, bias: mx.array | None = None) -> None:
        super().__init__()
        self._w = w
        if bias is not None:
            self.bias = bias
        self.freeze()

    def activate(self) -> None:
        self.freeze()

    def weight(self) -> mx.array:
        return self._w

    def __call__(self, x: mx.array) -> mx.array:
        y = x @ self._w.astype(x.dtype).T
        return y + self.bias if "bias" in self else y


def is_frozen_module(t) -> bool:
    return bool(getattr(t, "frozen", False))


class _TcqStackedExpert:
    """Handle of expert e of a ScalesTcqSwitch with the per-tensor trainable API used by the engines."""

    def __init__(self, switch: ScalesTcqSwitch, e: int) -> None:
        self.switch, self.e = switch, e

    def activate(self) -> None:
        self.switch.activate()

    def to_encoded(self) -> Encoded:
        return self.switch.to_encoded(self.e)


__all__ = ["ScalesTcqLinear", "ScalesTcqSwitch", "FrozenLinear", "is_frozen_module", "is_tcq", "split_tcq", "packed_words", "states", "unit_values",
           "unrotate", "value_table", "residual_parts", "add_residual"]

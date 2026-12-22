"""LittleBit L2: trainable representations for latent QAT (docs/littlebit_plan.md §3 L2, docs/littlebit_L2.md).

Clean-room implementation from the papers (LittleBit arXiv 2506.13771 §3, LittleBit-2 arXiv 2603.00042); no code
from the CC BY-NC reference repository.

TrainableLowRankBinaryLinear: the lrb representation (suc.quant.lowrank_binary) with FP32 latent factors

    y = sum_p  h_p ⊙ ( sign(U_p) · ( l_p ⊙ ( sign(V_p)ᵀ · (g_p ⊙ x) ) ) )      U_p (out, r), V_p (in, r) latent fp32

  * sign() is SmoothSign: forward sign(x) (x >= 0 -> +1, the codec's bit rule), backward d/dx tanh(k x) (k = 100 in
    the paper, configurable); everything (latents and the fp16 scale vectors h, g, l) is trained;
  * h, g, l are fp32 masters rounded to fp16 in the forward pass with a straight-through estimator, so the trained
    layer computes exactly what its encoding decodes to (`to_encoded()`: stored signs == sign of the latents, scales
    == the fp16 rounding of the masters); l is stored relative to a fixed per-path scale so every parameter is O(1);
  * one or two paths (path 2 fits the residual of the decoded path 1 at init, as the codec does);
  * initialisation = the codec's (truncated SVD -> Dual-SVID -> latent rotation none / random / Joint-ITQ) with the
    SAME random stream as LowRankBinaryCodec.encode(seed), so a fresh layer's encoding equals the codec's encoding
    bit for bit (unit-tested). The latents are the rotated real factors U_hat R, V_hat R (Σ^½ on both sides).
  * rotate_in (input Hadamard) is not supported for QAT.

TrainableTcqLinear: a TCQ (suc.quant.trellis) encoding with the trellis states FIXED; the fp16 row scales and, for the
"hyb" code, the fp16 LUT are trained (straight-through fp16 rounding), like TrainableSucLinear does for VQ.

`trainable_from_encoded` dispatches an Encoded to the matching trainable (vq / additive -> TrainableSucLinear,
tcq -> TrainableTcqLinear, lrb -> TrainableLowRankBinaryLinear, which needs latents: see `from_latents`).
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from suc.analysis import lowrank_math as lm
from suc.quant.codecs import Encoded
from suc.quant.lowrank_binary import (LowRankBinaryCodec, _balance, _f16, decode_lrb, latent_rotation, pack_signs,
                                      path_decode_np, refit_scales_l, truncated_svd, unpack_signs)

DEFAULT_SMOOTHSIGN_K = 100.0


def _ste16(x: mx.array) -> mx.array:
    """Forward: fp16 rounding (as float32); backward: identity."""
    return x + mx.stop_gradient(x.astype(mx.float16).astype(mx.float32) - x)


@lru_cache(maxsize=None)
def _smooth_sign_fn(k: float, ste: bool):
    @mx.custom_function
    def f(x):
        return mx.where(x >= 0, 1.0, -1.0).astype(x.dtype)

    @f.vjp
    def f_vjp(primals, cotangent, _output):
        x = primals[0] if isinstance(primals, (tuple, list)) else primals
        if ste:                                   # clipped straight-through estimator (ablation): 1 on |x| <= 1
            return (cotangent * (mx.abs(x) <= 1.0).astype(cotangent.dtype),)
        t = mx.tanh(k * x)
        return (cotangent * (k * (1.0 - t * t)).astype(cotangent.dtype),)

    return f


def smooth_sign(x: mx.array, k: float = DEFAULT_SMOOTHSIGN_K, estimator: str = "smoothsign") -> mx.array:
    """sign(x) in {-1, +1} (0 -> +1); gradient d/dx tanh(k x) ("smoothsign") or clipped STE ("ste")."""
    if estimator not in ("smoothsign", "ste"):
        raise ValueError(f"unknown sign estimator {estimator!r}")
    return _smooth_sign_fn(float(k), estimator == "ste")(x)


# ------------------------------------------------------------------------------------------------ lrb init

def init_lrb_latents(w: mx.array, codec: LowRankBinaryCodec, *, seed: int,
                     col_weights: mx.array | None = None) -> dict:
    """Latent factors and fp16 scales of an lrb initialisation, drawn from the same random stream as
    codec.encode(w, seed=seed, col_weights=col_weights) (identical signs and scales).

    Returns {"u": (P, out, r) fp32, "v": (P, in, r) fp32 latents, "h": (P, out), "g": (P, in), "l": (P, r) fp16
    numpy arrays, "params": the codec params dict}."""
    if codec.rotate_in:
        raise ValueError("latent QAT does not support lrb rotate_in")
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    out, inn = int(w.shape[0]), int(w.shape[1])
    r = codec.rank_of((out, inn))
    rng = np.random.default_rng(seed)
    target = np.array(w.astype(mx.float32), dtype=np.float32, copy=True)
    d = None
    if col_weights is not None:
        c = np.asarray(col_weights, np.float64).reshape(-1)
        if c.shape[0] != inn:
            raise ValueError(f"col_weights length {c.shape[0]} != in_features {inn}")
        d = np.sqrt(np.maximum(c, 1e-12 * max(c.max(), 1e-30))).astype(np.float32)
        target = target * d[None, :]
    res = {k: [] for k in ("u", "v", "h", "g", "l")}
    for _ in range(codec.paths):
        # mirrors lowrank_binary.fit_path (same rng calls in the same order)
        u, s, vt = truncated_svd(target, r, codec.svd, rng, codec.oversample, codec.power_iters)
        sq = np.sqrt(s).astype(np.float32)
        u_hat, v_hat = (u * sq).astype(np.float32), (vt.T * sq).astype(np.float32)
        rot, _ = latent_rotation(u_hat, v_hat, codec.rotation, codec.itq_iters, rng, False)
        if rot is not None:
            u_hat, v_hat = u_hat @ rot, v_hat @ rot
        h, l_u = lm.rank_one_abs(u_hat)
        g, l_v = lm.rank_one_abs(v_hat)
        h, g, l = _balance(h, g, l_u * l_v)
        su = np.where(u_hat >= 0, 1.0, -1.0).astype(np.float32)
        svt = np.where(v_hat.T >= 0, 1.0, -1.0).astype(np.float32)
        h16, g16 = _f16(h), _f16(g)
        if codec.refit_l:
            l = refit_scales_l(target, su, svt, h16.astype(np.float32), g16.astype(np.float32))
        l16 = _f16(l)
        dec = path_decode_np(su, svt, h16, g16, l16)
        if d is not None:
            g16 = _f16(g16.astype(np.float32) / d)
            dec = path_decode_np(su, svt, h16, g16, l16) * d[None, :]
        target = target - dec
        for k, v in (("u", u_hat), ("v", v_hat), ("h", h16), ("g", g16), ("l", l16)):
            res[k].append(v)
    params = {"rank": r, "paths": codec.paths, "rotation": codec.rotation, "itq_iters": codec.itq_iters,
              "svd": codec.svd, "refit_l": codec.refit_l, "rotate_in": False, "seed": seed, "bit_one": "+1",
              "layout": "rows_u32le_bitstream"}
    if d is not None:
        params["activation_weighted"] = True
    out_d = {k: np.stack(v) for k, v in res.items()}
    out_d["params"] = params
    out_d["codec"] = codec.name
    return out_d


# ------------------------------------------------------------------------------------------------ lrb trainable

class TrainableLowRankBinaryLinear(nn.Module):
    """lrb linear with FP32 latents (module docstring). Parameters (all float32, trainable):
      u (P, out, r), v (P, in, r)   latent factors (stored signs = sign(u), sign(v))
      h (P, out), g (P, in)         fp16-rounded in the forward pass (STE)
      l (P, r)                      relative to the fixed per-path scale _l_scale (fp16-rounded l = _l_scale * l)
    """

    def __init__(self, init: dict, bias: mx.array | None = None, *, k: float = DEFAULT_SMOOTHSIGN_K,
                 estimator: str = "smoothsign", compute_dtype: mx.Dtype = mx.float32,
                 tune: tuple[str, ...] = ("latents", "scales")) -> None:
        super().__init__()
        bad = set(tune) - {"latents", "scales"}
        if bad:
            raise ValueError(f"unknown tune parts {sorted(bad)}; expected a subset of ['latents', 'scales']")
        self._k, self._estimator, self._cdt = float(k), estimator, compute_dtype
        self._codec, self._params = init["codec"], dict(init["params"])
        self.u = mx.array(np.asarray(init["u"], np.float32))
        self.v = mx.array(np.asarray(init["v"], np.float32))
        self.h = mx.array(np.asarray(init["h"]).astype(np.float32))
        self.g = mx.array(np.asarray(init["g"]).astype(np.float32))
        l0 = np.asarray(init["l"]).astype(np.float32)
        sc = np.sqrt(np.mean(l0.astype(np.float64) ** 2, axis=1, keepdims=True))
        sc = np.where(sc > 0, sc, 1.0).astype(np.float32)
        self._l_scale = mx.array(sc)                             # (P, 1)
        self.l = mx.array(l0 / sc)
        if bias is not None:
            self.bias = bias
        self._shape = (int(self.u.shape[1]), int(self.v.shape[1]))
        self._tune = tuple(x for t in tune for x in ({"latents": ("u", "v"), "scales": ("h", "g", "l")}[t]))
        self.activate()

    # -------------------------------------------------------------------- construction
    @classmethod
    def from_weight(cls, w: mx.array, codec: LowRankBinaryCodec, *, seed: int, bias: mx.array | None = None,
                    col_weights: mx.array | None = None, **kw) -> "TrainableLowRankBinaryLinear":
        return cls(init_lrb_latents(w, codec, seed=seed, col_weights=col_weights), bias, **kw)

    @classmethod
    def from_latents(cls, state: dict, bias: mx.array | None = None, **kw) -> "TrainableLowRankBinaryLinear":
        """From latent_state() (a checkpoint)."""
        t = cls({"u": state["u"], "v": state["v"], "h": np.ones(1), "g": np.ones(1), "l": np.ones((1, 1)),
                 "params": state["params"], "codec": state["codec"]}, bias, **kw)
        t.h, t.g, t.l = (mx.array(np.asarray(state[k], np.float32)) for k in ("h", "g", "l"))
        t._l_scale = mx.array(np.asarray(state["l_scale"], np.float32))
        return t

    def latent_state(self) -> dict:
        """Everything needed to resume training (fp32 masters, not rounded)."""
        return {"u": np.array(self.u), "v": np.array(self.v), "h": np.array(self.h), "g": np.array(self.g),
                "l": np.array(self.l), "l_scale": np.array(self._l_scale), "params": dict(self._params),
                "codec": self._codec}

    def activate(self) -> None:
        self.freeze()
        if self._tune:
            self.unfreeze(keys=list(self._tune), recurse=False)

    @property
    def rank(self) -> int:
        return int(self.u.shape[2])

    @property
    def paths(self) -> int:
        return int(self.u.shape[0])

    # -------------------------------------------------------------------- forward
    def _scales(self):
        return _ste16(self.h), _ste16(self.g), _ste16(self.l * self._l_scale)

    def __call__(self, x: mx.array) -> mx.array:
        h, g, l = self._scales()
        xd = x.astype(self._cdt)
        y = None
        for p in range(self.paths):
            su = smooth_sign(self.u[p], self._k, self._estimator).astype(self._cdt)      # (out, r)
            sv = smooth_sign(self.v[p], self._k, self._estimator).astype(self._cdt)      # (in, r)
            t = ((xd * g[p].astype(self._cdt)) @ sv) * l[p].astype(self._cdt)
            yp = (t @ su.T) * h[p].astype(self._cdt)
            y = yp if y is None else y + yp
        y = y.astype(x.dtype)
        return y + self.bias if "bias" in self else y

    def weight(self) -> mx.array:
        """Dense float32 W_hat (out, in) of the current (rounded) state; differentiable."""
        h, g, l = self._scales()
        w = None
        for p in range(self.paths):
            su = smooth_sign(self.u[p], self._k, self._estimator)
            sv = smooth_sign(self.v[p], self._k, self._estimator)
            wp = (h[p][:, None] * su * l[p][None, :]) @ (sv.T * g[p][None, :])
            w = wp if w is None else w + wp
        return w

    # -------------------------------------------------------------------- export
    def to_encoded(self) -> Encoded:
        """lrb Encoded (decode_lrb layout): stored signs == sign(latents) (>= 0 -> bit 1), fp16 h, g, l."""
        u, v = np.array(self.u), np.array(self.v)
        h, g, l = (np.array(mx.stop_gradient(t)).astype(np.float16) for t in self._scales())
        arrays = {"u_sign": mx.array(np.stack([pack_signs(u[p]) for p in range(self.paths)])),
                  "vt_sign": mx.array(np.stack([pack_signs(v[p].T) for p in range(self.paths)])),
                  "h": mx.array(h), "g": mx.array(g), "l": mx.array(l)}
        params = dict(self._params)
        params["sign_bits"] = int(32 * (arrays["u_sign"].size + arrays["vt_sign"].size))
        params["qat"] = True
        return Encoded(self._codec, self._shape, params, arrays)


class ScalesLrbLinear(nn.Module):
    """lrb linear with the SIGNS FIXED (kept packed, as stored) and the scale vectors h, g, l trainable (fp32 masters,
    fp16-rounded in the forward pass by an STE; l relative to a fixed per-path scale): the scales-only e2e of large
    models, whose fp32 latents (~4 bytes per weight) do not fit beside the model. Built from an lrb Encoded alone;
    to_encoded() returns the same signs with the trained fp16 scales. Memory: the packed signs (~bpw / 8 bytes per
    weight) plus O(out + in + r) floats; weight() / the forward pass unpack the signs on the fly."""

    def __init__(self, e: Encoded, bias: mx.array | None = None, compute_dtype: mx.Dtype = mx.float32) -> None:
        super().__init__()
        if e.params.get("rotate_in"):
            raise ValueError("ScalesLrbLinear: rotate_in lrb encodings are not supported")
        self._enc = e
        self._cdt = compute_dtype
        self._shape = tuple(int(x) for x in e.shape)
        self._r = int(e.params["rank"])
        self._us = e.arrays["u_sign"]                    # (P, out, w) uint32, fixed (not a parameter)
        self._vs = e.arrays["vt_sign"]                   # (P, r, w) uint32, fixed
        self.h = e.arrays["h"].astype(mx.float32)
        self.g = e.arrays["g"].astype(mx.float32)
        l0 = np.asarray(e.arrays["l"]).astype(np.float32)
        sc = np.sqrt(np.mean(l0.astype(np.float64) ** 2, axis=1, keepdims=True))
        sc = np.where(sc > 0, sc, 1.0).astype(np.float32)
        self._l_scale = mx.array(sc)
        self.l = mx.array(l0 / sc)
        if bias is not None:
            self.bias = bias
        self.activate()

    def activate(self) -> None:
        self.freeze()
        self.unfreeze(keys=["h", "g", "l"], recurse=False)

    def _scales(self):
        return _ste16(self.h), _ste16(self.g), _ste16(self.l * self._l_scale)

    def _signs(self):
        return unpack_signs(self._us, self._r), unpack_signs(self._vs, self._shape[1])   # (P,out,r), (P,r,in)

    def __call__(self, x: mx.array) -> mx.array:
        h, g, l = self._scales()
        su, svt = self._signs()
        xd = x.astype(self._cdt)
        y = None
        for p in range(su.shape[0]):
            t = ((xd * g[p].astype(self._cdt)) @ svt[p].astype(self._cdt).T) * l[p].astype(self._cdt)
            yp = (t @ su[p].astype(self._cdt).T) * h[p].astype(self._cdt)
            y = yp if y is None else y + yp
        y = y.astype(x.dtype)
        return y + self.bias if "bias" in self else y

    def weight(self) -> mx.array:
        h, g, l = self._scales()
        su, svt = self._signs()
        w = None
        for p in range(su.shape[0]):
            wp = (h[p][:, None] * su[p] * l[p][None, :]) @ (svt[p] * g[p][None, :])
            w = wp if w is None else w + wp
        return w

    def to_encoded(self) -> Encoded:
        h, g, l = (np.array(mx.stop_gradient(t)).astype(np.float16) for t in self._scales())
        arrays = dict(self._enc.arrays)
        arrays.update(h=mx.array(h), g=mx.array(g), l=mx.array(l))
        params = dict(self._enc.params)
        params["qat"] = True
        return Encoded(self._enc.codec, self._shape, params, arrays)


# ------------------------------------------------------------------------------------------------ MoE expert stacks

class TrainableSwitch(nn.Module):
    """Stand-in for an mlx-lm SwitchLinear (MoE expert stack (E, out, in)) whose experts are trainables with a
    differentiable weight() (TrainableLowRankBinaryLinear, TrainableTcqLinear, ...; the router stays frozen).

    Each call materialises only the experts routed in that call (host-side np.unique of the indices) as a float32
    (U, out, in) stack and runs mx.gather_mm with remapped indices, so only routed experts receive gradients; an
    expert never routed gets exact zero gradients. At 1 bpw the per-token cost equals the low-rank path's
    (8 experts x 2 paths x r x (in + out) ~ 8 x in x out); the extra cost is the materialisation, once per call.
    `counts` (np.int64 (E,)) accumulates routed token-slots per expert while `counting` is set (coverage stats)."""

    def __init__(self, experts: list, names: list[str], bias: mx.array | None = None,
                 compute_dtype: mx.Dtype = mx.float32) -> None:
        super().__init__()
        if len(experts) != len(names) or not experts:
            raise ValueError("one name per expert trainable is required")
        self.experts = list(experts)
        self._names = tuple(names)
        self._cdt = compute_dtype
        self.counts = np.zeros(len(experts), np.int64)
        self.counting = False
        if bias is not None:
            self.bias = bias
        self.activate()

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def activate(self) -> None:
        self.freeze()
        for t in self.experts:
            t.activate()

    def factors(self, used: mx.array) -> tuple[mx.array, mx.array]:
        """Low-rank factors of the experts `used`, paths concatenated along the rank: A (U, P*r, in) =
        [l_p * Svt_p * g_p]_p and B (U, out, P*r) = [h_p * Su_p]_p, so W = B @ A (= weights(used)). Applying A then
        B to the routed tokens costs P*r*(in + out) per token instead of materialising out x in per expert (the
        factored e2e path: ~tokens-per-expert x (in + out) / (in x out) of the dense reconstruction work)."""
        h, g, l = (t[used] for t in self._scales())
        su = unpack_signs(self._us[used], self._r)                        # (U, P, out, r)
        svt = unpack_signs(self._vs[used], self._shape[1])                # (U, P, r, in)
        a = l[..., :, None] * svt * g[..., None, :]                       # (U, P, r, in)
        b = h[..., :, None] * su                                          # (U, P, out, r)
        U, P, r, n_in = a.shape
        a = a.reshape(U, P * r, n_in)
        b = b.transpose(0, 2, 1, 3).reshape(U, b.shape[2], P * r)
        return a, b

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        idx = mx.stop_gradient(indices)
        idx_np = np.asarray(idx)
        if self.counting:
            self.counts += np.bincount(idx_np.reshape(-1), minlength=len(self.experts)).astype(np.int64)
        used = np.unique(idx_np).astype(np.int64)
        remap = np.zeros(len(self.experts), np.uint32)
        remap[used] = np.arange(used.size, dtype=np.uint32)
        w = mx.stack([self.experts[int(e)].weight() for e in used]).astype(self._cdt)
        y = mx.gather_mm(x.astype(self._cdt), w.swapaxes(-1, -2), rhs_indices=mx.array(remap)[idx.astype(mx.uint32)],
                         sorted_indices=sorted_indices).astype(x.dtype)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[idx], -2)
        return y


class ScalesLrbSwitch(nn.Module):
    """Expert stack of signs-fixed lrb experts (all one shape / rank / path count) trained on the scales only, with
    the per-expert arrays STACKED: h (E, P, out), g (E, P, in), l (E, P, r) fp32 masters + packed signs (E, P, ., w).
    Same arithmetic as E ScalesLrbLinear inside a TrainableSwitch, but 3 trainable arrays per stack instead of 3 x E:
    the 35B e2e (30 720 routed-expert tensors) otherwise exceeds Metal's live-buffer limit (~500 k) once gradients and
    Adam state exist. Routed experts only are materialised per call, as in TrainableSwitch."""

    def __init__(self, encs: list, names: list[str], bias: mx.array | None = None,
                 compute_dtype: mx.Dtype = mx.float32, factored: bool = False) -> None:
        super().__init__()
        self._factored = bool(factored)
        e0 = encs[0]
        key = (tuple(e0.shape), e0.params["rank"], tuple(e0.arrays["h"].shape))
        for e in encs:
            if not e.codec.startswith("lrb") or e.params.get("rotate_in") or \
                    (tuple(e.shape), e.params["rank"], tuple(e.arrays["h"].shape)) != key:
                raise ValueError("ScalesLrbSwitch needs uniform lrb experts without rotate_in")
        self._encs = list(encs)
        self._names = tuple(names)
        self._cdt = compute_dtype
        self._shape = tuple(int(x) for x in e0.shape)
        self._r = int(e0.params["rank"])
        self._us = mx.stack([e.arrays["u_sign"] for e in encs])          # (E, P, out, w)
        self._vs = mx.stack([e.arrays["vt_sign"] for e in encs])         # (E, P, r, w)
        self.h = mx.stack([e.arrays["h"] for e in encs]).astype(mx.float32)
        self.g = mx.stack([e.arrays["g"] for e in encs]).astype(mx.float32)
        l0 = np.stack([np.asarray(e.arrays["l"]).astype(np.float32) for e in encs])          # (E, P, r)
        sc = np.sqrt(np.mean(l0.astype(np.float64) ** 2, axis=2, keepdims=True))
        sc = np.where(sc > 0, sc, 1.0).astype(np.float32)
        self._l_scale = mx.array(sc)
        self.l = mx.array(l0 / sc)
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
        self.unfreeze(keys=["h", "g", "l"], recurse=False)

    def _scales(self):
        return _ste16(self.h), _ste16(self.g), _ste16(self.l * self._l_scale)

    def weights(self, used: mx.array) -> mx.array:
        """(U, out, in) float32 weights of the experts `used`."""
        h, g, l = (t[used] for t in self._scales())
        su = unpack_signs(self._us[used], self._r)                        # (U, P, out, r)
        svt = unpack_signs(self._vs[used], self._shape[1])                # (U, P, r, in)
        w = (h[..., :, None] * su * l[..., None, :]) @ (svt * g[..., None, :])        # (U, P, out, in)
        return mx.sum(w, axis=1)

    def factors(self, used: mx.array) -> tuple[mx.array, mx.array]:
        """Low-rank factors of the experts `used`, paths concatenated along the rank: A (U, P*r, in) =
        [l_p * Svt_p * g_p]_p and B (U, out, P*r) = [h_p * Su_p]_p, so W = B @ A (= weights(used)). Applying A then
        B to the routed tokens costs P*r*(in + out) per token instead of materialising out x in per expert (the
        factored e2e path: ~tokens-per-expert x (in + out) / (in x out) of the dense reconstruction work)."""
        h, g, l = (t[used] for t in self._scales())
        su = unpack_signs(self._us[used], self._r)                        # (U, P, out, r)
        svt = unpack_signs(self._vs[used], self._shape[1])                # (U, P, r, in)
        a = l[..., :, None] * svt * g[..., None, :]                       # (U, P, r, in)
        b = h[..., :, None] * su                                          # (U, P, out, r)
        U, P, r, n_in = a.shape
        a = a.reshape(U, P * r, n_in)
        b = b.transpose(0, 2, 1, 3).reshape(U, b.shape[2], P * r)
        return a, b

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        idx = mx.stop_gradient(indices)
        idx_np = np.asarray(idx)
        if self.counting:
            self.counts += np.bincount(idx_np.reshape(-1), minlength=len(self._encs)).astype(np.int64)
        used = np.unique(idx_np).astype(np.int64)
        remap = np.zeros(len(self._encs), np.uint32)
        remap[used] = np.arange(used.size, dtype=np.uint32)
        ri = mx.array(remap)[idx.astype(mx.uint32)]
        if self._factored:
            a, b = self.factors(mx.array(used.astype(np.int32)))
            z = mx.gather_mm(x.astype(self._cdt), a.astype(self._cdt).swapaxes(-1, -2), rhs_indices=ri,
                             sorted_indices=sorted_indices)
            y = mx.gather_mm(z, b.astype(self._cdt).swapaxes(-1, -2), rhs_indices=ri,
                             sorted_indices=sorted_indices).astype(x.dtype)
        else:
            w = self.weights(mx.array(used.astype(np.int32))).astype(self._cdt)
            y = mx.gather_mm(x.astype(self._cdt), w.swapaxes(-1, -2), rhs_indices=ri,
                             sorted_indices=sorted_indices).astype(x.dtype)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[idx], -2)
        return y

    def expert(self, e: int) -> "_StackedExpert":
        return _StackedExpert(self, e)

    def to_encoded(self, e: int) -> Encoded:
        h, g, l = (np.array(mx.stop_gradient(t[e])).astype(np.float16) for t in self._scales())
        src = self._encs[e]
        arrays = dict(src.arrays)
        arrays.update(h=mx.array(h), g=mx.array(g), l=mx.array(l))
        params = dict(src.params)
        params["qat"] = True
        return Encoded(src.codec, self._shape, params, arrays)


class _StackedExpert:
    """Handle of expert e of a ScalesLrbSwitch with the per-tensor trainable API used by the engines."""

    def __init__(self, switch: ScalesLrbSwitch, e: int) -> None:
        self.switch, self.e = switch, e

    def activate(self) -> None:
        self.switch.activate()

    def to_encoded(self) -> Encoded:
        return self.switch.to_encoded(self.e)


# ------------------------------------------------------------------------------------------------ tcq trainable

class TrainableTcqLinear(nn.Module):
    """TCQ linear with fixed trellis states; trains the fp16 row scales (multiplicative factor, init 1) and, for the
    hyb code, the fp16 LUT (straight-through fp16 rounding). Decode arithmetic follows TrellisCodec.decode."""

    def __init__(self, e: Encoded, bias: mx.array | None = None,
                 tune: tuple[str, ...] = ("row_scales", "lut")) -> None:
        super().__init__()
        from suc.quant.trellis import chunks_to_states, hyb_index
        if not e.codec.startswith("tcq"):
            raise ValueError(f"TrainableTcqLinear needs a tcq encoding, got {e.codec!r}")
        bad = set(tune) - {"row_scales", "lut"}
        if bad:
            raise ValueError(f"unknown tune parts {sorted(bad)}")
        p = e.params
        self._enc, self._shape = e, tuple(e.shape)
        st = chunks_to_states(np.array(e.arrays["chunks"]), p["L"], p["kv"])          # (n_seq, steps)
        self._states = mx.array(st.astype(np.int32).reshape(-1))
        self._hyb = p["code"] == "hyb"
        if self._hyb:
            idx, flip = hyb_index(p["L"], p["Q"])
            self._lut_idx = mx.array(idx.astype(np.int32))
            self._flip = mx.array(np.where(flip, -1.0, 1.0).astype(np.float32))
            self.lut = e.arrays["lut"].astype(mx.float32)
        else:
            from suc.quant.trellis import TrellisCodec
            self._vals = mx.array(TrellisCodec._decode_values(p).astype(np.float32))
        self._s0 = e.arrays["row_scales"].astype(mx.float32)
        self.row_scales = mx.ones_like(self._s0)
        if bias is not None:
            self.bias = bias
        self._tune = tuple(t for t in tune if t in self)
        self.activate()

    def activate(self) -> None:
        self.freeze()
        if self._tune:
            self.unfreeze(keys=list(self._tune), recurse=False)

    def _values(self) -> mx.array:
        if self._hyb:
            lut = _ste16(self.lut)[self._lut_idx]                                       # (2^L, 2)
            return mx.stack([lut[:, 0], lut[:, 1] * self._flip], axis=1)
        return self._vals

    def weight(self) -> mx.array:
        from suc.quant.hadamard import rht_inverse, unrotate_weight
        p = self._enc.params
        out, inn = self._shape
        x = self._values()[self._states].reshape(out, inn) * _ste16(self._s0 * self.row_scales)[:, None]
        if not p["rotate"]:
            return x
        if p["rotate_in"] and p["rotate_out"]:
            return unrotate_weight(x, p["seed_in"], p["seed_out"])
        if p["rotate_in"]:
            return rht_inverse(x, p["seed_in"])
        return rht_inverse(x.T, p["seed_out"]).T

    def __call__(self, x: mx.array) -> mx.array:
        y = x @ self.weight().astype(x.dtype).T
        return y + self.bias if "bias" in self else y

    def to_encoded(self) -> Encoded:
        e = self._enc
        arrays = dict(e.arrays)
        arrays["row_scales"] = (self._s0 * self.row_scales).astype(mx.float16)
        if self._hyb:
            arrays["lut"] = self.lut.astype(mx.float16)
        return Encoded(e.codec, e.shape, dict(e.params), arrays)


# ------------------------------------------------------------------------------------------------ dispatch

def trainable_from_encoded(e: Encoded, bias: mx.array | None = None, *, latents: dict | None = None,
                           tune: tuple[str, ...] | None = None, **kw) -> nn.Module:
    """Trainable module of an encoding: vq / additive (+ residual) -> TrainableSucLinear (indices fixed),
    tcq -> TrainableTcqLinear (states fixed; packed streams or tcq + residual -> tcq_scales.ScalesTcqLinear), lrb -> TrainableLowRankBinaryLinear from `latents`
    (init_lrb_latents / latent_state output; the signs of an Encoded alone carry no latent magnitude)."""
    from suc.quant.finetune import TrainableSucLinear, _tunable
    if e.codec.startswith("lrb"):
        if latents is None:              # signs fixed, scales trainable (scales-only e2e of large models)
            return ScalesLrbLinear(e, bias, **{k: v for k, v in kw.items() if k == "compute_dtype"})
        if "l_scale" in latents:
            return TrainableLowRankBinaryLinear.from_latents(latents, bias, **({"tune": tune} if tune else {}), **kw)
        return TrainableLowRankBinaryLinear(latents, bias, **({"tune": tune} if tune else {}), **kw)
    from suc.quant.tcq_scales import ScalesTcqLinear, is_tcq
    if is_tcq(e) and ("packed_words" in e.arrays or e.params.get("base_codec")):
        # streams fixed and packed (as in a SUC1 file), row scales trainable; tcq + residual (frozen residual)
        return ScalesTcqLinear(e, bias, **{k: v for k, v in kw.items() if k == "compute_dtype"})
    if e.codec.startswith("tcq"):
        return TrainableTcqLinear(e, bias, **({"tune": tune} if tune else {}))
    if _tunable(e):
        return TrainableSucLinear(e, bias, **({"tune": tune} if tune else {}))
    raise ValueError(f"no trainable for codec {e.codec!r}")


__all__ = ["smooth_sign", "init_lrb_latents", "TrainableLowRankBinaryLinear", "TrainableTcqLinear", "ScalesLrbLinear",
           "TrainableSwitch",
           "trainable_from_encoded", "decode_lrb", "unpack_signs", "DEFAULT_SMOOTHSIGN_K"]

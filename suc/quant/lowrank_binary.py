"""Low-rank binary codec `lrb` (LittleBit / LittleBit-2 representation, docs/littlebit_plan.md §1, §3 L1).

Clean-room implementation from the papers (arXiv 2506.13771, 2603.00042); no code from the CC BY-NC reference.

Representation of one weight W (out, in), P = 1 or 2 paths (path 2 fits the residual of path 1):

    W_hat = sum_p diag(h_p) · S_U,p · diag(l_p) · S_Vt,p · diag(g_p)          (then, optionally, · V_in)
    S_U,p (out, r) and S_Vt,p (r, in) in {-1, +1};  h_p (out), g_p (in), l_p (r) fp16

y = W_hat x = h ⊙ (S_U · (l ⊙ (S_Vt · (g ⊙ x)))): two binary matmuls and three element-wise scalings per path.
With rotate_in the factorization is of W' = W V_inᵀ (V_in the randomized Hadamard transform of suc.quant.hadamard on
the input dimension, seed_in), so the runtime computes W' (V_in x); decode returns W_hat' V_in.

Encode, per path (all float32, numpy / Accelerate; the Joint-ITQ matmuls on the MLX default device):
  1. SVD of the target (exact LAPACK, or randomized with oversampling + power iterations) truncated to rank r;
  2. Dual-SVID latents U_hat = U_r Σ^½, V_hat = V_r Σ^½;
  3. latent rotation R (r x r orthogonal; (U_hat R)(V_hat R)ᵀ = U_hat V_hatᵀ in floating point): "none",
     "random" (Haar) or "itq" (Joint-ITQ from a Haar start, LittleBit-2 Alg. 1, `itq_iters` steps);
  4. signs S_U = sign(U_hat R), S_V = sign(V_hat R); |U_hat R| ≈ h l_uᵀ and |V_hat R| ≈ g l_vᵀ by rank-1 fits
     (Dual-SVID), l = l_u ⊙ l_v; h and g are normalised to unit RMS with their scale folded into l (fp16 range);
     optional refit_l: least-squares l given the stored signs and fp16 h, g (not in the papers; an ablation);
  5. h, g, l rounded to fp16; path 2 targets W' minus the DECODED path 1 (so the stored residual is exact).
col_weights c (per input column, e.g. E[x_j²]) make the fit activation-aware: steps 1-5 run on W' diag(√c) and g is
divided by √c at the end (positive column scaling does not change the signs of V_hat).

Research layout (Encoded.arrays), stacked over paths:
  u_sign  (P, out, ceil(r/32)) uint32   rows of S_U packed along r     } rows_u32le_bitstream (suc.quant.packing,
  vt_sign (P, r, ceil(in/32))  uint32   rows of S_Vt packed along in   } 1 bit per element), bit 1 = +1, 0 = -1
  h (P, out), g (P, in), l (P, r) fp16

Bits (Encoded.bits(), ACTUAL storage): indices = 32 · (u_sign.size + vt_sign.size) (packed words incl. row padding),
scales = 16 · (h + g + l sizes), metadata = 512 (rank, paths, seeds fit in the 64-byte descriptor). Given a target
bpw the rank is the largest r ≤ min(out, in) whose total is ≤ bpw · out · in (`rank_for`, `bits_for`).
"""
from __future__ import annotations

from typing import Literal

import mlx.core as mx
import numpy as np

from suc.analysis import lowrank_math as lm
from suc.quant.codecs import METADATA_BITS, Encoded
from suc.quant.hadamard import rht, rht_inverse, supported_size
from suc.quant.packing import words_per_row

FP16 = 16
ROTATIONS = ("none", "random", "itq")


# ------------------------------------------------------------------------------------------------ accounting

def lrb_bits(d_out: int, d_in: int, r: int, paths: int = 1) -> int:
    """Encoded.bits()["total"] of an lrb encoding: packed sign words + fp16 h, g, l per path + metadata."""
    per_path = 32 * (d_out * words_per_row(r, 1) + r * words_per_row(d_in, 1)) + FP16 * (d_out + d_in + r)
    return paths * per_path + METADATA_BITS


def rank_for(d_out: int, d_in: int, bpw: float, paths: int = 1) -> int:
    """Largest per-path rank r ≤ min(d_out, d_in) with lrb_bits ≤ bpw · d_out · d_in; 0 if not even r = 1 fits."""
    budget = bpw * d_out * d_in
    lo, hi = 0, min(d_out, d_in)
    while lo < hi:                       # lrb_bits is non-decreasing in r
        mid = (lo + hi + 1) // 2
        if lrb_bits(d_out, d_in, mid, paths) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ------------------------------------------------------------------------------------------------ bit packing

def pack_signs(s: np.ndarray) -> np.ndarray:
    """(rows, n) signs (>= 0 -> bit 1) -> (rows, ceil(n/32)) uint32 in the rows_u32le_bitstream layout
    (identical to suc.quant.packing.pack_indices(s >= 0, 1), via np.packbits)."""
    rows, n = s.shape
    w = words_per_row(n, 1)
    b = np.packbits(s >= 0, axis=1, bitorder="little")
    b = np.pad(b, ((0, 0), (0, 4 * w - b.shape[1])))
    return np.ascontiguousarray(b).view("<u4").astype(np.uint32).reshape(rows, w)


def unpack_signs(words: mx.array, n: int) -> mx.array:
    """(..., rows, w) uint32 -> (..., rows, n) float32 in {-1, +1}."""
    shifts = mx.arange(32, dtype=mx.uint32)
    bits = (words[..., None] >> shifts) & 1
    bits = bits.reshape(*words.shape[:-1], words.shape[-1] * 32)[..., :n]
    return bits.astype(mx.float32) * 2.0 - 1.0


# ------------------------------------------------------------------------------------------------ factorization

def truncated_svd(w: np.ndarray, r: int, method: Literal["exact", "randomized"], rng: np.random.Generator,
                  oversample: int = 16, power_iters: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-r SVD (U (out, r), sigma (r,), Vt (r, in)) of a float32 matrix."""
    if method == "exact" or r + oversample >= min(w.shape):
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        return u[:, :r], s[:r], vt[:r]
    if method != "randomized":
        raise ValueError(f"unknown svd method {method!r}")
    k = r + oversample
    y = w @ rng.standard_normal((w.shape[1], k)).astype(np.float32)
    q, _ = np.linalg.qr(y)
    for _ in range(power_iters):
        q, _ = np.linalg.qr(w.T @ q)
        q, _ = np.linalg.qr(w @ q)
    ub, s, vt = np.linalg.svd(q.T @ w, full_matrices=False)
    return (q @ ub)[:, :r], s[:r], vt[:r]


def latent_rotation(u_hat: np.ndarray, v_hat: np.ndarray, rotation: str, itq_iters: int,
                    rng: np.random.Generator, track: bool = False) -> tuple[np.ndarray | None, list[float]]:
    """r x r orthogonal latent rotation (None for "none") and the Joint-ITQ objective trace ||B - Z R||² (track)."""
    r = u_hat.shape[1]
    if rotation == "none":
        return None, []
    if rotation == "random":
        return lm.haar_orthogonal(r, rng).astype(np.float32), []
    if rotation != "itq":
        raise ValueError(f"unknown latent rotation {rotation!r}; expected one of {ROTATIONS}")
    from suc.analysis.spectra import joint_itq_fast
    return joint_itq_fast(u_hat, v_hat, itq_iters, rng, track=track)


def _balance(h: np.ndarray, g: np.ndarray, l: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-RMS h and g with their scale moved into l (keeps the fp16 vectors far from over/underflow)."""
    sh = float(np.sqrt(np.mean(h.astype(np.float64) ** 2))) or 1.0
    sg = float(np.sqrt(np.mean(g.astype(np.float64) ** 2))) or 1.0
    return (h / sh).astype(np.float32), (g / sg).astype(np.float32), (l * sh * sg).astype(np.float32)


def _f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32).astype(np.float16)


def refit_scales_l(w: np.ndarray, su: np.ndarray, svt: np.ndarray, h: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Least-squares l of W ≈ diag(h) S_U diag(l) S_Vt diag(g) for fixed signs and h, g (normal equations
    G l = b with G = (S_Uᵀ diag(h²) S_U) ⊙ (S_Vt diag(g²) S_Vtᵀ), b_k = (h ⊙ S_U[:, k])ᵀ W (g ⊙ S_Vt[k]))."""
    a = h[:, None] * su                                       # (out, r)
    c = svt * g[None, :]                                      # (r, in)
    gram = (a.T @ a) * (c @ c.T)
    b = np.einsum("ok,ok->k", a, w @ c.T)
    gram64 = gram.astype(np.float64)
    gram64[np.diag_indices_from(gram64)] *= 1.0 + 1e-6
    return np.linalg.solve(gram64, b.astype(np.float64)).astype(np.float32)


def fit_path(w: np.ndarray, r: int, *, svd: str, rotation: str, itq_iters: int, refit_l: bool,
             rng: np.random.Generator, oversample: int = 16, power_iters: int = 2, track: bool = False,
             svd_full: tuple | None = None) -> dict:
    """One path: signs and float32 h, g, l (fp16-rounded) approximating the float32 target w; returns arrays
    (su (out, r), svt (r, in) in ±1 float32, h, g, l fp16), the decoded float32 path and the ITQ trace.
    svd_full: a precomputed (U, sigma, Vt) of w with at least r components (reused across budgets by surveys)."""
    if svd_full is not None:
        u, s, vt = svd_full[0][:, :r], svd_full[1][:r], svd_full[2][:r]
    else:
        u, s, vt = truncated_svd(w, r, svd, rng, oversample, power_iters)
    sq = np.sqrt(s).astype(np.float32)
    u_hat, v_hat = (u * sq).astype(np.float32), (vt.T * sq).astype(np.float32)
    rot, trace = latent_rotation(u_hat, v_hat, rotation, itq_iters, rng, track)
    if rot is not None:
        u_hat, v_hat = u_hat @ rot, v_hat @ rot
    h, l_u = lm.rank_one_abs(u_hat)
    g, l_v = lm.rank_one_abs(v_hat)
    h, g, l = _balance(h, g, l_u * l_v)
    su = np.where(u_hat >= 0, 1.0, -1.0).astype(np.float32)
    svt = np.where(v_hat.T >= 0, 1.0, -1.0).astype(np.float32)
    h16, g16 = _f16(h), _f16(g)
    if refit_l:
        l = refit_scales_l(w, su, svt, h16.astype(np.float32), g16.astype(np.float32))
    l16 = _f16(l)
    dec = path_decode_np(su, svt, h16, g16, l16)
    return {"su": su, "svt": svt, "h": h16, "g": g16, "l": l16, "decoded": dec, "itq_trace": trace,
            "sigma": s}


def path_decode_np(su, svt, h16, g16, l16) -> np.ndarray:
    h, g, l = (x.astype(np.float32) for x in (h16, g16, l16))
    return (h[:, None] * su * l[None, :]) @ (svt * g[None, :])


# ------------------------------------------------------------------------------------------------ codec

class LowRankBinaryCodec:
    """kind "lrb": rank-r binary factorization with fp16 scales (module docstring). Exactly one of bpw / rank."""
    name = "lrb"

    def __init__(self, bpw: float | None = None, rank: int | None = None, paths: int = 1,
                 rotation: Literal["none", "random", "itq"] = "itq", itq_iters: int = 50,
                 svd: Literal["exact", "randomized"] = "exact", oversample: int = 16, power_iters: int = 2,
                 rotate_in: bool = False, refit_l: bool = False) -> None:
        if (bpw is None) == (rank is None):
            raise ValueError("lrb needs exactly one of bpw / rank")
        if bpw is not None and bpw <= 0:
            raise ValueError(f"bpw must be > 0, got {bpw}")
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if paths not in (1, 2):
            raise ValueError(f"paths must be 1 or 2, got {paths}")
        if rotation not in ROTATIONS:
            raise ValueError(f"rotation must be one of {ROTATIONS}, got {rotation!r}")
        if svd not in ("exact", "randomized"):
            raise ValueError(f"svd must be 'exact' or 'randomized', got {svd!r}")
        if itq_iters < 0:
            raise ValueError("itq_iters must be >= 0")
        self.bpw, self.rank, self.paths, self.rotation, self.itq_iters = bpw, rank, paths, rotation, itq_iters
        self.svd, self.oversample, self.power_iters = svd, oversample, power_iters
        self.rotate_in, self.refit_l = rotate_in, refit_l
        size = f"b{bpw:g}" if bpw is not None else f"r{rank}"
        rot = {"none": "_raw", "random": "_rrot", "itq": f"_itq{itq_iters}"}[rotation]
        self.name = (f"lrb_{size}_p{paths}{rot}" + ("_rsvd" if svd == "randomized" else "")
                     + ("_rht" if rotate_in else "") + ("_refit" if refit_l else ""))

    # -------------------------------------------------------------------- accounting
    def rank_of(self, shape) -> int:
        out, inn = int(shape[0]), int(shape[1])
        r = min(self.rank, out, inn) if self.rank is not None else rank_for(out, inn, self.bpw, self.paths)
        if r < 1:
            raise ValueError(f"lrb: budget {self.bpw} bpw too small for shape {(out, inn)} with {self.paths} path(s)")
        return r

    def bits_for(self, shape) -> int:
        return lrb_bits(int(shape[0]), int(shape[1]), self.rank_of(shape), self.paths)

    # -------------------------------------------------------------------- encode / decode
    def encode(self, w: mx.array, *, seed: int, col_weights: mx.array | None = None,
               seed_in: int | None = None, seed_out: int | None = None, track: bool = False,
               svd_full: tuple | None = None) -> Encoded:
        """seed_out is accepted (rotation groups) and ignored: lrb has no output rotation. track=True records the
        Joint-ITQ objective per path in params["itq_trace"] (tests / diagnostics). svd_full: precomputed full SVD
        (U, sigma, Vt) of the (unrotated, unweighted) float32 weight, used for path 1 instead of a new SVD (surveys
        encoding one tensor at several budgets); the result is the exact-SVD encoding up to SVD sign conventions."""
        if w.ndim != 2:
            raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
        out, inn = int(w.shape[0]), int(w.shape[1])
        r = self.rank_of((out, inn))
        rng = np.random.default_rng(seed)
        params = {"rank": r, "paths": self.paths, "rotation": self.rotation, "itq_iters": self.itq_iters,
                  "svd": self.svd, "refit_l": self.refit_l, "rotate_in": self.rotate_in, "seed": seed,
                  "bit_one": "+1", "layout": "rows_u32le_bitstream"}
        wt = w.astype(mx.float32)
        if self.rotate_in:
            if not supported_size(inn):
                raise ValueError(f"lrb rotate_in: unsupported Hadamard size {inn}")
            seed_in = int(rng.integers(0, 2 ** 31 - 1)) if seed_in is None else int(seed_in)
            params["seed_in"] = seed_in
            wt = rht(wt, seed_in)                              # W' = W V_inᵀ: rows transformed on the input dim
        target = np.array(wt, dtype=np.float32, copy=True)
        d = None
        if col_weights is not None:
            c = np.asarray(col_weights, np.float64).reshape(-1)
            if c.shape[0] != inn:
                raise ValueError(f"col_weights length {c.shape[0]} != in_features {inn}")
            if self.rotate_in:
                raise ValueError("lrb: col_weights with rotate_in is not supported (weights are per original column)")
            d = np.sqrt(np.maximum(c, 1e-12 * max(c.max(), 1e-30))).astype(np.float32)
            target = target * d[None, :]
            params["activation_weighted"] = True
        arrays = {k: [] for k in ("u_sign", "vt_sign", "h", "g", "l")}
        traces = []
        if svd_full is not None and (self.rotate_in or d is not None):
            raise ValueError("lrb: svd_full is only valid without rotate_in / col_weights")
        for i in range(self.paths):
            p = fit_path(target, r, svd=self.svd, rotation=self.rotation, itq_iters=self.itq_iters,
                         refit_l=self.refit_l, rng=rng, oversample=self.oversample, power_iters=self.power_iters,
                         track=track, svd_full=svd_full if i == 0 else None)
            g16 = p["g"]
            if d is not None:      # back to the unweighted space: g / sqrt(c), refit for the fp16 rounding below
                g16 = _f16(g16.astype(np.float32) / d)
            arrays["u_sign"].append(pack_signs(p["su"]))
            arrays["vt_sign"].append(pack_signs(p["svt"]))
            arrays["h"].append(p["h"])
            arrays["g"].append(g16)
            arrays["l"].append(p["l"])
            dec = p["decoded"] if d is None else path_decode_np(p["su"], p["svt"], p["h"], g16, p["l"]) * d[None, :]
            target = target - dec
            traces.append(p["itq_trace"])
        if track:
            params["itq_trace"] = traces
        enc = {k: mx.array(np.stack(v)) for k, v in arrays.items()}
        params["sign_bits"] = int(32 * (enc["u_sign"].size + enc["vt_sign"].size))
        return Encoded(self.name, (out, inn), params, enc)

    def decode(self, e: Encoded) -> mx.array:
        if e.codec != self.name:
            raise ValueError(f"cannot decode {e.codec!r} with codec {self.name!r}")
        return decode_lrb(e)


def decode_lrb(e: Encoded) -> mx.array:
    """Float32 W_hat of an lrb Encoded (sum over paths; inverse input rotation if rotate_in)."""
    out, inn = e.shape
    r = e.params["rank"]
    a = e.arrays
    su = unpack_signs(a["u_sign"], r)                          # (P, out, r)
    svt = unpack_signs(a["vt_sign"], inn)                      # (P, r, in)
    h, g, l = (a[k].astype(mx.float32) for k in ("h", "g", "l"))
    w = mx.zeros((out, inn), mx.float32)
    for p in range(su.shape[0]):
        w = w + (h[p][:, None] * su[p] * l[p][None, :]) @ (svt[p] * g[p][None, :])
    if e.params.get("rotate_in"):
        w = rht_inverse(w, e.params["seed_in"])
    return w


def lrb_from_config(cfg: dict) -> LowRankBinaryCodec:
    try:
        return LowRankBinaryCodec(**cfg)
    except TypeError as ex:
        raise ValueError(f"bad parameters for codec 'lrb': {ex}") from None


def nominal_bpw(shape, r: int, paths: int) -> float:
    """Total bpw of lrb_bits (helper for reports)."""
    return lrb_bits(int(shape[0]), int(shape[1]), r, paths) / (int(shape[0]) * int(shape[1]))


__all__ = ["LowRankBinaryCodec", "lrb_bits", "rank_for", "pack_signs", "unpack_signs", "decode_lrb",
           "truncated_svd", "latent_rotation", "fit_path", "refit_scales_l", "nominal_bpw"]

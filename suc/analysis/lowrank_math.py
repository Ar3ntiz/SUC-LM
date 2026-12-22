"""Pure-numpy math of the LittleBit L0 spectral survey (docs/littlebit_plan.md §1.2, §3 L0; docs/littlebit_L0.md).

Definitions follow LittleBit (arXiv 2506.13771) and LittleBit-2 (arXiv 2603.00042 v2):

- decay exponent gamma: sigma_k ~ C k^-gamma, estimated by least squares on log sigma_k vs log k
  (the paper says only "log linear regression"; the fit range is not given, see `fit_gamma`);
- bits: LittleBit-2 Eq. 25 (two residual paths) M = 2 r (d_in + d_out + 16) + 32 (d_in + d_out); Eq. 26 inverts it;
  Strategy A (tiny-rank FP16) stores U_r Sigma_r and V_r in FP16: 16 r (d_in + d_out) bits;
- Prop. 4.1: Strategy B (binary, rank r_B) beats A (FP16, rank r_A) iff
  sum_{r_A < k <= r_B} sigma_k^2 > Lambda sum_{k <= r_B} sigma_k^2 (discrete form of Eq. 3);
- lambda(u) = 1 - (1/r) (||u||_1 / ||u||_2)^2 (Lemma 4.2), Lambda = 1 - (1 - mean lambda_U)(1 - mean lambda_V) (§4.2);
- Dual-SVID: U_hat = U_r Sigma_r^1/2, V_hat = V_r Sigma_r^1/2; |U_hat| ~ h l_u^T and |V_hat^T| ~ l_v g^T by rank-1 SVD;
  W_pri = diag(h) sign(U) diag(l_u * l_v) sign(V)^T diag(g) (LittleBit Eq. 4, LittleBit-2 App. J);
- Joint-ITQ: Z = [U_hat; V_hat], alternate B = sign(Z R) and R = Psi Phi^T from SVD(B^T Z) = Phi Omega Psi^T
  (LittleBit-2 Alg. 1).
"""
from __future__ import annotations

import numpy as np

FP16_BITS = 16


# ------------------------------------------------------------------------------------------------ bits / ranks

def littlebit_bits(d_out: int, d_in: int, r: int, paths: int = 2) -> int:
    """LittleBit storage in bits (LittleBit-2 Eq. 25 for paths=2): per path r(d_in+d_out) sign bits, FP16 h, g
    and a merged FP16 l of length r."""
    return paths * (r * (d_in + d_out) + FP16_BITS * (d_in + d_out) + FP16_BITS * r)


def littlebit_rank(d_out: int, d_in: int, bpw: float, paths: int = 2) -> int:
    """Largest per-path rank within `bpw` (LittleBit-2 Eq. 26 for paths=2); 0 if the scales alone exceed it."""
    n, d = d_out * d_in, d_in + d_out
    r = (bpw * n - paths * FP16_BITS * d) // (paths * (d + FP16_BITS))
    return max(int(r), 0)


def fp16_rank(d_out: int, d_in: int, bpw: float) -> int:
    """Tiny-rank FP16 baseline (Strategy A): rank r_A with 16 r (d_in + d_out) <= bpw * d_out * d_in."""
    return max(int((bpw * d_out * d_in) // (FP16_BITS * (d_in + d_out))), 0)


def budget_ranks(d_out: int, d_in: int, bpw: float) -> dict:
    """Ranks at one budget, capped at min(d_out, d_in). r_binary = effective binary rank charged with the published
    two-path formula (2 x per-path rank); r_binary_single = one path with its own FP16 h, g, l."""
    s = min(d_out, d_in)
    r_path = littlebit_rank(d_out, d_in, bpw, paths=2)
    return {"r_fp16": min(fp16_rank(d_out, d_in, bpw), s),
            "r_path": r_path,
            "r_binary": min(2 * r_path, s),
            "r_binary_single": min(littlebit_rank(d_out, d_in, bpw, paths=1), s)}


# ------------------------------------------------------------------------------------------------ spectra

def fit_gamma(sigma: np.ndarray, mode: str = "full", rel_floor: float = 1e-6) -> float:
    """Decay exponent gamma of sigma_k ~ C k^-gamma by OLS of log sigma on log k (k = 1..s, sigma descending).

    mode "full": every rank; "half": k <= s/2 (drops the Marchenko-Pastur edge); "logbins": 64 log-spaced ranks
    (equal weight per decade). Values below rel_floor * sigma_1 (numerically unresolved) are excluded."""
    sig = np.asarray(sigma, np.float64)
    sig = sig[sig > rel_floor * sig[0]]
    s = sig.size
    if s < 3:
        return float("nan")
    k = np.arange(1, s + 1, dtype=np.float64)
    if mode == "half":
        sel = k <= max(3, s // 2)
        k, sig = k[sel], sig[sel]
    elif mode == "logbins":
        idx = np.unique(np.round(np.logspace(0, np.log10(s), 64)).astype(int)) - 1
        k, sig = k[idx], sig[idx]
    elif mode != "full":
        raise ValueError(f"unknown gamma fit mode {mode!r}")
    slope = np.polyfit(np.log(k), np.log(sig), 1)[0]
    return float(-slope)


def energy_cumsum(sigma: np.ndarray) -> np.ndarray:
    """c[r] = sum_{k <= r} sigma_k^2 for r = 0..s (c[0] = 0)."""
    e = np.asarray(sigma, np.float64) ** 2
    return np.concatenate([[0.0], np.cumsum(e)])


def tail_fraction(sigma: np.ndarray, ranks) -> list[float]:
    """Relative truncation error sum_{k > r} sigma_k^2 / sum sigma_k^2 at each rank."""
    c = energy_cumsum(sigma)
    s = c.size - 1
    return [float((c[-1] - c[min(int(r), s)]) / c[-1]) for r in ranks]


def break_even(sigma: np.ndarray, r_fp16: int, r_binary: int, big_lambda: float) -> dict:
    """Prop. 4.1, discrete: relative errors of A (FP16 rank r_fp16) and B (binary rank r_binary, distortion Lambda)."""
    c = energy_cumsum(sigma)
    s, tot = c.size - 1, c[-1]
    ra, rb = min(r_fp16, s), min(r_binary, s)
    err_a = (tot - c[ra]) / tot
    err_b = (tot - c[rb] + big_lambda * c[rb]) / tot
    return {"err_fp16": float(err_a), "err_binary": float(err_b), "binary_wins": bool(err_b < err_a)}


# ------------------------------------------------------------------------------------------------ latent geometry

def lam(u: np.ndarray) -> np.ndarray:
    """Per-row distortion lambda(u) = 1 - (1/r) (||u||_1 / ||u||_2)^2 (Lemma 4.2) of a (rows, r) matrix."""
    u = np.asarray(u, np.float64)
    r = u.shape[-1]
    l1 = np.abs(u).sum(-1)
    l2 = np.sqrt((u * u).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 1.0 - (l1 / l2) ** 2 / r
    return np.where(l2 > 0, out, 1.0)


def big_lambda(lam_u: float, lam_v: float) -> float:
    return float(1.0 - (1.0 - lam_u) * (1.0 - lam_v))


def kurtosis(x: np.ndarray) -> float:
    """Pearson (non-excess) kurtosis E[(x-m)^4] / E[(x-m)^2]^2 of all entries (Gaussian = 3)."""
    x = np.asarray(x, np.float64).ravel()
    x = x - x.mean()
    v = (x * x).mean()
    return float((x ** 4).mean() / (v * v)) if v > 0 else float("nan")


def haar_orthogonal(r: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random r x r orthogonal matrix (QR of a Gaussian with sign correction)."""
    q, rr = np.linalg.qr(rng.standard_normal((r, r)))
    return q * np.sign(np.diag(rr))


def joint_itq(u_hat: np.ndarray, v_hat: np.ndarray, iters: int, rng: np.random.Generator,
              track: bool = False) -> tuple[np.ndarray, list[float]]:
    """Joint-ITQ rotation (LittleBit-2 Alg. 1) of Z = [U_hat; V_hat] from a Haar start; returns (R, objective trace
    ||B - Z R||_F^2 per iteration if track)."""
    z = np.concatenate([u_hat, v_hat], axis=0).astype(np.float32)
    r = z.shape[1]
    rot = haar_orthogonal(r, rng).astype(np.float32)
    trace: list[float] = []
    for _ in range(iters):
        zr = z @ rot
        b = np.where(zr >= 0, 1.0, -1.0).astype(np.float32)
        if track:
            trace.append(float(((b - zr) ** 2).sum()))
        phi, _, psi_t = np.linalg.svd(b.T @ z, full_matrices=False)
        rot = (psi_t.T @ phi.T).astype(np.float32)
    return rot, trace


def rank_one_abs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank-1 SVD of |x| split with sqrt(s0) on both sides (LittleBit-2 App. J.1): |x| ~ a b^T."""
    m = np.abs(np.asarray(x, np.float32))
    # leading singular pair by a few power iterations (|x| is non-negative: Perron vector, fast convergence)
    b = m.mean(axis=0) + 1e-12
    for _ in range(30):
        a = m @ b
        a /= np.linalg.norm(a) + 1e-30
        b = m.T @ a
    s0 = np.linalg.norm(b)
    b = b / (s0 + 1e-30)
    return a * np.sqrt(s0), b * np.sqrt(s0)


def dual_svid_error(w: np.ndarray, u_hat: np.ndarray, v_hat: np.ndarray, w_norm2: float | None = None) -> float:
    """Relative squared Frobenius error of the Dual-SVID binary approximation built from latent factors
    U_hat (d_out x r), V_hat (d_in x r): diag(h) sign(U) diag(l_u l_v) sign(V)^T diag(g)."""
    h, l_u = rank_one_abs(u_hat)
    g, l_v = rank_one_abs(v_hat)
    su = np.where(u_hat >= 0, 1.0, -1.0).astype(np.float32)
    sv = np.where(v_hat >= 0, 1.0, -1.0).astype(np.float32)
    w_hat = (h[:, None] * su * (l_u * l_v)[None, :]) @ (sv * g[:, None]).T
    err = w.astype(np.float32) - w_hat
    n2 = float((w.astype(np.float64) ** 2).sum()) if w_norm2 is None else w_norm2
    return float((err.astype(np.float64) ** 2).sum() / n2)


def spearman(x, y) -> float:
    """Spearman rank correlation (average ranks for ties); nan with < 3 finite pairs."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return float("nan")

    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        r = np.empty(a.size)
        r[order] = np.arange(a.size)
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=r)
        return (sums / cnt)[inv]

    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")

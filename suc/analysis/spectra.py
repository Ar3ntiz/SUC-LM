"""LittleBit L0 spectral survey runner (`suc analyze-spectra`, docs/littlebit_plan.md §3 L0, docs/littlebit_L0.md).

Layer-streamed (D8): one tensor (or one batch of experts of a (layer, role) stack) at a time from SafetensorsStore.
Fast path: Gram of the smaller side in fp32 on the GPU (MLX), eigenvalues in fp64 on CPU threads (numpy/Accelerate).
The math lives in suc.analysis.lowrank_math.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from suc.analysis import lowrank_math as lm

METHODS = ("raw", "rot", "itq")
_FRACTIONS = (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)


def _seed_of(seed: int, name: str) -> int:
    return (seed * 1_000_003 + zlib.crc32(name.encode())) % (2**31)


# ------------------------------------------------------------------------------------------------ per-tensor stats

def spectrum_record(sigma: np.ndarray, shape: tuple[int, int], budgets, gamma_star) -> dict:
    """Survey statistics of one spectrum (descending sigma) of a d_out x d_in weight."""
    d_out, d_in = shape
    s = sigma.size
    rec = {"shape": [d_out, d_in],
           "gamma": {m: lm.fit_gamma(sigma, m) for m in ("full", "half", "logbins")},
           "sigma_max": float(sigma[0]), "sigma_min": float(sigma[-1]),
           "stable_rank": float((sigma.astype(np.float64) ** 2).sum() / float(sigma[0]) ** 2),
           "tail_at_fraction": {f"{f:g}": lm.tail_fraction(sigma, [max(1, int(f * s))])[0] for f in _FRACTIONS},
           "budgets": {}}
    for b in budgets:
        rk = lm.budget_ranks(d_out, d_in, b)
        rk["tail_fp16"], rk["tail_binary"] = lm.tail_fraction(sigma, [rk["r_fp16"], rk["r_binary"]])
        # break-even Lambda: B wins iff Lambda < (tail_fp16 - tail_binary) / head_binary
        head_b = 1.0 - rk["tail_binary"]
        rk["lambda_break_even"] = float((rk["tail_fp16"] - rk["tail_binary"]) / head_b) if head_b > 0 else 0.0
        rec["budgets"][f"{b:g}"] = rk
    return rec


def gram_eigs_batch(ws, eig_pool: ThreadPoolExecutor):
    """Singular values of a list of 2-D mx arrays of the same shape: batched fp32 Gram on GPU, fp64 eigvalsh on the
    CPU pool. Returns a future of an (E, s) descending array."""
    import mlx.core as mx
    w = mx.stack([x.astype(mx.float32) for x in ws]) if len(ws) > 1 else ws[0].astype(mx.float32)[None]
    m, n = w.shape[1:]
    g = w @ w.transpose(0, 2, 1) if m <= n else w.transpose(0, 2, 1) @ w
    g_np = np.array(g, copy=True)
    del w, g

    def work():
        ev = np.linalg.eigvalsh(g_np.astype(np.float64))
        return np.sqrt(np.clip(ev[:, ::-1], 0.0, None))

    return eig_pool.submit(work)


def joint_itq_fast(u_hat: np.ndarray, v_hat: np.ndarray, iters: int, rng: np.random.Generator,
                   track: bool = False) -> tuple[np.ndarray, list[float]]:
    """Joint-ITQ as lm.joint_itq, with the matmuls on the GPU and the Procrustes step as the polar factor
    R = (M^T M)^-1/2 M^T of M = B^T Z (= Psi Phi^T for M = Phi Omega Psi^T) from an fp32 eigh on the MLX CPU stream
    (~5x faster than a numpy SVD at r ~ 3000)."""
    import mlx.core as mx
    z = mx.array(np.concatenate([u_hat, v_hat], axis=0).astype(np.float32))
    rot = mx.array(lm.haar_orthogonal(u_hat.shape[1], rng).astype(np.float32))
    trace: list[float] = []
    for _ in range(iters):      # one small command buffer per step: long fused graphs hit the Metal GPU timeout
        zr = z @ rot
        mx.eval(zr)
        b = mx.where(zr >= 0, 1.0, -1.0)
        if track:
            trace.append(float(((b - zr) ** 2).sum()))
        m = b.T @ z
        mx.eval(m)
        mtm = m.T @ m
        mx.eval(mtm)
        w, psi = mx.linalg.eigh(mtm, stream=mx.cpu)
        w = mx.maximum(w, w.max() * 1e-12)
        rot = (psi * mx.rsqrt(w)[None, :]) @ (psi.T @ m.T)
        mx.eval(rot)
    return np.array(rot), trace


def _geometry_worker(args):
    # The sampled measurements run on the MLX CPU device (Accelerate): GPU command buffers of these workers hit the
    # Metal GPU timeout when other survey processes share the GPU (seen twice on Qwen3-8B, docs/littlebit_L0.md §5).
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    return geometry_record(*args)


def geometry_record(w: np.ndarray, budgets, itq_iters: int, seed: int) -> dict:
    """Full SVD of one sampled tensor: latent geometry (lambda / kurtosis) and the actual Dual-SVID initialization
    error, raw vs random rotation vs Joint-ITQ, at each budget's single-path binary rank; plus the FP16 tiny-rank
    error at the same bits."""
    t0 = time.time()
    w = np.asarray(w, np.float32)
    d_out, d_in = w.shape
    u, sig, vt = np.linalg.svd(w, full_matrices=False)
    w2 = float((sig.astype(np.float64) ** 2).sum())
    out = {"svd_seconds": time.time() - t0, "budgets": {}}
    out["sigma_svd"] = sig
    for b in budgets:
        rk = lm.budget_ranks(d_out, d_in, b)
        r = rk["r_binary_single"]
        if r < 1:
            continue
        sq = np.sqrt(sig[:r])
        u_hat, v_hat = u[:, :r] * sq, vt[:r].T * sq
        rng = np.random.default_rng(seed + int(b * 1000))
        rots = {"raw": None, "rot": lm.haar_orthogonal(r, rng).astype(np.float32),
                "itq": joint_itq_fast(u_hat, v_hat, itq_iters, rng)[0]}
        rec = {"r_binary_single": r, "r_fp16": rk["r_fp16"],
               "err_fp16": lm.tail_fraction(sig, [rk["r_fp16"]])[0],
               "tail_binary": lm.tail_fraction(sig, [r])[0]}
        for meth, rot in rots.items():
            uu, vv = (u_hat, v_hat) if rot is None else (u_hat @ rot, v_hat @ rot)
            lu, lv = lm.lam(uu), lm.lam(vv)
            rec[meth] = {"lambda_u_mean": float(lu.mean()), "lambda_v_mean": float(lv.mean()),
                         "lambda_u_max": float(lu.max()), "lambda_v_max": float(lv.max()),
                         "Lambda": lm.big_lambda(float(lu.mean()), float(lv.mean())),
                         "kurtosis_u": lm.kurtosis(uu), "kurtosis_v": lm.kurtosis(vv),
                         "err_dual_svid": lm.dual_svid_error(w, uu, vv, w2)}
            rec[meth]["binary_wins"] = rec[meth]["err_dual_svid"] < rec["err_fp16"]
        out["budgets"][f"{b:g}"] = rec
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ selection

def select_specs(adapter, names, cfg, seed: int):
    layers = set(cfg.layers) if cfg.layers is not None else None
    specs = [s for s in adapter.linears(names) if s.eligible and s.layer is not None
             and (layers is None or s.layer in layers) and (cfg.roles is None or s.role in cfg.roles)]
    if cfg.experts_per_layer is None:
        return specs
    chosen: dict[int, set[int]] = {}
    for layer in sorted({s.layer for s in specs}):
        experts = sorted({s.expert for s in specs if s.layer == layer and s.expert is not None})
        k = min(cfg.experts_per_layer, len(experts))
        chosen[layer] = set(random.Random(seed * 100_003 + layer).sample(experts, k))
    return [s for s in specs if s.expert is None or s.expert in chosen[s.layer]]


def sample_names(specs, per_role: int, seed: int) -> list[str]:
    """Stratified sample: per role, `per_role` tensors spread evenly over the layer range (seeded expert choice)."""
    by_role: dict[str, list] = defaultdict(list)
    for s in specs:
        by_role[s.role].append(s)
    out = []
    for role, ss in sorted(by_role.items()):
        layers = sorted({s.layer for s in ss})
        if per_role <= 0 or not layers:
            continue
        picks = [layers[round(i * (len(layers) - 1) / max(per_role - 1, 1))] for i in range(per_role)]
        rng = random.Random(seed * 7 + zlib.crc32(role.encode()))
        for layer in dict.fromkeys(picks):
            cand = [s for s in ss if s.layer == layer]
            out.append(rng.choice(cand).name)
    return out


# ------------------------------------------------------------------------------------------------ verdicts / summary

def _q(a, q):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], np.float64)
    return float(np.quantile(a, q)) if a.size else float("nan")


def reference_lambdas(geometry: dict, role_of: dict, budgets) -> dict:
    """Median measured Lambda per (method, budget, role) over the sampled tensors, plus "*" = all roles."""
    ref: dict = {}
    for meth in METHODS:
        for b in budgets:
            key = f"{b:g}"
            vals = defaultdict(list)
            for name, g in geometry.items():
                rec = g["budgets"].get(key)
                if rec:
                    vals[role_of[name]].append(rec[meth]["Lambda"])
                    vals["*"].append(rec[meth]["Lambda"])
            ref.setdefault(meth, {})[key] = {r: float(np.median(v)) for r, v in vals.items()}
    return ref


def add_verdicts(tensors: list[dict], ref: dict, gamma_star, gamma_fit: str) -> None:
    """Per tensor and budget: Prop. 4.1 verdict with the role's median measured Lambda (raw / rot / itq), and the
    published gamma < gamma* verdict (budget independent)."""
    for t in tensors:
        g = t["gamma"][gamma_fit]
        t["gamma_below_star"] = {m: bool(g < gs) for m, gs in zip(METHODS, gamma_star)}
        for key, rk in t["budgets"].items():
            rk["binary_wins_pred"] = {}
            for meth in METHODS:
                table = ref.get(meth, {}).get(key, {})
                lam_ref = table.get(t["role"], table.get("*"))
                rk["binary_wins_pred"][meth] = None if lam_ref is None else bool(lam_ref < rk["lambda_break_even"])


def summarize(tensors: list[dict], geometry: dict, budgets, gamma_fit: str) -> dict:
    def block(ts):
        n_w = np.array([t["shape"][0] * t["shape"][1] for t in ts], np.float64)
        gam = [t["gamma"][gamma_fit] for t in ts]
        out = {"tensors": len(ts), "weights": int(n_w.sum()),
               "gamma": {"median": _q(gam, 0.5), "p5": _q(gam, 0.05), "p95": _q(gam, 0.95),
                         "mean": float(np.nanmean(gam)) if gam else float("nan")},
               "gamma_variants_median": {m: _q([t["gamma"][m] for t in ts], 0.5) for m in ("full", "half", "logbins")},
               "frac_gamma_below_star": {m: float(np.mean([t["gamma_below_star"][m] for t in ts])) for m in METHODS},
               "budgets": {}}
        for b in budgets:
            key = f"{b:g}"
            d = {"lambda_break_even_median": _q([t["budgets"][key]["lambda_break_even"] for t in ts], 0.5)}
            for meth in METHODS:
                wins = [t["budgets"][key]["binary_wins_pred"][meth] for t in ts]
                if any(w is None for w in wins):
                    continue
                w = np.array(wins, bool)
                d[f"frac_wins_{meth}"] = float(w.mean())
                d[f"weight_frac_wins_{meth}"] = float(n_w[w].sum() / n_w.sum())
            out["budgets"][key] = d
        names = {t["name"] for t in ts}
        gs = [g for n, g in geometry.items() if n in names]
        if gs:
            geo = {}
            for b in budgets:
                key = f"{b:g}"
                recs = [g["budgets"][key] for g in gs if key in g["budgets"]]
                if not recs:
                    continue
                e = {"n": len(recs), "err_fp16_median": _q([r["err_fp16"] for r in recs], 0.5)}
                for meth in METHODS:
                    e[meth] = {k: _q([r[meth][k] for r in recs], 0.5) for k in
                               ("lambda_u_mean", "lambda_v_mean", "Lambda", "kurtosis_u", "kurtosis_v",
                                "err_dual_svid")}
                    e[meth]["frac_wins_actual"] = float(np.mean([r[meth]["binary_wins"] for r in recs]))
                geo[key] = e
            out["sample_geometry"] = geo
        return out

    by_role = defaultdict(list)
    for t in tensors:
        by_role[t["role"]].append(t)
    return {"all": block(tensors), "by_role": {r: block(ts) for r, ts in sorted(by_role.items())}}


def prediction_agreement(tensors: list[dict], geometry: dict) -> dict:
    """On the sampled tensors: does the Lambda-based Prop. 4.1 verdict match the actual Dual-SVID-vs-FP16 one?"""
    by_name = {t["name"]: t for t in tensors}
    agree, total, err_ratio = defaultdict(int), defaultdict(int), defaultdict(list)
    for name, g in geometry.items():
        for key, rec in g["budgets"].items():
            for meth in METHODS:
                pred = by_name[name]["budgets"][key]["binary_wins_pred"][meth]
                total[meth] += 1
                agree[meth] += int(pred == rec[meth]["binary_wins"])
                # Prop. 4.1 error with the tensor's own Lambda vs the actual Dual-SVID error
                pe = rec["tail_binary"] + rec[meth]["Lambda"] * (1 - rec["tail_binary"])
                err_ratio[meth].append(rec[meth]["err_dual_svid"] / pe if pe > 0 else float("nan"))
    return {m: {"agreement": agree[m] / total[m] if total[m] else None,
                "actual_over_prop41_err_median": _q(err_ratio[m], 0.5)} for m in METHODS}


def fisher_correlation(tensors: list[dict], paths, gamma_fit: str, budgets) -> dict:
    """Spearman correlation of gamma and of the Prop. 4.1 margin with the Phase 2 Fisher sensitivities."""
    out = {}
    by_name = {t["name"]: t for t in tensors}
    for p in paths:
        p = Path(p)
        if not p.exists():
            out[str(p)] = {"error": "missing"}
            continue
        calib = json.loads(p.read_text()).get("tensors", {})
        common = [n for n in calib if n in by_name and calib[n].get("fisher")]
        if not common:
            out[str(p)] = {"error": "no common tensors with Fisher data"}
            continue
        fmean = [calib[n]["fisher"]["mean"] for n in common]
        fproxy = [calib[n].get("fisher_proxy") for n in common]
        gam = [by_name[n]["gamma"][gamma_fit] for n in common]
        rec = {"n": len(common), "spearman_gamma_vs_fisher_mean": lm.spearman(gam, fmean),
               "spearman_gamma_vs_fisher_proxy": lm.spearman(gam, [np.nan if x is None else x for x in fproxy])}
        for b in budgets:
            key = f"{b:g}"
            marg = [by_name[n]["budgets"][key]["lambda_break_even"] for n in common]
            rec[f"spearman_lambda_break_even_{key}_vs_fisher_mean"] = lm.spearman(marg, fmean)
        roles = sorted({by_name[n]["role"] for n in common})
        rec["by_role_gamma_vs_fisher_mean"] = {
            r: lm.spearman([by_name[n]["gamma"][gamma_fit] for n in common if by_name[n]["role"] == r],
                           [calib[n]["fisher"]["mean"] for n in common if by_name[n]["role"] == r]) for r in roles}
        out[str(p)] = rec
    return out


# ------------------------------------------------------------------------------------------------ runners

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_artifact(cfg, name: str, arrays: dict[str, np.ndarray]) -> dict:
    from suc.provenance import utc_timestamp
    d = Path(cfg.spectra.artifact_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{utc_timestamp().replace(':', '').replace('-', '')}_{name}.npz"
    np.savez_compressed(path, **{k.replace("/", "|"): v.astype(np.float32) for k, v in arrays.items()})
    return {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size, "dtype": "float32",
            "keys": "tensor name -> descending singular values (Gram path)"}


_L0_HASH_CACHE = Path("~/.cache/suc/l0_file_sha256.json").expanduser()


def cached_model_hash(model_dir: Path) -> tuple[str, str]:
    """suc.io.hashing.model_hash, with the per-file sha256 of non-symlinked files (e.g. a NAS copy of the HF cache,
    where every byte would be re-read over SMB on each run) cached by (path, size, mtime_ns) after a full hash.
    Returns (hash, source): "full_hash" if every file was hashed now / taken from HF blob names, else "stat_cache"."""
    from suc.io import hashing
    cache = json.loads(_L0_HASH_CACHE.read_text()) if _L0_HASH_CACHE.exists() else {}
    d = Path(model_dir)
    files = sorted(d.glob("*.safetensors")) + ([d / "config.json"] if (d / "config.json").exists() else [])
    lines, source = [], "full_hash"
    for f in files:
        if f.is_symlink():
            sha = hashing._file_sha256(f, False)
        else:
            st = f.stat()
            key, stat = str(f.resolve()), [st.st_size, st.st_mtime_ns]
            hit = cache.get(key)
            if hit and hit["stat"] == stat:
                sha, source = hit["sha256"], "stat_cache"
            else:
                sha = hashing.sha256_file(f)
                cache[key] = {"stat": stat, "sha256": sha}
                _L0_HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
                _L0_HASH_CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))
        lines.append(f"{f.relative_to(d).as_posix()}\t{sha}\n")
        _FILE_SHAS[f.name] = sha
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest(), source


_FILE_SHAS: dict[str, str] = {}


def lfs_reference_check(reference: str) -> dict:
    """Compare the local shard sha256 (computed by cached_model_hash) with the LFS sha256 the Hub exposes for
    `reference` = "org/name@revision" (works for gated repos without access). Never raises."""
    repo, _, rev = reference.partition("@")
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=rev or None, files_metadata=True)
        ref = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs and s.rfilename.endswith(".safetensors")}
    except Exception as ex:   # offline, network, API change
        return {"reference": reference, "error": f"{type(ex).__name__}: {ex}"}
    files = {n: {"local": _FILE_SHAS.get(n), "reference": h, "match": _FILE_SHAS.get(n) == h}
             for n, h in sorted(ref.items())}
    return {"reference": reference, "files": files, "all_match": bool(files) and all(v["match"] for v in files.values())}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_spectra(config_path: str | Path) -> Path:
    from suc.config import config_hash, config_to_dict, load_spectra_config
    from suc.provenance import run_metadata, seed_everything, write_result
    cfg = load_spectra_config(config_path)
    seed_everything(cfg.seed)
    if cfg.synthetic is not None:
        return run_synthetic(cfg)
    import mlx.core as mx

    from suc.cli.bench import resolve_model_dir, resolved_revision
    from suc.io.safetensors_store import SafetensorsStore
    from suc.models.adapters import get_adapter

    sc = cfg.spectra
    t_start = time.time()
    model_dir = resolve_model_dir(cfg)
    adapter = get_adapter(json.loads((model_dir / "config.json").read_text()))
    hf_store = SafetensorsStore.from_dir(model_dir)
    adapter.validate(hf_store.names())
    store = adapter.source_store(hf_store)
    specs = select_specs(adapter, store.names(), sc, cfg.seed)
    m_hash, m_hash_source = cached_model_hash(model_dir)
    metadata = run_metadata(model=cfg.model.id, model_revision=resolved_revision(model_dir, cfg.model.revision),
                            model_hash=m_hash, dataset_hash="none", seed=cfg.seed, config_hash=config_hash(cfg))
    metadata["model_hash_source"] = m_hash_source
    lfs_check = lfs_reference_check(sc.lfs_reference) if sc.lfs_reference else None
    if lfs_check is not None:
        _log(f"LFS reference check: {json.dumps(lfs_check)[:300]}")
    _log(f"{cfg.name}: {len(specs)} tensors ({adapter.family}, {adapter.num_layers} layers)")

    # groups of same-shape tensors run as one batched Gram: an expert stack chunk, or a single dense tensor
    groups: list[list] = []
    stacks: dict[tuple, list] = defaultdict(list)
    for s in specs:
        if s.expert is None:
            groups.append([s])
        else:
            stacks[(s.layer, s.role)].append(s)
    for key in sorted(stacks):
        ss = stacks[key]
        groups.extend(ss[i:i + sc.expert_batch] for i in range(0, len(ss), sc.expert_batch))
    groups.sort(key=lambda g: (g[0].layer, g[0].expert is not None, g[0].role))

    sigmas: dict[str, np.ndarray] = {}
    tensors: list[dict] = []
    pending: list = []
    eig_seconds = 0.0

    def collect(item) -> None:
        nonlocal eig_seconds
        grp, shape, fut = item
        t0 = time.time()
        sig = fut.result()
        eig_seconds += time.time() - t0
        for s, sv in zip(grp, sig):
            sigmas[s.name] = sv.astype(np.float32)
            rec = {"name": s.name, "role": s.role, "layer": s.layer, "expert": s.expert}
            rec.update(spectrum_record(sv, shape, sc.budgets_bpw, sc.gamma_star))
            tensors.append(rec)

    with ThreadPoolExecutor(sc.eig_workers) as pool:
        for gi, grp in enumerate(groups):
            ws = [store.load(s.name) for s in grp]
            shapes = {tuple(w.shape) for w in ws}
            if len(shapes) != 1 or len(next(iter(shapes))) != 2:
                raise ValueError(f"group {[s.name for s in grp][:3]}: non-2-D or mixed shapes {shapes}")
            pending.append((grp, next(iter(shapes)), gram_eigs_batch(ws, pool)))
            del ws
            while len(pending) > 2 * sc.eig_workers:
                collect(pending.pop(0))
            if gi % 50 == 0:
                _log(f"group {gi}/{len(groups)} (layer {grp[0].layer} {grp[0].role}), {len(tensors)} tensors done")
                gc.collect()
                mx.clear_cache()
        for item in pending:
            collect(item)
    t_survey = time.time() - t_start
    _log(f"survey done: {len(tensors)} tensors in {t_survey:.0f} s")

    # sampled tensors: full SVD, latent geometry, actual Dual-SVID error
    role_of = {t["name"]: t["role"] for t in tensors}
    geometry: dict[str, dict] = {}
    sample_b = sc.sample_budgets_bpw or sc.budgets_bpw
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    names = sample_names(specs, sc.sample_per_role, cfg.seed)
    with ProcessPoolExecutor(sc.geometry_workers, mp_context=mp.get_context("spawn")) as ex:
        futs = []
        for name in names:      # loads stay in this process (one tensor at a time); workers get the fp32 copy
            w = np.array(store.load(name).astype(mx.float32))
            futs.append(ex.submit(_geometry_worker, (w, sample_b, sc.itq_iters, _seed_of(cfg.seed, name))))
            del w
            while sum(not f.done() for f in futs) > 2 * sc.geometry_workers:
                time.sleep(1)
        results = [f.result() for f in futs]
    for i, (name, g) in enumerate(zip(names, results)):
        sv = g.pop("sigma_svd")
        gp = sigmas[name]
        ok = sv > 1e-3 * sv[0]
        g["gram_vs_svd_max_rel_dev"] = float(np.max(np.abs(gp[ok] - sv[ok]) / sv[ok]))
        g["gram_vs_svd_gamma_full"] = [lm.fit_gamma(gp, "full"), lm.fit_gamma(sv, "full")]
        geometry[name] = g
        _log(f"sample {i}: {name} ({role_of[name]}) {g['seconds']:.0f} s, gram dev {g['gram_vs_svd_max_rel_dev']:.2e}")

    ref = reference_lambdas(geometry, role_of, sc.budgets_bpw)
    add_verdicts(tensors, ref, sc.gamma_star, sc.gamma_fit)
    artifact = _save_artifact(cfg, cfg.name, sigmas)
    result = {
        "metadata": metadata, "name": cfg.name, "config": config_to_dict(cfg),
        "architecture": {"family": adapter.family, "num_layers": adapter.num_layers, "is_moe": adapter.is_moe,
                         "num_experts": adapter.num_experts},
        "definitions": {"gamma_fit": sc.gamma_fit, "gamma_star_published": dict(zip(METHODS, sc.gamma_star)),
                        "bits": "LittleBit-2 Eq. 25 (two paths), r_binary = 2 x per-path rank; FP16 rank r_A = "
                                "floor(bpw N / (16 (d_in + d_out)))",
                        "verdict_pred": "Prop. 4.1 discrete with the role's median measured Lambda at the budget",
                        "kurtosis": "Pearson (non-excess, Gaussian = 3) of all entries of the latent factor"},
        "reference_Lambda": ref,
        "summary": summarize(tensors, geometry, sc.budgets_bpw, sc.gamma_fit),
        "prediction_agreement": prediction_agreement(tensors, geometry) if geometry else None,
        "fisher_correlation": fisher_correlation(tensors, sc.fisher_results, sc.gamma_fit, sc.budgets_bpw),
        "artifact": artifact,
        "lfs_reference_check": lfs_check,
        "timing_s": {"total": time.time() - t_start, "survey": t_survey, "eig_wait": eig_seconds},
        "geometry": geometry,
        "tensors": tensors,
    }
    return write_result(result, cfg.output_dir, cfg.name)


def synthetic_point(dim: int, gamma: float, budgets, itq_iters: int, seed: int) -> dict:
    """One synthetic matrix: sigma_k = k^-gamma, Haar U, V; relative errors of FP16 tiny rank and of Dual-SVID raw /
    rotation / Joint-ITQ at each budget (single-path binary rank, as in Prop. 4.1)."""
    rng = np.random.default_rng(seed)
    u = lm.haar_orthogonal(dim, rng).astype(np.float32)
    v = lm.haar_orthogonal(dim, rng).astype(np.float32)
    sig = np.arange(1, dim + 1, dtype=np.float64) ** (-gamma)
    w = (u * sig.astype(np.float32)) @ v.T
    w2 = float((sig ** 2).sum())
    out = {"gamma": gamma, "gamma_fit_full": lm.fit_gamma(sig, "full"), "budgets": {}}
    for b in budgets:
        rk = lm.budget_ranks(dim, dim, b)
        r = rk["r_binary_single"]
        sq = np.sqrt(sig[:r]).astype(np.float32)
        u_hat, v_hat = u[:, :r] * sq, v[:, :r] * sq
        rec = {"r_fp16": rk["r_fp16"], "r_binary_single": r, "err_fp16": lm.tail_fraction(sig, [rk["r_fp16"]])[0]}
        rot = lm.haar_orthogonal(r, rng).astype(np.float32)
        itq = joint_itq_fast(u_hat, v_hat, itq_iters, rng)[0]
        for meth, rr in (("raw", None), ("rot", rot), ("itq", itq)):
            uu, vv = (u_hat, v_hat) if rr is None else (u_hat @ rr, v_hat @ rr)
            rec[meth] = {"err": lm.dual_svid_error(w, uu, vv, w2),
                         "Lambda": lm.big_lambda(float(lm.lam(uu).mean()), float(lm.lam(vv).mean()))}
        out["budgets"][f"{b:g}"] = rec
    return out


def crossing(gammas, err_bin, err_fp) -> float | None:
    """Smallest gamma where binary stops beating FP16 (linear interpolation of the error difference)."""
    d = np.asarray(err_bin) - np.asarray(err_fp)
    for i in range(1, d.size):
        if d[i - 1] < 0 <= d[i]:
            g0, g1 = gammas[i - 1], gammas[i]
            return float(g0 + (g1 - g0) * (-d[i - 1]) / (d[i] - d[i - 1]))
    return None if d[0] >= 0 else float("inf")


def run_synthetic(cfg) -> Path:
    from suc.config import config_hash, config_to_dict
    from suc.provenance import run_metadata, write_result
    sy = cfg.synthetic
    t0 = time.time()
    metadata = run_metadata(model="synthetic", model_revision="none", model_hash="none", dataset_hash="none",
                            seed=cfg.seed, config_hash=config_hash(cfg))
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(sy.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(synthetic_point, sy.dim, g, sy.budgets_bpw, sy.itq_iters, cfg.seed + i)
                for i, g in enumerate(sy.gammas)]
        points = []
        for g, f in zip(sy.gammas, futs):
            points.append(f.result())
            _log(f"synthetic gamma {g}: {time.time() - t0:.0f} s")
    gamma_star = {}
    for b in sy.budgets_bpw:
        key = f"{b:g}"
        fp = [p["budgets"][key]["err_fp16"] for p in points]
        gamma_star[key] = {m: crossing(list(sy.gammas), [p["budgets"][key][m]["err"] for p in points], fp)
                           for m in METHODS}
    result = {"metadata": metadata, "name": cfg.name, "config": config_to_dict(cfg), "gamma_star": gamma_star,
              "points": points, "timing_s": {"total": time.time() - t0}}
    return write_result(result, cfg.output_dir, cfg.name)

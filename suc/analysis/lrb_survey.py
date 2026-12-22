"""LittleBit L1 survey of the lrb codec (`suc analyze-lrb`, docs/littlebit_plan.md §3 L1, docs/littlebit_L1.md).

Survey run (config `lrb_survey`): per selected tensor, CPU worker processes (MLX CPU device: one GPU process only,
docs/littlebit_L0.md §5) load the tensor (D8), compute one full SVD and every lrb variant x budget, and write the
decoded weights as fp16 .npy files; the main process (GPU) encodes the tcq / vq baselines, substitutes each
reconstruction into the BF16 model, measures the next-token KL vs the BF16 logits on validation tokens of the Phase 2
corpus, restores the tensor and deletes the file. Per tensor it also records L0's weight-only predictors (gamma_half,
Lambda* at pred_budgets_bpw) for the Spearman correlation with the lrb-vs-baseline advantage.

Timing run (config `timing`): sequential encode cost of random matrices of given shapes (stage split), extrapolated
to the shape census of L0 result JSONs.
"""
from __future__ import annotations

import gc
import json
import os
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from suc.analysis import lowrank_math as lm

VARIANTS = {   # name -> codec kwargs
    "raw": dict(rotation="none", paths=1),
    "random": dict(rotation="random", paths=1),
    "itq": dict(rotation="itq", paths=1),
    "itq_p2": dict(rotation="itq", paths=2),
}


def _log(msg: str) -> None:
    print(f"[lrb-survey] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _seed_of(seed: int, name: str) -> int:
    return (seed + zlib.crc32(name.encode())) % (2 ** 31)


# ------------------------------------------------------------------------------------------------ worker side

def _worker_init(threads: int) -> None:
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


def predictors(sigma: np.ndarray, shape, budgets) -> dict:
    out = {"gamma_half": lm.fit_gamma(sigma, "half"), "gamma_full": lm.fit_gamma(sigma, "full")}
    for b in budgets:
        rk = lm.budget_ranks(shape[0], shape[1], b)
        tf, tb = lm.tail_fraction(sigma, [rk["r_fp16"], rk["r_binary"]])
        out[f"lambda_star@{b:g}"] = float((tf - tb) / (1.0 - tb)) if tb < 1 else 0.0
        out[f"tail_single@{b:g}"] = lm.tail_fraction(sigma, [rk["r_binary_single"]])[0]
    return out


def encode_tensor(args) -> dict:
    """All lrb rows of one tensor (worker process). Returns rows with paths of decoded fp16 weights."""
    import mlx.core as mx

    from suc.io.safetensors_store import SafetensorsStore
    from suc.quant.lowrank_binary import LowRankBinaryCodec, path_decode_np, refit_scales_l, unpack_signs

    model_dir, name, sc, seed, tmp = args
    t0 = time.time()
    store = SafetensorsStore.from_dir(Path(model_dir))
    w_mx = store.load(name).astype(mx.float32)
    w = np.array(w_mx, dtype=np.float32, copy=True)
    shape = w.shape
    w2 = float((w.astype(np.float64) ** 2).sum())
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    svd_s = time.time() - t0
    rows, files = [], []
    tseed = _seed_of(seed, name)

    def emit(variant, bpw, bits, rank, w_hat, secs, extra=None):
        err = float(((w.astype(np.float64) - w_hat) ** 2).sum() / w2)
        f = Path(tmp) / f"{zlib.crc32(name.encode()):08x}_{variant}_{bpw:g}.npy"
        np.save(f, w_hat.astype(np.float16))
        rows.append({"variant": variant, "target_bpw": bpw, "bits": int(bits), "bpw": bits / (shape[0] * shape[1]),
                     "rank": int(rank), "rel_mse": err, "seconds": secs, "file": str(f), **(extra or {})})

    want = set(sc["variants"])
    for b in sc["budgets_bpw"]:
        for v, kw in VARIANTS.items():
            if v not in want and not (v == "itq" and "itq_refit" in want):
                continue
            c = LowRankBinaryCodec(bpw=b, itq_iters=sc["itq_iters"], **kw)
            try:
                c.rank_of(shape)
            except ValueError:
                continue
            t1 = time.time()
            e = c.encode(w_mx, seed=tseed, svd_full=(u, s, vt))
            w_hat = np.array(c.decode(e))
            secs = time.time() - t1
            if v in want:
                emit(v, b, e.bits()["total"], e.params["rank"], w_hat, secs)
            if v == "itq" and "itq_refit" in want:      # same signs / h / g, least-squares l (ablation)
                r = e.params["rank"]
                su = np.array(unpack_signs(e.arrays["u_sign"][0], r))
                svt = np.array(unpack_signs(e.arrays["vt_sign"][0], shape[1]))
                h16, g16 = np.array(e.arrays["h"][0]), np.array(e.arrays["g"][0])
                l16 = refit_scales_l(w, su, svt, h16.astype(np.float32), g16.astype(np.float32)).astype(np.float16)
                emit("itq_refit", b, e.bits()["total"], r, path_decode_np(su, svt, h16, g16, l16), secs)
    for b in sc["rht_bpw"]:
        c = LowRankBinaryCodec(bpw=b, itq_iters=sc["itq_iters"], rotate_in=True)
        try:
            t1 = time.time()
            e = c.encode(w_mx, seed=tseed)
            emit("itq_rht", b, e.bits()["total"], e.params["rank"], np.array(c.decode(e)), time.time() - t1)
        except ValueError:
            pass
    pred = predictors(s, shape, sc["pred_budgets_bpw"])
    del u, vt, w, w_mx
    gc.collect()
    return {"name": name, "shape": list(shape), "rows": rows, "predictors": pred, "svd_seconds": svd_s,
            "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ main side

def _kl_of(model, name, w_hat, kl_tokens, ref, chunk, orig):
    import mlx.core as mx

    from suc.analysis.sensitivity import set_weight
    from suc.evaluation.reconstruct import _kl
    set_weight(model, name, mx.array(w_hat).astype(orig.dtype))
    d = _kl(model, kl_tokens, ref, chunk)
    set_weight(model, name, orig)
    return {k: d[k] for k in ("kl_mean", "kl_p95", "top1_agreement", "delta_ce")}


def _expert_view(name):
    """Checkpoint expert names map to a row of mlx-lm's stacked switch_mlp tensor (not substituted: KL skipped)."""
    return ".experts." in name


def run_survey(cfg, config_path) -> Path:
    import multiprocessing as mp

    import mlx.core as mx
    from mlx_lm.utils import load_model

    from suc.analysis.sensitivity import get_weight
    from suc.analysis.spectra import select_specs
    from suc.cli.bench import resolve_model_dir, resolved_revision
    from suc.config import config_hash, config_to_dict
    from suc.evaluation.reconstruct import load_validation_tokens, reference_logits
    from suc.io.hashing import model_hash, sha256_file
    from suc.io.safetensors_store import SafetensorsStore
    from suc.models.adapters import get_adapter
    from suc.provenance import run_metadata, write_result
    from suc.quant.codecs import make_codec

    sc = cfg.lrb_survey
    t_start = time.time()
    model_dir = resolve_model_dir(cfg)
    adapter = get_adapter(json.loads((model_dir / "config.json").read_text()))
    store = SafetensorsStore.from_dir(model_dir)
    adapter.validate(store.names())
    specs = select_specs(adapter, store.names(), sc, cfg.seed)
    names = [s.name for s in specs]
    role_of = {s.name: s.role for s in specs}
    _log(f"{cfg.name}: {len(names)} tensors")

    data_hash, kl_tokens, ref, model = "none", None, None, None
    if sc.kl:
        art = Path(sc.calib_artifact)
        data_hash = sha256_file(art)
        kl_tokens = load_validation_tokens(art, sc.kl_sequences)[:, :sc.kl_tokens]
        model, _ = load_model(model_dir)
        ref = reference_logits(model, kl_tokens, sc.kl_chunk)
    metadata = run_metadata(model=cfg.model.id, model_revision=resolved_revision(model_dir, cfg.model.revision),
                            model_hash=model_hash(model_dir), dataset_hash=data_hash, seed=cfg.seed,
                            config_hash=config_hash(cfg))
    tmp = Path(sc.tmp_dir) / cfg.name
    tmp.mkdir(parents=True, exist_ok=True)
    sc_d = {"variants": list(sc.variants), "budgets_bpw": list(sc.budgets_bpw), "rht_bpw": list(sc.rht_bpw),
            "itq_iters": sc.itq_iters, "pred_budgets_bpw": list(sc.pred_budgets_bpw)}
    baselines = [(c.name, make_codec(c.codec_dict())) for c in sc.baselines]
    tensors = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(sc.workers, initializer=_worker_init, initargs=(sc.worker_threads,), maxtasksperchild=4) as pool:
        jobs = [(str(model_dir), n, sc_d, cfg.seed, str(tmp)) for n in names]
        for i, res in enumerate(pool.imap_unordered(encode_tensor, jobs)):
            name = res["name"]
            do_kl = sc.kl and not _expert_view(name)
            orig = get_weight(model, name) if do_kl else None
            w = store.load(name).astype(mx.float32)
            w2 = mx.sum(w * w).item()
            for bname, codec in baselines:           # GPU, main process
                t1 = time.time()
                e = codec.encode(w, seed=_seed_of(cfg.seed, name))
                w_hat = codec.decode(e)
                mx.eval(w_hat)
                bits = e.bits()["total"]
                row = {"variant": bname, "target_bpw": None, "bits": int(bits), "bpw": bits / w.size,
                       "rel_mse": mx.sum((w - w_hat) ** 2).item() / w2, "seconds": time.time() - t1}
                if do_kl:
                    row.update(_kl_of(model, name, np.array(w_hat), kl_tokens, ref, sc.kl_chunk, orig))
                res["rows"].append(row)
                del e, w_hat
            for row in res["rows"]:
                f = row.pop("file", None)
                if f is None:
                    continue
                if do_kl:
                    row.update(_kl_of(model, name, np.load(f), kl_tokens, ref, sc.kl_chunk, orig))
                os.remove(f)
            res["role"] = role_of[name]
            tensors.append(res)
            mx.clear_cache()
            _log(f"{i + 1}/{len(names)} {name} ({res['seconds']:.0f} s worker)")
    try:
        tmp.rmdir()
    except OSError:
        pass
    tensors.sort(key=lambda t: names.index(t["name"]))
    result = {"metadata": metadata, "name": cfg.name, "kind": "lrb_survey", "config": config_to_dict(cfg), "config_path": str(config_path),
              "kl_protocol": {"sequences": sc.kl_sequences, "tokens": sc.kl_tokens, "partition": "validation",
                              "artifact": sc.calib_artifact} if sc.kl else None,
              "tensors": tensors, "summary": summarize(tensors, sc), "seconds": time.time() - t_start}
    return write_result(result, cfg.output_dir, cfg.name)


# ------------------------------------------------------------------------------------------------ summary

def _interp(rows, x, key="rel_mse", tol=0.05):
    """log(metric) linearly interpolated in bpw over the given rows; up to `tol` bpw outside their range the nearest
    end value is used (actual bpw of tcq / vq points sit 0.005-0.05 above the nominal grid), else None."""
    pts = sorted((r["bpw"], r[key]) for r in rows if r.get(key) is not None and r[key] > 0)
    if len(pts) < 2 or not pts[0][0] - tol <= x <= pts[-1][0] + tol:
        return None
    xs, ys = zip(*pts)
    return float(np.exp(np.interp(x, xs, np.log(ys))))


def summarize(tensors, sc, grid=(1.0, 1.5, 2.0)) -> dict:
    out = {"itq_vs_raw": {}, "median": {}, "advantage": {}}
    # gate 1: Joint-ITQ beats Dual-SVID at every budget (per tensor, rel_mse and KL)
    for b in sc.budgets_bpw:
        wins, kwins, n = 0, 0, 0
        for t in tensors:
            r = {x["variant"]: x for x in t["rows"] if x.get("target_bpw") == b}
            if "itq" in r and "raw" in r:
                n += 1
                wins += r["itq"]["rel_mse"] < r["raw"]["rel_mse"]
                if "kl_mean" in r["itq"]:
                    kwins += r["itq"]["kl_mean"] < r["raw"]["kl_mean"]
        out["itq_vs_raw"][f"{b:g}"] = {"tensors": n, "rel_mse_wins": wins, "kl_wins": kwins}
    # medians per role x variant x budget
    by = defaultdict(lambda: defaultdict(list))
    for t in tensors:
        for x in t["rows"]:
            key = f"{x['variant']}@{x['target_bpw']:g}" if x.get("target_bpw") is not None else x["variant"]
            for m in ("rel_mse", "kl_mean", "bpw"):
                if m in x:
                    by[(t["role"], key)][m].append(x[m])
                    by[("all", key)][m].append(x[m])
    for (role, key), d in sorted(by.items()):
        out["median"].setdefault(role, {})[key] = {m: float(np.median(v)) for m, v in d.items()}
    # lrb (itq 1 path, itq 2 paths) vs each baseline family at matched bpw: log ratio (positive = lrb better), + Spearman
    base_names = sorted({x["variant"] for t in tensors for x in t["rows"] if x.get("target_bpw") is None})
    families = {"tcq": [b for b in base_names if b.startswith("tcq")], "vq": [b for b in base_names if b.startswith("vq")]}
    for lrb_v, fam, members in [(v, f, m) for v in ("itq", "itq_p2") for f, m in families.items()]:
        if not members:
            continue
        for x in grid:
            for metric in ("rel_mse", "kl_mean"):
                adv, preds = [], defaultdict(list)
                for t in tensors:
                    lr = [r for r in t["rows"] if r["variant"] == lrb_v]
                    br = [r for r in t["rows"] if r["variant"] in members]
                    a, b_ = _interp(lr, x, metric), _interp(br, x, metric)
                    if a is None or b_ is None:
                        continue
                    adv.append(float(np.log(b_ / a)))
                    for k, v in t["predictors"].items():
                        preds[k].append(v)
                if len(adv) < 3:
                    continue
                out["advantage"][f"{lrb_v} vs {fam}@{x:g}:{metric}"] = {
                    "tensors": len(adv), "median_log_ratio": float(np.median(adv)),
                    "lrb_better_fraction": float(np.mean(np.array(adv) > 0)),
                    "spearman": {k: lm.spearman(v, adv) for k, v in preds.items()}}
    return out


# ------------------------------------------------------------------------------------------------ timing

def run_timing(cfg, config_path) -> Path:
    import mlx.core as mx

    from suc.config import config_hash, config_to_dict
    from suc.provenance import run_metadata, write_result
    from suc.quant import lowrank_binary as lrb

    tc = cfg.timing
    if tc.device == "cpu":
        mx.set_default_device(mx.cpu)
    rows = []
    rng = np.random.default_rng(cfg.seed)
    for shape in tc.shapes:
        w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        r = lrb.rank_for(shape[0], shape[1], tc.bpw, tc.paths)
        for method in tc.svd:
            for rep in range(tc.repeats):
                t0 = time.time()
                svd = lrb.truncated_svd(w, r, method, np.random.default_rng(rep))
                t_svd = time.time() - t0
                sq = np.sqrt(svd[1])
                t1 = time.time()
                lrb.latent_rotation(svd[0] * sq, svd[2].T * sq, "itq", tc.itq_iters, np.random.default_rng(rep))
                t_itq = time.time() - t1
                c = lrb.LowRankBinaryCodec(bpw=tc.bpw, paths=tc.paths, itq_iters=tc.itq_iters, svd=method)
                t2 = time.time()
                e = c.encode(mx.array(w), seed=rep)
                mx.eval(c.decode(e))
                rows.append({"shape": list(shape), "rank": r, "svd": method, "repeat": rep, "svd_seconds": t_svd,
                             "itq_seconds": t_itq, "encode_seconds": time.time() - t2})
                _log(f"timing {shape} r={r} {method}: svd {t_svd:.1f}s itq {t_itq:.1f}s total {rows[-1]['encode_seconds']:.1f}s")
    extrap = {}
    per_shape = defaultdict(dict)
    for r_ in rows:
        per_shape[tuple(r_["shape"])].setdefault(r_["svd"], []).append(r_["encode_seconds"])
    for path in tc.census_results:
        census = defaultdict(int)
        for t in json.loads(Path(path).read_text())["tensors"]:
            census[tuple(t["shape"])] += 1
        res = {}
        for method in tc.svd:
            tot, missing = 0.0, {}
            for shp, n in census.items():
                v = per_shape.get(shp, {}).get(method) or per_shape.get(shp[::-1], {}).get(method)
                if v:
                    tot += n * float(np.median(v))
                else:
                    missing[f"{shp[0]}x{shp[1]}"] = n
            res[method] = {"hours_single_process": tot / 3600, "unmeasured_shapes": missing}
        extrap[Path(path).name] = {"tensors": sum(census.values()), **res}
    metadata = run_metadata(model="synthetic", model_revision="none", model_hash="none", dataset_hash="none",
                            seed=cfg.seed, config_hash=config_hash(cfg))
    result = {"metadata": metadata, "name": cfg.name, "kind": "lrb_timing", "config": config_to_dict(cfg), "config_path": str(config_path),
              "rows": rows, "extrapolation": extrap}
    return write_result(result, cfg.output_dir, cfg.name)


def run_lrb(config_path) -> Path:
    from suc.config import load_lrb_survey_config
    from suc.provenance import seed_everything
    cfg = load_lrb_survey_config(config_path)
    seed_everything(cfg.seed)
    return run_timing(cfg, config_path) if cfg.timing is not None else run_survey(cfg, config_path)

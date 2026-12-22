"""Exact empirical Fisher of every eligible linear, layer-streamed (D8): suc.analysis.fisher.fisher_diag_streamed on
the first `--sequences` calibration sequences, summarized per tensor into a result JSON.

The calibration partition is built exactly as the `calibrate` stage of `suc compress` builds it (default calibration
mix v3, seq_len 512, 512 calibration + 128 validation sequences, seed 12345 → the same rows a later compress run of
the model uses; the first 32 = plan.fisher_sequences default). The result has the Phase 2 layout read by
`suc analyze-spectra` (spectra.fisher_results: json["tensors"][name]["fisher"]["mean"]) plus median / max / sum and
the shape, so LittleBit can correlate γ / Λ with sensitivity without re-running the sweep. F itself is not stored.

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/fisher_streamed.py --model Qwen/Qwen4-35B-A3B \
      --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --work-dir logs/q4m/fisher_work
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> Path:
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import snapshot_download

    from suc.analysis.calibrate import load_domain_docs
    from suc.analysis.fisher import fisher_diag_streamed
    from suc.config import CalibrationConfig
    from suc.data.calibration import build_partitions, partitions_manifest
    from suc.io.hashing import model_hash
    from suc.io.safetensors_store import SafetensorsStore
    from suc.models.adapters import get_adapter
    from suc.models.streaming import load_lazy
    from suc.provenance import run_metadata, seed_everything, write_result

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--model-dir", default=None, help="local snapshot (default: snapshot_download of --model)")
    ap.add_argument("--sequences", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--loss", default="ce", choices=("ce", "kl_self"))
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--output-dir", default="experiments/results")
    a = ap.parse_args(argv)
    seed_everything(a.seed)
    d = Path(a.model_dir) if a.model_dir else Path(snapshot_download(a.model, revision=a.revision))
    cfg = json.loads((d / "config.json").read_text())
    adapter = get_adapter(cfg)
    store = adapter.source_store(SafetensorsStore.from_dir(d))
    specs = [s for s in adapter.linears(store.names()) if s.eligible and s.layer is not None]

    c = CalibrationConfig()                                    # compress defaults: seq 512, 512 / 128, mix v3
    model, tok = load_lazy(d)
    docs, sources, hashes = load_domain_docs(tok, c.mix)
    docs.pop("ood", None)
    parts = build_partitions({k: docs[k] for k in c.mix}, tok, seq_len=c.seq_len, mix=c.mix, seed=a.seed,
                             n_sequences={"calibration": c.n_calibration, "validation": c.n_validation})
    manifest = partitions_manifest(parts, sources, hashes)
    tokens = parts["calibration"]["tokens"][: a.sequences]
    tok_sha = hashlib.sha256(np.asarray(tokens).astype("<i4").tobytes()).hexdigest()
    print(f"{len(specs)} eligible tensors, Fisher on {tokens.shape[0]} x {tokens.shape[1]} tokens", flush=True)

    meta = {s.name: s for s in specs}
    out: dict[str, dict] = {}

    def on_group(group: str, fisher: dict[str, mx.array]) -> None:
        for n, f in fisher.items():
            v = np.asarray(f.astype(mx.float32)).ravel()
            s = meta.get(n)
            out[n] = {"role": s.role if s else None, "layer": s.layer if s else None,
                      "expert": s.expert if s else None, "shape": list(f.shape),
                      "fisher": {"mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()),
                                 "sum": float(v.sum(dtype=np.float64))}}
        print(f"fisher {group}: {len(fisher)} tensors", flush=True)

    t0 = time.time()
    info = fisher_diag_streamed(model, tokens, [s.name for s in specs], model_dir=d, on_group=on_group,
                                micro_batch=a.micro_batch, loss=a.loss, seed=a.seed, work_dir=a.work_dir,
                                fingerprint=f"{a.model}@{a.revision}:{tok_sha}:{a.loss}:{a.micro_batch}")
    missing = sorted(set(meta) - set(out))
    md = run_metadata(model=a.model, model_revision=a.revision, model_hash=model_hash(d),
                      dataset_hash=manifest["partitions_hash"], seed=a.seed, config_hash="scripts/fisher_streamed.py")
    res = {"metadata": md, "name": "fisher_streamed",
           "fisher": {"sequences": int(tokens.shape[0]), "seq_len": int(tokens.shape[1]), "loss": a.loss,
                      "micro_batch": a.micro_batch, "estimator": "exact streamed empirical Fisher (fisher_diag_streamed)",
                      "calibration_mix": c.mix, "tokens_sha256": tok_sha, "seconds": round(time.time() - t0, 1),
                      "forward_seconds": info.get("forward_seconds"), "reverse_seconds": info.get("reverse_seconds"),
                      "peak_memory_bytes": info.get("peak_memory_bytes"), "missing_tensors": missing[:20],
                      "n_missing": len(missing)},
           "calibration": {k: manifest[k] for k in manifest if k != "samples"},
           "tensors": out}
    p = write_result(res, a.output_dir, f"fisher_streamed_{a.model.split('/')[-1]}")
    print(f"wrote {p} ({len(out)} tensors, {len(missing)} missing)")
    return p


if __name__ == "__main__":
    main()

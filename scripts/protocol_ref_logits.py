#!/usr/bin/env python3
"""Rebuild the KL protocol of a `suc compress` run directory whose reference logits were cleaned up: a protocol
directory with its calibrate/data.safetensors (copied) and reference/ref_logits.safetensors (the BF16 logits of the
first `--sequences` validation rows, key "logits", shape (n, L, vocab) bf16 — the reference stage's format) so that
scripts/suc1_cross_kl.py can score SUC1 files on it (--run-dir OUT). One model resident, block by block
(BlockwiseForward), 4 rows per call as reference_logits.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/protocol_ref_logits.py --run-dir RUN --model-dir DIR --out OUT
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402

from suc.evaluation.reconstruct import reference_logits  # noqa: E402
from suc.io.hashing import sha256_file  # noqa: E402
from suc.models.streaming import BlockwiseForward, load_lazy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sequences", type=int, default=16)
    a = ap.parse_args()
    src = a.run_dir / "calibrate" / "data.safetensors"
    (a.out / "calibrate").mkdir(parents=True, exist_ok=True)
    (a.out / "reference").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, a.out / "calibrate" / "data.safetensors")
    tok = mx.load(str(src))["validation"][: a.sequences]
    t0 = time.time()
    model, _ = load_lazy(a.model_dir)
    chunks = reference_logits(BlockwiseForward(model), tok)
    logits = mx.concatenate(chunks, axis=0)
    mx.save_safetensors(str(a.out / "reference" / "ref_logits.safetensors"), {"logits": logits})
    rec = {"source_run_dir": str(a.run_dir), "calibrate_sha256": sha256_file(src), "sequences": int(tok.shape[0]),
           "seq_len": int(tok.shape[1]), "shape": list(logits.shape), "model_dir": str(a.model_dir),
           "tool": "scripts/protocol_ref_logits.py (BlockwiseForward, bf16 logits)", "seconds": time.time() - t0}
    (a.out / "reference" / "reference.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

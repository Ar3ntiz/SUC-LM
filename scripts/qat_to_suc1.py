#!/usr/bin/env python3
"""SUC1 file of a latent-QAT result (suc qat: lrb / tcq encodings of a `<work>/<name>/e2e_final` or `<name>_final`
directory): the trained encodings as stored (signs, f16 scales, TCQ states / row scales), every other tensor as in the
deployment recipe of the family file (compress_qwen4_35b_a3b_side8: BF16 embedding, n-gram tables row-affine 4-bit),
the LM head at MLX affine `--head-bits` g64 (4 = the main_model_bpp_plan accounting of qat_run), the rest raw.
Layer-streamed (D8): one checkpoint tensor resident at a time (write_suc1_streamed); verified on load.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/qat_to_suc1.py --model-dir DIR --model-id Qwen/Qwen4-35B-A3B \
        --revision REV --encodings experiments/artifacts/qat_work/l6_qwen4_main/e2e_final --out FILE [--head-bits 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402

from suc.io import repack  # noqa: E402
from suc.io.hashing import model_hash, sha256_file  # noqa: E402
from suc.io.safetensors_store import SafetensorsStore  # noqa: E402
from suc.io.suc1 import SucModel, write_suc1_streamed  # noqa: E402
from suc.models.adapters import get_adapter  # noqa: E402
from suc.models.streaming import tokenizer_dir  # noqa: E402
from suc.quant.codecs import make_codec  # noqa: E402
from suc.quant.qat_store import load_encodings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--encodings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head-bits", type=int, default=4)
    ap.add_argument("--table-bits", type=int, default=4)
    a = ap.parse_args()

    t0 = time.time()
    cfg = json.loads((a.model_dir / "config.json").read_text())
    store = SafetensorsStore.from_dir(a.model_dir)
    adapter = get_adapter(cfg)
    adapter.validate(store.names())
    if hasattr(adapter, "source_store"):       # HF namespace -> SUC namespace (qwen4: prefix, per-expert slices)
        store = adapter.source_store(store)
    got = load_encodings(a.encodings)
    if got is None:
        raise SystemExit(f"no encodings at {a.encodings}")
    encs = got[0]
    names = list(store.names())
    missing = sorted(set(encs) - set(names))
    if missing:
        raise SystemExit(f"encodings not in the checkpoint namespace: {missing[:3]}")
    tables = {n for n in adapter.table_tensors(names) if n.endswith(".weight")} if hasattr(adapter, "table_tensors") \
        else set()
    head = [n for n in names if n.endswith("lm_head.weight") and n not in encs]
    head_codec = make_codec({"kind": "affine", "bits": a.head_bits})
    quant = repack._TableQuantizer(repack.safetensors_table_source(store), a.table_bits, "f16") if tables else None
    order = sorted(set(names) - tables) + sorted(tables)

    def get(n: str):
        if n in encs:
            e = encs[n]
            mx.eval(*e.arrays.values())
            return e
        if n in tables:
            return repack.row_affine_prepared(n, store.info(n).shape, quant)
        w = store.load(n)
        if n in head:
            e = head_codec.encode(w.astype(mx.float32), seed=0)
            mx.eval(*e.arrays.values())
            return e
        return w

    tdir = tokenizer_dir(a.model_dir)
    tj = (tdir / "tokenizer.json") if tdir is not None else None
    tid = f"{a.model_id}@{a.revision}" + (f";tokenizer.json:sha256:{sha256_file(tj)}" if tj and tj.exists() else "")
    codecs = sorted({e.codec for e in encs.values()})
    meta = {"model": a.model_id, "model_revision": a.revision, "model_hash": model_hash(a.model_dir),
            "qat": {"encodings": str(a.encodings), "tensors": len(encs), "codecs": codecs,
                    "head": {"codec": head_codec.name, "tensors": head},
                    "ngram_tables": {"codec": "row_affine", "bits": a.table_bits, "tensors": len(tables)}}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_suc1_streamed(a.out, architecture=cfg, tokenizer_id=tid, names=order, get=get, metadata=meta)
    sm = SucModel.load(a.out, verify=True)
    reps: dict[str, int] = {}
    for n in sm.names():
        r = sm.descriptor(n)["representation_type"]
        reps[r] = reps.get(r, 0) + 1
    print(json.dumps({"out": str(a.out), "bytes": a.out.stat().st_size, "gib": a.out.stat().st_size / 2**30,
                      "tensors": len(sm.names()), "representations": reps, "seconds": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()

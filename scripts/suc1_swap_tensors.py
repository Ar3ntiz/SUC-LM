#!/usr/bin/env python3
"""SUC1 file = BASE with some tensors taken from a DONOR SUC1 file, every payload copied byte for byte from its mmap
(suc.io.suc1.stored: no decode / re-encode, no GPU). Typical use: give a finished (or QAT-trained) file another
embedding / LM head representation by taking them from the encode stage of a run that differs only in
plan.embedding_codec, e.g. compress_qwen4_35b_a3b_tcq20 + the affine 8-bit head of compress_qwen4_35b_a3b_tcq20_e8:

    .venv/bin/python scripts/suc1_swap_tensors.py --base .../compress_qwen4_35b_a3b_tcq20/container/model.suc1 \\
        --donor .../compress_qwen4_35b_a3b_tcq20_e8/encode/head.suc1 --out FILE [--names a,b]

Default --names: every tensor of the donor (all must exist in the base with the same shape). Layer-streamed: one
tensor resident at a time. Checks: the output loads with its checksum; every tensor not swapped has the base's
descriptor and payload bytes; every swapped tensor has the donor's; a decode of each swapped tensor (CPU) equals
the donor's decode bit for bit. The output metadata gains a `tensor_swaps` entry (base / donor sha256, names).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402

from suc.io.repack import footer_sha256  # noqa: E402
from suc.io.suc1 import SucModel, stored, write_suc1_streamed  # noqa: E402


def payload_digest(sm: SucModel, name: str) -> str:
    """sha256 over the tensor's payload records (key, dtype, shape) and bytes, plus its codebook bytes."""
    h = hashlib.sha256()
    p = stored(sm, name)
    for it in p.items:
        r = it.record
        h.update(json.dumps([r["key"], r.get("dtype"), r.get("shape")]).encode())
        h.update(bytes(it.produce()))
    for c in p.codebooks:
        h.update(c.data)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--donor", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", default=None, help="comma-separated tensor names (default: every donor tensor)")
    a = ap.parse_args()
    mx.set_default_device(mx.cpu)
    t0 = time.time()
    base, donor = SucModel.load(a.base, verify=False), SucModel.load(a.donor, verify=False)
    names = a.names.split(",") if a.names else donor.names()
    bad = [n for n in names if n not in base.names() or n not in donor.names()
           or base.descriptor(n)["shape"] != donor.descriptor(n)["shape"]]
    if bad:
        raise SystemExit(f"tensors missing or of another shape in base / donor: {bad[:3]}")
    swap = set(names)
    meta = dict(base.metadata)
    meta["tensor_swaps"] = list(meta.get("tensor_swaps", [])) + [
        {"base_sha256": footer_sha256(a.base), "donor": str(a.donor.resolve()), "donor_sha256": footer_sha256(a.donor),
         "names": sorted(swap), "codecs": {n: donor.descriptor(n)["codec"] for n in sorted(swap)}}]
    info = write_suc1_streamed(a.out, architecture=dict(base.architecture), tokenizer_id=base.tokenizer_id,
                               names=base.names(), metadata=meta,
                               get=lambda n: stored(donor if n in swap else base, n))
    out = SucModel.load(a.out, verify=True)
    if out.names() != base.names():
        raise SystemExit("tensor set changed")
    mismatch = [n for n in out.names() if payload_digest(out, n) != payload_digest(donor if n in swap else base, n)]
    decode_err = {n: float(mx.max(mx.abs(out.decode_tensor(n).astype(mx.float32)
                                         - donor.decode_tensor(n).astype(mx.float32)))) for n in sorted(swap)}
    size = lambda m, ns: sum(int(m.descriptor(n)["compressed_size"]) for n in ns)  # noqa: E731
    rec = {"base": str(a.base.resolve()), "donor": str(a.donor.resolve()), "output": str(a.out.resolve()),
           "sha256": info.get("sha256"), "bytes": a.out.stat().st_size, "base_bytes": a.base.stat().st_size,
           "swapped": {n: {"base_codec": base.descriptor(n)["codec"], "codec": donor.descriptor(n)["codec"],
                           "base_bytes": size(base, [n]), "bytes": size(donor, [n])} for n in sorted(swap)},
           "payload_mismatches": mismatch, "decode_max_abs_err": decode_err, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(rec, indent=1))
    if mismatch or any(e != 0.0 for e in decode_err.values()):
        raise SystemExit("verification failed")


if __name__ == "__main__":
    main()

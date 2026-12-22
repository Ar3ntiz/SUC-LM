#!/usr/bin/env python3
"""SUC1 file of a scales-only tcq e2e (suc qat from scripts/suc1_to_qat_init.py): the BASE SUC1 file copied byte for
byte (stored payloads, no decode / re-encode) except the fp16 row scales of every trained tcq tensor, which are
replaced by the trained ones. Same format and layout, same payload bytes (the directory gains a qat_scales metadata entry); layer-streamed (one tensor at a time).
Verifies that the new file loads with its checksum and that a sample of trained tensors decodes to the trained
encodings' weights.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/qat_tcq_scales_to_suc1.py --base FILE \
        --encodings experiments/artifacts/qat_work/<name>/e2e_final --out FILE
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from suc.io.repack import footer_sha256  # noqa: E402
from suc.io.suc1 import Prepared, SucModel, _Item, stored, write_suc1_streamed  # noqa: E402
from suc.quant.qat_engine import decode_encoding  # noqa: E402
from suc.quant.qat_store import load_encodings  # noqa: E402
from suc.quant.tcq_scales import is_tcq, split_tcq  # noqa: E402


def with_scales(sm: SucModel, name: str, scales: np.ndarray) -> Prepared:
    p = stored(sm, name)
    key = "base.row_scales" if sm.descriptor(name)["residual_type"] != "none" else "row_scales"
    items, hit = [], 0
    for it in p.items:
        if it.record["key"] == key:
            if it.record["dtype"] != "f16" or list(it.record["shape"]) != [scales.size]:
                raise SystemExit(f"{name}: stored {key} is {it.record['dtype']} {it.record['shape']}")
            data = scales.astype(np.float16).tobytes()
            if len(data) != it.nbytes:
                raise SystemExit(f"{name}: {len(data)} bytes for {it.nbytes}")
            it = _Item(it.section, it.nbytes, lambda data=data: data, it.record)
            hit += 1
        items.append(it)
    if hit != 1:
        raise SystemExit(f"{name}: no {key} payload")
    return Prepared(p.descriptor, items, p.codebooks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--encodings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-tensors", type=int, default=8)
    ap.add_argument("--revert-worse", type=Path, default=None,
                    help="result JSON of the block-stage run: the blocks of every group whose held-out loss rose keep "
                         "the base file's scales (best of two per group)")
    a = ap.parse_args()
    t0 = time.time()
    sm = SucModel.load(a.base, verify=False)
    got = load_encodings(a.encodings)
    if got is None:
        raise SystemExit(f"no encodings at {a.encodings}")
    encs = {n: e for n, e in got[0].items() if is_tcq(e)}
    reverted: list[int] = []
    if a.revert_worse is not None:
        groups = json.loads(a.revert_worse.read_text())["results"]["stages"]["block"]["groups"]
        for e in groups.values():
            if not e.get("reverted") and sum(e["loss_final"]) > sum(e["loss_init"]):
                reverted += list(range(*e["blocks"]))
        layer = re.compile(r"(?:^|\.)layers\.(\d+)\.")
        encs = {n: e for n, e in encs.items()
                if not ((m := layer.search(n)) and int(m.group(1)) in reverted)}
    missing = sorted(set(encs) - set(sm.names()))
    if missing:
        raise SystemExit(f"trained tensors not in the base file: {missing[:3]}")
    changed = 0

    def get(n: str):
        nonlocal changed
        if n not in encs:
            return stored(sm, n)
        s = np.array(split_tcq(encs[n])[1]["row_scales"].astype(mx.float16))
        changed += int(np.any(s.view(np.uint16) != np.asarray(sm.encoded_packed(n).arrays[
            "base.row_scales" if encs[n].params.get("base_codec") else "row_scales"]).view(np.uint16)))
        return with_scales(sm, n, s)

    meta = dict(sm.metadata)
    hist = list(meta.get("qat_scales", []))
    hist.append({"base_sha256": footer_sha256(a.base), "encodings": str(a.encodings), "tensors": len(encs),
                 **({"reverted_blocks": sorted(reverted)} if a.revert_worse is not None else {})})
    meta["qat_scales"] = hist
    info = write_suc1_streamed(a.out, architecture=dict(sm.architecture), tokenizer_id=sm.tokenizer_id,
                               names=sm.names(), get=get, metadata=meta)
    out = SucModel.load(a.out, verify=True)
    rng = np.random.default_rng(0)
    sample = [sorted(encs)[i] for i in rng.choice(len(encs), min(a.verify_tensors, len(encs)), replace=False)]
    err = 0.0
    for n in sample:
        w = out.decode_tensor(n).astype(mx.float32)
        err = max(err, float(mx.max(mx.abs(w - decode_encoding(encs[n])))))
    rec = {"base": str(a.base.resolve()), "output": str(a.out.resolve()), "bytes": a.out.stat().st_size,
           "base_bytes": a.base.stat().st_size, "sha256": info.get("sha256"), "tensors_trained": len(encs),
           "tensors_changed": changed, "verify_tensors": sample, "verify_max_abs_err": err,
           "footer_sha256": footer_sha256(a.out), "reverted_blocks": sorted(reverted), "seconds": time.time() - t0}
    payload = [sum(int(m.descriptor(n)["compressed_size"]) for n in m.names()) for m in (sm, out)]
    rec["payload_bytes"] = payload[1]
    if err > 1e-5 or payload[0] != payload[1]:      # the directory grows by the qat_scales metadata entry
        print(json.dumps(rec, indent=1))
        raise SystemExit("verification failed")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()

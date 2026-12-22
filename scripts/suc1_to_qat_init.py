#!/usr/bin/env python3
"""Student init of a scales-only e2e (suc qat, e2e_teacher: targets, init_blocks) from a SUC1 file (e.g. a
`suc compress` TCQ file): every tcq tensor (plain or + residual) as stored, streams packed ("packed_words", never
unpacked) -> trained on its row scales (suc.quant.tcq_scales); every other compressed tensor (VQ, affine, ...: the
embedding / LM head too, n-gram tables with --tables) FROZEN at its decoded weight (bf16, the dtype the model runs it
in), accounted at its stored size. Raw tensors (norms, ...) are left to the checkpoint. Writes one encodings directory (suc.quant.qat_store).

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/suc1_to_qat_init.py --suc1 FILE --out experiments/artifacts/qat_work/X_init
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402

from suc.io.repack import footer_sha256  # noqa: E402
from suc.io.suc1 import SucModel  # noqa: E402
from suc.quant.qat_engine import frozen_encoding  # noqa: E402
from suc.quant.qat_store import save_encodings  # noqa: E402


def table_tensors(sm: SucModel) -> set[str]:
    """Lookup tables of the file in any representation (qwen4 n-gram rows: row-affine or affine), by the model
    class's is_table_tensor."""
    from suc.models.streaming import get_model_classes
    try:
        model_cls, _ = get_model_classes(dict(sm.architecture))
    except Exception:
        return set()
    is_table = getattr(model_cls, "is_table_tensor", None)
    return {n for n in sm.names() if is_table is not None and is_table(n)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suc1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tables", action="store_true", help="also freeze the n-gram tables at their decoded weight")
    a = ap.parse_args()
    t0 = time.time()
    sm = SucModel.load(a.suc1, verify=False)
    tables = table_tensors(sm)
    encs, kinds = {}, Counter()
    for n in sm.names():
        d = sm.descriptor(n)
        rep = d["representation_type"]
        if rep == "raw" or (n in tables and not a.tables):
            kinds[f"left:{rep}"] += 1
            continue
        if rep == "tcq":
            encs[n] = sm.encoded_packed(n)
            kinds["tcq+res" if d["residual_type"] != "none" else "tcq"] += 1
        else:
            w = sm.decode_tensor(n).astype(mx.bfloat16)        # the models run their dense weights in bf16
            mx.eval(w)
            encs[n] = frozen_encoding(w, stored_bits=8 * int(d["compressed_size"]))
            kinds[f"frozen:{rep}"] += 1
    src = {"suc1": str(a.suc1.resolve()), "sha256": footer_sha256(a.suc1), "kinds": dict(kinds)}
    save_encodings(a.out, encs, extra_meta={"source": src})
    print(json.dumps(src), f"{time.time() - t0:.0f}s ->", a.out)


if __name__ == "__main__":
    main()

"""Probe the QAT corpus v2 sources: first records of each source rendered with a tokenizer (length stats, one sample).
CPU only, no forbidden sets. Usage: python scripts/qat_v2_source_probe.py <tokenizer dir> [records]"""
import itertools
import sys

import numpy as np

from suc.data import qat_corpus as qc

tok_dir = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
qc._init_worker(tok_dir, None, 32, 13, 16)
for src in (*qc.QAT_SOURCES_V2, *qc.EVAL_SOURCES_V2):
    recs = list(itertools.islice(qc.iter_records(src), n))
    out = qc._doc_task(src, recs)
    lens = out["lens"]
    st = out["stats"]
    print(f"== {src.name} [{src.domain}] records {len(recs)} kept {st.get('kept')} empty {st.get('empty', 0)} "
          f"lenfilt {st.get('length_filtered', 0)} cut {st.get('cut', 0)} tokens mean "
          f"{lens.mean() if len(lens) else 0:.0f} p50 {np.median(lens) if len(lens) else 0:.0f} max "
          f"{lens.max() if len(lens) else 0} subs {dict(list(out['subs'].items())[:6])}", flush=True)
    if len(lens):
        t = qc._W["tok"].decode(out["tokens"][: min(int(lens[0]), 220)].tolist())
        print("   " + t.replace("\n", "\\n")[:700], flush=True)

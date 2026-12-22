"""LittleBit protocol-check corpus (docs/littlebit_L2.md §2): WikiText-2 train + a C4 partition, as in the papers.

PROTOCOL EXCEPTION, used ONLY for the L2 reproduction of LittleBit-2 on Llama-2-7B: the papers' QAT data contains the
WikiText-2 *train* split, so their WikiText-2 *test* perplexity is in-distribution. SUC's own runs never use this
corpus (they use the disjoint `qat` partition, suc.data.qat_corpus); every result built on it carries
"in_distribution_wikitext2": true. WikiText-2 test / validation are never read here.

Rows (seq_len tokens, no BOS): the WikiText-2-raw-v1 train text joined as the evaluation joins the test split, tokenized
as one stream and cut into consecutive rows; then C4 en train documents of shard 00000 (pinned revision) in file order,
each followed by EOS, concatenated and cut, until `c4_tokens` tokens. Rows are shuffled (seeded) and written in the
`qat` manifest layout (shards/shard_*.npy int32 + manifest.json with dataset_hash), so the QAT runner reads both alike.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

C4_REPO, C4_REV, C4_FILE = "allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2", "en/c4-train.00000-of-01024.json.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_paper_corpus(tokenizer, out_dir: str | Path, *, seq_len: int = 2048, c4_tokens: int = 10_000_000,
                       seed: int = 0, shard_rows: int = 4096) -> dict:
    from huggingface_hub import hf_hub_download

    from suc.evaluation.data import load_wikitext2
    out = Path(out_dir)
    if (out / "manifest.json").exists():
        return json.loads((out / "manifest.json").read_text())
    text, wt_hash = load_wikitext2("train")
    wt = np.asarray(tokenizer.encode(text, add_special_tokens=False), np.int32)
    n_wt = len(wt) // seq_len
    rows = [wt[:n_wt * seq_len].reshape(n_wt, seq_len)]
    path = hf_hub_download(repo_id=C4_REPO, repo_type="dataset", filename=C4_FILE, revision=C4_REV)
    eos = tokenizer.eos_token_id
    buf, have, docs = [], 0, 0
    with gzip.open(path, "rt") as f:
        for line in f:
            ids = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False) + [eos]
            buf.append(np.asarray(ids, np.int32))
            have += len(ids)
            docs += 1
            if have >= c4_tokens:
                break
    c4 = np.concatenate(buf)[:c4_tokens]
    n_c4 = len(c4) // seq_len
    rows.append(c4[:n_c4 * seq_len].reshape(n_c4, seq_len))
    allrows = np.concatenate(rows)
    src = np.concatenate([np.zeros(n_wt, np.uint8), np.ones(n_c4, np.uint8)])
    perm = np.random.default_rng(seed).permutation(len(allrows))
    (out / "shards").mkdir(parents=True, exist_ok=True)
    shards = []
    for i in range(0, len(perm), shard_rows):
        p = perm[i:i + shard_rows]
        f = out / "shards" / f"shard_{i // shard_rows:05d}.npy"
        fd = out / "shards" / f"shard_{i // shard_rows:05d}_domains.npy"
        np.save(f, allrows[p])
        np.save(fd, src[p])
        shards.append({"file": f.name, "sha256": _sha256(f), "domains_file": fd.name, "rows": int(len(p))})
    h = hashlib.sha256(json.dumps([(s["file"], s["sha256"], s["rows"]) for s in shards]).encode()).hexdigest()
    manifest = {"partition": "littlebit_paper_recipe", "in_distribution_wikitext2": True, "seq_len": seq_len,
                "rows": int(len(perm)), "tokens": int(len(perm) * seq_len), "domains": ["wikitext2_train", "c4"],
                "rows_per_domain": {"wikitext2_train": int(n_wt), "c4": int(n_c4)}, "dtype": "int32",
                "sources": {"wikitext2_train_parquet_sha256": wt_hash, "c4": [C4_REPO, C4_REV, C4_FILE],
                            "c4_docs": docs},
                "shards": shards, "dataset_hash": h}
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out / "manifest.json")
    return manifest


def load_corpus_rows(corpus_dir: str | Path, rows: int, offset: int = 0, seq_len: int | None = None
                     ) -> tuple[np.ndarray, dict]:
    """(rows, T) int32 rows [offset, offset + rows) of a qat / paper corpus (memory-mapped shards; copies only the
    requested rows) and the manifest. seq_len < manifest seq_len truncates each row."""
    d = Path(corpus_dir)
    man = json.loads((d / "manifest.json").read_text())
    if offset + rows > man["rows"]:
        raise ValueError(f"corpus has {man['rows']} rows, requested [{offset}, {offset + rows})")
    sdir = d / "shards" if (d / "shards").exists() else d
    parts, pos = [], 0
    for s in man["shards"]:
        lo, hi = max(offset, pos), min(offset + rows, pos + s["rows"])
        if lo < hi:
            parts.append(np.load(sdir / s["file"], mmap_mode="r")[lo - pos:hi - pos])
        pos += s["rows"]
    out = np.ascontiguousarray(np.concatenate(parts)).astype(np.int32)
    if seq_len is not None:
        out = np.ascontiguousarray(out[:, :seq_len])
    return out, man

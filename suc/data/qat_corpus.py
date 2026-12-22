"""QAT corpus: partition `qat` for LittleBit L2 (docs/littlebit_plan.md §3 L2, docs/littlebit_qat_corpus.md).

`suc build-qat-corpus <config.yaml>`: CPU only (no MLX array is ever created), resumable, unattended.

Sources (QAT_SOURCES, pinned) cover the calibration-mix families with files that are NOT the calibration files:
C4 en *train* shards (calibration: a validation shard), codeparrot-clean *train* (calibration: -valid),
NuminaMath-CoT without its MATH / GSM8K / synthetic subsets (calibration: GSM8K train, MATH train) and
UltraChat-200k train_sft (calibration: Dolly). Licences are the dataset-card strings.

Disjointness. Every *forbidden* text (default_forbidden_texts) is tokenized with the corpus tokenizer and its token
n-grams (n = ngram_n, 32) are hashed with the polynomial of suc.data.calibration._ngram_hashes:
  calibration  every document of the calibration mix v3 sources (calibration + validation partitions of any seed)
  ood          the OOD source (PubMedQA unlabeled, all of it)
  wikitext2    WikiText-2-raw-v1 train + validation + test (no WikiText-2 at all)
  eval         every evaluation item, all fields: experiments/eval suites, MATH-500, MATH test (all 5,000),
               GSM8K test (main + socratic), HumanEval+, MBPP+, MultiPL-E HumanEval (cpp/go/java/js/rs)
  pg19         PG-19 test (long-context evaluation)
plus eval13: the problem statements of the evaluation items at n = eval_ngram_n (13), and `exact`: normalized-text
sha256 of every forbidden document. A QAT document is dropped if any of its n-grams (within the document) hits a set;
the removal is counted per source and per set. Then, in canonical order, exact duplicates (normalized text) and
near duplicates (>= dedup_threshold of the document's sampled n-gram hashes, h % dedup_sample_mod == 0, already
seen) are dropped. Packing follows suc.data.calibration: per domain, documents shuffled with a seed derived from
(seed, "qat", domain), each followed by eos, concatenated and cut into seq_len rows until the quota (largest
remainder of mix x rows); rows of all domains shuffled together. The packed shards are re-verified: 0 forbidden
n-grams within rows is required (a nonzero count fails the run).

Stages (artifact_dir/<name>/): forbidden/ (hash sets), sources/<source>/chunk_*.npz (work units of chunk_records
filtered records, written atomically in order; a rerun resumes after the last chunk), shards (shard_*.npy int32
[rows, seq_len] + shard_*_domains.npy uint8) and manifest.json. Intermediates are deleted after success unless
keep_intermediate.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import itertools
import json
import math
import os
import shutil
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Literal

import numpy as np

_P64 = np.uint64(0x100000001B3)
PERMISSIVE_CODE_LICENSES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0")
FORBIDDEN_VERSION = "qat-forbidden-v1"
GROUPS32 = ("calibration", "ood", "wikitext2", "eval", "pg19")
EVAL_GROUP = "domain_eval"          # v2: the held-out per-domain eval set (template n-grams exempt)
EXACT_GROUPS = ("exact", "domain_eval_exact")


# ---------------------------------------------------------------- sources

@dataclass(frozen=True)
class QatSource:
    """A pinned multi-file source of one domain. Records are read file by file in order; `record_filter`
    keeps records whose field value is allowed; `count_field` is tallied per kept record (sub-source mix).
    template "messages": text_fields[0] is a list of {role, content} turns (multi-turn chat).
    `inline_records` (tests) replaces the download."""
    name: str
    domain: str
    repo_id: str
    revision: str
    files: tuple[str, ...]
    format: Literal["parquet", "jsonl", "jsonl.gz", "json.gz", "json", "generated"]
    text_fields: tuple[str, ...]
    template: Literal["plain", "qa", "chat", "messages", "sharegpt", "sharegpt_think", "glaive"] = "plain"
    license: str = ""
    record_filter: tuple[tuple[str, tuple[str, ...]], ...] = ()
    count_field: str | None = None
    inline_records: tuple | None = None
    stream: bool = False          # parquet read row group by row group over HTTP (HfFileSystem), no full download
    min_tokens: int = 0           # drop documents with fewer tokens (0 = no limit)
    max_tokens: int = 0           # drop documents with more tokens (0 = no limit)
    cut_tokens: int = 0           # keep only the first cut_tokens tokens of a longer document (0 = whole)
    interleave: int = 0           # > 0: read the files round-robin, this many records per turn (sorted datasets)
    row_mod: tuple = ()           # (m, residues): keep row i of each file only if i % m in residues (corpus / eval
                                  # split of the same files)


_C4_REV = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
_CP_REV = "3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4"
_NUMINA_REV = "9d8d210c9f6a36c8f3cd84045668c9b7800ef517"
_UC_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"
_NUMINA_FILES = tuple(f"data/train-0000{i}-of-00005.parquet" for i in range(5))
_OT_FILES = tuple(f"data/train-0000{i}-of-00006.parquet" for i in range(6))

QAT_SOURCES: tuple[QatSource, ...] = (
    QatSource("c4_en_train", "natural", "allenai/c4", _C4_REV,
              tuple(f"en/c4-train.{i:05d}-of-01024.json.gz" for i in range(8)), "json.gz", ("text",),
              license="odc-by"),
    QatSource("codeparrot_clean_train", "code", "codeparrot/codeparrot-clean-train", _CP_REV,
              tuple(f"file-{i:012d}.json.gz" for i in range(1, 17)), "json.gz", ("content",),
              license="per-file GitHub license, filtered to: " + ", ".join(PERMISSIVE_CODE_LICENSES),
              record_filter=(("license", PERMISSIVE_CODE_LICENSES),), count_field="license"),
    QatSource("numina_gradeschool", "math", "AI-MO/NuminaMath-CoT", _NUMINA_REV, _NUMINA_FILES, "parquet",
              ("problem", "solution"), template="qa", license="apache-2.0",
              record_filter=(("source", ("orca_math", "cn_k12")),), count_field="source"),
    QatSource("numina_competition", "math_competition", "AI-MO/NuminaMath-CoT", _NUMINA_REV, _NUMINA_FILES,
              "parquet", ("problem", "solution"), template="chat", license="apache-2.0",
              record_filter=(("source", ("olympiads", "amc_aime", "aops_forum")),), count_field="source"),
    QatSource("ultrachat_200k_sft", "instruction", "HuggingFaceH4/ultrachat_200k", _UC_REV,
              ("data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
               "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
               "data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet"), "parquet", ("messages",),
              template="messages", license="mit"),
)


# ---- v2 (docs/littlebit_qat_corpus_v2.md). Corpus files and eval ("held-out") files never overlap.
_FW2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
_FWE_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
_GHC_REV = "c48d40f9e70f0196f8236901ee35807f7d6c44c0"
_OT_REV = "bd093c3994fd54d2390985b66988ddf282a55eb6"
_HFC_REV = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"
_GLV2_REV = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
CODE_LANGUAGES = ("Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "GO", "Rust", "Ruby", "PHP",
                  "Shell", "Scala", "SQL", "Lua", "Julia", "Haskell", "Perl")
OTHER_LANGUAGES = ("deu_Latn", "fra_Latn", "spa_Latn", "por_Latn", "rus_Cyrl", "cmn_Hani", "jpn_Jpan")


def _fw2(lang: str, domain: str, split: str = "train", name: str | None = None) -> QatSource:
    return QatSource(name or f"fineweb2_{lang}_{split}", domain, "HuggingFaceFW/fineweb-2", _FW2_REV,
                     (f"data/{lang}/{split}/000_00000.parquet",), "parquet", ("text",), license="odc-by",
                     stream=True)


def _fwe(files: range, domain: str, name: str, **kw) -> QatSource:
    return QatSource(name, domain, "HuggingFaceFW/fineweb-edu", _FWE_REV,
                     tuple(f"sample/10BT/{i:03d}_00000.parquet" for i in files), "parquet", ("text",),
                     license="odc-by", stream=True, **kw)


def _ghc(files: range, domain: str, name: str) -> QatSource:
    return QatSource(name, domain, "codeparrot/github-code-clean", _GHC_REV,
                     tuple(f"data/train-{i:05d}-of-00880.parquet" for i in files), "parquet", ("code",),
                     license="dataset apache-2.0; per-file GitHub license, filtered to: "
                     + ", ".join(PERMISSIVE_CODE_LICENSES), stream=True,
                     record_filter=(("license", PERMISSIVE_CODE_LICENSES), ("language", CODE_LANGUAGES)),
                     count_field="language")


def _numina(files: tuple, domain: str, name: str, subs: tuple, template: str) -> QatSource:
    return QatSource(name, domain, "AI-MO/NuminaMath-CoT", _NUMINA_REV, files, "parquet", ("problem", "solution"),
                     template=template, license="apache-2.0", record_filter=(("source", subs),), count_field="source")


def _ot(files: tuple, domain: str, name: str, **kw) -> QatSource:
    return QatSource(name, domain, "open-thoughts/OpenThoughts-114k", _OT_REV, files, "parquet", ("conversations",),
                     template="sharegpt_think", license="apache-2.0 (traces: DeepSeek-R1, MIT)", **kw)


def _hermes(files: tuple, domain: str, name: str) -> QatSource:
    return QatSource(name, domain, "NousResearch/hermes-function-calling-v1", _HFC_REV, files, "json",
                     ("conversations",), template="sharegpt", license="apache-2.0", interleave=64)


_GRADE, _COMP = ("orca_math", "cn_k12"), ("olympiads", "amc_aime", "aops_forum")
_NUM_TRAIN = _NUMINA_FILES[:4]
_NUM_EVAL = _NUMINA_FILES[4:]
_UC_FILES = ("data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
             "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
             "data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet")

QAT_SOURCES_V2: tuple[QatSource, ...] = (
    dataclasses.replace(QAT_SOURCES[0], domain="english"),
    _fwe(range(0, 2), "english", "fineweb_edu_general"),
    _fw2("ita_Latn", "italian"),
    *(_fw2(lang, "multilingual") for lang in OTHER_LANGUAGES),
    _ghc(range(0, 40), "code", "github_code_clean_train"),
    _numina(_NUM_TRAIN, "math", "numina_gradeschool", _GRADE, "qa"),
    _numina(_NUM_TRAIN, "math", "numina_competition", _COMP, "chat"),
    QatSource("logic_puzzles_qa", "logic", "suc.data.logic_puzzles", "generated", ("train-qa",), "generated",
              ("problem", "solution"), template="qa", license="generated in this repository"),
    QatSource("logic_puzzles_chat", "logic", "suc.data.logic_puzzles", "generated", ("train-chat",), "generated",
              ("problem", "solution"), template="chat", license="generated in this repository"),
    _ot(_OT_FILES, "extended_reasoning", "openthoughts_114k", min_tokens=4096, max_tokens=16384, interleave=64,
        row_mod=(10, tuple(range(1, 10)))),
    QatSource("ultrachat_200k_sft", "chat_tool", "HuggingFaceH4/ultrachat_200k", _UC_REV, _UC_FILES, "parquet",
              ("messages",), template="messages", license="mit"),
    _hermes(("func-calling-singleturn.json", "func-calling.json", "json-mode-singleturn.json"), "chat_tool",
            "hermes_function_calling"),
    QatSource("glaive_function_calling_v2", "chat_tool", "glaiveai/glaive-function-calling-v2", _GLV2_REV,
              ("glaive-function-calling-v2.json",), "json", ("system", "chat"), template="glaive",
              license="apache-2.0"),
    _fwe(range(2, 13), "long_context", "fineweb_edu_long", min_tokens=8192, cut_tokens=32768),
)

# held-out sources of the per-domain eval set (domain = eval domain)
EVAL_SOURCES_V2: tuple[QatSource, ...] = (
    _fwe(range(13, 14), "english", "eval_fineweb_edu", max_tokens=8191),
    _fw2("ita_Latn", "italian", "test", "eval_fineweb2_ita_test"),
    _ghc(range(879, 880), "code", "eval_github_code_clean"),
    _numina(_NUM_EVAL, "math", "eval_numina_gradeschool", _GRADE, "qa"),
    _numina(_NUM_EVAL, "math", "eval_numina_competition", _COMP, "chat"),
    QatSource("eval_logic_puzzles", "logic", "suc.data.logic_puzzles", "generated", ("eval",), "generated",
              ("problem", "solution"), template="chat", license="generated in this repository"),
    _ot(_OT_FILES, "extended_reasoning", "eval_openthoughts_114k", min_tokens=4096, max_tokens=16384, interleave=64,
        row_mod=(10, (0,))),
    QatSource("eval_ultrachat_test_sft", "chat_tool", "HuggingFaceH4/ultrachat_200k", _UC_REV,
              ("data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",), "parquet", ("messages",),
              template="messages", license="mit"),
    _hermes(("json-mode-agentic.json",), "chat_tool", "eval_hermes_json_agentic"),
    _fwe(range(13, 14), "long_context", "eval_fineweb_edu_long", min_tokens=16384, cut_tokens=32768),
)


def _get(record: dict, field: str):
    v = record
    for k in field.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def _as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(str(x) for x in v if x)
    return str(v)


def _iter_file(path, fmt: str, columns: list[str]) -> Iterator[dict]:
    """Records of a local file path, or of an open binary file object (streamed parquet)."""
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            yield from batch.to_pylist()
        return
    if fmt == "json":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        yield from (data if isinstance(data, list) else data.get("data", []))
        return
    opener = gzip.open if fmt.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _hf_path(src: QatSource, fn: str) -> str:
    return f"datasets/{src.repo_id}@{src.revision}/{fn}"


def remote_sha256(src: QatSource, fn: str) -> str:
    """sha256 of a pinned file's content from the Hub's LFS metadata (streamed files are never downloaded whole)."""
    from huggingface_hub import HfApi
    info = HfApi().get_paths_info(src.repo_id, [fn], repo_type="dataset", revision=src.revision)[0]
    return info.lfs.sha256 if getattr(info, "lfs", None) else ""


def source_file(src: QatSource, fn: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=src.repo_id, repo_type="dataset", filename=fn, revision=src.revision)


def iter_records(src: QatSource, file_hashes: dict | None = None) -> Iterator[dict]:
    """Filtered records {field: value, "_sub": count_field value} in file order. Files are fetched lazily;
    their sha256 is put into `file_hashes` when opened."""
    fields = list(src.text_fields) + [f for f, _ in src.record_filter]
    if src.count_field:
        fields.append(src.count_field)
    if src.inline_records is not None:
        files: Iterable = [None]
    else:
        files = src.files
    if src.format == "generated":                    # records are (namespace, index); workers generate them
        ns = src.files[0]
        i = 0
        while True:
            yield {"_gen": (ns, i), "_sub": ""}
            i += 1
    if src.interleave and src.inline_records is None:
        its = []
        for fn in files:
            path = source_file(src, fn)
            if file_hashes is not None:
                file_hashes[fn] = sha256_file(path)
            its.append(_rows_of(src, _iter_file(path, src.format, sorted({f.split(".")[0] for f in fields}))))
        while its:
            alive = []
            for it in its:
                batch = list(itertools.islice(it, src.interleave))
                yield from (r for r in (_select(src, x) for x in batch) if r is not None)
                if len(batch) == src.interleave:
                    alive.append(it)
            its = alive
        return
    for fn in files:
        if fn is None:
            raw: Iterable[dict] = src.inline_records
        elif src.stream:
            from huggingface_hub import HfFileSystem
            if file_hashes is not None:
                file_hashes[fn] = "lfs:" + remote_sha256(src, fn)
            fobj = HfFileSystem().open(_hf_path(src, fn), "rb", block_size=8 << 20)
            raw = _iter_file(fobj, src.format, sorted({f.split(".")[0] for f in fields}))
        else:
            path = source_file(src, fn)
            if file_hashes is not None:
                file_hashes[fn] = sha256_file(path)
            raw = _iter_file(path, src.format, sorted({f.split(".")[0] for f in fields}))
        for r in _rows_of(src, raw):
            rec = _select(src, r)
            if rec is not None:
                yield rec


def _rows_of(src: QatSource, raw: Iterable[dict]) -> Iterator[dict]:
    """Records of one file after the row_mod split (row index within the file)."""
    if not src.row_mod:
        yield from raw
        return
    m, keep = src.row_mod
    for i, r in enumerate(raw):
        if i % m in keep:
            yield r


def _select(src: QatSource, r: dict) -> dict | None:
    if any(_as_text(_get(r, f)) not in allowed for f, allowed in src.record_filter):
        return None
    rec = {f: _get(r, f) for f in src.text_fields}
    if src.count_field:
        rec["_sub"] = _as_text(_get(r, src.count_field))
    return rec


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- tokenizers and rendering

class HashWordTokenizer:
    """Toy tokenizer for tests: whitespace words -> crc32 % 50000 + 1 (stable across processes); eos = 0."""
    eos_token_id = 0
    chat_template = None
    name_or_path = ""

    def encode(self, text, add_special_tokens=False):
        return [zlib.crc32(w.encode()) % 50000 + 1 for w in text.split()]

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}


def load_tokenizer(spec: str):
    """"hashword" = HashWordTokenizer; otherwise a local tokenizer directory for transformers.AutoTokenizer."""
    if spec == "hashword":
        return HashWordTokenizer()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(spec)


def _has_chat(tok) -> bool:
    if getattr(tok, "chat_template", None):
        return True
    from suc.data.sources import _model_encoder
    return _model_encoder(tok) is not None


def _chat(tok, msgs: list[dict], thinking: bool = False) -> str:
    """Model chat template (as suc.data.sources.render); a plain "### Role:" rendering when the tokenizer has
    none (base models such as Llama-2-7B). thinking: assistant messages carry `reasoning_content` (rendered by the
    template with thinking enabled; inline <think>...</think> in the fallback)."""
    if not _has_chat(tok):
        def body(m):
            r = m.get("reasoning_content")
            return f"<think>\n{r}\n</think>\n\n{m['content']}" if r else m["content"]
        return "\n\n".join(f"### {m['role'].capitalize()}:\n{body(m)}" for m in msgs)
    if not getattr(tok, "chat_template", None):        # checkpoint encoder (DeepSeek-V4 encoding/encoding_*.py)
        from suc.data.sources import _model_encoder
        if thinking:                                    # keep the reasoning of every assistant turn
            return _model_encoder(tok)(msgs, thinking_mode="thinking", drop_thinking=False,
                                       add_default_bos_token=False)
        return _model_encoder(tok)(msgs, thinking_mode="chat", add_default_bos_token=False)
    if thinking:
        return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=True)
    try:
        return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False)


def render(src, rec: dict, tok) -> str:
    """Document text of a record; same conventions as suc.data.sources.render (plain / qa / chat) plus
    "messages" (multi-turn chat). Works for QatSource and suc.data.sources.SourceSpec."""
    if src.template == "messages":
        turns = rec.get(src.text_fields[0]) or []
        msgs = [{"role": str(m.get("role")), "content": str(m.get("content") or "")} for m in turns
                if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")]
        if not any(m["content"].strip() for m in msgs):
            return ""
        return _chat(tok, msgs)
    if src.template in ("sharegpt", "sharegpt_think"):
        think = src.template == "sharegpt_think"
        msgs = _sharegpt(rec.get(src.text_fields[0]), think=think)
        return _chat(tok, msgs, thinking=think) if msgs else ""
    if src.template == "glaive":
        msgs = _glaive(_as_text(rec.get(src.text_fields[0])), _as_text(rec.get(src.text_fields[1])))
        return _chat(tok, msgs) if msgs else ""
    vals = [_as_text(rec.get(f)) for f in src.text_fields]
    if src.template == "plain":
        return "\n\n".join(v for v in vals if v)
    if src.template == "qa":
        return f"Question: {vals[0]}\nAnswer: {vals[1]}" if (vals[0] or vals[1]) else ""
    if src.template == "chat":
        if not any(vals):
            return ""
        return _chat(tok, [{"role": "user", "content": "\n\n".join(v for v in vals[:-1] if v)},
                           {"role": "assistant", "content": vals[-1]}])
    raise ValueError(f"unknown template {src.template!r}")


_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
          "tool": "tool", "function": "tool", "observation": "tool"}


def _sharegpt(turns, think: bool = False) -> list[dict]:
    """ShareGPT turns [{from, value}] -> chat messages (system / user / assistant / tool). think: OpenThoughts
    markers -> <think>...</think> + solution (the reasoning kept in the assistant message)."""
    if isinstance(turns, str):
        try:
            turns = json.loads(turns)
        except ValueError:
            return []
    msgs = []
    for t in turns or []:
        if not isinstance(t, dict):
            continue
        role = _ROLES.get(str(t.get("from", t.get("role", ""))).lower())
        content = str(t.get("value", t.get("content", "")) or "")
        if role is None:
            continue
        if think and role == "assistant" and "<|end_of_thought|>" in content:
            thought, _, sol = content.partition("<|end_of_thought|>")
            thought = thought.replace("<|begin_of_thought|>", "").strip()
            sol = sol.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
            msgs.append({"role": role, "content": sol, "reasoning_content": thought})
            continue
        msgs.append({"role": role, "content": content})
    if not any(m["role"] == "assistant" and m["content"].strip() for m in msgs):
        return []
    return msgs


def _glaive(system: str, chat: str) -> list[dict]:
    """glaive-function-calling-v2 record ("SYSTEM: ...", "USER: ... ASSISTANT: ... FUNCTION RESPONSE: ...") ->
    chat messages; the function-call / response JSON is kept verbatim."""
    import re
    msgs = []
    sysm = system.strip()
    if sysm.startswith("SYSTEM:"):
        sysm = sysm[len("SYSTEM:"):].strip()
    if sysm:
        msgs.append({"role": "system", "content": sysm})
    parts = re.split(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)", chat)
    role_of = {"USER:": "user", "ASSISTANT:": "assistant", "FUNCTION RESPONSE:": "tool"}
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.replace("<|endoftext|>", "").strip()
        if body:
            msgs.append({"role": role_of[tag], "content": body})
    if not any(m["role"] == "assistant" for m in msgs):
        return []
    return msgs


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def doc_key(text: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(normalize(text).encode("utf-8")).digest()[:8], "little"))


# ---------------------------------------------------------------- n-gram hashing

def ngram_positions(tokens: np.ndarray, starts: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Hashes of every n-gram that lies inside one segment of a concatenated token stream, and the segment index
    of each. `starts` = segment start offsets (sorted, starts[0] == 0). Same polynomial as
    suc.data.calibration._ngram_hashes (h = h * P + tok + 1)."""
    L = len(tokens) - n + 1
    if L <= 0:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    t = tokens.astype(np.uint64) + np.uint64(1)
    h = np.zeros(L, np.uint64)
    for j in range(n):
        h = h * _P64 + t[j:j + L]
    seg = np.searchsorted(starts, np.arange(len(tokens)), side="right") - 1
    ok = seg[:L] == seg[n - 1:]
    return h[ok], seg[:L][ok]


def member(sorted_set: np.ndarray, h: np.ndarray) -> np.ndarray:
    if len(sorted_set) == 0 or len(h) == 0:
        return np.zeros(len(h), bool)
    idx = np.searchsorted(sorted_set, h)
    np.minimum(idx, len(sorted_set) - 1, out=idx)
    return sorted_set[idx] == h


# ---------------------------------------------------------------- forbidden texts

_WT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
_MATH500 = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl")
_GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
_HEP = ("evalplus/humanevalplus", "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
        "data/test-00000-of-00001-5973903632b82d40.parquet")
_MBPP = ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
         "data/test-00000-of-00001-d5781c9c51e02795.parquet")
_MPLE = ("nuprl/MultiPL-E", "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2", ("cpp", "go", "java", "js", "rs"))
_PG19 = ("emozilla/pg19-test", "c5e39bf32e33f9111323aa68d7d9000d22722035",
         "data/test-00000-of-00001-29a571947c0b5ccc.parquet")
# (group, label, text, problem statement or None)
ForbiddenItem = tuple[str, str, str, "str | None"]


def _pieces(text: str, size: int = 50_000) -> list[str]:
    """Split a long text at line breaks into pieces of ~size chars (n-grams across a cut are not hashed)."""
    out, cur, n = [], [], 0
    for line in text.split("\n"):
        cur.append(line)
        n += len(line) + 1
        if n >= size:
            out.append("\n".join(cur))
            cur, n = [], 0
    if cur:
        out.append("\n".join(cur))
    return out


def default_forbidden_texts(tok, repo_root: str | Path = ".") -> tuple[list[ForbiddenItem], dict]:
    """Every text the QAT corpus must be disjoint from, and their provenance (file sha256, item counts)."""
    from huggingface_hub import hf_hub_download

    from suc.config import CALIB_MIX_V3
    from suc.data.sources import load_source, sources_for

    items: list[ForbiddenItem] = []
    prov: dict = {}

    def dl(repo, rev, fn):
        p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, revision=rev)
        return p, {"repo": repo, "revision": rev, "file": fn, "sha256": sha256_file(p)}

    def rows(p, cols=None):
        return list(_iter_file(p, "jsonl" if p.endswith(".jsonl") else "parquet", cols)) if cols else \
            [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

    for name, spec in sources_for(CALIB_MIX_V3).items():          # calibration + validation + OOD sources
        recs, sha = load_source(spec)
        group = "ood" if spec.domain == "ood" else "calibration"
        n0 = len(items)
        items += [(group, name, t, None) for t in (render(spec, r, tok) for r in recs) if t]
        prov[name] = {"group": group, "repo": spec.repo_id, "revision": spec.revision, "file": spec.filename,
                      "sha256": sha, "docs": len(items) - n0}
    for split in ("train", "validation", "test"):                  # WikiText-2, every split
        p, info = dl("Salesforce/wikitext", _WT_REV, f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
        text = "\n\n".join(r["text"] for r in rows(p, ["text"]))
        pcs = _pieces(text)
        items += [("wikitext2", f"wikitext2/{split}", t, None) for t in pcs]
        prov[f"wikitext2_{split}"] = {"group": "wikitext2", **info, "docs": len(pcs)}
    for path in sorted(Path(repo_root, "experiments", "eval").glob("*.json")):   # committed eval suites
        if path.name == "calibration_disjointness.json":
            continue
        raw = path.read_bytes()
        d = json.loads(raw)
        cases = d.get("cases") if isinstance(d, dict) else None
        if not cases:
            continue
        for c in cases:
            q = _as_text(c.get("question"))
            ch = c.get("choices")
            ch = "\n".join(map(str, ch.values() if isinstance(ch, dict) else ch)) if ch else ""
            items.append(("eval", f"{path.stem}:{c.get('id')}", "\n".join(x for x in (q, ch, _as_text(c.get("answer")))
                                                                           if x), q or None))
        prov[f"suite/{path.name}"] = {"group": "eval", "sha256": hashlib.sha256(raw).hexdigest(), "docs": len(cases)}
    p, info = dl(*_MATH500)
    rs = rows(p)
    items += [("eval", f"math500/{r['unique_id']}", f"{r['problem']}\n{r['solution']}", r["problem"]) for r in rs]
    prov["math500"] = {"group": "eval", **info, "docs": len(rs)}
    from suc.data.sources import _MATH_REV, MATH_SUBJECTS
    for sub in MATH_SUBJECTS:                                      # the whole MATH test split (MATH-500 superset)
        p, info = dl("EleutherAI/hendrycks_math", _MATH_REV, f"{sub}/test-00000-of-00001.parquet")
        rs = rows(p, ["problem", "solution"])
        items += [("eval", f"math_test/{sub}/{i}", f"{r['problem']}\n{r['solution']}", r["problem"])
                  for i, r in enumerate(rs)]
        prov[f"math_test_{sub}"] = {"group": "eval", **info, "docs": len(rs)}
    for cfgname in ("main", "socratic"):
        p, info = dl("openai/gsm8k", _GSM_REV, f"{cfgname}/test-00000-of-00001.parquet")
        rs = rows(p, ["question", "answer"])
        items += [("eval", f"gsm8k_test/{cfgname}/{i}", f"{r['question']}\n{r['answer']}", r["question"])
                  for i, r in enumerate(rs)]
        prov[f"gsm8k_test_{cfgname}"] = {"group": "eval", **info, "docs": len(rs)}
    p, info = dl(*_HEP)
    rs = rows(p, ["task_id", "prompt", "canonical_solution", "test"])
    items += [("eval", r["task_id"], f"{r['prompt']}{r['canonical_solution']}\n{r['test']}", r["prompt"]) for r in rs]
    prov["humanevalplus"] = {"group": "eval", **info, "docs": len(rs)}
    p, info = dl(*_MBPP)
    rs = rows(p, ["task_id", "prompt", "code", "test", "test_list"])
    items += [("eval", f"mbppplus/{r['task_id']}", "\n".join([r["prompt"], r["code"], _as_text(r["test_list"]),
                                                            r["test"] or ""]), r["prompt"]) for r in rs]
    prov["mbppplus"] = {"group": "eval", **info, "docs": len(rs)}
    repo, rev, langs = _MPLE
    for lang in langs:
        p, info = dl(repo, rev, f"humaneval-{lang}/test-00000-of-00001.parquet")
        rs = rows(p, ["name", "prompt", "tests"])
        items += [("eval", f"multipl-e/{lang}/{r['name']}", f"{r['prompt']}\n{r['tests']}", r["prompt"]) for r in rs]
        prov[f"multipl_e_{lang}"] = {"group": "eval", **info, "docs": len(rs)}
    p, info = dl(*_PG19)
    n0 = len(items)
    for r in rows(p, ["short_book_title", "text"]):
        items += [("pg19", f"pg19/{r['short_book_title']}", t, None) for t in _pieces(r["text"])]
    prov["pg19_test"] = {"group": "pg19", **info, "docs": len(items) - n0}
    return items, prov


# ---------------------------------------------------------------- worker processes

_W: dict = {}


def _init_worker(tok_spec: str, forbidden_dir: str | None, n: int, n13: int, mod: int) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _W.clear()
    _W.update(tok=load_tokenizer(tok_spec), n=n, n13=n13, mod=mod, sets={})
    if forbidden_dir:
        for g in (*GROUPS32, EVAL_GROUP, "eval13", *EXACT_GROUPS):
            f = Path(forbidden_dir) / f"{g}.npy"
            if g in (*GROUPS32, "eval13", "exact") or f.exists():
                _W["sets"][g] = np.load(f, mmap_mode="r")


def _encode(texts: list[str]) -> list[list[int]]:
    tok = _W["tok"]
    if hasattr(tok, "__call__") and not isinstance(tok, HashWordTokenizer):
        return tok(texts, add_special_tokens=False)["input_ids"]
    return [tok.encode(t, add_special_tokens=False) for t in texts]


def _concat(ids: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.fromiter((len(x) for x in ids), np.int64, len(ids))
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]) if len(ids) else np.zeros(0, np.int64)
    toks = np.fromiter((t for x in ids for t in x), np.int64, int(lens.sum()))
    return toks, starts


def _forbidden_task(batch: list[ForbiddenItem]) -> dict:
    """Hash a batch of forbidden texts: {group: unique n-gram hashes}, eval13 hashes, exact keys, token counts."""
    n, n13 = _W["n"], _W["n13"]
    ids = _encode([t for _, _, t, _ in batch])
    out: dict = {"tokens": Counter(), "short": Counter()}
    toks, starts = _concat(ids)
    h, seg = ngram_positions(toks, starts, n)
    groups = np.array([g for g, _, _, _ in batch])
    for g in set(groups.tolist()):
        out[g] = np.unique(h[groups[seg] == g])
    for (g, _, _, _), x in zip(batch, ids):
        out["tokens"][g] += len(x)
        out["short"][g] += len(x) < n
    st = [s for _, _, _, s in batch if s]
    if st:
        sids = _encode(st)
        t2, s2 = _concat(sids)
        out["eval13"] = np.unique(ngram_positions(t2, s2, n13)[0])
        out["short"]["eval13"] += sum(len(x) < n13 for x in sids)
    out["exact"] = np.unique(np.array([doc_key(t) for _, _, t, _ in batch], np.uint64))
    return out


def _doc_task(src: QatSource, recs: list[dict]) -> dict:
    """Render, tokenize and filter one chunk. Returns kept documents (tokens concatenated, offsets, keys, sampled
    hashes for near-dup) and the removal counts."""
    tok, n, n13, mod, sets = _W["tok"], _W["n"], _W["n13"], _W["mod"], _W["sets"]
    stats = Counter(records=len(recs))
    subs = Counter()
    texts, sub_of = [], []
    if src.format == "generated":
        from suc.data.logic_puzzles import generate
        recs = [{**generate(*r["_gen"]), "_sub": ""} for r in recs]
        for r in recs:
            r["_sub"] = r["kind"]
    for r in recs:
        t = render(src, r, tok)
        if not t.strip():
            stats["empty"] += 1
            continue
        texts.append(t)
        sub_of.append(r.get("_sub", ""))
    ids = _encode(texts)
    if src.min_tokens or src.max_tokens or src.cut_tokens:
        lens0 = [len(x) for x in ids]
        ok = [(not src.min_tokens or n >= src.min_tokens) and (not src.max_tokens or n <= src.max_tokens)
              for n in lens0]
        stats["length_filtered"] = ok.count(False)
        texts = [t for t, k in zip(texts, ok) if k]
        sub_of = [x for x, k in zip(sub_of, ok) if k]
        ids = [x[:src.cut_tokens] if src.cut_tokens else x for x, k in zip(ids, ok) if k]
        stats["cut"] = sum(1 for n, k in zip(lens0, ok) if k and src.cut_tokens and n > src.cut_tokens)
    eos = getattr(tok, "eos_token_id", None)
    # hash each document followed by the eos that packing puts after it: n-grams ending in that eos are in the rows
    toks, starts = _concat([list(x) + [eos] for x in ids] if eos is not None else ids)
    nd = len(texts)
    drop = np.zeros(nd, bool)
    keys = np.array([doc_key(t) for t in texts], np.uint64)
    ex = np.zeros(nd, bool)
    for g in EXACT_GROUPS:
        ex |= member(sets.get(g, np.zeros(0, np.uint64)), keys)
    stats["exact_forbidden"] = int(ex.sum())
    drop |= ex
    h, seg = ngram_positions(toks, starts, n)
    for g in (*GROUPS32, EVAL_GROUP):
        if g not in sets:
            continue
        hit = np.zeros(nd, bool)
        hs = member(sets.get(g, np.zeros(0, np.uint64)), h)
        hit[np.unique(seg[hs])] = True
        stats[f"hit_{g}"] = int(hit.sum())          # documents hitting this set (sets may overlap)
        drop |= hit
    h13, seg13 = ngram_positions(toks, starts, n13)
    hit = np.zeros(nd, bool)
    hit[np.unique(seg13[member(sets.get("eval13", np.zeros(0, np.uint64)), h13)])] = True
    stats["hit_eval13"] = int(hit.sum())
    drop |= hit
    stats["dropped_forbidden"] = int(drop.sum())
    keep = np.flatnonzero(~drop)
    stats["kept"] = len(keep)
    lens = np.array([len(x) for x in ids], np.int64)
    stats["kept_tokens"] = int(lens[keep].sum()) + len(keep)          # + one eos per document
    for i in keep:
        subs[sub_of[i]] += 1
    kt = [np.asarray(ids[i], np.int32) for i in keep]
    samp = (h % np.uint64(mod)) == 0
    hs, ss = h[samp], seg[samp]
    remap = -np.ones(nd, np.int64)
    remap[keep] = np.arange(len(keep))
    m = remap[ss] >= 0
    hs, ss = hs[m], remap[ss[m]]
    order = np.lexsort((hs, ss))
    hs, ss = hs[order], ss[order]
    first = np.ones(len(hs), bool)
    first[1:] = (hs[1:] != hs[:-1]) | (ss[1:] != ss[:-1])
    hs, ss = hs[first], ss[first]
    return {"tokens": np.concatenate(kt) if kt else np.zeros(0, np.int32),
            "lens": lens[keep].astype(np.int64), "keys": keys[keep],
            "samp": hs, "samp_doc": ss.astype(np.int64), "stats": dict(stats), "subs": dict(subs)}


# ---------------------------------------------------------------- stages

def _log(msg: str) -> None:
    print(f"[qat-corpus {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _ordered_map(ex, fn, args_iter: Iterable[tuple], inflight: int) -> Iterator:
    """Results of fn(*args) in submission order, at most `inflight` pending (backpressure on the reader)."""
    if ex is None:
        for a in args_iter:
            yield fn(*a)
        return
    q: deque = deque()
    for a in args_iter:
        q.append(ex.submit(fn, *a))
        if len(q) >= inflight:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _fp(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def build_forbidden(fdir: Path, items: list[ForbiddenItem], prov: dict, ex, workers: int, fingerprint: str) -> dict:
    done = fdir / "done.json"
    if done.exists() and json.loads(done.read_text()).get("fingerprint") == fingerprint:
        return json.loads(done.read_text())
    fdir.mkdir(parents=True, exist_ok=True)
    batches, cur, size = [], [], 0
    for it in items:
        cur.append(it)
        size += len(it[2])
        if size >= 1_000_000 or len(cur) >= 512:
            batches.append(cur)
            cur, size = [], 0
    if cur:
        batches.append(cur)
    acc: dict[str, list[np.ndarray]] = {g: [] for g in (*GROUPS32, "eval13", "exact")}
    tokens, short = Counter(), Counter()
    for out in _ordered_map(ex, _forbidden_task, ((b,) for b in batches), 2 * workers):
        tokens.update(out.pop("tokens"))
        short.update(out.pop("short"))
        for g, a in out.items():
            acc[g].append(a)
    groups = {}
    for g, arrs in acc.items():
        u = np.unique(np.concatenate(arrs)) if arrs else np.zeros(0, np.uint64)
        _atomic_npy(fdir / f"{g}.npy", u.astype(np.uint64))
        groups[g] = {"unique_hashes": int(len(u)), "tokens": int(tokens.get(g, 0)),
                     "docs_shorter_than_n": int(short.get(g, 0))}
    for g in GROUPS32:
        groups[g]["docs"] = sum(1 for it in items if it[0] == g)
    groups["eval13"]["docs"] = sum(1 for it in items if it[3])
    groups["exact"]["docs"] = len(items)
    _log("forbidden sets: " + ", ".join(f"{g} {v['unique_hashes']}" for g, v in groups.items()))
    rec = {"fingerprint": fingerprint, "groups": groups, "sources": prov}
    _atomic_json(done, rec)
    return rec


def _chunks(src: QatSource, size: int, skip: int, file_hashes: dict) -> Iterator[tuple[int, list[dict]]]:
    it = iter_records(src, file_hashes)
    for _ in range(skip * size):
        if next(it, None) is None:
            return
    idx, cur = skip, []
    for r in it:
        cur.append(r)
        if len(cur) == size:
            yield idx, cur
            idx, cur = idx + 1, []
    if cur:
        yield idx, cur


def build_source(sdir: Path, src: QatSource, budget_tokens: int, chunk_records: int, ex, workers: int,
                 fingerprint: str) -> dict:
    """Collect chunks of `src` until the kept tokens reach budget_tokens (resumes after the last written chunk)."""
    sdir.mkdir(parents=True, exist_ok=True)
    meta_p = sdir / "stage.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"fingerprint": fingerprint, "files": {},
                                                                     "exhausted": False}
    if meta["fingerprint"] != fingerprint:
        raise RuntimeError(f"{sdir}: written by a different source / tokenizer / forbidden set; delete it to rebuild")
    stats = []
    while (sdir / f"chunk_{len(stats):06d}.json").exists() and (sdir / f"chunk_{len(stats):06d}.npz").exists():
        stats.append(json.loads((sdir / f"chunk_{len(stats):06d}.json").read_text()))
    cum = sum(s["stats"]["kept_tokens"] for s in stats)
    if cum < budget_tokens and not meta["exhausted"]:
        light = dataclasses.replace(src, inline_records=None)
        files: dict = {}
        reached = False
        gen = ((light, recs) for _, recs in _chunks(src, chunk_records, len(stats), files))
        for out in _ordered_map(ex, _doc_task, gen, 2 * workers):
            i = len(stats)
            tmp = sdir / f"chunk_{i:06d}.tmp.npz"
            np.savez(tmp, tokens=out["tokens"], lens=out["lens"], keys=out["keys"], samp=out["samp"],
                     samp_doc=out["samp_doc"])
            os.replace(tmp, sdir / f"chunk_{i:06d}.npz")
            s = {"stats": out["stats"], "subs": out["subs"]}
            _atomic_json(sdir / f"chunk_{i:06d}.json", s)
            stats.append(s)
            cum += out["stats"]["kept_tokens"]
            if i % 20 == 0:
                _log(f"{src.name}: chunk {i}, {cum / 1e6:.1f} / {budget_tokens / 1e6:.1f} M tokens")
            if cum >= budget_tokens:
                reached = True
                break
        meta["files"].update(files)
        meta["exhausted"] = not reached
        _atomic_json(meta_p, meta)
    tot, subs = Counter(), Counter()
    for s in stats:
        tot.update(s["stats"])
        subs.update(s["subs"])
    return {"chunks": len(stats), "stats": dict(tot), "subs": dict(subs), "exhausted": meta["exhausted"],
            "files": meta["files"]}


def _load_docs(sdir: Path, n_chunks: int) -> Iterator[tuple[np.ndarray, int, np.ndarray]]:
    """(tokens, key, sampled hashes) per kept document, in chunk order."""
    for i in range(n_chunks):
        z = np.load(sdir / f"chunk_{i:06d}.npz")
        toks, lens, keys, samp, sd = z["tokens"], z["lens"], z["keys"], z["samp"], z["samp_doc"]
        offs = np.concatenate([[0], np.cumsum(lens)])
        cut = np.searchsorted(sd, np.arange(len(lens) + 1))
        for j in range(len(lens)):
            yield toks[offs[j]:offs[j + 1]], int(keys[j]), samp[cut[j]:cut[j + 1]]


HIST_EDGES = (0, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def length_histogram(lengths) -> dict:
    """Document-length histogram (tokens): {"<lo>-<hi>": count}, last bin open."""
    a = np.asarray(list(lengths), np.int64)
    edges = list(HIST_EDGES) + [np.iinfo(np.int64).max]
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        out[f"{lo}-{hi - 1}" if hi != edges[-1] else f">={lo}"] = int(((a >= lo) & (a < hi)).sum())
    return out


def pack(docs: list[np.ndarray], order, n_rows: int, L: int, eos: int, aligned: bool
         ) -> tuple[np.ndarray | None, int, list[int]]:
    """n_rows x L rows from docs taken in `order`, each followed by eos. aligned=False: one concatenated stream cut
    into rows (calibration convention). aligned=True: every row starts at a document start; documents are appended
    while they fit and the last one is cut at the row end (its remainder dropped). Returns (rows or None when the
    documents run out, shortfall tokens, lengths of the documents used)."""
    need = n_rows * L
    used: list[int] = []
    if not aligned:
        buf, have = [], 0
        for i in order:
            if have >= need:
                break
            buf += [docs[i], np.array([eos], np.int32)]
            have += len(docs[i]) + 1
            used.append(len(docs[i]))
        if have < need:
            return None, need - have, used
        return np.concatenate(buf)[:need].reshape(n_rows, L).astype(np.int32), 0, used
    out = np.empty((n_rows, L), np.int32)
    it = iter(order)
    for r in range(n_rows):
        fill = 0
        while fill < L:
            i = next(it, None)
            if i is None:
                return None, (n_rows - r) * L - fill, used
            d = np.concatenate([docs[i], np.array([eos], np.int32)])
            k = min(len(d), L - fill)
            out[r, fill:fill + k] = d[:k]
            fill += k
            used.append(len(docs[i]))
    return out, 0, used


def dedup_and_pack(root: Path, sources: list[QatSource], src_info: dict, quotas: dict[str, int],
                   row_len: dict[str, int], aligned: dict[str, bool], c, seed: int, eos: int, tag: str = "qat",
                   subdir: str = "sources") -> tuple[dict[str, np.ndarray] | None, dict, dict[str, int], dict]:
    """Exact / near dedup over all `sources` (in order), then per-domain packing (quotas[d] rows of row_len[d]).
    Returns (rows per domain or None, per-source dedup stats, shortfall tokens per domain, per-domain info:
    used-document length histogram, documents used, used tokens per document (for hashing))."""
    from suc.data.calibration import _rng

    seen_keys: set[int] = set()
    seen_samp: set[int] = set()
    dstats: dict[str, Counter] = {}
    rows, short, info = {}, {}, {}
    for d in quotas:
        docs: list[np.ndarray] = []
        for s in (s for s in sources if s.domain == d):
            st = dstats[s.name] = Counter()
            for toks, key, samp in _load_docs(root / subdir / s.name, src_info[s.name]["chunks"]):
                if key in seen_keys:
                    st["exact_dup"] += 1
                    continue
                if len(samp) >= 4 and sum(int(x) in seen_samp for x in samp) >= c.dedup_threshold * len(samp):
                    st["near_dup"] += 1
                    continue
                seen_keys.add(key)
                seen_samp.update(int(x) for x in samp)
                docs.append(toks)
                st["kept_after_dedup"] += 1
        perm = _rng(seed, tag, d).permutation(len(docs))
        r, miss, used = pack(docs, perm, quotas[d], row_len[d], eos, aligned[d])
        if r is None:
            short[d] = miss
            continue
        rows[d] = r
        info[d] = {"docs_used": len(used), "doc_length_histogram": length_histogram(used),
                   "doc_tokens_mean": float(np.mean(used)) if used else 0.0,
                   "used_docs": [docs[i] for i in perm[:len(used)]]}
        for s in (s for s in sources if s.domain == d):
            dstats[s.name]["domain_docs_used"] = len(used)
    return (None if short else rows), {k: dict(v) for k, v in dstats.items()}, short, info


def _verify_task(path: str, seq_len: int) -> dict:
    a = np.load(path)
    flat = a.reshape(-1).astype(np.int64)
    starts = np.arange(0, len(flat), seq_len)
    out = {}
    for n, groups in ((_W["n"], (*GROUPS32, EVAL_GROUP)), (_W["n13"], ("eval13",))):
        h, seg = ngram_positions(flat, starts, n)
        for g in groups:
            if g not in _W["sets"]:
                continue
            m = member(_W["sets"][g], h)
            out[g] = {"ngrams": int(m.sum()), "rows": int(len(np.unique(seg[m])))}
    return out


# ---------------------------------------------------------------- driver

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "tokenizer.model",
                    "special_tokens_map.json", "chat_template.jinja", "added_tokens.json")


def resolve_tokenizer(cfg) -> tuple[str, str, str]:
    """(tokenizer spec for load_tokenizer, revision, sha256 over the tokenizer files)."""
    c = cfg.qat_corpus
    if c.tokenizer_spec:
        return c.tokenizer_spec, cfg.model.revision, hashlib.sha256(c.tokenizer_spec.encode()).hexdigest()
    if cfg.model.local_path:
        d, rev = Path(cfg.model.local_path), cfg.model.revision
        if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
            d = d / "tokenizer-compat"      # Qwen4: remote-code tiktoken tokenizer + the same BPE as a fast one
    else:
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(cfg.model.id, revision=cfg.model.revision,
                                   allow_patterns=list(_TOKENIZER_FILES) + ["config.json"]))
        rev = d.name if d.parent.name == "snapshots" else cfg.model.revision
    h = hashlib.sha256()
    for f in _TOKENIZER_FILES:
        if (d / f).exists():
            h.update(f.encode())
            h.update(bytes.fromhex(sha256_file(d / f)))
    return str(d), rev, h.hexdigest()


def _collect(root: Path, subdir: str, srcs: list[QatSource], quotas: dict, row_len: dict, aligned: dict, c, seed: int,
             eos: int, ex, workers: int, f_fp: str, tag: str, overshoot: float):
    """Per-source collection + dedup / packing, collecting more while a domain falls short (up to 8 rounds)."""
    budget = {}
    for s in srcs:
        k = sum(1 for x in srcs if x.domain == s.domain)
        budget[s.name] = int(math.ceil(quotas.get(s.domain, 0) * row_len.get(s.domain, c.seq_len) * overshoot / k))
    short: dict = {}
    for attempt in range(8):
        src_info = {}
        for s in srcs:
            s_fp = _fp(repr(s), f_fp, c.chunk_records, c.ngram_n, c.eval_ngram_n, c.dedup_sample_mod)
            src_info[s.name] = build_source(root / subdir / s.name, s, budget[s.name], c.chunk_records, ex, workers,
                                            s_fp)
        rows, dstats, short, info = dedup_and_pack(root, srcs, src_info, quotas, row_len, aligned, c, seed, eos,
                                                   tag=tag, subdir=subdir)
        if rows is not None:
            return rows, dstats, src_info, info
        _log(f"{subdir} round {attempt}: domains short {short}; collecting more")
        for d, miss in short.items():
            ds = [s for s in srcs if s.domain == d]
            if all(src_info[s.name]["exhausted"] for s in ds):
                raise RuntimeError(f"qat_corpus: domain {d!r} short by {miss} tokens and its sources are exhausted "
                                   f"({[s.name for s in ds]}; add files or lower the size)")
            for s in ds:
                if not src_info[s.name]["exhausted"]:
                    budget[s.name] = int(budget[s.name] * 1.5) + miss
    raise RuntimeError(f"qat_corpus: domains still short after 8 rounds: {short}")


def _write_shards(sdir: Path, rows: dict[str, np.ndarray], doms: list[str], shard_rows: int, perm_rng) -> list[dict]:
    allrows = np.concatenate([rows[d] for d in doms])
    dom_idx = np.concatenate([np.full(len(rows[d]), i, np.uint8) for i, d in enumerate(doms)])
    perm = perm_rng.permutation(len(allrows))
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    shards = []
    for i in range(0, len(perm), shard_rows):
        p = perm[i:i + shard_rows]
        f, fd = sdir / f"shard_{i // shard_rows:05d}.npy", sdir / f"shard_{i // shard_rows:05d}_domains.npy"
        _atomic_npy(f, allrows[p].astype(np.int32))
        _atomic_npy(fd, dom_idx[p])
        cnt = Counter(doms[j] for j in dom_idx[p].tolist())
        shards.append({"file": f.name, "sha256": sha256_file(f), "domains_file": fd.name,
                       "domains_sha256": sha256_file(fd), "rows": int(len(p)),
                       "rows_per_domain": {d: cnt.get(d, 0) for d in doms}})
    return shards


def _eval_group(fdir: Path, docs: list[np.ndarray], keys: list[int], n: int, min_docs: int, eos: int) -> dict:
    """domain_eval hash set: the n-grams of the eval documents (used tokens), minus template n-grams that occur in
    >= min_docs distinct eval documents (chat scaffolding, system prompts, puzzle phrasing); exact keys too."""
    per_doc = [np.unique(ngram_positions(np.append(d.astype(np.int64), eos), np.zeros(1, np.int64), n)[0])
               for d in docs]
    allh = np.concatenate(per_doc) if per_doc else np.zeros(0, np.uint64)
    u, cnt = np.unique(allh, return_counts=True)
    keep = u[cnt < min_docs]
    _atomic_npy(fdir / f"{EVAL_GROUP}.npy", keep.astype(np.uint64))
    _atomic_npy(fdir / "domain_eval_exact.npy", np.unique(np.array(keys, np.uint64)))
    return {"unique_hashes": int(len(keep)), "template_hashes_exempt": int((cnt >= min_docs).sum()),
            "template_min_docs": min_docs, "docs": len(docs)}


def build_eval_set(root: Path, srcs: list[QatSource], c, seed: int, eos: int, ex, workers: int, f_fp: str,
                   fdir: Path) -> dict:
    """Held-out per-domain eval set: eval_rows[d] rows of eval_row_len[d] tokens per eval domain from the eval
    sources (filtered against every base forbidden set, deduplicated), document-aligned rows, written to
    domain_eval/<domain>.npy; then the domain_eval forbidden group the corpus is filtered against."""
    quotas = dict(c.eval_rows)
    row_len = {d: int(c.eval_row_len[d]) for d in quotas}
    rows, dstats, src_info, info = _collect(root, "eval_sources", [s for s in srcs if s.domain in quotas], quotas,
                                            row_len, dict.fromkeys(quotas, True), c, seed, eos, ex, workers, f_fp,
                                            "qat-eval", 1.5)
    edir = root / "domain_eval"
    edir.mkdir(parents=True, exist_ok=True)
    domains, docs, keys = {}, [], []
    for d in quotas:
        f = edir / f"{d}.npy"
        _atomic_npy(f, rows[d])
        used = info[d].pop("used_docs")
        docs += [u[: row_len[d]] for u in used]
        dig = hashlib.sha256()
        for u in used:
            k = doc_key_tokens(u)
            keys.append(k)
            dig.update(int(k).to_bytes(8, "little"))
        domains[d] = {"file": f.name, "sha256": sha256_file(f), "rows": int(rows[d].shape[0]), "row_len": row_len[d],
                      "tokens": int(rows[d].size), **info[d], "doc_keys_sha256": dig.hexdigest(),
                      "sources": [s.name for s in srcs if s.domain == d]}
    group = _eval_group(fdir, docs, keys, c.ngram_n, c.eval_boilerplate_docs, eos)
    per_source = {s.name: {"domain": s.domain, "repo": s.repo_id, "revision": s.revision, "license": s.license,
                           "files_read": src_info[s.name]["files"], "filter": src_info[s.name]["stats"],
                           "dedup": dstats.get(s.name, {})} for s in srcs if s.name in src_info}
    man = {"partition": "qat_domain_eval", "dtype": "int32", "eos_token_id": eos, "domains": domains,
           "dataset_hash": _fp("qat_domain_eval", [(v["file"], v["sha256"]) for v in domains.values()])}
    _atomic_json(edir / "manifest.json", man)
    _log("eval set: " + ", ".join(f"{d} {v['rows']}x{v['row_len']}" for d, v in domains.items())
         + f"; domain_eval {group['unique_hashes']} hashes ({group['template_hashes_exempt']} template exempt)")
    return {"manifest": man, "group": group, "sources": per_source}


def doc_key_tokens(toks: np.ndarray) -> int:
    return int.from_bytes(hashlib.sha256(np.asarray(toks, np.int64).tobytes()).digest()[:8], "little")


def run_qat_corpus(config_path: str | Path, *, sources: Iterable[QatSource] | None = None,
                   eval_sources: Iterable[QatSource] | None = None, forbidden: Callable | None = None,
                   repo_root: str | Path = ".") -> Path:
    """Build (or resume) the QAT corpus of a config; write the result JSON; return its path.
    `sources` / `eval_sources` / `forbidden(tokenizer) -> (items, provenance)` can be injected (tests)."""
    from suc.config import config_hash, config_to_dict, load_qat_corpus_config
    from suc.data.calibration import _quotas, _rng
    from suc.provenance import run_metadata, write_result

    t_start = time.perf_counter()
    cfg = load_qat_corpus_config(config_path)
    c = cfg.qat_corpus
    v2 = c.sources == "v2"
    srcs = [s for s in (sources if sources is not None else (QAT_SOURCES_V2 if v2 else QAT_SOURCES))
            if s.domain in c.mix]
    esrcs = [s for s in (eval_sources if eval_sources is not None else EVAL_SOURCES_V2) if s.domain in c.eval_rows]
    missing = sorted(set(c.mix) - {s.domain for s in srcs}) + sorted(set(c.eval_rows) - {s.domain for s in esrcs})
    if missing:
        raise ValueError(f"qat_corpus: no source for domain(s) {missing}")
    workers = c.workers or os.cpu_count() or 1
    tok_spec, tok_rev, tok_hash = resolve_tokenizer(cfg)
    tok = load_tokenizer(tok_spec)
    eos = tok.eos_token_id
    if eos is None:
        raise ValueError("tokenizer has no eos_token_id")
    root = Path(c.artifact_dir) / cfg.name
    root.mkdir(parents=True, exist_ok=True)
    timings = {}

    def pool(fdir):
        if workers <= 1:
            _init_worker(tok_spec, fdir, c.ngram_n, c.eval_ngram_n, c.dedup_sample_mod)
            return None
        import multiprocessing as mp
        return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                   initargs=(tok_spec, fdir, c.ngram_n, c.eval_ngram_n, c.dedup_sample_mod))

    # 1. forbidden n-gram sets
    t0 = time.perf_counter()
    _log(f"{cfg.name}: {workers} workers, tokenizer {tok_spec}")
    items, prov = (forbidden or (lambda t: default_forbidden_texts(t, repo_root)))(tok)
    f_fp = _fp(FORBIDDEN_VERSION, tok_hash, c.ngram_n, c.eval_ngram_n, prov, len(items))
    fdir = root / "forbidden"
    ex = pool(None)
    try:
        frec = build_forbidden(fdir, items, prov, ex, workers, f_fp)
    finally:
        if ex is not None:
            ex.shutdown()
    del items
    timings["forbidden_s"] = round(time.perf_counter() - t0, 1)

    # 2. v2: held-out per-domain eval set, then its n-grams become a forbidden group
    ev = None
    if c.eval_rows:
        t0 = time.perf_counter()
        for f in (fdir / f"{EVAL_GROUP}.npy", fdir / "domain_eval_exact.npy"):
            f.unlink(missing_ok=True)
        ex = pool(str(fdir))
        try:
            ev = build_eval_set(root, esrcs, c, cfg.seed, eos, ex, workers, f_fp, fdir)
        finally:
            if ex is not None:
                ex.shutdown()
        f_fp = _fp(f_fp, ev["manifest"]["dataset_hash"], c.eval_boilerplate_docs)
        timings["eval_set_s"] = round(time.perf_counter() - t0, 1)

    # 3. per-source collection + dedup / packing
    t0 = time.perf_counter()
    doms = list(c.mix)
    row_len = {d: int(c.row_len.get(d, c.seq_len)) for d in doms}
    if len(set(row_len.values())) == 1:
        quotas = _quotas(c.mix, math.ceil(c.target_tokens / c.seq_len)) if row_len[doms[0]] == c.seq_len else \
            _quotas(c.mix, math.ceil(c.target_tokens / row_len[doms[0]]))
    else:
        quotas = {d: max(1, round(c.mix[d] * c.target_tokens / row_len[d])) for d in doms}
    aligned = {d: v2 and row_len[d] > c.seq_len for d in doms}
    ex = pool(str(fdir))
    try:
        rows, dstats, src_info, info = _collect(root, "sources", srcs, quotas, row_len, aligned, c, cfg.seed, eos, ex,
                                                workers, f_fp, "qat", c.overshoot)
        timings["collect_dedup_pack_s"] = round(time.perf_counter() - t0, 1)

        # 4. shards: one bucket per row length (v1: a single bucket written at the root, as before)
        t0 = time.perf_counter()
        lens = sorted(set(row_len.values()))
        buckets = []
        for L in lens:
            bd = [d for d in doms if row_len[d] == L]
            bdir = root if len(lens) == 1 else root / f"len{L}"
            rng = _rng(cfg.seed, "qat") if len(lens) == 1 else _rng(cfg.seed, "qat", f"len{L}")
            shards = _write_shards(bdir / "shards", {d: rows[d] for d in bd}, bd, c.shard_rows, rng)
            buckets.append({"dir": "." if bdir == root else bdir.name, "seq_len": L, "domains": bd, "shards": shards,
                            "rows": sum(s["rows"] for s in shards),
                            "dataset_hash": _fp("qat", L, [(s["file"], s["sha256"], s["rows"]) for s in shards])})
        del rows
        dataset_hash = buckets[0]["dataset_hash"] if len(buckets) == 1 else \
            _fp("qat-v2", [(b["seq_len"], b["dataset_hash"]) for b in buckets])
        timings["shards_s"] = round(time.perf_counter() - t0, 1)

        # 5. verification of the packed rows (and of the eval rows against the base sets)
        t0 = time.perf_counter()
        groups = (*GROUPS32, *((EVAL_GROUP,) if ev else ()), "eval13")
        ver = {g: {"ngrams": 0, "rows": 0} for g in groups}
        jobs = [(str((root / b["dir"] / "shards" / s["file"]).resolve()), b["seq_len"]) for b in buckets
                for s in b["shards"]]
        for out in _ordered_map(ex, _verify_task, jobs, 2 * workers):
            for g, v in out.items():
                ver[g]["ngrams"] += v["ngrams"]
                ver[g]["rows"] += v["rows"]
        ever = None
        if ev:
            ever = {g: {"ngrams": 0, "rows": 0} for g in (*GROUPS32, "eval13")}
            ejobs = [(str(root / "domain_eval" / v["file"]), v["row_len"]) for v in ev["manifest"]["domains"].values()]
            for out in _ordered_map(ex, _verify_task, ejobs, 2 * workers):
                for g, v in out.items():
                    if g in ever:
                        ever[g]["ngrams"] += v["ngrams"]
                        ever[g]["rows"] += v["rows"]
        timings["verify_s"] = round(time.perf_counter() - t0, 1)
    finally:
        if ex is not None:
            ex.shutdown(cancel_futures=True)
    _log(f"verification: corpus {ver}; eval set {ever}")
    if any(v["ngrams"] for v in ver.values()) or (ever and any(v["ngrams"] for v in ever.values())):
        raise RuntimeError(f"qat_corpus: packed rows still contain forbidden n-grams: {ver} / eval set {ever}")

    per_source = {}
    for s in srcs:
        si = src_info[s.name]
        per_source[s.name] = {"domain": s.domain, "repo": s.repo_id, "revision": s.revision, "license": s.license,
                              "template": s.template, "record_filter": [list(x) for x in s.record_filter],
                              "doc_tokens": {"min": s.min_tokens, "max": s.max_tokens, "cut": s.cut_tokens},
                              "files_read": si["files"], "chunks": si["chunks"], "filter": si["stats"],
                              "kept_by_" + (s.count_field or "source"): si["subs"], "dedup": dstats.get(s.name, {})}
    for d in info:
        info[d].pop("used_docs", None)
    tokenizer = {"id": cfg.model.id, "revision": tok_rev, "sha256": tok_hash, "eos_token_id": eos}
    for b in buckets:
        if b["dir"] != ".":
            _atomic_json(root / b["dir"] / "manifest.json",
                         {"partition": "qat", "seq_len": b["seq_len"], "rows": b["rows"],
                          "tokens": b["rows"] * b["seq_len"], "domains": b["domains"], "dtype": "int32",
                          "rows_per_domain": {d: quotas[d] for d in b["domains"]}, "tokenizer": tokenizer,
                          "shards": b["shards"], "dataset_hash": b["dataset_hash"]})
    tokens_per_domain = {d: quotas[d] * row_len[d] for d in doms}
    manifest = {"partition": "qat", "domains": doms, "dtype": "int32", "rows_per_domain": {d: quotas[d] for d in doms},
                "row_len": row_len, "tokens_per_domain": tokens_per_domain, "tokenizer": tokenizer,
                "dataset_hash": dataset_hash}
    if len(buckets) == 1:
        manifest.update(seq_len=buckets[0]["seq_len"], rows=buckets[0]["rows"],
                        tokens=buckets[0]["rows"] * buckets[0]["seq_len"], shards=buckets[0]["shards"])
        manifest.pop("row_len")
        manifest.pop("tokens_per_domain")
    else:
        manifest.update(tokens=sum(tokens_per_domain.values()), packing={d: "aligned" if aligned[d] else "stream"
                                                                         for d in doms},
                        buckets=[{k: b[k] for k in ("dir", "seq_len", "domains", "rows", "dataset_hash")}
                                 for b in buckets], doc_length_histogram={d: info[d]["doc_length_histogram"]
                                                                          for d in doms})
    _atomic_json(root / "manifest.json", manifest)
    timings["total_s"] = round(time.perf_counter() - t_start, 1)
    result = {
        "metadata": run_metadata(model=cfg.model.id, model_revision=tok_rev, model_hash=tok_hash,
                                 dataset_hash=dataset_hash, seed=cfg.seed, config_hash=config_hash(cfg),
                                 repo_dir=repo_root),
        "kind": "qat_corpus",
        "config": config_to_dict(cfg),
        "note": "model_hash = sha256 over the tokenizer files (the corpus depends on the tokenizer only)",
        "workers": workers,
        "artifact_dir": str(root),
        "manifest": manifest,
        "forbidden": {"ngram_n": c.ngram_n, "eval_ngram_n": c.eval_ngram_n, "groups": frec["groups"],
                      "sources": frec["sources"]},
        "sources": per_source,
        "verification": {"packed_rows_forbidden_hits": ver, "passed": True},
        "timings": timings,
    }
    if v2:
        result["domains"] = {d: {"rows": quotas[d], "row_len": row_len[d], "tokens": tokens_per_domain[d],
                                 "packing": "aligned" if aligned[d] else "stream", **info[d]} for d in doms}
    if ev:
        result["eval_set"] = {"dir": str(root / "domain_eval"), **ev}
        result["verification"]["eval_rows_forbidden_hits"] = ever
        result["forbidden"]["groups"][EVAL_GROUP] = ev["group"]
    path = write_result(result, cfg.output_dir, cfg.name)
    if not c.keep_intermediate:
        for sub in ("sources", "eval_sources"):
            shutil.rmtree(root / sub, ignore_errors=True)
        shutil.rmtree(fdir, ignore_errors=True)
    return path

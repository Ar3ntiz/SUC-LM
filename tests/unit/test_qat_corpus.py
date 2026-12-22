"""suc build-qat-corpus (suc.data.qat_corpus): tiny synthetic sources, toy tokenizer, no network."""
import json

import numpy as np
import pytest
import yaml

from suc.config import CALIB_MIX_V3, qat_corpus_config_from_dict
from suc.data import qat_corpus as qc
from suc.data.calibration import _ngram_hashes

DOMAINS = ("natural", "code", "math", "math_competition", "instruction")


def _doc(tag: str, i: int, words: int = 60) -> str:
    return " ".join(f"{tag}{i}w{j}" for j in range(words))


def _sources(n=400, extra=None):
    out = []
    for d in DOMAINS:
        recs = [{"text": _doc(d, i)} for i in range(n)]
        if extra and d in extra:
            recs = extra[d] + recs
        out.append(qc.QatSource(f"src_{d}", d, "local", "0", (), "jsonl", ("text",), inline_records=tuple(recs)))
    return out


FORBIDDEN_DOC = _doc("natural", 3)                     # an exact copy of a corpus document (calibration)
EVAL_PROMPT = " ".join(f"evalq{j}" for j in range(20))  # a short evaluation problem statement


def _forbidden(tok):
    items = [("calibration", "cal/0", FORBIDDEN_DOC, None),
             ("wikitext2", "wt/0", " ".join(_doc("code", 5).split()[10:50]), None),   # 40-word excerpt
             ("eval", "suite:1", EVAL_PROMPT + " answer 42", EVAL_PROMPT),
             ("ood", "ood/0", _doc("oodsrc", 0), None),
             ("pg19", "pg/0", _doc("book", 0), None)]
    return items, {"toy": {"docs": len(items)}}


def _cfg(tmp_path, name="qat_toy", **kw):
    c = {"target_tokens": 40 * 64, "seq_len": 64, "shard_rows": 16, "chunk_records": 50, "workers": 1,
         "tokenizer_spec": "hashword", "artifact_dir": str(tmp_path / "art"), **kw}
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump({"name": name, "model": {"id": "toy"}, "qat_corpus": c,
                                 "output_dir": str(tmp_path / "results")}))
    return p


def _run(tmp_path, sources=None, **kw):
    path = qc.run_qat_corpus(_cfg(tmp_path, **kw), sources=sources or _sources(), forbidden=_forbidden)
    return json.loads(path.read_text())


def _shards(res):
    root = res["artifact_dir"]
    return np.concatenate([np.load(f"{root}/shards/{s['file']}") for s in res["manifest"]["shards"]])


def test_config_defaults_and_validation():
    c = qat_corpus_config_from_dict({"name": "x", "model": {"id": "Qwen/Qwen3-0.6B"}}).qat_corpus
    assert c.mix == CALIB_MIX_V3 and c.seq_len == 2048 and c.target_tokens == 50_000_000 and c.ngram_n == 32
    with pytest.raises(ValueError):
        qat_corpus_config_from_dict({"name": "x", "model": {"id": "m"}, "qat_corpus": {"bogus": 1}})
    with pytest.raises(ValueError):
        qat_corpus_config_from_dict({"name": "x", "model": {"id": "m"}, "qat_corpus": {"mix": {"natural": 0.5}}})


def test_ngram_positions_match_calibration_hash_and_respect_segments():
    a = np.arange(1, 41, dtype=np.int64)
    b = np.arange(100, 130, dtype=np.int64)
    h, seg = qc.ngram_positions(np.concatenate([a, b]), np.array([0, 40]), 8)
    assert set(h.tolist()) == set(_ngram_hashes(a, 8).tolist()) | set(_ngram_hashes(b, 8).tolist())
    assert len(h) == (40 - 7) + (30 - 7) and set(seg.tolist()) == {0, 1}


def test_build_disjoint_shapes_and_removals(tmp_path):
    res = _run(tmp_path)
    m = res["manifest"]
    assert m["seq_len"] == 64 and m["rows"] == 40 and m["tokens"] == 40 * 64
    assert m["rows_per_domain"] == {"natural": 14, "code": 10, "math": 7, "math_competition": 1, "instruction": 8}
    rows = _shards(res)
    assert rows.shape == (40, 64) and rows.dtype == np.int32
    assert sum(s["rows"] for s in m["shards"]) == 40 and len(m["shards"]) == 3
    # removals counted per source and set
    assert res["sources"]["src_natural"]["filter"]["hit_calibration"] == 1
    assert res["sources"]["src_natural"]["filter"]["exact_forbidden"] == 1
    assert res["sources"]["src_code"]["filter"]["hit_wikitext2"] == 1
    assert res["verification"]["passed"] and all(v["ngrams"] == 0
                                                 for v in res["verification"]["packed_rows_forbidden_hits"].values())
    # independent check: no 32-gram of any forbidden text inside the packed rows
    tok = qc.HashWordTokenizer()
    corpus = _ngram_hashes(rows, 32)
    for _, _, text, _ in _forbidden(tok)[0]:
        ids = np.array(tok.encode(text))
        if len(ids) >= 32:
            assert np.intersect1d(corpus, _ngram_hashes(ids, 32)).size == 0
    for k in ("model", "model_hash", "git_commit", "dataset_hash", "seed", "runtime", "timestamp"):
        assert k in res["metadata"]
    # intermediates removed by default
    assert not (tmp_path / "art" / "qat_toy" / "sources").exists()


def test_eval13_and_dedup(tmp_path):
    contaminated = {"text": "intro words here " + EVAL_PROMPT[:200] + " and more filler words to pass"}
    dup = {"text": _doc("math", 7).upper()}                      # exact duplicate after normalization
    near = {"text": _doc("math", 8) + " tail"}                   # near duplicate of math doc 8
    extra = {"instruction": [contaminated], "math": [dup, near]}
    res = _run(tmp_path, sources=_sources(extra=extra), dedup_sample_mod=1)
    assert res["sources"]["src_instruction"]["filter"]["hit_eval13"] == 1
    d = res["sources"]["src_math"]["dedup"]
    assert d["exact_dup"] == 1 and d["near_dup"] == 1


def test_deterministic_across_workers(tmp_path):
    a = _run(tmp_path / "a")
    b = _run(tmp_path / "b", workers=2)
    assert a["manifest"]["dataset_hash"] == b["manifest"]["dataset_hash"]
    assert np.array_equal(_shards(a), _shards(b))


def test_resume_after_interruption(tmp_path, monkeypatch):
    full = _run(tmp_path / "ref", keep_intermediate=True)
    calls = {"n": 0}
    real = qc._doc_task

    def flaky(src, recs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return real(src, recs)

    monkeypatch.setattr(qc, "_doc_task", flaky)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "res", keep_intermediate=True)
    chunks = sorted((tmp_path / "res" / "art" / "qat_toy" / "sources").rglob("chunk_*.npz"))
    assert len(chunks) == 3
    monkeypatch.setattr(qc, "_doc_task", real)
    again = _run(tmp_path / "res", keep_intermediate=True)
    assert again["manifest"]["dataset_hash"] == full["manifest"]["dataset_hash"]


def test_short_domain_collects_more_then_fails_when_exhausted(tmp_path):
    dupes = {"natural": [{"text": _doc("dupe", 0)}] * 20}    # 20 exact copies: budget met before dedup only
    res = _run(tmp_path / "ok", sources=_sources(extra=dupes), overshoot=1.0, chunk_records=5)
    assert res["manifest"]["rows"] == 40 and res["sources"]["src_natural"]["dedup"]["exact_dup"] == 19
    assert res["sources"]["src_natural"]["chunks"] > 4
    srcs = _sources(n=5)
    with pytest.raises(RuntimeError, match="exhausted"):
        _run(tmp_path / "bad", sources=srcs)


def test_render_messages_and_fallback_chat():
    tok = qc.HashWordTokenizer()
    s = qc.QatSource("m", "instruction", "r", "0", (), "jsonl", ("messages",), template="messages")
    out = qc.render(s, {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}, tok)
    assert out == "### User:\nhi\n\n### Assistant:\nyo"
    assert qc.render(s, {"messages": []}, tok) == ""


# ---------------------------------------------------------------- v2: per-domain row lengths + held-out eval set

from suc.config import QAT_MIX_V2, QAT_V2_EVAL, QAT_V2_ROW_LEN  # noqa: E402
from suc.data import logic_puzzles  # noqa: E402
from suc.data.paper_corpus import load_corpus_rows  # noqa: E402

TEMPLATE = " ".join(f"sysprompt{j}" for j in range(40))      # boilerplate shared by every eval and corpus doc
V2_ROW = {"extended_reasoning": 128, "long_context": 256}
V2_EVAL_DOMS = ("english", "italian", "code", "logic", "long_context")


def _v2_sources(n=300):
    out = []
    for d in QAT_MIX_V2:
        if d == "logic":
            out.append(qc.QatSource("gen_logic", d, "local", "generated", ("train",), "generated",
                                    ("problem", "solution"), template="qa"))
            continue
        words = {"extended_reasoning": 150, "long_context": 300}.get(d, 40)
        recs = [{"text": TEMPLATE + " " + _doc(d, i, words)} for i in range(n)]
        if d == "english":
            recs = [{"text": _doc("evalenglish", i)} for i in range(4)] + recs     # copies of the eval documents
            # the last 31 words of each eval document: a 32-gram only together with the eos packing appends
            recs = [{"text": " ".join(_doc("evalenglish", i).split()[-31:])} for i in range(4)] + recs
        out.append(qc.QatSource(f"src_{d}", d, "local", "0", (), "jsonl", ("text",), inline_records=tuple(recs),
                                min_tokens=100 if d == "long_context" else 0, cut_tokens=300))
    return out


def _v2_eval_sources(n=60):
    out = []
    for d in V2_EVAL_DOMS:
        if d == "logic":
            out.append(qc.QatSource("eval_gen_logic", d, "local", "generated", ("eval",), "generated",
                                    ("problem", "solution"), template="qa"))
            continue
        words = 300 if d == "long_context" else 60
        recs = [{"text": TEMPLATE + " " + _doc(f"eval{d}", i, words)} for i in range(n)]
        if d == "english":                     # no template: these documents are copied into the corpus source
            recs = [{"text": _doc("evalenglish", i)} for i in range(4)]
        out.append(qc.QatSource(f"eval_{d}", d, "local", "0", (), "jsonl", ("text",), inline_records=tuple(recs)))
    return out


def _run_v2(tmp_path, **kw):
    c = {"sources": "v2", "mix": "qat_v2", "target_tokens": 40 * 64, "row_len": V2_ROW,
         "eval_rows": dict.fromkeys(V2_EVAL_DOMS, 2), "eval_row_len": {**dict.fromkeys(V2_EVAL_DOMS, 64),
                                                                       "long_context": 256}, **kw}
    p = _cfg(tmp_path, name="qat_v2_toy", **c)
    path = qc.run_qat_corpus(p, sources=_v2_sources(), eval_sources=_v2_eval_sources(), forbidden=_forbidden)
    return json.loads(path.read_text())


def test_v2_config_presets():
    c = qat_corpus_config_from_dict({"name": "x", "model": {"id": "m"},
                                     "qat_corpus": {"sources": "v2", "mix": "qat_v2"}}).qat_corpus
    assert c.mix == QAT_MIX_V2 and abs(sum(c.mix.values()) - 1) < 1e-9
    assert c.row_len == QAT_V2_ROW_LEN and c.eval_rows == {k: v[0] for k, v in QAT_V2_EVAL.items()}
    assert c.mix["italian"] == pytest.approx(0.20) and "multilingual" not in c.mix and "german" not in c.eval_rows
    with pytest.raises(ValueError):          # v2 domains need sources v2
        qat_corpus_config_from_dict({"name": "x", "model": {"id": "m"}, "qat_corpus": {"mix": "qat_v2"}})
    with pytest.raises(ValueError):          # the eval set needs sources v2
        qat_corpus_config_from_dict({"name": "x", "model": {"id": "m"},
                                     "qat_corpus": {"eval_rows": {"english": 2}, "eval_row_len": {"english": 8}}})


def test_pack_aligned_rows_start_at_documents():
    docs = [np.arange(10 * i, 10 * i + n, dtype=np.int32) for i, n in enumerate((5, 12, 3, 20, 4, 10))]
    rows, miss, used = qc.pack(docs, range(6), 3, 8, -1, aligned=True)
    assert miss == 0 and rows.shape == (3, 8)
    assert rows[0].tolist() == [0, 1, 2, 3, 4, -1, 10, 11]       # doc 1 cut at the row end
    assert rows[1].tolist() == [20, 21, 22, -1, 30, 31, 32, 33]  # next row starts at doc 2
    assert rows[2].tolist() == [40, 41, 42, 43, -1, 50, 51, 52] and used == [5, 12, 3, 20, 4, 10]
    assert qc.pack(docs, range(6), 9, 8, -1, aligned=True)[0] is None


def test_v2_build_buckets_eval_set_and_disjointness(tmp_path):
    res = _run_v2(tmp_path)
    man, root = res["manifest"], res["artifact_dir"]
    assert {b["seq_len"] for b in man["buckets"]} == {64, 128, 256}
    for b in man["buckets"]:                                   # every bucket is a v1-style corpus dir
        rows, bman = load_corpus_rows(f"{root}/{b['dir']}", b["rows"])
        assert rows.shape == (b["rows"], b["seq_len"]) and bman["seq_len"] == b["seq_len"]
    assert man["rows_per_domain"]["long_context"] >= 1 and set(man["doc_length_histogram"]) == set(QAT_MIX_V2)
    ev = res["eval_set"]["manifest"]["domains"]
    assert set(ev) == set(V2_EVAL_DOMS) and ev["long_context"]["row_len"] == 256
    ev_rows = {d: np.load(f"{root}/domain_eval/{v['file']}") for d, v in ev.items()}
    assert all(ev_rows[d].shape == (2, ev[d]["row_len"]) for d in ev)
    # the copied eval document was removed from the corpus; the shared template was not a reason to drop anything
    assert res["sources"]["src_english"]["filter"]["hit_domain_eval"] == 8
    assert res["eval_set"]["group"]["template_hashes_exempt"] > 0
    assert res["verification"]["packed_rows_forbidden_hits"]["domain_eval"]["ngrams"] == 0
    assert all(v["ngrams"] == 0 for v in res["verification"]["eval_rows_forbidden_hits"].values())
    # independent check: no 32-gram of an eval row occurs in the corpus unless it is template text
    tok = qc.HashWordTokenizer()
    tmpl = set(_ngram_hashes(np.array(tok.encode(TEMPLATE), np.int64), 32).tolist())
    ev_h = set()
    for r in ev_rows.values():
        for row in r:
            ev_h |= set(_ngram_hashes(row.astype(np.int64), 32).tolist())
    corp = set()
    for b in man["buckets"]:
        rows, _ = load_corpus_rows(f"{root}/{b['dir']}", b["rows"])
        for row in rows:
            corp |= set(_ngram_hashes(row.astype(np.int64), 32).tolist())
    leaked = (ev_h & corp) - tmpl
    assert not leaked or all(h in tmpl for h in leaked)
    assert res["domains"]["logic"]["rows"] >= 1 and res["sources"]["gen_logic"]["kept_by_source"]


def test_v2_eval_set_deterministic(tmp_path):
    a = _run_v2(tmp_path / "a")
    b = _run_v2(tmp_path / "b", workers=2)
    assert a["eval_set"]["manifest"]["dataset_hash"] == b["eval_set"]["manifest"]["dataset_hash"]
    assert a["manifest"]["dataset_hash"] == b["manifest"]["dataset_hash"]


def test_logic_puzzles_deterministic_and_unique():
    kinds = set()
    for i in range(60):
        p = logic_puzzles.generate("train", i)
        assert p == logic_puzzles.generate("train", i) and "Answer:" in p["solution"]
        kinds.add(p["kind"])
    assert len(kinds) >= 6
    assert logic_puzzles.generate("train", 0) != logic_puzzles.generate("eval", 0)


def test_render_sharegpt_think_and_glaive():
    tok = qc.HashWordTokenizer()
    src = qc.QatSource("ot", "extended_reasoning", "l", "0", (), "jsonl", ("conversations",),
                       template="sharegpt_think")
    conv = [{"from": "user", "value": "Q?"},
            {"from": "assistant", "value": "<|begin_of_thought|>hmm<|end_of_thought|><|begin_of_solution|>42"
                                           "<|end_of_solution|>"}]
    t = qc.render(src, {"conversations": conv}, tok)
    assert "<think>" in t and "</think>" in t and "42" in t and "begin_of" not in t
    g = qc.QatSource("gl", "chat_tool", "l", "0", (), "json", ("system", "chat"), template="glaive")
    t = qc.render(g, {"system": "SYSTEM: You can call f", "chat": "USER: hi ASSISTANT: <functioncall> {} "
                      "<|endoftext|> FUNCTION RESPONSE: {\"ok\": 1} ASSISTANT: done <|endoftext|>"}, tok)
    assert "### Tool:" in t and "### System:" in t and "endoftext" not in t
    assert qc.render(src, {"conversations": [{"from": "user", "value": "only"}]}, tok) == ""


def test_interleave_and_row_mod_split(tmp_path, monkeypatch):
    files = {}
    for f in ("A", "B"):
        p = tmp_path / f"{f}.jsonl"
        p.write_text("".join(json.dumps({"text": f"{f}{i}"}) + "\n" for i in range(7)))
        files[f] = str(p)
    monkeypatch.setattr(qc, "source_file", lambda src, fn: files[fn])

    def texts(**kw):
        s = qc.QatSource("s", "english", "local", "0", ("A", "B"), "jsonl", ("text",), interleave=2, **kw)
        return [r["text"] for r in qc.iter_records(s)]

    assert texts() == ["A0", "A1", "B0", "B1", "A2", "A3", "B2", "B3", "A4", "A5", "B4", "B5", "A6", "B6"]
    ev, corp = texts(row_mod=(3, (0,))), texts(row_mod=(3, (1, 2)))
    assert ev == ["A0", "A3", "B0", "B3", "A6", "B6"]
    assert not set(ev) & set(corp) and len(ev) + len(corp) == 14

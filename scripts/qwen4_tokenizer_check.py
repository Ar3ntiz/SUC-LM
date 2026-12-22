"""Qwen4 tokenizer check: the fast tokenizer in `tokenizer-compat/` (what SUC loads, suc.models.streaming.tokenizer_dir)
vs the reference `Qwen4Tokenizer` (tokenization_qwen4.py, remote code over tiktoken), docs/arch/qwen4_moe.md §4.

Two steps, two environments:
  1. texts  (project venv): writes the texts (WikiText-2 test + validation, a fixed set of edge-case strings: code,
     CJK, emoji, combining marks, digits, whitespace runs, special-token text) and the compat token ids to an .npz.
  2. ref    (venv with tiktoken, e.g. ~/.venvs/hf-qwen4moe): encodes the same texts with the reference tiktoken
     encoding (see QWEN4_PAT) and adds the reference ids to the .npz.
  3. result (project venv): result JSON (experiments/results) with exact-match counts and the first mismatch.

  .venv/bin/python scripts/qwen4_tokenizer_check.py texts --model-dir $M --out logs/q4m/tok.npz
  ~/.venvs/hf-qwen4moe/bin/python scripts/qwen4_tokenizer_check.py ref --model-dir $M --npz logs/q4m/tok.npz
  .venv/bin/python scripts/qwen4_tokenizer_check.py result --model-dir $M --npz logs/q4m/tok.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EDGE = ["def f(x):\n\treturn x**2  # square\n\n\n", "\u6771\u4eac\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002\u5317\u4eac\u662f\u4e2d\u56fd\u7684\u9996\u90fd\u3002",
        "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u2014 \ufb01 \u00bd \u2460", "e\u0301 a\u0308 n\u0303 (combining marks)",
        "12345678901234567890 3.14159 1e-9 0x1F", "   leading\n\n\r\n trailing   ",
        "emoji \U0001F600\U0001F44D\U0001F3FD\U0001F468\u200d\U0001F469\u200d\U0001F467 end",
        "<|im_start|>user\nhi<|im_end|>", "\u00dcn\u00efc\u00f6d\u00e9 \u00c0\u00c9\u00ce\u00d5\u00dc \u00df \u01c5 \u0130\u0131",
        "\u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd \u0928\u092e\u0938\u094d\u0924\u0947", "x" * 300, "won't they've I'M WE'LL",
        "\u200b zero-width and\u00a0nbsp"]


def texts_side(a) -> None:
    import numpy as np

    from suc.evaluation.data import load_wikitext2
    from suc.models.streaming import load_lazy, tokenizer_dir

    test, _ = load_wikitext2("test")
    val, _ = load_wikitext2("validation")
    texts = [test, val] + EDGE
    tok = __import__("mlx_lm.utils", fromlist=["load_tokenizer"]).load_tokenizer(tokenizer_dir(a.model_dir))
    ids = [np.array(tok.encode(t, add_special_tokens=False), dtype=np.int64) for t in texts]
    np.savez(a.out, texts=np.array(json.dumps(texts)), **{f"compat_{i}": x for i, x in enumerate(ids)})
    print(f"wrote {a.out}: {len(texts)} texts, {sum(x.size for x in ids)} compat tokens")


# Reference: the tiktoken Encoding that tokenization_qwen4.Qwen4Tokenizer.__init__ builds (same pat_str, BPE ranks from
# tiktoken.model, 276 special / reserved slots after the base vocabulary named from tokenizer_config.json's
# added_tokens_decoder), encoded as Qwen4Tokenizer.encode(text) does: allowed_special="all". Built directly because
# AutoTokenizer(trust_remote_code=True) refuses to import tokenization_qwen4.py without xgrammar, which it only uses
# for constrained decoding.
QWEN4_PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)" r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" r"|\p{N}"
             r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" r"|\s*[\r\n]+" r"|\s+(?!\S)" r"|\s+")


def ref_side(a) -> None:
    import numpy as np
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    d = Path(a.model_dir)
    z = dict(np.load(a.npz))
    texts = json.loads(str(z["texts"]))
    ranks = load_tiktoken_bpe(str(d / "tiktoken.model"))
    known = {int(k): v["content"] for k, v in json.loads((d / "tokenizer_config.json").read_text())
             .get("added_tokens_decoder", {}).items()}
    first = len(ranks)
    specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)}
    enc = tiktoken.Encoding(name="tiktoken.model", pat_str=QWEN4_PAT, mergeable_ranks=ranks, special_tokens=specials)
    if enc.n_vocab != 248320:
        raise ValueError(f"unexpected Qwen4 vocabulary size {enc.n_vocab}")
    ref = {f"ref_{i}": np.array(enc.encode(t, allowed_special="all"), dtype=np.int64) for i, t in enumerate(texts)}
    np.savez(a.npz, **z, **ref, ref_class=np.array("tiktoken.Encoding as Qwen4Tokenizer"),
             transformers=np.array(f"tiktoken {tiktoken.__version__}"))
    print(f"reference tiktoken: {sum(x.size for x in ref.values())} tokens")


def result_side(a) -> Path:
    import hashlib

    import numpy as np

    from suc.io.hashing import model_hash
    from suc.provenance import run_metadata, write_result

    z = np.load(a.npz)
    texts = json.loads(str(z["texts"]))
    rows = []
    for i, t in enumerate(texts):
        c, r = z[f"compat_{i}"], z[f"ref_{i}"]
        n = min(c.size, r.size)
        diff = np.nonzero(c[:n] != r[:n])[0]
        first = int(diff[0]) if diff.size else (n if c.size != r.size else None)
        rows.append({"text": "wikitext2_test" if i == 0 else "wikitext2_validation" if i == 1 else t[:60],
                     "compat_tokens": int(c.size), "ref_tokens": int(r.size), "identical": first is None,
                     "first_mismatch": first})
    ok = all(r["identical"] for r in rows)
    h = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    md = run_metadata(model="Qwen/Qwen4-35B-A3B", model_revision=a.revision, model_hash=model_hash(a.model_dir),
                      dataset_hash=f"wikitext2_test+validation+edge:{h[:16]}", seed=0,
                      config_hash="scripts/qwen4_tokenizer_check.py")
    res = {"metadata": md, "name": "qwen4_tokenizer_check", "all_identical": ok,
           "reference": f"{z['ref_class']} ({z['transformers']}, tiktoken.model + tokenization_qwen4.py constructor)",
           "candidate": "tokenizer-compat/tokenizer.json via mlx_lm.utils.load_tokenizer", "texts": rows}
    p = write_result(res, a.output_dir, "qwen4_tokenizer_check")
    print(f"all identical: {ok}; wrote {p}")
    return p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="side", required=True)
    for name in ("texts", "ref", "result"):
        s = sub.add_parser(name)
        s.add_argument("--model-dir", required=True)
        if name == "texts":
            s.add_argument("--out", required=True)
        else:
            s.add_argument("--npz", required=True)
        if name == "result":
            s.add_argument("--revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
            s.add_argument("--output-dir", default="experiments/results")
    a = ap.parse_args(argv)
    if a.side != "ref":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    {"texts": texts_side, "ref": ref_side, "result": result_side}[a.side](a)


if __name__ == "__main__":
    main()

"""Full-precision reference numbers of a checkpoint, layer-streamed (D8): WikiText-2 test PPL on a slice and a short
greedy generation, written as a result JSON. Used for new families (docs/arch/qwen4_moe.md §8) before any compression.

PPL: suc.evaluation.streamed.streamed_quality over the first `--max-tokens` tokens of WikiText-2 test, windows of
`--seq-len` (non-overlapping, as suc.evaluation.perplexity), weights in the checkpoint dtype (BF16), one block resident
— the same computation as the `reference` stage of `suc compress` with eval.max_tokens set.

Generation: greedy, no KV cache; every step re-runs the whole sequence block by block from a fresh lazy load
(stream_blocks, release=True), so no more than one block of weights is resident. Slow (one full weight sweep per
token, served mostly from the page cache) but exact; meant for a few dozen tokens as a coherence check.

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/fp_reference_quality.py --model Qwen/Qwen4-35B-A3B \
      --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --max-tokens 65568
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROMPTS = ("The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "Question: What is 17 * 23?\nAnswer:")


def greedy_streamed(model_dir: Path, prompt_ids: list[int], new_tokens: int, eos: set[int]) -> list[int]:
    import mlx.core as mx

    from suc.models.streaming import load_lazy, stream_blocks

    ids = list(prompt_ids)
    for _ in range(new_tokens):
        model = load_lazy(model_dir)[0]
        r = stream_blocks(model, mx.array([ids]), return_logits=True, release=True, micro_batch=1)
        nxt = int(mx.argmax(r["logits"][0, -1]).item())
        ids.append(nxt)
        del model, r
        mx.clear_cache()
        if nxt in eos:
            break
    return ids[len(prompt_ids):]


def main(argv=None) -> Path:
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import snapshot_download

    from suc.evaluation.data import load_wikitext2, tokenize
    from suc.evaluation.streamed import streamed_quality
    from suc.io.hashing import model_hash
    from suc.models.streaming import load_lazy
    from suc.provenance import run_metadata, seed_everything, write_result

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--model-dir", default=None, help="local snapshot (default: snapshot_download of --model)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=16 * 2049)
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="experiments/results")
    a = ap.parse_args(argv)
    seed_everything(a.seed)
    d = Path(a.model_dir) if a.model_dir else Path(snapshot_download(a.model, revision=a.revision))
    model, tok = load_lazy(d)
    text, wiki_hash = load_wikitext2("test")
    toks = tokenize(tok, text)
    sha = hashlib.sha256(np.asarray(toks, dtype=np.int32).astype("<i4").tobytes()).hexdigest()
    t0 = time.time()
    q = streamed_quality(model, ppl_tokens=toks, seq_len=a.seq_len, max_tokens=a.max_tokens)
    ppl_s = time.time() - t0
    print(f"BF16 PPL {q['perplexity']['ppl']:.4f} on {q['perplexity']['tokens_scored']} tokens ({ppl_s:.0f} s)", flush=True)
    del model
    mx.clear_cache()
    gens = []
    if not a.no_generate:
        eos = set(tok.eos_token_ids) | {tok.eos_token_id}
        for p in PROMPTS:
            ids = list(tok.encode(p, add_special_tokens=False))
            t0 = time.time()
            out = greedy_streamed(d, ids, a.new_tokens, eos)
            gens.append({"prompt": p, "prompt_ids": ids, "output_ids": out, "output": tok.decode(out),
                         "seconds": round(time.time() - t0, 1)})
            print(repr(p), "->", repr(gens[-1]["output"]), flush=True)
    md = run_metadata(model=a.model, model_revision=a.revision, model_hash=model_hash(d),
                      dataset_hash=f"wikitext2_test:{wiki_hash}", seed=a.seed,
                      config_hash="scripts/fp_reference_quality.py")
    res = {"metadata": md, "name": "fp_reference_quality", "dtype": "checkpoint (bf16)",
           "perplexity": q["perplexity"], "ppl_seq_len": a.seq_len, "ppl_max_tokens": a.max_tokens,
           "ppl_tokens_total": int(toks.size), "ppl_tokens_sha256": sha, "ppl_seconds": round(ppl_s, 1),
           "streaming": q["streaming"], "tokenizer_dir": str(getattr(tok, "name_or_path", "")),
           "generation": {"mode": "greedy, layer-streamed, no cache", "new_tokens": a.new_tokens, "samples": gens}}
    p = write_result(res, a.output_dir, f"fp_reference_{a.model.split('/')[-1]}")
    print(f"wrote {p}")
    return p


if __name__ == "__main__":
    main()

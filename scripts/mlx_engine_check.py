#!/usr/bin/env python3
"""KL of the mlx-vlm engine logits (scripts/mlx_engine_logits.py) against a run directory's BF16 reference, with the
arithmetic of the GGUF / SUC1 rows (scripts/gguf_compare.kl_vs_reference); writes the result JSON.

    prepare: --windows-out FILE (the WikiText-2 windows of the run's reference)
    report:  --logits F --tokens F --log LOG --score-result JSON
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from suc.provenance import run_metadata, write_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--windows-out")
    ap.add_argument("--mlx")
    ap.add_argument("--logits")
    ap.add_argument("--tokens")
    ap.add_argument("--log")
    ap.add_argument("--score-result")
    ap.add_argument("--engine")
    ap.add_argument("--name", default="mlxvlm_kl_qwen4_35b_a3b_mlx4bit")
    a = ap.parse_args()
    run = Path(a.run_dir)
    if a.windows_out:
        from mlx_lm.utils import load_tokenizer

        from suc.evaluation.data import load_wikitext2, tokenize
        from suc.evaluation.streamed import ppl_windows
        from suc.models.streaming import tokenizer_dir

        ref = json.loads((run / "reference" / "reference.json").read_text())
        toks = tokenize(load_tokenizer(tokenizer_dir(a.mlx)), load_wikitext2(ref["wikitext_split"])[0])
        if hashlib.sha256(np.asarray(toks).astype("<i4").tobytes()).hexdigest() != ref["ppl_tokens_sha256"]:
            raise SystemExit("WikiText-2 tokens differ from the reference's")
        mx.save_safetensors(a.windows_out, {"windows": ppl_windows(toks, 2048, None)})
        return
    from gguf_compare import kl_vs_reference

    info = json.loads(next(x for x in Path(a.log).read_text().splitlines() if x.startswith("INFO "))[5:])
    kl = kl_vs_reference(run, Path(a.tokens), Path(a.logits), info["rows"], info["seq_len"], info["vocab"])
    score = json.loads(Path(a.score_result).read_text())
    config = {"run_dir": str(run), "engine": a.engine, "sequences": info["rows"], "seq_len": info["seq_len"],
              "mlx": score["config"]["mlx"]}
    tok = np.fromfile(a.tokens, "<i4")
    md = run_metadata(model=score["metadata"]["model"], model_revision=score["metadata"]["model_revision"],
                      model_hash=score["metadata"]["model_hash"], dataset_hash=hashlib.sha256(tok.tobytes()).hexdigest(),
                      seed=score["metadata"]["seed"],
                      config_hash=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                      repo_dir=REPO)
    res = {"metadata": md, "kind": a.name, "config": config, "kl": kl, "engine_info": info,
           "perplexity": info.get("perplexity"), "suc_class_score_result": Path(a.score_result).name}
    print(write_result(res, REPO / "experiments" / "results", a.name))
    print(json.dumps(kl), info.get("perplexity"))


if __name__ == "__main__":
    main()

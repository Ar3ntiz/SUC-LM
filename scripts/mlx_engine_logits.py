#!/usr/bin/env python3
"""Logits of an MLX folder through mlx-vlm itself, to check scripts/mlx_quant_quality.py's implementation.

Runs under the interpreter and packages LM Studio's mlx-llm engine vendors (--site), so it imports no SUC code:
for every row of the input token file it writes the bf16 logits of positions 0 .. L-2 (the layout of
scripts/gguf_compare.kl_vs_reference), and optionally sums the WikiText-2 window NLL.

    <vendor python> mlx_engine_logits.py --site SITE [--site SITE2] --mlx DIR --data data.safetensors --out logits.bf16 \\
        --tokens-out tokens.i32 [--windows windows.safetensors]
"""
import argparse
import json
import math
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, action="append", help="site-packages (repeat; searched in order)")
    for a in ("--mlx", "--data", "--out", "--tokens-out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--windows")
    ap.add_argument("--sequences", type=int, default=16)
    a = ap.parse_args()
    sys.path[:0] = a.site
    import mlx.core as mx
    import mlx_vlm
    import numpy as np
    from mlx_vlm.utils import load_model

    model = load_model(Path(a.mlx))
    lm = model.language_model

    def logits(row):
        out = lm(row[None])
        return getattr(out, "logits", out)[0]

    val = mx.load(a.data)["validation"][: a.sequences]
    np.asarray(val).astype("<i4").tofile(a.tokens_out)
    with open(a.out, "wb") as f:
        for i in range(val.shape[0]):
            lg = logits(val[i])[:-1].astype(mx.bfloat16)
            mx.eval(lg)
            f.write(np.asarray(lg.view(mx.uint16)).tobytes())
            vocab = lg.shape[1]
            print(f"row {i + 1}/{val.shape[0]}", flush=True)
    info = {"mlx": mx.__version__, "mlx_vlm": mlx_vlm.__version__, "vocab": vocab, "rows": val.shape[0],
            "seq_len": val.shape[1], "model_class": f"{type(model).__module__}.{type(model).__name__}"}
    if a.windows:
        w = mx.load(a.windows)["windows"]
        total = 0.0
        for i in range(w.shape[0]):
            lg = logits(w[i, :-1]).astype(mx.float32)
            logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            total += (-mx.take_along_axis(logp, w[i, 1:, None], axis=-1).sum()).item()
            mx.clear_cache()
            if i % 20 == 0:
                print(f"window {i + 1}/{w.shape[0]}", flush=True)
        n = w.shape[0] * (w.shape[1] - 1)
        info["perplexity"] = {"ppl": math.exp(total / n), "nll_mean": total / n, "tokens_scored": n,
                              "windows": w.shape[0], "seq_len": w.shape[1] - 1}
    print("INFO " + json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

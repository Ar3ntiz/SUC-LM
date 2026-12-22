#!/usr/bin/env python3
"""Decode parity of the C++ graph (suc1-generate) and the Python runtime on one real SUC1 file, without timing (safe
to run next to other GPU jobs; benchmarks/cpp_generate_check.py adds timing and perplexity).

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/cpp_python_parity.py --file model.suc1 --name NAME
        [--steps 32] [--expert-budget 4G] [--build ~/suc-local/cpp-build] [--out-dir experiments/results]

Per fixed prompt (the Qwen3 token ids of benchmarks/cpp_generate_check.PROMPTS, valid ids of every Qwen tokenizer),
fed token by token (`--prefill token`: every position is a decode step):
  1. C++ greedy generation of --steps tokens (qwen3 files: --projections separate) with the logits and the hidden
     states (after the embedding and every block; hyper-connection graphs: the streams C++ exports) of every position;
  2. the Python runtime load_suc1_model(group=False) teacher-forced on the C++ sequence: fraction of bit-identical
     hidden states and logits, max |difference|, KL(python || C++) mean / max, top-1 agreement;
  3. free-running Python greedy: identical-prefix length against the C++ tokens;
  4. MoE files with --expert-budget B: the same C++ run with SSD expert streaming (routed experts read on demand into
     slot pools of B bytes): tokens, logits and hidden states must equal the resident run bit for bit.
One result JSON (write_result) with the run metadata of the file's model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from cpp_generate_check import PROMPTS, prefix_len  # noqa: E402
from suc.provenance import run_metadata, write_result  # noqa: E402
from suc.runtime.suc1_model import greedy, kl_rows, load_suc1_model, run_tokens  # noqa: E402


def cpp(build: Path, file: Path, prompt: list[int], steps: int, out: Path, extra: list[str]) -> dict:
    j = out / "run.json"
    cmd = [str(build / "suc1-generate"), str(file), "--tokens", ",".join(map(str, prompt)), "--steps", str(steps),
           "--logits-out", str(out / "l.npy"), "--hidden-out", str(out / "h.npy"), "--json", str(j),
           "--prefill", "token", "--quiet", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"suc1-generate failed: {r.stderr[-3000:]}")
    gen = [int(x) for x in r.stdout.split("generated:")[1].split()[0].split(",") if x.strip()]
    return {"generated": gen, "run": json.loads(j.read_text())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--build", type=Path, default=Path(os.environ.get("SUC_CPP_BUILD", Path.home() / "suc-local/cpp-build")))
    ap.add_argument("--out-dir", type=Path, default=REPO / "experiments/results")
    ap.add_argument("--expert-budget", default=None, help="also run C++ with SSD expert streaming of this budget")
    a = ap.parse_args()

    t0 = time.time()
    model, sm, rep = load_suc1_model(a.file, group=False)
    load_s = time.time() - t0
    model_type = sm.architecture.get("model_type") if hasattr(sm, "architecture") else None
    extra = ["--projections", "separate"] if model_type == "qwen3" else []
    rows, ok = {}, True
    for name, prompt in PROMPTS.items():
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            c = cpp(a.build, a.file, prompt, a.steps, d, extra)
            cl, ch = np.load(d / "l.npy"), np.load(d / "h.npy")
            stream = None
            if a.expert_budget:
                s_ = cpp(a.build, a.file, prompt, a.steps, d, extra + ["--expert-budget", a.expert_budget])
                sl, sh = np.load(d / "l.npy"), np.load(d / "h.npy")
                stream = {"budget": a.expert_budget, "tokens_equal": s_["generated"] == c["generated"],
                          "logits_bit_identical": bool(np.array_equal(sl, cl)),
                          "hidden_bit_identical": bool(sh.shape == ch.shape and np.array_equal(sh, ch)),
                          "memory": s_["run"].get("memory"), "expert_stream": s_["run"].get("expert_stream")}
        gen = c["generated"]
        seq = prompt + gen[:-1]
        pl, ph = run_tokens(model, seq)
        ph = ph[:, :, : ch.shape[2]]
        same_h = (ph == ch).reshape(ph.shape[0], ph.shape[1], -1).all(-1)
        kl = kl_rows(pl, cl)
        free = greedy(model, prompt, a.steps)
        row = {"prompt_tokens": len(prompt), "positions": len(seq), "generated": gen,
               "hidden_shape": list(ch.shape),
               "hidden_bit_identical_fraction": float(same_h.mean()),
               "hidden_max_abs_diff": float(np.abs(ph - ch).max()),
               "logits_bit_identical_fraction": float(np.mean(pl == cl)),
               "logits_max_abs_diff": float(np.abs(pl - cl).max()),
               "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
               "teacher_forced_top1_agreement": float(np.mean(pl.argmax(-1)[len(prompt) - 1:] == np.array(gen))),
               "free_greedy_identical_prefix": prefix_len(free, gen),
               "cpp_model_type": c["run"].get("model_type"), "expert_streaming": stream}
        ok = ok and row["hidden_bit_identical_fraction"] == 1.0 and row["logits_bit_identical_fraction"] == 1.0
        if stream is not None:
            ok = ok and stream["tokens_equal"] and stream["logits_bit_identical"] and stream["hidden_bit_identical"]
        rows[name] = row
        print(f"{name}: hidden identical {row['hidden_bit_identical_fraction']:.4f}, logits identical "
              f"{row['logits_bit_identical_fraction']:.5f}, KL max {row['kl_max']:.2e}, free greedy prefix "
              f"{row['free_greedy_identical_prefix']}/{a.steps}"
              + (f"; streamed experts: tokens equal {stream['tokens_equal']}, logits identical "
                 f"{stream['logits_bit_identical']}" if stream else ""), flush=True)
    md = sm.metadata
    result = {"metadata": run_metadata(model=md.get("model", "?"), model_revision=md.get("model_revision", "?"),
                                       model_hash=md.get("model_hash", "?"),
                                       dataset_hash=hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest(),
                                       seed=0, config_hash=hashlib.sha256(json.dumps(vars(a), default=str,
                                                                                     sort_keys=True).encode()).hexdigest()),
              "kind": "cpp_python_parity", "file": str(a.file), "file_bytes": a.file.stat().st_size,
              "model_type": model_type, "steps": a.steps, "cpp_args": extra, "python_runtime": "load_suc1_model(group=False)",
              "load_python_s": load_s, "decode_bit_identical": ok, "prompts": rows}
    print("wrote", write_result(result, a.out_dir, a.name))
    print("decode bit-identical:", ok)


if __name__ == "__main__":
    main()

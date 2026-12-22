"""Cold streamed-decode runs, plain syncs vs optimistic auto, from a JSON spec
(docs/optimization/OPTIMISTIC_DECODE_ALL_MODELS.md).

Spec: list of {name, file, budget, mode: "plain" | "auto", steps?}. Before every run: wait for the GPU lock /
studio_wait_idle.sh, evict the file from the page cache (scripts/page_cache.py evict), then
`frontier_measure.py generate --long-prompt 2048` (the shared real-text speed prompt, tokenized with the file's own
tokenizer) with --expert-budget and SUC_STREAM_OPTIMISTIC=0 (plain) or auto. Appends one record per run to OUT.json.

  .venv/bin/python scripts/opt_cold_measure.py SPEC.json BUILD OUT.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

PY = ".venv/bin/python"


def pc(*a: str) -> dict:
    r = subprocess.run([PY, "scripts/page_cache.py", *a], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def gate() -> None:
    while os.path.exists(os.path.expanduser("~/lb_locks/gpu_timing.lock")):
        time.sleep(60)
    subprocess.run(["bash", "scripts/studio_wait_idle.sh", "--interval", "30", "--quiet-checks", "3", "-q"], check=True)


def main() -> int:
    spec, build, outp = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    out = json.load(open(outp)) if os.path.exists(outp) else {"build": build, "runs": []}
    done = {r["name"] for r in out["runs"] if r.get("rc") == 0}
    for s in spec:
        if s["name"] in done:
            continue
        gate()
        ev = pc("evict", s["file"])
        res0 = pc("residency", s["file"])["resident_fraction"]
        env = dict(os.environ, SUC_STREAM_OPTIMISTIC="0" if s["mode"] == "plain" else "auto")
        t0 = time.perf_counter()
        r = subprocess.run([PY, "scripts/frontier_measure.py", "generate", "--name", s["name"], "--suc1", s["file"],
                            "--long-prompt", "2048", "--steps", str(s.get("steps", 256)), "--timeout", "3600",
                            "--build", build, "--", "--expert-budget", str(s["budget"])],
                           capture_output=True, text=True, env=env)
        js = [ln for ln in r.stdout.splitlines() if ln.startswith("/") and ln.endswith(".json")]
        rec = {"name": s["name"], "spec": s, "rc": r.returncode, "wall_s": time.perf_counter() - t0,
               "evicted": ev, "residency_before": res0, "json": os.path.basename(js[-1]) if js else None}
        if js:
            d = json.load(open(js[-1]))
            rr, sm = d["run"] or {}, d["summary"]
            m = rr.get("memory", {})
            rec.update(decode_tok_s=sm.get("decode_tok_s_median"), ttft_s=sm.get("ttft_s"), hit_rate=sm.get("hit_rate"),
                       total_GB=(m.get("mapped_file", 0) + m.get("phys_footprint", 0)) / 1e9,
                       decode_gpu_ms=rr.get("decode_gpu_ms_per_token_median"), generated=rr.get("generated"),
                       optimistic_steps=rr.get("optimistic_steps"), optimistic_replays=rr.get("optimistic_replays"))
        else:
            rec["stderr"] = (r.stderr or "")[-2000:]
        out["runs"].append(rec)
        print(json.dumps({k: rec.get(k) for k in ("name", "rc", "decode_tok_s", "ttft_s", "hit_rate", "total_GB",
                                                  "optimistic_steps", "residency_before")}), flush=True)
        json.dump(out, open(outp, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

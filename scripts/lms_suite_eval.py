#!/usr/bin/env python3
"""`suc eval` through a running OpenAI-compatible server, recording which quantized folder the server runs
(model_hash = sha256 over the per-file sha256 of a scripts/mlx_quant_quality.py score result)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import suc.cli.eval as ev  # noqa: E402
from server_speed import _lms_ps  # noqa: E402
from suc.config import load_eval_config  # noqa: E402
from suc.provenance import write_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--score-result", required=True, help="mlx_quant_quality.py score JSON of the served folder")
    ap.add_argument("--engine", required=True)
    a = ap.parse_args()
    cfg = load_eval_config(a.config)
    score = json.loads(Path(a.score_result).read_text())
    mh = hashlib.sha256(json.dumps(score["files_sha256"], sort_keys=True).encode()).hexdigest()
    res = ev.run_eval(cfg, model_hash_value=mh, config_path=a.config)
    res["lms_ps"] = _lms_ps()
    res["config"]["engine"] = a.engine
    res["config"]["served_folder"] = score["config"]["mlx"]
    path = write_result(res, REPO / "experiments" / "results", cfg.name)
    path.with_suffix(".md").write_text(ev.render_markdown(res))
    print(path, {k: v["summary"] for k, v in res["systems"].items()})


if __name__ == "__main__":
    main()

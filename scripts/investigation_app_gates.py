#!/usr/bin/env python3
"""Run app qualification once and retain source identities and unedited logs."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    paths = [p for folder in ("Sources", "tests", "scripts", "Engine")
             for p in (ROOT / "SUCStudio" / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    paths.append(Path(__file__).resolve())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--targeted-only", action="store_true")
    args = parser.parse_args()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "SUCStudio", "scripts/investigation_app_gates.py"], cwd=ROOT).returncode:
        parser.error("Commit app and runner changes before qualification")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)  # Never replace an earlier run.
    before = inputs()
    (out / "input_hashes.json").write_text(json.dumps(before, indent=2) + "\n")
    manifest = {
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "SDKROOT": os.environ.get("SDKROOT"),
        "input_manifest_sha256": sha(out / "input_hashes.json"),
        "complete": False, "accepted": False, "suites": [],
    }

    def save():
        (out / "app_gates.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    names = ["tool-result-ownership"] if args.targeted_only else ["swift", "universal", "localization"]
    for name in names:
        command = [str(ROOT / "SUCStudio" / "scripts" / ("test-" + name + ".sh"))]
        log = out / (name + ".txt")
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        manifest["suites"].append({"name": name, "command": command,
                                  "exit_code": result.returncode, "log": log.name,
                                  "log_sha256": sha(log)})
        save()
        print(name + ": exit " + str(result.returncode), flush=True)
        if result.returncode:
            manifest["inputs_unchanged"] = inputs() == before
            manifest["complete"] = True
            save()
            return 1
    manifest["inputs_unchanged"] = inputs() == before
    manifest["complete"] = True
    manifest["accepted"] = manifest["inputs_unchanged"]
    save()
    return 0 if manifest["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())

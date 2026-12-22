"""Hold the LittleBit GPU timing lock for an interactive timing session (benchmarks/gpu_lock.py protocol): acquire,
wait for an idle GPU, write ~/lb_locks/l3_ready, then hold until ~/lb_locks/l3_release exists or --max-min passes."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.gpu_lock import LOCK, gpu_timing_lock  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--max-min", type=float, default=90)
a = ap.parse_args()
ready, release = LOCK.parent / "l3_ready", LOCK.parent / "l3_release"
release.unlink(missing_ok=True)
with gpu_timing_lock(poll_s=30, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)):
    ready.write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
    t_end = time.time() + 60 * a.max_min
    while time.time() < t_end and not release.exists():
        time.sleep(5)
ready.unlink(missing_ok=True)
release.unlink(missing_ok=True)

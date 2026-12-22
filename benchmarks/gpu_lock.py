"""GPU timing lock shared by the LittleBit sessions on the Studio (docs/littlebit_L3.md §ops).

Protocol: create ~/lb_locks/gpu_timing.lock (other sessions start no new GPU job while it exists), wait until no other
process of a ~/.venvs/suc-lm-* virtualenv is running, time, remove the lock immediately after.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import time
from pathlib import Path

LOCK = Path.home() / "lb_locks" / "gpu_timing.lock"


def other_venv_processes() -> list[str]:
    me = os.getpid()
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        if pid == me or ppid == me or "/.venvs/suc-lm-" not in cmd:
            continue
        rows.append(f"{pid} {cmd[:120]}")
    return rows


@contextlib.contextmanager
def gpu_timing_lock(poll_s: float = 60.0, log=print):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    while True:     # another timing session holds the lock: wait for it
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid {os.getpid()} littlebit-l3 {time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
            os.close(fd)
            break
        except FileExistsError:
            log(f"[lock] {LOCK} held: {LOCK.read_text().strip()!r}; waiting")
            time.sleep(poll_s)
    try:
        while procs := other_venv_processes():
            log(f"[lock] waiting for {len(procs)} process(es): {procs[0]}")
            time.sleep(poll_s)
        log("[lock] GPU idle, timing")
        yield
    finally:
        LOCK.unlink(missing_ok=True)
        log("[lock] released")

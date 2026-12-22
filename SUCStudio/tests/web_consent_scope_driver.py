"""Run the WebKit consent scope suite against two owned loopback origins."""
from contextlib import ExitStack
from pathlib import Path
import selectors
import subprocess
import sys

binary, fixture = (str(Path(arg).resolve(strict=True)) for arg in sys.argv[1:])


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
    process.stdout.close()


def server(stack, *arguments):
    process = subprocess.Popen(
        ["/usr/bin/python3", fixture, *arguments], stdout=subprocess.PIPE, text=True
    )
    stack.callback(stop, process)
    with selectors.DefaultSelector() as ready:
        ready.register(process.stdout, selectors.EVENT_READ)
        if not ready.select(timeout=5):
            raise TimeoutError("TE05 loopback fixture did not publish its port")
        port = process.stdout.readline().strip()
    if not port.isascii() or not port.isdecimal() or not 0 < int(port) <= 65535:
        raise RuntimeError(f"TE05 invalid loopback fixture port: {port!r}")
    return port


with ExitStack() as owned:
    other = server(owned)
    origin = server(owned, other)
    run = subprocess.run(
        [binary, f"http://127.0.0.1:{origin}", f"http://127.0.0.1:{other}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
    )
    print(run.stdout, end="")
    if run.returncode != 0 or any(
        run.stdout.count(f"PASS TE05 {case}:") != 1
        for case in ("direct visit", "same-origin search", "cross-origin redirect", "link and iframe")
    ):
        sys.exit("TE05 consent scope did not finish with all expected observations")

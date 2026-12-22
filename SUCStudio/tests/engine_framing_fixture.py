#!/usr/bin/env python3
"""Isolated protocol fixture; never loads weights or starts inference."""
import json
import sys
import time

for raw in sys.stdin:
    command = json.loads(raw)
    if command.get("command") == "shutdown":
        break
    if command.get("command") != "framing_fixture":
        continue
    mode = command["mode"]
    if mode in ("normal-exit", "restart-old", "restart-new"):
        event = {"normal-exit": "fixture_terminal", "restart-old": "fixture_old", "restart-new": "fixture_new"}[mode]
        print(json.dumps({"event": event, "id": mode}), flush=True)
        if mode != "restart-new":
            # Permit the readability callback to enqueue without reaching 33 ms flush.
            time.sleep(0.005)
            break
        continue
    stream = sys.stdout if mode == "stdout" else sys.stderr
    stream.write("x" * (4 * 1024 * 1024 + 1))
    stream.flush()
    # Force the over-limit prefix to arrive separately from its JSON-looking tail.
    time.sleep(0.25)
    try:
        stream.write('{"event":"fixture_tail","id":"old-line"}\n')
        if mode == "stderr":
            stream.write("fixture_log_recovery\n")
        stream.flush()
        sys.stdout.write('{"event":"fixture_recovery","id":"new-line"}\n')
        sys.stdout.flush()
    except BrokenPipeError:
        break

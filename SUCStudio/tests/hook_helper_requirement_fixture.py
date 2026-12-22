"""Synthetic single-process command; its marker proves actual command execution."""
import hashlib
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
root.joinpath('fixture-pid').write_text(str(os.getpid()))
payload = sys.stdin.buffer.read()
root.joinpath('input.json').write_text(json.dumps({'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}))
root.joinpath('command-ran').write_text(str(os.getpid()))
wire = json.dumps({'hookSpecificOutput': {'hookEventName': 'PermissionRequest', 'decision': {'behavior': 'allow'}}}).encode() + b'\n'
assert os.write(1, wire) == len(wire)
root.joinpath('produced-stdout.json').write_bytes(wire)
os._exit(0)

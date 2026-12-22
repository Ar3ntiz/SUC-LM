"""Artificial policy hook; one process, no descendants, read/early-close stdin."""
import hashlib
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
response = pathlib.Path(sys.argv[2]).read_bytes()
mode = sys.argv[3]
assert mode in ('read', 'close')
root.joinpath('fixture-pid').write_text(str(os.getpid()))
if mode == 'read':
    payload = sys.stdin.buffer.read()
    decoded = json.loads(payload)
    root.joinpath('input.json').write_text(json.dumps({'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(), 'event': decoded['hook_event_name']}))
assert os.write(1, response) == len(response)
root.joinpath('produced-stdout.json').write_bytes(response)
root.joinpath('output-emitted').write_text('yes')
os.close(0)
root.joinpath('stdin-closed').write_text('yes')
root.joinpath('exit-requested').write_text('0')
os._exit(0)

"""Artificial hook: emit a valid denial, close stdin unread, exit; no descendants."""
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
root.joinpath('fixture-pid').write_text(str(os.getpid()))
wire = json.dumps({'decision': 'block', 'reason': 'TE01_VALID_DENIAL'}).encode() + b'\n'
# os.write returns before the emission marker: the marker is not a predicted output.
assert os.write(1, wire) == len(wire)
root.joinpath('produced-stdout.json').write_bytes(wire)
root.joinpath('output-emitted').write_text('yes')
os.close(0)
root.joinpath('stdin-closed').write_text('yes')
root.joinpath('exit-requested').write_text('0')
os._exit(0)

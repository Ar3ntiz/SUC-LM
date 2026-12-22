"""Artificial transport fixture: one exec'd process, no descendants or inference."""
import hashlib
import json
import os
import pathlib
import sys
import time

mode, folder = sys.argv[1:3]
root = pathlib.Path(folder)
(root / 'fixture-pid').write_text(str(os.getpid()))

def mark(name, value='yes'):
    (root / name).write_text(value)

def write_all(fd, data):
    while data:
        data = data[os.write(fd, data):]

def read_input(slow=False):
    size, digest = 0, hashlib.sha256()
    while True:
        chunk = sys.stdin.buffer.read(4096)
        if not chunk:
            break
        size += len(chunk)
        digest.update(chunk)
        if slow:
            time.sleep(0.001)
    mark('input.json', json.dumps({'bytes': size, 'sha256': digest.hexdigest()}))

if mode == 'slow-read':
    mark('reading')
    read_input(slow=True)
    write_all(1, b'{"systemMessage":"READ_COMPLETE"}\n')
elif mode == 'dual-output':
    # Output precedes reading stdin, exercising concurrent drains during the write.
    write_all(1, b'A' * (384 * 1024))
    write_all(2, b'B' * (384 * 1024))
    mark('output-produced.json', json.dumps({'stdout_bytes': 384 * 1024, 'stderr_bytes': 384 * 1024}))
    read_input()
elif mode == 'empty-close':
    os.close(0)
    mark('stdin-closed')
    write_all(1, b'{"plugins":[]}\n')
elif mode in ('status2', 'exit3', 'invalid-json'):
    if mode == 'status2':
        write_all(2, b'TE01_TRANSPORT_STDERR_DENY')
    elif mode == 'exit3':
        write_all(2, b'TE01_TRANSPORT_EXIT3')
    else:
        write_all(1, b'{invalid-json')
    os.close(0)
    mark('stdin-closed')
    os._exit(2 if mode == 'status2' else 3 if mode == 'exit3' else 0)
elif mode in ('timeout-write', 'cancel-write'):
    # Keep stdin open and unread; do not emit a result that could be accepted.
    mark('stdin-held-open')
    while True:
        time.sleep(0.05)
elif mode in ('timeout-after-epipe', 'cancel-after-epipe'):
    write_all(1, b'{"decision":"block","reason":"MUST_NOT_RECOVER_AFTER_STOP"}\n')
    os.close(0)
    mark('stdin-closed')
    # Keep the process alive after early closure. The runner must wait for its
    # normal timeout/cancellation rather than recover this emitted denial.
    while True:
        time.sleep(0.05)
else:
    raise ValueError('Unknown fixture mode: ' + mode)

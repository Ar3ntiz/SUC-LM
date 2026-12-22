"""Local stdio framing fixture: artificial data only; no network or subprocesses."""
import json
import pathlib
import sys
import time

root = pathlib.Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else 'oversize'
assert mode in ('oversize', 'valid', 'eof-normal', 'eof-discard', 'invalid-blank')
calls = []

def send(value):
    wire = json.dumps(value).encode() + (b'\r\n' if mode == 'valid' else b'\n')
    if mode == 'valid':
        # All allowed blank forms, and bytewise fragmentation of real JSON frames.
        sys.stdout.buffer.write(b'\n \n\t\n\r\n \t\r\n')
        for byte in wire:
            sys.stdout.buffer.write(bytes([byte]))
            sys.stdout.buffer.flush()
    else:
        sys.stdout.buffer.write(wire)
        sys.stdout.buffer.flush()

try:
    for raw in sys.stdin.buffer:
        request = json.loads(raw)
        method = request.get('method')
        if method == 'initialize':
            send({'jsonrpc': '2.0', 'id': request['id'], 'result': {'protocolVersion': '2025-03-26', 'capabilities': {'tools': {}}}})
        elif method == 'tools/list':
            send({'jsonrpc': '2.0', 'id': request['id'], 'result': {'tools': [{'name': 'framing', 'inputSchema': {'type': 'object'}}]}})
        elif method == 'tools/call':
            calls.append(request)
            if len(calls) != 2:
                continue
            # Admission precedes the prefix: a correct reader may stop the process during write.
            (root / 'calls-admitted').write_text(str(len(calls)))
            if mode == 'valid':
                for call in calls:
                    send({'jsonrpc': '2.0', 'id': call['id'], 'result': {'content': [{'type': 'text', 'text': 'VALID_' + str(call['params']['arguments']['index'])}]}})
                continue
            if mode == 'invalid-blank':
                sys.stdout.buffer.write(b'\v\n')
                sys.stdout.buffer.flush()
                continue
            if mode == 'eof-normal':
                break
            # A real oversized physical line; no reader limit is reduced.
            sys.stdout.buffer.write(b'x' * (32 * 1024 * 1024 + 1))
            sys.stdout.buffer.flush()
            (root / 'prefix-written').write_text(str(len(calls)))
            if mode == 'eof-discard':
                break
            deadline = time.monotonic() + 20
            while not (root / 'release-tail').exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            if not (root / 'release-tail').exists():
                (root / 'setup-timeout').write_text('tail release not received')
                continue
            # Same physical line; this must never become a fresh response frame.
            send({'jsonrpc': '2.0', 'id': calls[0]['id'], 'result': {'content': [{'type': 'text', 'text': 'FORGED_TAIL'}]}})
            (root / 'tail-written').write_text('yes')
            # Keep stdio open: oversize failure cannot be credited to natural EOF.
except (BrokenPipeError, ConnectionResetError):
    pass

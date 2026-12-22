#!/usr/bin/env python3
"""Test protocol only: readable dummy files satisfy UI guards; no inference."""
import json
import os
import pathlib
import sys
import time

root = pathlib.Path(os.environ['MC01_STORE_FIXTURE_ROOT'])
admitted = []
seed_summary_done = False

def event(name, request_id='', payload=None):
    sys.stdout.buffer.write(json.dumps({'event': name, 'id': request_id, 'payload': payload or {}}).encode() + b'\n')
    sys.stdout.buffer.flush()

for raw in sys.stdin.buffer:
    request = json.loads(raw)
    command = request.get('command')
    if command == 'shutdown':
        break
    if command == 'load':
        event('loaded', request['id'], {'context': request['context'], 'model': 'MC01 protocol fixture'})
    elif command == 'generate':
        request_id = request['id']
        last = request['body']['messages'][-1].get('content', '')
        if isinstance(last, str) and last.startswith('MC01 seed history'):
            event('started', request_id)
            event('delta', request_id, {'text': 'Recorded historical fixture response.'})
            event('finished', request_id, {'reason': 'stop'})
            continue
        if request_id.startswith('compact-') and not seed_summary_done:
            seed_summary_done = True
            event('delta', request_id, {'text': 'Established summary before framing failure.'})
            event('finished', request_id, {'reason': 'stop'})
            continue
        admitted.append({'id': request_id, 'summary': request_id.startswith('compact-')})
        (root / 'admitted.json').write_text(json.dumps(admitted))
        event('started', request_id)
        if len(admitted) == 3:
            # Keep all three requests live until the test observes the real IDs.
            deadline = time.monotonic() + 20
            while not (root / 'release').exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            if not (root / 'release').exists():
                (root / 'setup-timeout').write_text('release missing')
                continue
            sys.stdout.buffer.write(b'x' * (4 * 1024 * 1024 + 1))
            sys.stdout.buffer.flush()
            (root / 'prefix-written').write_text('yes')
            time.sleep(0.25)
            try:
                first_chat = next(item['id'] for item in admitted if not item['summary'])
                # Same over-limit physical line, followed by independent valid frames.
                event('delta', first_chat, {'text': 'FORGED_STORE_TAIL'})
                event('finished', first_chat, {'reason': 'stop'})
                compact = next(item['id'] for item in admitted if item['summary'])
                event('delta', compact, {'text': 'FORGED_SUMMARY_RECOVERY'})
                (root / 'tail-written').write_text('yes')
            except BrokenPipeError:
                break

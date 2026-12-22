#!/usr/bin/env python3
"""Protocol fixture only: records admission; never loads weights or runs inference."""
import hashlib
import json
import os
import pathlib
import sys

root = pathlib.Path(os.environ['TE01_HOOK_STORE_ROOT'])
generates = []
(root / 'engine-generates.json').write_text('[]')

def event(name, request_id='', payload=None):
    sys.stdout.buffer.write(json.dumps({'event': name, 'id': request_id, 'payload': payload or {}}).encode() + b'\n')
    sys.stdout.buffer.flush()

for raw in sys.stdin.buffer:
    request = json.loads(raw)
    command = request.get('command')
    if command == 'shutdown':
        break
    if command == 'load':
        (root / 'engine-load-admitted.json').write_text(json.dumps({'id': request['id'], 'context': request['context']}))
        event('loaded', request['id'], {'context': request['context'], 'model': 'TE01 caller protocol fixture'})
    elif command == 'generate':
        last = request['body']['messages'][-1].get('content', '')
        assert isinstance(last, str)
        prompt = last.encode()
        generates.append({'id': request['id'], 'prompt_bytes': len(prompt), 'prompt_sha256': hashlib.sha256(prompt).hexdigest()})
        (root / 'engine-generates.json').write_text(json.dumps(generates))
        event('started', request['id'])
        event('delta', request['id'], {'text': 'TE01_UNEXPECTED_ENGINE_ADMISSION'})
        event('finished', request['id'], {'reason': 'stop'})

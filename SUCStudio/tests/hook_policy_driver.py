"""Acquire all policy cases independently, preserving real exits and setup failures."""
import json
import pathlib
import signal
import subprocess
import sys

binary, fixture, destination, helper = sys.argv[1:]
root = pathlib.Path(destination)
results = []
for mode in ('read', 'close'):
    for kind in ('deny-pre', 'deny-user', 'deny-permission', 'grant', 'updated-input', 'context', 'replacement', 'continuation'):
        name = kind + '-' + mode
        folder = root / name
        assert not folder.exists(), 'Fresh acquisition required'
        with (root / (name + '.log')).open('wb') as log:
            process = subprocess.Popen([binary, kind, mode, fixture, str(folder), helper], stdout=log, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=20)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                process.terminate()
                try:
                    code = process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait(timeout=2)
        observation = json.loads((folder / 'observation.json').read_text()) if (folder / 'observation.json').exists() else None
        marker = f'PASS TE01 policy {kind} {mode}'
        completed = (root / (name + '.log')).read_text(errors='replace').count(marker) == 1
        results.append({'kind': kind, 'mode': mode, 'returncode': code, 'signal': signal.Signals(-code).name if code < 0 else None, 'driver_timeout': timed_out, 'completed_marker': completed, 'observation': observation})
        (root / 'cases.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps({'case': name, 'returncode': code, 'timeout': timed_out, 'observed': observation is not None}), flush=True)
sys.exit(0 if len(results) == 16 and all(item['returncode'] == 0 and not item['driver_timeout'] and item['completed_marker'] and item['observation'] is not None for item in results) else 1)

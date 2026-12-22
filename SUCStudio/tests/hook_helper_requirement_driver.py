"""Isolate negative helper-contract cases and require actual observations and markers."""
import json
import pathlib
import subprocess
import sys

binary, fixture, destination = sys.argv[1:]
root = pathlib.Path(destination)
results = []
for mode in ('nil-empty', 'nil-normal', 'missing-path', 'non-executable', 'invoke'):
    folder = root / mode
    assert not folder.exists(), 'Fresh acquisition required'
    with (root / (mode + '.log')).open('wb') as log:
        process = subprocess.Popen([binary, mode, fixture, str(folder)], stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=10)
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
    marker = (root / (mode + '.log')).read_text(errors='replace').count(f'PASS TE04 helper-required {mode}:') == 1
    results.append({'case': mode, 'returncode': code, 'driver_timeout': timed_out, 'completion_marker': marker, 'observation': observation})
    (root / 'cases.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps({'case': mode, 'returncode': code, 'timeout': timed_out, 'observed': observation is not None}), flush=True)
sys.exit(0 if len(results) == 5 and all(item['returncode'] == 0 and not item['driver_timeout'] and item['completion_marker'] and item['observation'] and item['observation']['matches_helper_required_contract'] and item['observation']['fixture_exited_or_not_started'] for item in results) else 1)

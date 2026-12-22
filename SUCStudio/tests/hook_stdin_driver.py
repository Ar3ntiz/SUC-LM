"""Run each real hook probe in isolation; retain crashes instead of masking SIGPIPE."""
import json
import pathlib
import os
import time
import signal
import subprocess
import sys

binary, fixture, evidence, helper = sys.argv[1:]
root = pathlib.Path(evidence)
results = []
for mode in ('direct-small', 'direct-large', 'invoke'):
    folder = root / mode
    assert not folder.exists(), 'Each acquisition must use a fresh case directory'
    with (root / (mode + '.log')).open('wb') as log:
        process = subprocess.Popen([binary, mode, fixture, str(folder), helper], stdout=log, stderr=subprocess.STDOUT)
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
    fixture_exited = False
    pid_file = folder / 'fixture-pid'
    if pid_file.exists():
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                fixture_exited = True
                break
            time.sleep(0.005)
    marker = f'PASS TE01 {mode}:'
    completed = (root / (mode + '.log')).read_text(errors='replace').count(marker) == 1
    result = {'mode': mode, 'returncode': code, 'signal': signal.Signals(-code).name if code < 0 else None, 'driver_timeout': timed_out, 'completed_marker': completed, 'observation_present': (folder / 'observation.json').exists(), 'fixture_exited_after_case': fixture_exited, 'output_emitted': (folder / 'output-emitted').exists(), 'stdin_closed': (folder / 'stdin-closed').exists(), 'exit_requested': (folder / 'exit-requested').read_text() if (folder / 'exit-requested').exists() else None}
    results.append(result)
    (root / 'cases.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(result), flush=True)
sys.exit(0 if len(results) == 3 and all(item['returncode'] == 0 and not item['driver_timeout'] and item['completed_marker'] and item['observation_present'] and item['fixture_exited_after_case'] and item['output_emitted'] and item['stdin_closed'] for item in results) else 1)

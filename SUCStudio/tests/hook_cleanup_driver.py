"""Explicit test containment and exact-PID identity checks; never production cleanup."""
import ctypes
import errno
import json
import os
import pathlib
import signal
import struct
import subprocess
import sys
import time
import uuid
import traceback

binary, fixture, directory = map(lambda value: str(pathlib.Path(value).resolve()), sys.argv[1:4])
mode = sys.argv[4] if len(sys.argv) > 4 else 'fallback'
assert mode in ('fallback', 'helper')
helper = str(pathlib.Path(sys.argv[5]).resolve()) if mode == 'helper' else None
root = pathlib.Path(directory)
root.mkdir(exist_ok=False)
token = str(uuid.uuid4())
libc = ctypes.CDLL(None, use_errno=True)
libc.sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]

def argv(pid):
    # CTL_KERN=1/KERN_PROCARGS2=49 from the local macOS SDK sys/sysctl.h.
    mib = (ctypes.c_int * 3)(1, 49, pid)
    capacity = os.sysconf('SC_ARG_MAX')
    buffer = ctypes.create_string_buffer(capacity)
    size = ctypes.c_size_t(capacity)
    if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), 'sysctl KERN_PROCARGS2')
    raw = buffer.raw[:size.value]
    count = struct.unpack_from('=i', raw)[0]
    cursor = raw.index(b'\0', 4) + 1  # executable path, then padding
    while cursor < len(raw) and raw[cursor] == 0:
        cursor += 1
    result = []
    for _ in range(count):
        end = raw.index(b'\0', cursor)
        result.append(raw[cursor:end].decode())
        cursor = end + 1
    return result

def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False

def ps_field(pid, field):
    return subprocess.check_output(['/bin/ps', '-p', str(pid), '-o', field + '='], text=True).strip()

def identity(pid):
    return {'pid': pid, 'ppid': int(ps_field(pid, 'ppid')), 'pgid': os.getpgid(pid), 'sid': os.getsid(pid), 'argv': argv(pid), 'start': ps_field(pid, 'lstart')}

def read(name):
    return json.loads((root / name).read_text())

def release():
    (root / 'shell-release').touch()
    (root / 'child-release').touch()

driver_python = argv(os.getpid())[0]
records = {}
error = None
watchdog = False
signal_actions = []
process = None
expected_swift = [binary, fixture, str(root), token] + ([mode, helper] if helper else [])
try:
    with (root / 'process.log').open('wb') as log:
        process = subprocess.Popen(expected_swift, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        containment = identity(process.pid)
        assert containment['pgid'] == process.pid and containment['sid'] == process.pid
        assert containment['argv'] == expected_swift
        records['swift'] = containment
        (root / 'driver.json').write_text(json.dumps({'driver_pid': os.getpid(), 'start_new_session': True, 'containment': containment, 'token': token,  'driver_interpreter_argv0': driver_python, 'mode': mode, 'explicit_helper': helper}, indent=2) + '\n')
        admitted = False
        deadline = time.monotonic() + 25
        while process.poll() is None and time.monotonic() < deadline:
            if not admitted and all((root / name).exists() for name in ('shell.json', 'child.json', 'observer.json', 'shell-command.txt')):
                shell, child, observer = read('shell.json'), read('child.json'), read('observer.json')
                for item in (shell, child, observer):
                    assert item['token'] == token and item['root'] == str(root) and item['fixture'] == fixture
                    assert item['pid'] > 0
                assert shell['ppid'] == process.pid and child['ppid'] == shell['pid'] and observer['ppid'] == shell['pid']
                assert child['stdout_fifo'] and child['stderr_fifo'] and child['stdout_access_mode'] == os.O_WRONLY and child['stderr_access_mode'] == os.O_WRONLY
                actual = {role: identity(item['pid']) for role, item in (('shell', shell), ('child', child), ('observer', observer))}
                (root / 'admission-candidate.json').write_text(json.dumps(actual, indent=2) + '\n')
                assert actual['shell']['argv'] in (['/bin/zsh', '-c', (root / 'shell-command.txt').read_text()], ['zsh', '-c', (root / 'shell-command.txt').read_text()]), 'shell argv mismatch'
                for role, item, tail in (('child', child, [fixture, 'child', str(root), token]), ('observer', observer, [fixture, 'shell', str(root), token, str(shell['pid']), str(shell['ppid'])])):
                    assert actual[role]['argv'][1:] == tail, role + ' argv tail mismatch'
                    assert actual[role]['argv'][0] == driver_python, role + ' interpreter argv0 differs from the same /usr/bin/python3 driver'
                for role, item in (('shell', shell), ('child', child), ('observer', observer)):
                    assert all(actual[role][key] == item[key] for key in ('pid', 'ppid', 'pgid', 'sid')), role + ' topology mismatch'
                records.update(actual)
                (root / 'admission.json').write_text(json.dumps(actual, indent=2) + '\n')
                (root / 'driver-admission-verified').touch()
                admitted = True
            time.sleep(0.005)
        if process.poll() is None:
            watchdog = True
except Exception as failure:
    error = repr(failure)
    (root / 'driver-error.txt').write_text(traceback.format_exc())
finally:
    # Always release these cooperative fixture files first, even on setup failure.
    release()
    if process is not None:
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            watchdog = True
        for role in ('child', 'observer', 'shell', 'swift'):
            item = records.get(role)
            if not item or not alive(item['pid']):
                continue
            try:
                current = identity(item['pid'])
                if current['argv'] != item['argv'] or current['start'] != item['start']:
                    raise ValueError('Identity changed; signal refused')
                # Signal only exact owned identities; the outer group is independently owned.
                if role == 'swift' and current['pgid'] == item['pid'] and current['sid'] == item['pid']:
                    os.killpg(item['pid'], signal.SIGTERM)
                    signal_actions.append({'role': role, 'target': 'explicit driver group', 'signal': 'SIGTERM'})
                else:
                    os.kill(item['pid'], signal.SIGTERM)
                    signal_actions.append({'role': role, 'target': item['pid'], 'signal': 'SIGTERM'})
                watchdog = True
            except ProcessLookupError:
                pass
            except Exception as failure:
                error = (error or '') + '; cleanup refused: ' + repr(failure)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            error = (error or '') + '; owned test did not exit after release/TERM; no broader signals used'
    cleanup_deadline = time.monotonic() + 2
    while any(alive(item['pid']) for item in records.values()) and time.monotonic() < cleanup_deadline:
        time.sleep(0.005)
    survivors = {role: item for role, item in records.items() if alive(item['pid'])}
    candidate_exit_checks = {}
    for filename in ('shell.json', 'child.json', 'observer.json'):
        if (root / filename).exists():
            candidate = read(filename)
            candidate_exit_checks[filename] = {'pid': candidate['pid'], 'exited': not alive(candidate['pid'])}
    candidate_cleanup_complete = len(candidate_exit_checks) == 3 and all(item['exited'] for item in candidate_exit_checks.values())
    snapshot = read('snapshot.json') if (root / 'snapshot.json').exists() else None
    cleanup = read('cleanup.json') if (root / 'cleanup.json').exists() else None
    reproduced = bool(snapshot and cleanup and snapshot['admitted'] and snapshot['shell_exited'] and snapshot['observer_exited'] and snapshot['child_alive_before_release'] and not snapshot['task_returned_before_release'] and cleanup['cooperative_cleanup'] and cleanup['runner_returned_after_release'] and cleanup['returned_status'] == 0 and not survivors and candidate_cleanup_complete and not watchdog and error is None)
    helper_pass = bool(mode == 'helper' and process and process.returncode == 0 and snapshot and snapshot['child_alive_at_admission'] and snapshot['runtime_cleanup_before_release'] and cleanup and cleanup['returned_status'] == 0 and not survivors and candidate_cleanup_complete and not watchdog and error is None and (root / 'process.log').read_text(errors='replace').count('PASS TE04 helper natural:') == 1)
    result = {'returncode': process.returncode if process else None, 'error': error, 'driver_watchdog_or_signals': watchdog, 'signal_actions': signal_actions, 'survivors': survivors, 'candidate_exit_checks': candidate_exit_checks, 'candidate_cleanup_complete': candidate_cleanup_complete, 'classification': 'PASS' if helper_pass else ('RED' if reproduced else 'INCONCLUSIVE'), 'helper_pass': helper_pass, 'mode': mode, 'reproduced': reproduced, 'snapshot': snapshot, 'cleanup': cleanup}
    (root / 'driver-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'classification': result['classification'], 'returncode': result['returncode'], 'survivors': list(survivors), 'error': error, 'watchdog': watchdog}), flush=True)
sys.exit(0 if helper_pass else (1 if reproduced else 70))

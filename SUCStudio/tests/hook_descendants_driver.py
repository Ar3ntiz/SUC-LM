"""Per-case containment and exact owned identity cleanup; no production registry."""
import ctypes
import hashlib
import json
import os
import pathlib
import signal
import struct
import subprocess
import sys
import time
import traceback
import uuid

binary, fixture, helper, directory = [str(pathlib.Path(value).resolve()) for value in sys.argv[1:5]]
root = pathlib.Path(directory)
root.mkdir(exist_ok=False)
libc = ctypes.CDLL(None, use_errno=True)
libc.sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]

def argv(pid):
    mib = (ctypes.c_int * 3)(1, 49, pid)  # Local macOS SDK: CTL_KERN/KERN_PROCARGS2.
    capacity = os.sysconf('SC_ARG_MAX')
    buffer = ctypes.create_string_buffer(capacity)
    size = ctypes.c_size_t(capacity)
    if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), 'sysctl KERN_PROCARGS2')
    raw = buffer.raw[:size.value]
    count = struct.unpack_from('=i', raw)[0]
    cursor = raw.index(b'\0', 4) + 1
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

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

python_argv0 = argv(os.getpid())[0]
helper_hash = hashlib.sha256(pathlib.Path(helper).read_bytes()).hexdigest()
results = []
for mode in ('timeout', 'cancel', 'pre-cancel'):
    case = root / mode
    case.mkdir()
    token = str(uuid.uuid4())
    expected_swift = [binary, mode, fixture, str(case), token, helper]
    process, error, watchdog, admitted = None, None, False, False
    records, actions = {}, []
    try:
        with (case / 'process.log').open('wb') as log:
            process = subprocess.Popen(expected_swift, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            containment = identity(process.pid)
            assert containment['pgid'] == process.pid and containment['sid'] == process.pid and containment['argv'] == expected_swift
            records['swift'] = containment
            save(case / 'driver.json', {'driver_pid': os.getpid(), 'containment': containment, 'token': token, 'mode': mode, 'helper': helper, 'helper_sha256': helper_hash, 'driver_python_argv0': python_argv0})
            # Keep the pre-cancel process alive until its exact Swift identity is recorded.
            (case / 'driver-start-verified').touch()
            deadline = time.monotonic() + 22
            while process.poll() is None and time.monotonic() < deadline:
                files = [case / (role + '.json') for role in ('shell', 'child', 'grandchild', 'observer')]
                if mode != 'pre-cancel' and not admitted and all(path.exists() for path in files):
                    values = {role: json.loads((case / (role + '.json')).read_text()) for role in ('shell', 'child', 'grandchild', 'observer')}
                    for value in values.values():
                        assert value['token'] == token and value['root'] == str(case) and value['fixture'] == fixture and value['pid'] > 0
                    assert values['shell']['ppid'] == process.pid
                    assert values['child']['ppid'] == values['shell']['pid'] and values['observer']['ppid'] == values['shell']['pid']
                    assert values['grandchild']['ppid'] == values['child']['pid']
                    actual = {role: identity(value['pid']) for role, value in values.items()}
                    save(case / 'admission-candidate.json', actual)
                    command = (case / 'shell-command.txt').read_text()
                    assert actual['shell']['argv'] in (['/bin/zsh', '-c', command], ['zsh', '-c', command])
                    for role, value in values.items():
                        assert all(actual[role][key] == value[key] for key in ('pid', 'ppid', 'pgid', 'sid'))
                        assert value['pgid'] == values['shell']['pid'] and value['sid'] == values['shell']['sid']
                        if role != 'shell':
                            tail = [fixture, 'shell' if role == 'observer' else role, str(case), token]
                            if role == 'observer':
                                tail += [str(values['shell']['pid']), str(values['shell']['ppid'])]
                            assert actual[role]['argv'][0] == python_argv0 and actual[role]['argv'][1:] == tail
                    for role in ('child', 'grandchild'):
                        value = values[role]
                        assert value['sigterm_ignored'] and value['sighup_ignored']
                        for stream in ('stdout', 'stderr'):
                            assert value[stream + '_fifo'] and value[stream + '_access_mode'] == os.O_WRONLY
                            assert (value[stream + '_device'], value[stream + '_inode']) == (values['observer'][stream + '_device'], values['observer'][stream + '_inode'])
                    records.update(actual)
                    save(case / 'admission.json', actual)
                    (case / 'driver-admission-verified').touch()
                    admitted = True
                time.sleep(0.005)
            if process.poll() is None:
                watchdog = True
    except Exception as failure:
        error = repr(failure)
        (case / 'driver-error.txt').write_text(traceback.format_exc())
    finally:
        # Safety release precedes signals and does not count as runtime cleanup.
        for name in ('shell-release', 'grandchild-release', 'child-release'):
            (case / name).touch()
        if process is not None:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watchdog = True
            # Include only candidates whose full argv/topology can be revalidated.
            for role in ('grandchild', 'child', 'observer', 'shell'):
                path = case / (role + '.json')
                if role not in records and path.exists():
                    try:
                        value = json.loads(path.read_text())
                        if not alive(value['pid']):
                            continue  # Read-only ESRCH; never signal an exited candidate.
                        candidate = identity(value['pid'])
                        expected_tail = [fixture, 'shell' if role == 'observer' else role, str(case), token]
                        if role == 'observer':
                            shell = json.loads((case / 'shell.json').read_text())
                            expected_tail += [str(shell['pid']), str(shell['ppid'])]
                        if role == 'shell':
                            command = (case / 'shell-command.txt').read_text()
                            assert candidate['argv'] in (['/bin/zsh', '-c', command], ['zsh', '-c', command]) and value['token'] == token and value['root'] == str(case)
                        else:
                            assert candidate['argv'][0] == python_argv0 and candidate['argv'][1:] == expected_tail
                        records[role] = candidate
                    except ProcessLookupError:
                        pass
                    except Exception as failure:
                        error = (error or '') + '; candidate identity refused: ' + repr(failure)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                for role in ('grandchild', 'child', 'observer', 'shell', 'swift'):
                    item = records.get(role)
                    if not item or not alive(item['pid']):
                        continue
                    try:
                        current = identity(item['pid'])
                        assert current['argv'] == item['argv'] and current['start'] == item['start'], 'identity changed; signal refused'
                        # Individual identities only; never a Foundation-inferred group.
                        os.kill(item['pid'], sig)
                        actions.append({'role': role, 'pid': item['pid'], 'signal': sig.name})
                        watchdog = True
                    except ProcessLookupError:
                        pass
                    except Exception as failure:
                        error = (error or '') + '; cleanup refused: ' + repr(failure)
                time.sleep(0.1)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                error = (error or '') + '; owned Swift process did not exit'
        cleanup_deadline = time.monotonic() + 2
        while any(alive(item['pid']) for item in records.values()) and time.monotonic() < cleanup_deadline:
            time.sleep(0.005)
        survivors = {role: item for role, item in records.items() if alive(item['pid'])}
        candidates = {}
        for role in ('shell', 'child', 'grandchild', 'observer'):
            path = case / (role + '.json')
            if path.exists():
                value = json.loads(path.read_text())
                candidates[role] = {'pid': value['pid'], 'exited': not alive(value['pid'])}
        snapshot = json.loads((case / 'snapshot.json').read_text()) if (case / 'snapshot.json').exists() else None
        log = (case / 'process.log').read_text(errors='replace')
        marker = 'PASS TE04 descendants ' + mode + ':'
        no_external_cleanup = not watchdog and not actions
        if mode == 'pre-cancel':
            runtime_pass = bool(snapshot and snapshot['at_before_run_barrier'] and snapshot['task_cancelled_before_run'] and snapshot['task_returned_before_safety_cleanup'] and snapshot['runner_error'] and snapshot['returned_status'] is None and snapshot['fixture_records'] == [] and not candidates)
        else:
            runtime_pass = bool(admitted and snapshot and snapshot['all_alive_at_admission'] and snapshot['runtime_cleanup_before_safety_release'] and snapshot['task_returned_before_safety_cleanup'] and snapshot['runner_error'] and snapshot['returned_status'] is None and len(candidates) == 4 and all(value['exited'] for value in candidates.values()))
        passed = bool(process and process.returncode == 0 and runtime_pass and no_external_cleanup and not survivors and error is None and log.count(marker) == 1)
        result = {'mode': mode, 'classification': 'PASS' if passed else 'INCONCLUSIVE', 'returncode': process.returncode if process else None, 'error': error, 'admitted': admitted, 'watchdog_or_external_signals': watchdog, 'signal_actions': actions, 'survivors': survivors, 'candidate_exit_checks': candidates, 'snapshot': snapshot}
        save(case / 'driver-result.json', result)
        results.append(result)
        print(json.dumps({'mode': mode, 'classification': result['classification'], 'error': error, 'survivors': list(survivors)}), flush=True)
        if not passed:
            break
final_helper_hash = hashlib.sha256(pathlib.Path(helper).read_bytes()).hexdigest()
accepted = len(results) == 3 and all(value['classification'] == 'PASS' for value in results) and helper_hash == final_helper_hash
save(root / 'driver-result.json', {'accepted': accepted, 'helper_sha256_before': helper_hash, 'helper_sha256_after': final_helper_hash, 'cases': results})
sys.exit(0 if accepted else 70)

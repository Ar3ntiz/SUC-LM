"""Owned helper-path fixtures; no process group/session changes or external jobs."""
import fcntl
import json
import os
import pathlib
import signal
import stat
import subprocess
import sys
import time

role, directory, token = sys.argv[1:4]
root = pathlib.Path(directory).resolve()
fixture = str(pathlib.Path(__file__).resolve())

def save(name, value):
    temporary = root / (name + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True))
    temporary.replace(root / name)

def identity():
    value = {'pid': os.getpid(), 'ppid': os.getppid(), 'pgid': os.getpgid(0), 'sid': os.getsid(0), 'role': role, 'token': token, 'root': str(root), 'fixture': fixture}
    for fd, name in ((1, 'stdout'), (2, 'stderr')):
        info = os.fstat(fd)
        value[name + '_fifo'] = stat.S_ISFIFO(info.st_mode)
        value[name + '_device'] = info.st_dev
        value[name + '_inode'] = info.st_ino
        value[name + '_access_mode'] = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
    return value

def wait_for(name):
    deadline = time.monotonic() + 30
    while not (root / name).exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    if not (root / name).exists():
        (root / (role + '-lifetime-expired')).write_text('yes')
        os._exit(70)

if role in ('child', 'grandchild'):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    value = identity()
    value['sigterm_ignored'] = True
    value['sighup_ignored'] = True
    save(role + '.json', value)
    descendant = None
    if role == 'child':
        descendant = subprocess.Popen(['/usr/bin/python3', fixture, 'grandchild', str(root), token])
    wait_for(role + '-release')
    if descendant is not None:
        # Cooperative safety cleanup is separate from the runtime verdict.
        descendant.wait(timeout=3)
    (root / (role + '-exit-requested')).write_text('0')
    os._exit(0)
elif role == 'shell':
    shell_pid, shell_ppid = map(int, sys.argv[4:6])
    assert os.getppid() == shell_pid
    save('observer.json', identity())
    save('shell.json', {'pid': shell_pid, 'ppid': shell_ppid, 'pgid': os.getpgid(shell_pid), 'sid': os.getsid(shell_pid), 'role': 'shell', 'token': token, 'root': str(root), 'fixture': fixture, 'observer_pid': os.getpid()})
    wait_for('shell-release')
    (root / 'observer-exit-requested').write_text('0')
    os._exit(0)
else:
    raise ValueError('Unknown owned fixture role: ' + role)

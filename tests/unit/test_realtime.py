"""Real-time scheduling for the arms' receiver and the loop's own thread (control.scheduling.prefer_realtime), and
its one-time install on the robot (ops.realtime): at normal priority the receiver stalled 13.4 ms between two of its
2.5 ms ticks and stopped the arms twice in one session (2026-12-14)."""

import ctypes
import os
import sys
from types import SimpleNamespace

import pytest

from robot_platform.control import scheduling
from robot_platform.control.scheduling import LOOP_PRIORITY, RECEIVER_PRIORITY, prefer_realtime
from robot_platform.ops import realtime
from robot_platform.ops.cpu_partition import Host


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """A Linux host's /proc in a directory, and the scheduler calls recorded."""
    monkeypatch.setattr(scheduling.sys, 'platform', 'linux')
    monkeypatch.setattr(scheduling, 'PROC', tmp_path)
    calls = []
    monkeypatch.setattr(scheduling.os, 'sched_param', lambda level: ('param', level), raising=False)
    monkeypatch.setattr(scheduling.os, 'SCHED_FIFO', 1, raising=False)
    monkeypatch.setattr(scheduling.os, 'SCHED_RESET_ON_FORK', 0x40000000, raising=False)
    monkeypatch.setattr(
        scheduling.os,
        'sched_setscheduler',
        lambda pid, policy, param: calls.append((pid, policy, param)),
        raising=False,
    )
    return tmp_path, calls


def process(root, pid, threads, limit):
    for tid in threads:
        (root / str(pid) / 'task' / str(tid)).mkdir(parents=True)
    (root / str(pid) / 'limits').write_text(
        'Limit                     Soft Limit           Hard Limit           Units\n'
        f'Max realtime priority     {limit}                    {limit}                    \n',
        encoding='utf-8',
    )


def test_the_receiver_runs_fifo_on_every_thread_within_its_limit(linux):
    root, calls = linux
    process(root, 4242, (4242, 4243, 4244), 50)
    assert prefer_realtime(RECEIVER_PRIORITY, 4242) == ['fifo_40']
    assert sorted(calls) == [(tid, 1, ('param', 40)) for tid in (4242, 4243, 4244)]
    calls.clear()
    process(root, 5000, (5000,), 20)
    assert prefer_realtime(RECEIVER_PRIORITY, 5000) == ['fifo_20']  # Capped by the limit it holds.
    assert calls == [(5000, 1, ('param', 20))]


def test_the_loop_takes_it_for_its_own_thread_alone(linux, monkeypatch):
    _, calls = linux
    monkeypatch.setattr(scheduling, 'realtime_limit', lambda pid=None: 50)
    assert prefer_realtime(LOOP_PRIORITY) == ['fifo_30']
    # Its own thread (0), and threads or children it starts later begin at normal priority again.
    assert calls == [(0, 1 | 0x40000000, ('param', 30))]


def test_without_the_limit_or_where_refused_nothing_changes(linux, monkeypatch):
    root, calls = linux
    process(root, 4242, (4242,), 0)
    assert prefer_realtime(RECEIVER_PRIORITY, 4242) == [] and calls == []
    process(root, 6000, (6000,), 50)

    def refuse(*args):
        raise PermissionError('not permitted')

    monkeypatch.setattr(scheduling.os, 'sched_setscheduler', refuse, raising=False)
    assert prefer_realtime(RECEIVER_PRIORITY, 6000) == []
    monkeypatch.setattr(scheduling.sys, 'platform', 'win32')
    assert prefer_realtime(RECEIVER_PRIORITY) == [] and scheduling.realtime_limit() == 0


def loop(root, pid=77, limit=None):
    """A running session's loop (helm.edge), with the real-time limit its login gave it."""
    entry = root / 'proc' / str(pid)
    entry.mkdir(parents=True)
    (entry / 'cmdline').write_bytes(b'python3\0-u\0-m\0robot_platform.helm.edge\0')
    if limit is not None:
        (entry / 'limits').write_text(
            f'Max realtime priority     {limit}       {limit}\n'
            'Max locked memory         unlimited            unlimited            bytes\n',
            encoding='utf-8',
        )


def test_install_writes_the_limit_a_new_sessions_login_takes(tmp_path):
    (tmp_path / 'proc').mkdir()
    host = Host(tmp_path, systemctl=lambda *args: pytest.fail(f'nothing restarts: systemctl {args}'))
    report = realtime.install(host, user='ltr')
    limits = tmp_path / 'etc/security/limits.d/50-minerva-realtime.conf'
    assert limits.read_text(encoding='utf-8').endswith('ltr - rtprio 50\nltr - memlock unlimited\n')
    assert report['limits_file'] == ['ltr - rtprio 50', 'ltr - memlock unlimited'] and report['session_pid'] is None
    loop(tmp_path, limit=50)  # A session started afterwards: its loop holds the limits.
    assert realtime.status(host)['session_realtime_limit'] == 50
    assert realtime.status(host)['session_memlock_limit'] == 'unlimited'
    (tmp_path / 'proc/77').rename(tmp_path / 'proc/gone')
    assert realtime.remove(host)['limits_file'] is None and not limits.exists()


def test_install_refuses_during_a_session(tmp_path):
    loop(tmp_path)
    with pytest.raises(RuntimeError, match='A Helm session is running'):
        realtime.install(Host(tmp_path), user='ltr')
    assert not (tmp_path / 'etc/security/limits.d/50-minerva-realtime.conf').exists()


def test_status_runs_without_root(tmp_path):
    (tmp_path / 'proc').mkdir()
    report = realtime.status(Host(tmp_path))
    assert report['limits_file'] is None and report['session_realtime_limit'] is None
    assert report['session_memlock_limit'] is None
    if getattr(os, 'geteuid', lambda: -1)() != 0:
        assert realtime.main(['install']) == 2  # Changing the limits needs sudo.


def test_a_session_before_install_holds_the_default_locked_memory_limit(tmp_path):
    entry = tmp_path / 'proc' / '78'
    entry.mkdir(parents=True)
    (entry / 'cmdline').write_bytes(b'python3\0-u\0-m\0robot_platform.helm.edge\0')
    (entry / 'limits').write_text(
        'Max realtime priority     50                   50\n'
        'Max locked memory         8388608              8388608              bytes\n',
        encoding='utf-8',
    )
    report = realtime.status(Host(tmp_path))
    # Under a finite limit the receivers do not lock (control_core memory_lock): status shows it.
    assert report['session_realtime_limit'] == 50 and report['session_memlock_limit'] == 8388608


def test_memory_locked_kb_reads_vmlck(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduling, 'PROC', tmp_path)
    (tmp_path / '4242').mkdir()
    (tmp_path / '4242' / 'status').write_text('Name:\tguarded_control\nVmLck:\t   21504 kB\nVmRSS:\t 21800 kB\n')
    assert scheduling.memory_locked_kb(4242) == 21504
    (tmp_path / '4243').mkdir()
    (tmp_path / '4243' / 'status').write_text('Name:\tguarded_control\nVmLck:\t       0 kB\n')
    assert scheduling.memory_locked_kb(4243) == 0
    assert scheduling.memory_locked_kb(9999) is None  # Gone, or not Linux.


def test_the_loop_locks_its_memory_only_without_a_limit(monkeypatch):
    calls, limit, answer = [], [-1], [0]
    library = SimpleNamespace(mlockall=lambda flags: calls.append(flags) or answer[0])
    fake = SimpleNamespace(RLIMIT_MEMLOCK=8, RLIM_INFINITY=-1, getrlimit=lambda which: (limit[0], limit[0]))
    monkeypatch.setitem(sys.modules, 'resource', fake)
    monkeypatch.setattr(ctypes, 'CDLL', lambda name, **options: library)
    monkeypatch.setattr(scheduling.sys, 'platform', 'linux')
    assert scheduling.lock_memory() == ['memory_locked']
    assert calls == [1 | 2 | 4]  # Now and later, each page when it is first used: never every mapping at once.
    answer[0] = -1  # The kernel refused.
    assert scheduling.lock_memory() == []
    calls.clear()
    limit[0] = 997093376  # Minerva's before ops.realtime: a later allocation could fail against it.
    assert scheduling.lock_memory() == [] and calls == []
    monkeypatch.setattr(scheduling.sys, 'platform', 'win32')
    limit[0] = -1
    assert scheduling.lock_memory() == [] and calls == []

"""ops.cpu_partition on a host directory: the cameras are confined and checked before the partition file the
loop reads appears, and the file goes first when the split is removed. The split keeps CPU 3 for the head's
receiver; the real-time limit an earlier install gave the robot user's service manager goes, with no restart. The
kernel's own work (unbound workqueues, kernel threads) keeps to the background CPUs and the NVMe interrupt threads
run below the loop, from a unit of root's that applies it at every boot and puts it back when removed. The background
CPUs' ksoftirqd threads, which finish the USB host's transfers (the arms' CAN replies), run real-time between the NVMe
threads and the loop (2026-12-21)."""

import json
import os
import re
import sys
from types import SimpleNamespace

import pytest

from robot_platform.control.scheduling import LOOP_PRIORITY, RECEIVER_PRIORITY, cpu_partition, head_cpus
from robot_platform.ops import cpu_partition as installer
from robot_platform.ops.cpu_partition import (
    DROP_IN,
    KERNEL_IRQ_PRIORITY,
    KERNEL_SOFTIRQ_PRIORITY,
    KERNEL_UNIT,
    SERVICES,
    STALE_DROP_IN,
    Host,
    cpu_list,
    cpu_mask,
    drop_in,
    install,
    kernel_script,
    mask_cpus,
    remove,
    status,
)

NVME_INTERRUPTS = {205: 'irq/237-nvme0q5', 206: 'irq/238-nvme0q6'}  # Those for CPUs 4 and 5's queues.
SOFTIRQ_THREADS = {14 + 5 * cpu: f'ksoftirqd/{cpu}' for cpu in range(6)}  # As the Jetson numbers them.
BACKGROUND_SOFTIRQ = [f'ksoftirqd/{cpu}' for cpu in (0, 1, 2)]


def interrupt_thread(root, pid, name, priority):
    """A kernel thread's /proc entry: comm, and stat with rt_priority as field 40 and its policy as 41."""
    entry = root / 'proc' / str(pid)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / 'comm').write_text(name + '\n', encoding='utf-8')
    fields = ['S', '2'] + ['0'] * 35 + [str(priority), '1' if priority else '0'] + ['0'] * 11  # Fields 3 onwards.
    (entry / 'stat').write_text(f'{pid} ({name}) ' + ' '.join(fields) + '\n', encoding='utf-8')


class System:
    """systemctl over a host directory: a restart starts a new process placed as the unit's drop-in says, as
    systemd does, unless `honour` is off."""

    def __init__(self, root, honour=True, kernel=True):
        self.root, self.honour, self.kernel, self.calls, self.pids, self.next = root, honour, kernel, [], {}, 1000
        self.stale_at_reload = []  # Whether a STALE_DROP_IN was still there at each daemon-reload.
        for unit in SERVICES:
            self.start(unit)

    def start(self, unit):
        self.next += 1
        pid = self.next
        drop = self.root / 'etc/systemd/system' / (unit + '.d') / DROP_IN
        placed = '0-5'
        if self.honour and drop.exists():
            placed = drop.read_text(encoding='utf-8').splitlines()[-1].split('=')[1].replace(' ', ',')
        for tid in (pid, pid + 500):
            task = self.root / 'proc' / str(pid) / 'task' / str(tid)
            task.mkdir(parents=True)
            (task / 'status').write_text(f'Name:\tpython3\nCpus_allowed_list:\t{placed}\n', encoding='utf-8')
        (self.root / 'proc' / str(pid) / 'cmdline').write_bytes(b'/usr/bin/python3\0/home/ltr/camera_node.py\0')
        self.pids[unit] = pid

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == 'show':
            return 'loaded\n' if args[2] == 'LoadState' else f'{self.pids[args[-1]]}\n'
        if args[0] == 'daemon-reload':
            units = self.root / 'etc/systemd/system'
            self.stale_at_reload.append(any(units.glob('user@*.service.d/' + STALE_DROP_IN)))
        if args[0] == 'try-restart':
            # Cameras restart while no partition is in place (install) and after it is gone (remove).
            assert not (self.root / 'etc/minerva/cpu-partition.json').exists()
            self.start(args[1])
        if args == ('restart', KERNEL_UNIT):
            self.run_kernel_script('apply')
        if args == ('disable', '--now', KERNEL_UNIT):
            self.run_kernel_script('restore')
        return ''

    def run_kernel_script(self, action):
        """What the unit's script does to the kernel, read from the script's own line for `action`."""
        if not self.kernel:
            return  # A kernel that keeps its placement.
        script = (self.root / 'usr/local/sbin/minerva-kernel-work').read_text(encoding='utf-8')
        mask, priority, softirq = re.search(
            action + r'\) mask=(\w+); cpus=[\d,]+; priority=(\d+); softirq="([^"]+)" ;;', script
        ).groups()
        (self.root / 'sys/devices/virtual/workqueue/cpumask').write_text(mask + '\n', encoding='utf-8')
        for pid, name in NVME_INTERRUPTS.items():
            interrupt_thread(self.root, pid, name, int(priority))
        named = re.search(r'\n    (ksoftirqd/[^)]+)\) chrt \$softirq', script).group(1).split('|')
        for pid, name in SOFTIRQ_THREADS.items():
            if name in named:  # chrt -f -p N or -o -p 0, as the script's line for `action` says.
                interrupt_thread(self.root, pid, name, int(softirq.split()[-1]))


def boot(root):
    """A Jetson as booted: six CPUs online, unbound kernel work on all of them, NVMe interrupt threads at 50."""
    (root / 'sys/devices/system/cpu').mkdir(parents=True)
    (root / 'sys/devices/system/cpu/online').write_text('0-5\n', encoding='utf-8')
    (root / 'sys/devices/virtual/workqueue').mkdir(parents=True)
    (root / 'sys/devices/virtual/workqueue/cpumask').write_text('3f\n', encoding='utf-8')
    for pid, name in NVME_INTERRUPTS.items():
        interrupt_thread(root, pid, name, 50)
    for pid, name in SOFTIRQ_THREADS.items():
        interrupt_thread(root, pid, name, 0)


@pytest.fixture
def jetson(tmp_path):
    boot(tmp_path)
    system = System(tmp_path)
    return SimpleNamespace(root=tmp_path, system=system, host=Host(tmp_path, systemctl=system))


def session(root, pid=77, cpus='4-5'):
    task = root / 'proc' / str(pid) / 'task' / str(pid)
    task.mkdir(parents=True)
    (task / 'status').write_text(f'Cpus_allowed_list:\t{cpus}\n', encoding='utf-8')
    (root / 'proc' / str(pid) / 'cmdline').write_bytes(b'python3\0-u\0-m\0robot_platform.helm.edge\0')


def stale(root, user=1000):
    """The LimitRTPRIO drop-in a 2026-11-03 install left for the robot user's service manager."""
    path = root / 'etc/systemd/system' / f'user@{user}.service.d' / STALE_DROP_IN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[Service]\nLimitRTPRIO=20\n', encoding='utf-8')
    return path


def test_install_confines_the_cameras_then_writes_the_partition(jetson):
    report = install(jetson.host)
    for unit in SERVICES:
        assert (jetson.root / 'etc/systemd/system' / (unit + '.d') / DROP_IN).read_text(encoding='utf-8') == (
            '# robot_platform.ops.cpu_partition: this camera keeps off the control CPUs.\n'
            '[Service]\nCPUAffinity=\nCPUAffinity=0 1 2\n'
        )
    partition = jetson.root / 'etc/minerva/cpu-partition.json'
    assert cpu_partition(partition) == ({4, 5}, {0, 1, 2}) and head_cpus(partition) == {3}
    restarts = [args for args in jetson.system.calls if args[0] in ('daemon-reload', 'try-restart', 'restart')]
    assert restarts == (  # Helm's manager: never.
        [('daemon-reload',)] + [('try-restart', unit) for unit in SERVICES] + [('restart', KERNEL_UNIT)]
    )
    assert ('enable', KERNEL_UNIT) in jetson.system.calls  # At every boot, too.
    assert report == {
        'partition': {'control': [4, 5], 'background': [0, 1, 2], 'head': [3]},
        'kernel': {
            'unit': True,
            'workqueue_cpus': [0, 1, 2],
            'nvme_interrupts': {name: KERNEL_IRQ_PRIORITY for name in NVME_INTERRUPTS.values()},
            'softirq_threads': {name: KERNEL_SOFTIRQ_PRIORITY for name in BACKGROUND_SOFTIRQ},
        },
        'sessions': {},
        'cameras': {unit: {'drop_in': True, 'pid': jetson.system.pids[unit], 'cpus': [0, 1, 2]} for unit in SERVICES},
    }
    unit = (jetson.root / 'etc/systemd/system' / KERNEL_UNIT).read_text(encoding='utf-8')
    assert 'ExecStart=/usr/local/sbin/minerva-kernel-work apply' in unit
    assert 'ExecStop=/usr/local/sbin/minerva-kernel-work restore' in unit and 'WantedBy=multi-user.target' in unit
    assert os.name == 'nt' or os.stat(jetson.root / 'usr/local/sbin/minerva-kernel-work').st_mode & 0o777 == 0o755


def test_a_kernel_that_keeps_its_placement_is_reported_and_the_split_stays(tmp_path):
    boot(tmp_path)
    host = Host(tmp_path, systemctl=System(tmp_path, kernel=False))
    with pytest.raises(RuntimeError, match=r'may run on CPUs \[0, 1, 2, 3, 4, 5\] \(wanted \[0, 1, 2\]\) and irq/237'):
        install(host)
    assert cpu_partition(tmp_path / 'etc/minerva/cpu-partition.json') == ({4, 5}, {0, 1, 2})


def test_the_kernel_script_keeps_its_work_off_the_control_and_head_cpus_and_below_the_loop():
    script = kernel_script((0, 1, 2), {0, 1, 2, 3, 4, 5})
    assert 'apply) mask=07; cpus=0,1,2; priority=25; softirq="-f -p 26" ;;' in script
    assert 'restore) mask=3f; cpus=0,1,2,3,4,5; priority=50; softirq="-o -p 0" ;;' in script
    # Only the background CPUs' ksoftirqd: the head's CPU and the control CPUs keep theirs as the kernel runs them.
    assert '    ksoftirqd/0|ksoftirqd/1|ksoftirqd/2) chrt $softirq "$pid" >/dev/null || exit 1 ;;' in script
    assert KERNEL_IRQ_PRIORITY < KERNEL_SOFTIRQ_PRIORITY < LOOP_PRIORITY < RECEIVER_PRIORITY
    assert 'echo "$mask" > /sys/devices/virtual/workqueue/cpumask' in script and 'irq/*-nvme*' in script
    assert 'minerva/' not in script  # Root never runs the robot user's files.
    assert cpu_mask({0, 1, 2}) == '07' and mask_cpus('00000000,0000003f\n') == {0, 1, 2, 3, 4, 5}


def test_installing_again_moves_an_older_split_to_this_one(jetson):
    # Installed 2026-10-18: the cameras on 0-3, no head CPU. The old file goes before the cameras move.
    old = jetson.root / 'etc/minerva/cpu-partition.json'
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({'control': [4, 5], 'background': [0, 1, 2, 3], 'services': list(SERVICES)}))
    for unit in SERVICES:
        path = jetson.root / 'etc/systemd/system' / (unit + '.d') / DROP_IN
        path.parent.mkdir(parents=True)
        path.write_text(drop_in((0, 1, 2, 3)), encoding='utf-8')
    assert head_cpus(old) is None
    report = install(jetson.host)
    assert report['partition']['head'] == [3] and all(
        camera['cpus'] == [0, 1, 2] for camera in report['cameras'].values()
    )


def test_install_deletes_the_real_time_drop_in_that_never_took(jetson):
    # The manager's systemd-user PAM session dropped its limit (2026-11-03): deleted before the reload, no restart.
    path = stale(jetson.root)
    keep = path.parent / 'override.conf'  # Another drop-in for the manager stays, and so does their directory.
    keep.write_text('[Service]\n', encoding='utf-8')
    install(jetson.host)
    assert not path.exists() and keep.exists() and jetson.system.stale_at_reload == [False]
    keep.unlink()
    stale(jetson.root)
    stale(jetson.root, user=1001)
    install(jetson.host)
    assert not any((jetson.root / 'etc/systemd/system').glob('user@*'))  # Their directories too, once empty.
    restarts = [args for args in jetson.system.calls if args[0] == 'restart']
    assert restarts == [('restart', KERNEL_UNIT)] * 2  # The kernel's unit at each install; the manager never.


def test_install_refuses_during_a_session_offline_cpus_or_a_missing_camera(jetson):
    session(jetson.root)
    with pytest.raises(RuntimeError, match='Helm session is running'):
        install(jetson.host)
    (jetson.root / 'proc/77/cmdline').write_bytes(b'python3\0other\0')
    (jetson.root / 'sys/devices/system/cpu/online').write_text('0-3\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='nvpmodel'):
        install(jetson.host)
    (jetson.root / 'sys/devices/system/cpu/online').write_text('0-5\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='nvpmodel'):
        install(jetson.host, head=(2,))  # The head's CPU is the background's too.
    host = Host(jetson.root, systemctl=lambda *args: 'not-found\n' if args[2] == 'LoadState' else '')
    with pytest.raises(RuntimeError, match='is not installed'):
        install(host)
    assert not (jetson.root / 'etc').exists()
    assert [args[0] for args in jetson.system.calls] == []


def test_a_camera_left_on_every_cpu_leaves_the_loop_unpinned(tmp_path):
    boot(tmp_path)
    host = Host(tmp_path, systemctl=System(tmp_path, honour=False))
    with pytest.raises(RuntimeError, match='still run outside'):
        install(host)
    assert not (tmp_path / 'etc/minerva/cpu-partition.json').exists()


def test_remove_unpins_the_loop_before_the_cameras_return_everywhere(jetson):
    install(jetson.host)
    stale(jetson.root)
    session(jetson.root)
    with pytest.raises(RuntimeError, match='Helm session is running'):
        remove(jetson.host)
    (jetson.root / 'proc/77/cmdline').write_bytes(b'python3\0other\0')
    report = remove(jetson.host)
    assert not (jetson.root / 'etc/minerva/cpu-partition.json').exists()
    assert not any((jetson.root / 'etc/systemd/system').iterdir())  # The stale drop-in and the kernel's unit too.
    assert not (jetson.root / 'usr/local/sbin/minerva-kernel-work').exists()
    assert ('disable', '--now', KERNEL_UNIT) in jetson.system.calls
    assert [args for args in jetson.system.calls if args[0] == 'restart'] == [('restart', KERNEL_UNIT)]  # install's.
    assert report['partition'] is None and all(
        camera == {'drop_in': False, 'pid': camera['pid'], 'cpus': [0, 1, 2, 3, 4, 5]}
        for camera in report['cameras'].values()
    )
    assert report['kernel'] == {
        'unit': False,
        'workqueue_cpus': [0, 1, 2, 3, 4, 5],
        'nvme_interrupts': {name: 50 for name in NVME_INTERRUPTS.values()},
        'softirq_threads': {name: 0 for name in BACKGROUND_SOFTIRQ},  # Back to normal priority.
    }


def test_status_reports_where_the_cameras_and_a_session_run(jetson):
    install(jetson.host)
    session(jetson.root, pid=77, cpus='4-5')
    assert status(jetson.host)['sessions'] == {77: [4, 5]}


def test_only_root_changes_the_units(monkeypatch, capsys):
    monkeypatch.setattr(os, 'geteuid', lambda: 1000, raising=False)
    assert installer.main(['install']) == 2 and installer.main(['remove']) == 2
    assert 'run them with sudo' in capsys.readouterr().err
    # As root, only without bytecode: root-owned caches in the release would block pruning it.
    monkeypatch.setattr(os, 'geteuid', lambda: 0, raising=False)
    monkeypatch.setattr(sys, 'flags', SimpleNamespace(dont_write_bytecode=False))
    assert installer.main(['install']) == 2 and 'python3 -B' in capsys.readouterr().err
    ran = []
    monkeypatch.setattr(sys, 'flags', SimpleNamespace(dont_write_bytecode=True))
    monkeypatch.setattr(installer, 'install', lambda: ran.append('install') or {})
    assert installer.main(['install']) == 0 and ran == ['install']


def test_cpu_lists_read_as_the_kernel_writes_them():
    assert cpu_list('0-3,5\n') == {0, 1, 2, 3, 5} and cpu_list('4') == {4}
    assert drop_in((0, 1)).endswith('CPUAffinity=\nCPUAffinity=0 1\n')


def test_a_ksoftirqd_left_at_normal_priority_is_reported(tmp_path):
    # A script that set the NVMe threads but not the USB host's deferred work: install says which thread kept its own.
    boot(tmp_path)
    system = System(tmp_path)
    host = Host(tmp_path, systemctl=system)
    original = system.run_kernel_script

    def without_softirq(action):
        original(action)
        interrupt_thread(tmp_path, 24, 'ksoftirqd/2', 0)

    system.run_kernel_script = without_softirq
    with pytest.raises(RuntimeError, match=r'ksoftirqd/2 kept their priority'):
        install(host)

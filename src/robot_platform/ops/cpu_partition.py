"""Split Minerva's Jetson CPUs between the arms' control, the head's receiver and the cameras (see control.scheduling).

On the Jetson, once, from the active release:
    cd ~/minerva/current/src && sudo python3 -B -m robot_platform.ops.cpu_partition install
`remove` undoes it; `status` (no sudo) reports what is in place. -B: a root run must not leave root-owned
bytecode in the release, which the deploy, running as the robot's user, could then not prune.

The camera services shared all six cores with the teleop loop and its receiver, and their load stretched the
loop's cycles until a command expired (2026-10-17). Holding both arms enabled with the camera threads on CPUs 0-3
and the loop and receiver on 4-5, 104 s had no missed cycle and the slowest took 8.05 ms; shared, 77 s missed 60
and the slowest took 14.0 ms.

install gives each camera service a CPUAffinity drop-in, restarts the running ones and checks where they now run,
and only then writes the partition file the loop reads, so the loop never keeps to its CPUs while the cameras can
still use them; remove takes the file away first for the same reason. Both refuse while a Helm session runs on
the robot: restarting a camera interrupts its stream.

The split also keeps CPU 3 for the head's receiver alone (2026-11-03): beside the cameras on 0-3 its 10 ms ticks
started up to 15 ms late, and one late tick stopped the head mid-session. Installing again moves an older split to
this one; Helm, which keeps itself to the background CPUs, moves when it next starts (a deploy restarts it).

The kernel's own work keeps to the background CPUs too (2026-12-18). Its disk write-back ran on the quiet control
CPUs while an episode was written to the NVMe drive, so the drive's completions came back on those CPUs' queues,
whose interrupt threads run SCHED_FIFO 50, above the arms' receiver (40): the receiver's ticks came up to 9 ms late
and a command expired, mid-task, three times in an evening. Writing 3 GB from the background CPUs with nothing else
running reproduced it: a SCHED_FIFO 40 thread on CPUs 4-5 woke up to 7.2 ms late (0.13 ms idle), and nine in ten of
the drive's interrupts were for CPUs 4-5's queues. install therefore writes KERNEL_SCRIPT and KERNEL_UNIT, which at
every boot hold the kernel's unbound work (workqueues, kernel threads not bound to a CPU) to the background CPUs and
run the NVMe interrupt threads below the loop (KERNEL_IRQ_PRIORITY), so I/O started on a control CPU anyway (work
over SSH there) waits for the loop and the receiver rather than stopping them. remove stops the unit, which puts
both back, and deletes it.

The USB host's deferred work runs at that priority too (2026-12-21). Both CAN adapters and every camera sit behind one
USB controller whose interrupt lands on CPU 0, and the kernel finishes their transfers in softirq work there; when it
falls behind, ksoftirqd/0 does it, at normal priority, below the NVMe interrupt threads and beside the cameras and Helm.
It had waited 532 s to run against 127 s running since boot, and in a replay soak no drive's reply reached the arms'
receiver for 31 ms, on both buses at once, though it sent every 2.5 ms: the receiver braked on a command it got too
late and cut the arms' torque when their feedback went stale. apply runs the background CPUs' ksoftirqd threads
SCHED_FIFO KERNEL_SOFTIRQ_PRIORITY, above the NVMe threads and below the loop; restore puts them back to normal.
"""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

from robot_platform.control.scheduling import LOOP_PRIORITY, PARTITION, cpu_partition, head_cpus

CONTROL = (4, 5)
HEAD = (3,)
BACKGROUND = (0, 1, 2)
SERVICES = ('aizee-scene-cam.service', 'minerva-left-wrist.service', 'minerva-right-wrist.service')
DROP_IN = '50-minerva-cpu-partition.conf'
# The LimitRTPRIO drop-in an earlier install gave the robot user's service manager (user@UID.service), to run the
# head's receiver real-time: the manager's systemd-user PAM session drops the limit, so it never took (2026-11-03).
# install and remove delete it.
STALE_DROP_IN = '50-minerva-realtime.conf'
UNITS = PurePosixPath('/etc/systemd/system')
ONLINE = PurePosixPath('/sys/devices/system/cpu/online')
WORKQUEUES = PurePosixPath('/sys/devices/virtual/workqueue/cpumask')  # Where unbound kernel work may run.
# Root's, at a fixed path: a unit that runs as root never runs a file the robot's user may change (the release).
KERNEL_SCRIPT = PurePosixPath('/usr/local/sbin/minerva-kernel-work')
KERNEL_UNIT = 'minerva-kernel-work.service'
KERNEL_IRQ_PRIORITY = LOOP_PRIORITY - 5  # The NVMe interrupt threads': below the loop and the receiver.
# The background CPUs' ksoftirqd threads': above the NVMe threads, so the USB host's deferred work (the arms' CAN
# replies) runs before disk completions and every normal process there, and still below the loop and the receiver.
KERNEL_SOFTIRQ_PRIORITY = KERNEL_IRQ_PRIORITY + 1
DEFAULT_IRQ_PRIORITY = 50  # The kernel's own for interrupt threads.
SESSION = 'robot_platform.helm.edge'  # The command line of a Helm session's loop on the robot.


def cpu_list(text):
    """'0-3,5' -> {0, 1, 2, 3, 5}"""
    cpus = set()
    for part in text.strip().split(','):
        first, _, last = part.partition('-')
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def cpu_mask(cpus):
    """{0, 1, 2} -> '07', as the workqueue cpumask takes it."""
    return format(sum(1 << cpu for cpu in cpus), '02x')


def mask_cpus(text):
    """'07' or '00000000,0000003f' (the kernel's form) -> {0, 1, 2}"""
    value = int(text.strip().replace(',', '') or '0', 16)
    return {cpu for cpu in range(value.bit_length()) if value >> cpu & 1}


def kernel_script(background, online):
    """The script KERNEL_UNIT runs as root: apply at boot, restore when stopped (remove)."""
    keep, every = ','.join(map(str, sorted(background))), ','.join(map(str, sorted(online)))
    softirq = '|'.join(f'ksoftirqd/{cpu}' for cpu in sorted(background))
    return f"""#!/bin/sh
# robot_platform.ops.cpu_partition: the kernel's own work keeps off the arms' control CPUs and the head's CPU.
# Its disk write-back on the control CPUs brought the NVMe drive's completions back there, in interrupt threads
# above the arms' receiver, whose ticks came up to 9 ms late and let a command expire (2026-12-18).
# The USB host's deferred work on those CPUs (ksoftirqd) waited behind them and the arms' CAN replies with it: no
# drive's reply reached the receiver for 31 ms, on both buses (2026-12-21).
# apply: unbound workqueues and kernel threads not bound to a CPU run on CPUs {keep}; NVMe interrupt threads
#        run SCHED_FIFO {KERNEL_IRQ_PRIORITY} and the ksoftirqd threads of CPUs {keep} SCHED_FIFO
#        {KERNEL_SOFTIRQ_PRIORITY}, below the teleop loop and the receiver.
# restore: every CPU ({every}), SCHED_FIFO {DEFAULT_IRQ_PRIORITY} and ksoftirqd at normal priority again.
case "$1" in
apply) mask={cpu_mask(background)}; cpus={keep}; priority={KERNEL_IRQ_PRIORITY}; softirq="-f -p {KERNEL_SOFTIRQ_PRIORITY}" ;;
restore) mask={cpu_mask(online)}; cpus={every}; priority={DEFAULT_IRQ_PRIORITY}; softirq="-o -p 0" ;;
*) echo "usage: $0 apply|restore" >&2; exit 2 ;;
esac
echo "$mask" > {WORKQUEUES} || exit 1
for pid in 2 $(ps -o pid= --ppid 2); do
    taskset -apc "$cpus" "$pid" >/dev/null 2>&1  # A kernel thread bound to its CPU refuses, and stays there.
done
for pid in $(ps -o pid= --ppid 2); do
    case "$(cat /proc/$pid/comm 2>/dev/null)" in
    irq/*-nvme*) chrt -f -p "$priority" "$pid" >/dev/null || exit 1 ;;
    {softirq}) chrt $softirq "$pid" >/dev/null || exit 1 ;;
    esac
done
exit 0
"""


def kernel_unit():
    return f"""# robot_platform.ops.cpu_partition: the kernel's own work keeps off the arms' control CPUs.
[Unit]
Description=Minerva: keep the kernel's own work (disk write-back, NVMe interrupts) off the arms' control CPUs
After=local-fs.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={KERNEL_SCRIPT} apply
ExecStop={KERNEL_SCRIPT} restore

[Install]
WantedBy=multi-user.target
"""


def drop_in(cpus=BACKGROUND):
    return (
        '# robot_platform.ops.cpu_partition: this camera keeps off the control CPUs.\n'
        '[Service]\nCPUAffinity=\nCPUAffinity=' + ' '.join(map(str, cpus)) + '\n'
    )


class Host:
    """The robot's files, processes and services. Tests root it in a directory and record systemctl."""

    def __init__(self, root='/', systemctl=None):
        self.root = Path(root)
        self._systemctl = systemctl

    def path(self, absolute):
        return self.root.joinpath(*PurePosixPath(absolute).parts[1:])

    def systemctl(self, *args):
        if self._systemctl is not None:
            return self._systemctl(*args)
        return subprocess.run(['systemctl', *args], check=True, capture_output=True, text=True).stdout

    def main_pid(self, unit):
        return int(self.systemctl('show', '-p', 'MainPID', '--value', unit).strip() or 0)

    def sessions(self):
        """Processes running a Helm session's loop."""
        found = []
        for entry in self.path('/proc').iterdir():
            if entry.name.isdigit():
                try:
                    argv = (entry / 'cmdline').read_bytes().split(b'\0')
                except OSError:
                    continue
                if SESSION.encode() in argv:
                    found.append(int(entry.name))
        return found

    def workqueue_cpus(self):
        """The CPUs unbound kernel work may run on, or None where the kernel does not say."""
        try:
            return mask_cpus(self.path(WORKQUEUES).read_text())
        except (OSError, ValueError):
            return None

    def nvme_interrupt_priorities(self):
        """{name: SCHED_FIFO priority} of each NVMe interrupt thread (irq/N-nvme0qM): 0 for one not real-time."""
        return self._priorities(lambda name: name.startswith('irq/') and '-nvme' in name)

    def softirq_priorities(self, cpus):
        """{name: SCHED_FIFO priority} of the ksoftirqd thread of each of `cpus`: 0 for one not real-time."""
        names = {f'ksoftirqd/{cpu}' for cpu in cpus}
        return self._priorities(names.__contains__)

    def _priorities(self, wanted):
        found = {}
        for entry in self.path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                name = (entry / 'comm').read_text().strip()
                if not wanted(name):
                    continue
                stat = (entry / 'stat').read_text()
            except OSError:
                continue  # Not a kernel thread's, or it has ended.
            fields = stat[stat.rindex(')') + 2 :].split()  # Field 3 (state) onwards; comm may hold spaces.
            found[name] = int(fields[37])  # Field 40: rt_priority (0 for a thread that is not real-time).
        return found

    def cpus(self, pid):
        """{thread: the CPUs it may run on} for every thread of `pid`."""
        result = {}
        try:
            tasks = list((self.path('/proc') / str(pid) / 'task').iterdir())
        except FileNotFoundError:
            return result  # The process has ended (a camera that failed to start is restarted by systemd).
        for task in tasks:
            try:
                status = (task / 'status').read_text()
            except OSError:
                continue  # That thread has ended.
            for line in status.splitlines():
                if line.startswith('Cpus_allowed_list:'):
                    result[int(task.name)] = cpu_list(line.split(':', 1)[1])
        return result


def _write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    partial.write_text(text, encoding='utf-8')
    os.chmod(partial, mode)
    os.replace(partial, path)


def _unlink(paths):
    """Delete each of `paths` that exists, and its drop-in directory once that is empty."""
    for path in paths:
        if path.exists():
            path.unlink()
            if not any(path.parent.iterdir()):
                path.parent.rmdir()


def _stale(host):
    """Every user service manager's STALE_DROP_IN."""
    return sorted(host.path(UNITS).glob('user@*.service.d/' + STALE_DROP_IN))


def _quiet(host):
    sessions = host.sessions()
    if sessions:
        raise RuntimeError(
            f'A Helm session is running on this robot (process {sessions[0]}); stop it in Helm '
            'first: restarting a camera interrupts its stream.'
        )


def _restart(host):
    """Reload the units, restart the running cameras; {unit: CPUs of each thread of its new process, or None}."""
    host.systemctl('daemon-reload')
    placed = {}
    for unit in SERVICES:
        host.systemctl('try-restart', unit)  # Only a running service restarts; a stopped one keeps stopped.
        pid = host.main_pid(unit)
        placed[unit] = host.cpus(pid) if pid else None
    return placed


def install(host=None, control=CONTROL, background=BACKGROUND, head=HEAD):
    host = host or Host()
    _quiet(host)
    online = cpu_list(host.path(ONLINE).read_text())
    groups = (control, background, head)
    if not set().union(*map(set, groups)) <= online or any(set(a) & set(b) for a, b in combinations(groups, 2)):
        raise RuntimeError(
            f'CPUs {sorted(online)} are online here: control {list(control)}, background '
            f'{list(background)} and head {list(head)} must be online and apart. Check the power mode '
            '(nvpmodel).'
        )
    for unit in SERVICES:
        if host.systemctl('show', '-p', 'LoadState', '--value', unit).strip() != 'loaded':
            raise RuntimeError(f'{unit} is not installed here.')
    partition = host.path(PARTITION)
    if partition.exists():
        partition.unlink()  # An older split's: the loop keeps to no CPUs while the cameras move.
    for unit in SERVICES:
        _write(host.path(UNITS / (unit + '.d') / DROP_IN), drop_in(background))
    _unlink(_stale(host))  # It never took, so its manager (Helm's) needs no restart.
    _write(host.path(KERNEL_SCRIPT), kernel_script(background, online), mode=0o755)
    _write(host.path(UNITS / KERNEL_UNIT), kernel_unit())
    placed = _restart(host)
    stray = {
        unit: sorted(set().union(*threads.values()))
        for unit, threads in placed.items()
        if threads and any(cpus != set(background) for cpus in threads.values())
    }
    if stray:
        raise RuntimeError(
            f'Cameras still run outside CPUs {list(background)}: {stray}. The loop was left '
            'unpinned; run remove, then check the units with systemctl cat.'
        )
    _write(
        partition,
        json.dumps(
            {'control': list(control), 'background': list(background), 'head': list(head), 'services': list(SERVICES)},
            indent=2,
        )
        + '\n',
    )
    cpu_partition(partition), head_cpus(partition)  # The loop and the head read it back the same way.
    host.systemctl('enable', KERNEL_UNIT)
    host.systemctl('restart', KERNEL_UNIT)  # Applies it now, as at every boot, and again after an earlier install.
    placed, interrupts = host.workqueue_cpus(), host.nvme_interrupt_priorities()
    softirq = host.softirq_priorities(background)
    left = sorted(name for name, priority in interrupts.items() if priority != KERNEL_IRQ_PRIORITY) + sorted(
        name for name, priority in softirq.items() if priority != KERNEL_SOFTIRQ_PRIORITY
    )
    if placed != set(background) or left:
        raise RuntimeError(
            f"The kernel's unbound work may run on CPUs {sorted(placed or ())} (wanted {list(background)})"
            + (f' and {", ".join(left)} kept their priority' if left else '')
            + f': see systemctl status {KERNEL_UNIT}. The cameras and the loop are split as before.'
        )
    return status(host)


def remove(host=None):
    host = host or Host()
    _quiet(host)
    partition = host.path(PARTITION)
    if partition.exists():
        partition.unlink()  # First: the loop stops keeping to its CPUs before the cameras may use them.
    if host.path(UNITS / KERNEL_UNIT).exists():
        host.systemctl('disable', '--now', KERNEL_UNIT)  # Stopping it restores the kernel's placement.
    for path in (host.path(UNITS / KERNEL_UNIT), host.path(KERNEL_SCRIPT)):
        if path.exists():
            path.unlink()
    _unlink([host.path(UNITS / (unit + '.d') / DROP_IN) for unit in SERVICES] + _stale(host))
    _restart(host)
    return status(host)


def status(host=None):
    host = host or Host()
    partition = cpu_partition(host.path(PARTITION))
    head = head_cpus(host.path(PARTITION))
    report = {
        'partition': None
        if partition is None
        else {
            'control': sorted(partition[0]),
            'background': sorted(partition[1]),
            'head': None if head is None else sorted(head),
        },
        'kernel': {
            'unit': host.path(UNITS / KERNEL_UNIT).exists(),
            'workqueue_cpus': None if (cpus := host.workqueue_cpus()) is None else sorted(cpus),
            'nvme_interrupts': host.nvme_interrupt_priorities(),
            'softirq_threads': host.softirq_priorities(partition[1] if partition is not None else BACKGROUND),
        },
        'cameras': {},
        'sessions': {},
    }
    for unit in SERVICES:
        pid = host.main_pid(unit)
        threads = host.cpus(pid) if pid else {}
        report['cameras'][unit] = {
            'drop_in': host.path(UNITS / (unit + '.d') / DROP_IN).exists(),
            'pid': pid or None,
            'cpus': sorted(set().union(*threads.values())) if threads else None,
        }
    for pid in host.sessions():
        threads = host.cpus(pid)
        report['sessions'][pid] = sorted(set().union(*threads.values())) if threads else None
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python3 -m robot_platform.ops.cpu_partition',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('action', choices=('install', 'remove', 'status'))
    args = parser.parse_args(argv)
    if args.action != 'status' and getattr(os, 'geteuid', lambda: -1)() != 0:
        print('install and remove change systemd units: run them with sudo.', file=sys.stderr)
        return 2
    if args.action != 'status' and not sys.flags.dont_write_bytecode:
        print(
            'Run as sudo python3 -B -m robot_platform.ops.cpu_partition, so no root-owned bytecode is left '
            'in the release.',
            file=sys.stderr,
        )
        return 2
    try:
        report = {'install': install, 'remove': remove, 'status': status}[args.action]()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

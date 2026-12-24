"""Let the robot user's services run real-time (SCHED_FIFO): the arms' receiver and the teleop loop's own thread take
it where they may (control.scheduling.prefer_realtime). At normal priority the receiver stalled 13.4 ms between two
of its 2.5 ms ticks, past its 10 ms lateness bound, and stopped the arms twice in one session (2026-12-14).

On the Jetson, once, from the active release:
    cd ~/minerva/current/src && sudo python3 -B -m robot_platform.ops.realtime install
`remove` undoes it; `status` (no sudo) reports it. -B: a root run must not leave root-owned bytecode in the release.

The limit goes where a session's processes take their limits from: PAM (pam_limits reading limits.d). Helm starts
each session's loop through its own loopback SSH login, which PAM gives the limit, and the receiver is the loop's child,
so a session started after install holds it: nothing restarts. (A LimitRTPRIO drop-in on user@UID.service never took:
its manager's systemd-user PAM session sets the limits again, 2026-11-03; ops.cpu_partition removes it.) status shows
the limits a running session's loop holds. install refuses while a Helm session runs.

It also lifts the locked-memory limit, so the arms' and the head's receivers keep their pages in RAM (mlockall,
rust control_core memory_lock): in soak 7 (2026-12-21) a page of the arms' receiver, dropped while the session's logs
filled the page cache, was read back from the SD card mid-run; in that minute Helm saw drive feedback 25.4 ms old,
against the receiver's 30 ms feedback timeout. The receivers lock only under an unlimited limit.
"""

import argparse
import json
import os
import sys

from robot_platform.ops.cpu_partition import Host, _quiet, _write

LIMITS = '/etc/security/limits.d/50-minerva-realtime.conf'
RTPRIO = 50  # Above the receiver's and the loop's priorities (control.scheduling), below the kernel's own threads.
MEMLOCK = 'unlimited'  # The receivers lock their pages only under an unlimited limit (memory_lock in control_core).


def limits_text(user):
    return (
        "# robot_platform.ops.realtime: the arms' receiver and the teleop loop may run SCHED_FIFO,\n"
        '# and the receivers may lock their memory in RAM.\n'
        f'{user} - rtprio {RTPRIO}\n'
        f'{user} - memlock {MEMLOCK}\n'
    )


def session_limit(host):
    """(A running session loop's process id, the SCHED_FIFO priority it may take), or (None, None) with none running."""
    pid, limits = session_limits(host)
    return pid, limits.get('realtime')


def session_limits(host):
    """(A running session loop's process id, {'realtime': its SCHED_FIFO limit, 'memlock': its locked-memory limit
    in bytes or 'unlimited'}), or (None, {}) with none running."""
    for pid in host.sessions():
        try:
            lines = (host.path('/proc') / str(pid) / 'limits').read_text().splitlines()
        except OSError:
            continue
        limits = {}
        for line in lines:
            try:
                if line.startswith('Max realtime priority'):
                    soft = line.split()[3]
                    limits['realtime'] = 99 if soft == 'unlimited' else int(soft)
                elif line.startswith('Max locked memory'):
                    soft = line.split()[3]
                    limits['memlock'] = soft if soft == 'unlimited' else int(soft)
            except (ValueError, IndexError):
                continue
        if limits:
            return pid, limits
    return None, {}


def install(host=None, user=None):
    host = host or Host()
    _quiet(host)
    user = user or os.environ.get('SUDO_USER') or 'ltr'
    _write(host.path(LIMITS), limits_text(user))
    return status(host)


def remove(host=None):
    host = host or Host()
    _quiet(host)
    path = host.path(LIMITS)
    if path.exists():
        path.unlink()
    return status(host)


def status(host=None):
    host = host or Host()
    pid, limits = session_limits(host)
    text = host.path(LIMITS).read_text(encoding='utf-8') if host.path(LIMITS).exists() else None
    entries = [line for line in text.strip().splitlines() if not line.startswith('#')] if text else []
    return {
        'limits_file': entries or None,
        'session_pid': pid,
        'session_realtime_limit': limits.get('realtime'),
        'session_memlock_limit': limits.get('memlock'),
        'note': f'A session started after install may run its receiver and loop SCHED_FIFO (up to {RTPRIO}), and its '
        'receivers lock their memory in RAM.',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python3 -m robot_platform.ops.realtime',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('action', choices=('install', 'remove', 'status'))
    args = parser.parse_args(argv)
    if args.action != 'status' and getattr(os, 'geteuid', lambda: -1)() != 0:
        print('install and remove change the system limits: run them with sudo.')
        return 2
    if args.action != 'status' and not sys.flags.dont_write_bytecode:
        print(
            'Run as sudo python3 -B -m robot_platform.ops.realtime, so no root-owned bytecode is left in the release.'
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

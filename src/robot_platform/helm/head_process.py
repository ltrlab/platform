"""Subprocess owner for Minerva head teleop (extracted from helm.head_teleop)."""

from collections import deque
import math
import threading

from .head_teleop import LAND_S, START_S, aimed, serve_head


class HeadProcess:
    """A live head in a process of its own (serve_head), beside the arms' loop (helm.teleop), which talks to it as
    to HeadTeleop and HeadLoop together. On a thread in the arms' process the head shared their interpreter, and the
    arms' slow cycles kept time with its 40 ms cycle (phase-locked, R 0.7, in two full VR sessions): one of their
    commands expired (2026-10-31, live-20261031T195313Z, "command_expired · wrong_owner"). Nothing here waits for the
    head: actions and headset poses go to a sender thread, the head's status comes back on a reader thread, and the
    arms' side reads the last of it. `open_receiver` and `open_harness` go to the child (module-level callables)."""

    # The head's close: its Return first, if it was still powered (land, LAND_S at most), then its torque off at its
    # rest and its service stopped (a few seconds).
    JOIN_S = LAND_S + 10.0

    def __init__(self, bundle, *, live=True, open_receiver=None, open_harness=None, start_s=START_S):
        self.bundle, self.live = bundle, live
        self.open_receiver, self.open_harness, self.start_s = open_receiver, open_harness, start_s
        self.session = None  # True once built: the arms' side asks as it asks HeadTeleop.
        self.scheduling = []
        self._fault = None
        self._status, self._word = None, {}
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._actions = deque()
        self._pose = None
        self._aim = self._aimed = None  # The aim to send, and the last one taken here: the status is a cycle behind it.
        self._numbered = self._restarts = 0
        self._closing, self._closed = False, None
        self._process = self._conn = None
        self._threads = []

    @classmethod
    def instead_of(cls, head):
        """The process for an unbuilt HeadTeleop, with its openers where they are not its own (a test's harness)."""
        own = lambda opener: None if getattr(opener, '__self__', None) is head else opener  # noqa: E731
        return cls(
            head.bundle, live=head.live, open_receiver=own(head.open_receiver), open_harness=own(head.open_harness)
        )

    # -- HeadTeleop's face -----------------------------------------------------------------------

    @property
    def fault(self):
        with self._lock:
            return self._fault or self._word.get('fault')

    @fault.setter
    def fault(self, value):
        with self._lock:
            self._fault = value

    @property
    def state(self):
        with self._lock:
            return self._word.get('state')

    @property
    def returning(self):
        with self._lock:
            return self._word.get('returning')

    def status(self):
        with self._lock:
            status = dict(self._status) if self._status is not None else {'state': None}
            if self._fault:
                status['fault'] = self._fault
            return status

    def pose(self, yaw, pitch, *, now=None):
        if not (math.isfinite(yaw) and math.isfinite(pitch)):
            raise ValueError('A headset pose is finite yaw and pitch')
        with self._wake:
            self._pose = (float(yaw), float(pitch))  # Only the newest goes.
            self._wake.notify()

    def aim(self, request):
        """HeadTeleop.aim, checked here against the head's last status and sent on: the newest only. Returns the
        angles asked for, inside its range (the head's process keeps them clear of the shoulder too)."""
        with self._wake:
            look = (self._status or {}).get('look')
            if look is None:
                raise ValueError('The head is still starting')
            # Both angles: an aim this one replaces before it went may have changed the other.
            self._aim = self._aimed = aimed(request, self._aimed or look, look['range'], look.get('table'))
            self._wake.notify()
            return dict(self._aimed)

    # -- HeadLoop's face -------------------------------------------------------------------------

    def post(self, action):
        if action is None:
            return
        with self._wake:
            if not self._actions or self._actions[-1][:2] != ('action', action):  # A faulted loop repeats its action.
                self._numbered += 1
                self._actions.append(('action', action, self._numbered))
            self._wake.notify()

    @property
    def restartable(self):
        """Whether a restart can reach the head: its process built it and runs on (it ended: no)."""
        with self._lock:
            alive = self._process is not None and self._closed is None and not self._closing
            return bool(self.session) and alive and not self._fault and self._process.is_alive()

    def restart(self):
        """Ask the head's process to re-arm the faulted head (HeadTeleop.restart), after the actions before it. The
        outcome comes back in its status: `restart_pending`, then `fault` (None once re-armed) and `restart_refused`."""
        with self._wake:
            self._restarts += 1
            self._actions.append(('restart', self._restarts))
            self._wake.notify()

    @property
    def restart_pending(self):
        with self._lock:
            return self._word.get('restart', (0, None))[0] < self._restarts

    @property
    def restart_refused(self):
        """Why the last restart did not re-arm the head, once it was taken; None if it did, or none was asked."""
        with self._lock:
            number, refused = self._word.get('restart', (0, None))
            return refused if number == self._restarts else None

    @property
    def pending(self):
        """Whether actions wait for the head: here, on their way, or in its loop (a landing session waits too)."""
        with self._lock:
            waiting = bool(self._actions) or self._word.get('received', 0) < self._numbered
            return waiting or bool(self._word.get('pending'))

    def stop(self):
        """Its cycles end with close(), in its own process."""

    # -- the process -----------------------------------------------------------------------------

    def build(self):
        import multiprocessing
        from robot_platform.models.urdf import verified_assets

        context = multiprocessing.get_context('spawn')  # Never a fork of the arms' process, its threads and locks.
        conn, child = context.Pipe()
        self._process = context.Process(
            target=serve_head,
            name='helm-head',
            daemon=True,
            args=(self.bundle, self.live, child, self.open_receiver, self.open_harness, verified_assets()),
        )
        self._process.start()
        child.close()
        self._conn = conn
        if not conn.poll(self.start_s):
            raise RuntimeError(f'the head process did not answer within {self.start_s:g} s')
        try:
            message = conn.recv()
        except EOFError:
            self._process.join(2.0)
            raise RuntimeError(
                f'the head process ended before it answered (exit code {self._process.exitcode})'
            ) from None
        if message[0] == 'fault':
            raise RuntimeError(message[1])
        self.scheduling, self.session = message[1], True
        self._threads = [
            threading.Thread(target=self._send, daemon=True, name='helm-head-send'),
            threading.Thread(target=self._read, daemon=True, name='helm-head-read'),
        ]
        for thread in self._threads:
            thread.start()

    def _send(self):
        while True:
            with self._wake:
                self._wake.wait_for(
                    lambda: self._actions or self._pose is not None or self._aim is not None or self._closing
                )
                actions, pose, aim, closing = list(self._actions), self._pose, self._aim, self._closing
                self._actions.clear()
                self._pose = self._aim = None
            try:
                for message in actions:
                    self._conn.send(message)
                if pose is not None:
                    self._conn.send(('pose', *pose))
                if aim is not None:
                    self._conn.send(('aim', aim))
                if closing:
                    self._conn.send(('close',))
                    return
            except (OSError, EOFError, ValueError):
                return

    def _read(self):
        try:
            while True:
                message = self._conn.recv()
                with self._lock:
                    if message[0] == 'status':
                        self._status, self._word = message[1], message[2]
                    elif message[0] == 'closed':
                        self._closed = message[1] or ''
                        return
        except (EOFError, OSError):
            with self._lock:
                if not self._closing and not self._fault:
                    self._fault = 'the head process ended unexpectedly'

    def close(self):
        if self._process is None:
            return
        with self._wake:
            self._closing = True
            self._wake.notify_all()
        if self.session is not None:
            for thread in self._threads:
                thread.join(self.JOIN_S)
        self._process.join(self.JOIN_S)
        stuck = self._process.is_alive()
        if stuck:
            self._process.terminate()
            self._process.join(2.0)
        self._conn.close()
        if stuck:
            raise RuntimeError('the head process did not close in time: stopped')
        if self._closed:
            raise RuntimeError(self._closed)

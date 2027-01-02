"""Helm's live view of the arms, kept running whenever Minerva is online.

The stopped reader (helm.link) reads every drive with its torque off; nothing in
it can enable a motor. LiveView starts it whenever Minerva is reached over the
tether and nothing else holds the motors (a teleop session, a servo sweep or
return, Minerva Check), stops it before one of those starts, and starts it again
once it ends. When Minerva is offline the reader's connection fails; it tries
again every OFFLINE_RETRY_S. Disconnect in Helm's header turns the live view
off, Connect turns it on again.
"""

import threading
import time

POLL_S = 1.0
OFFLINE_RETRY_S = 10.0
# After the reader stops for a session, it stays off this long for the session to take the motors. A session
# holding them keeps it off; one that never started lets it start again.
HANDOFF_S = 5.0


from .session import WIRED


class LiveView:
    """`owner()` names what holds the arms' motors (or None). Optional `head_setup` and `head_owner()` keep the
    neck's limp reader running alongside it whenever no session holds the head. Call tick() to act now; start() polls."""

    def __init__(
        self,
        session,
        link,
        owner,
        *,
        head_setup=None,
        head_owner=None,
        clock=time.monotonic,
        poll_s=POLL_S,
        retry_s=OFFLINE_RETRY_S,
        handoff_s=HANDOFF_S,
    ):
        self.session, self.link, self.owner = session, link, owner
        self.head_setup = head_setup
        self.head_owner = head_owner or owner
        self.clock, self.poll_s, self.retry_s, self.handoff_s = clock, poll_s, retry_s, handoff_s
        self.enabled = True
        self.head_enabled = True
        self._lock = threading.Lock()
        self._quiet_until = 0.0
        self._head_quiet_until = 0.0
        self._failed = False
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name='helm-live-view')
            self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def _run(self):
        while not self._stop.wait(self.poll_s):
            try:
                self.tick()
            except Exception:  # The reader reports its own failures; the view keeps trying.
                pass

    def tick(self):
        """Start the arm and/or head reader when it should run and doesn't. True when either was started."""
        started = False
        with self._lock:
            now = self.clock()
            if not self.enabled or getattr(self.session, 'connection', 'tether') not in WIRED:
                return False
            if not self.link.running and now >= self._quiet_until and self.owner() is None:
                if self.session.feed.get('state') == 'fault' and not self._failed:
                    # Its last try failed (Minerva offline, or a fault it names): try again in a while.
                    self._failed, self._quiet_until = True, now + self.retry_s
                else:
                    self._failed = False
                    self.link.connect()
                    started = True
            if (
                self.head_enabled
                and self.head_setup is not None
                and not self.head_setup.reading
                and now >= self._head_quiet_until
                and self.head_owner() is None
            ):
                try:
                    self.head_setup.start()
                    started = True
                except (OSError, ValueError, RuntimeError):
                    self._head_quiet_until = now + self.retry_s
        return started

    def yield_motors(self):
        """Stop the arm reader for a session that needs the motors (blocks until its CAN links are down)."""
        with self._lock:
            self._quiet_until = self.clock() + self.handoff_s
        self.link.disconnect()

    def yield_head(self):
        """Stop the head reader for a session that needs the head's serial port."""
        with self._lock:
            self._head_quiet_until = self.clock() + self.handoff_s
        if self.head_setup is not None:
            self.head_setup.stop()

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)
            self.head_enabled = bool(enabled)
            self._quiet_until, self._head_quiet_until, self._failed = 0.0, 0.0, False

    def set_head_enabled(self, enabled):
        with self._lock:
            self.head_enabled = bool(enabled)
            self._head_quiet_until = 0.0

    def snapshot(self):
        return {'enabled': self.enabled, 'owner': self.owner()}

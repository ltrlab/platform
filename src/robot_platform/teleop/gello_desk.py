"""What the GELLO bridge and its tray icon on Windows say to each other (teleop.gello_bridge, teleop.gello_tray).

The bridge runs outside the desktop, from startup, whether anyone is logged in or not: Windows gives such a process no
icon. The icon is a program of its own in the operator's desktop, and the two meet in one folder that only the
operator's account writes (`--control`):

- `status.json`, the bridge's: what it is doing, written when that changes and at least every WRITE_EVERY_S. One older
  than STALE_S means the bridge is not running.
- `command.json`, the icon's: one request (DO), taken within half a second. One older than COMMAND_STALE_S is dropped,
  so nothing asked before a restart happens after it. `end` is the installer's (scripts/install_gello_bridge.ps1):
  outside the desktop, only the bridge itself or an administrator can end it.

The bridge decides, not the icon: while a teleop session uses the leaders it refuses to reconnect, pause or end. None
of this touches a leader sample: those are served by the link's own process (teleop.leader_link).
"""

import json
import os
from pathlib import Path
import threading
import time

SCHEMA = 1
STATUS, COMMAND = 'status.json', 'command.json'
DO = ('reconnect', 'pause', 'resume', 'end')
WRITE_EVERY_S = 5.0
STALE_S = 15.0
COMMAND_STALE_S = 10.0
TICK_S = 0.5
BUSY = 'A teleop session is using the leaders: stop it in Helm first'


def write_json(path, value, *, tries=5):
    """Replace `path` whole. Windows refuses while the other side has it open, for a moment: try again."""
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value), encoding='utf-8')
    for left in reversed(range(tries)):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if not left:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(0.02)


def read_json(path):
    """The object in `path`, or None: absent, unreadable just now, or not one."""
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def ask(folder, do, *, clock=time.time):
    """The icon's request to the bridge."""
    if do not in DO:
        raise ValueError(f'The bridge does {", ".join(DO)}, not {do!r}')
    write_json(Path(folder) / COMMAND, {'schema': SCHEMA, 'do': do, 'at': clock()})


class Desk:
    """The bridge's end: reports what it is doing, and does what the icon asks between and during its connections."""

    def __init__(self, folder, *, note=lambda: '', clock=time.time):
        """`note`: the bridge's last log line, shown while it has no connection."""
        self.folder, self.note, self.clock = Path(folder), note, clock
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._wake, self._ended = threading.Event(), threading.Event()
        self.stop = threading.Event()  # Set when the bridge is asked to end: what gello_bridge.run stops on.
        self.paused, self.session, self.address = False, None, None
        self.refused = None  # Why the last request was not done.
        self._said, self._said_at = None, 0.0
        self._thread = None

    # -- the bridge's loop ---------------------------------------------------------------

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name='bridge-desk')
        self._thread.start()
        return self

    def began(self, session, address):
        """A connection opened: True if it may serve, False if the bridge was paused meanwhile."""
        with self._lock:
            if self.paused:
                return False
            self.session, self.address = session, address
            return True

    def finished(self):
        with self._lock:
            self.session = None

    def rest(self, stop, seconds):
        """The pause between two attempts: cut short by a request to reconnect, and as long as the bridge is paused."""
        until = time.monotonic() + seconds
        while not stop.is_set() and (self.paused or time.monotonic() < until):
            if self._wake.wait(0.2):
                self._wake.clear()
                if not self.paused:
                    return

    def close(self):
        """The bridge ends: say so, rather than leave the icon to notice the silence."""
        self._ended.set()
        if self._thread is not None:
            self._thread.join(2.0)
        try:
            write_json(self.folder / STATUS, {'schema': SCHEMA, 'state': 'stopped', 'at': self.clock()})
        except OSError:
            pass

    # -- the files -----------------------------------------------------------------------

    def _run(self):
        while not self._ended.is_set():
            self.tick()
            self._ended.wait(TICK_S)

    def tick(self):
        try:
            self._obey()
            self._report()
        except OSError:  # A full or locked disk costs the icon its news, never the bridge its work.
            pass

    def _obey(self):
        path = self.folder / COMMAND
        asked = read_json(path)
        if asked is None:
            return
        path.unlink(missing_ok=True)
        do, at = asked.get('do'), asked.get('at')
        if do not in DO or type(at) not in (int, float) or abs(self.clock() - at) > COMMAND_STALE_S:
            return
        with self._lock:
            self.refused = None
            if do == 'resume':
                self.paused = False
            elif self.session is not None and not self.session.leave():
                self.refused = BUSY
                return
            elif do == 'pause':
                self.paused = True
            elif do == 'end':
                self.stop.set()
        self._wake.set()

    def status(self):
        with self._lock:
            session, paused, address = self.session, self.paused, self.address
        helm = getattr(session, 'helm', None)
        found = {'state': 'paused' if paused else 'connected' if helm else 'searching', 'pid': os.getpid()}
        if helm and not paused:
            found.update(host=helm.get('host'), path=helm.get('path'), address=address, leaders=session.leaders_in)
            found['problem'] = session.problem
        elif not paused:
            found['problem'] = str(self.note())[:300] or None
        found['refused'] = self.refused
        return found

    def _report(self):
        found, now = self.status(), self.clock()
        if found == self._said and 0 <= now - self._said_at < WRITE_EVERY_S:
            return
        write_json(self.folder / STATUS, {'schema': SCHEMA, 'at': now, **found})
        self._said, self._said_at = found, now

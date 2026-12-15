"""The GELLO bridge's icon on Windows: what it says of the bridge, what its menu offers, and the bridge's end, which
decides: it reconnects and pauses when asked, and refuses both while a teleop session uses the leaders."""

import io
import json
import struct
import threading
import time

import pytest

from robot_platform.teleop import gello_bridge
from robot_platform.teleop.gello_bridge import BridgeSession
from robot_platform.teleop.gello_desk import BUSY, COMMAND, COMMAND_STALE_S, STALE_S, STATUS, Desk, ask, read_json
from robot_platform.teleop.gello_tray import COLORS, GLYPHS, HELM_PORT, helm_url, icon_image, menu, view, write_ico

NOW = 1_000_000.0
CONNECTED = {'at': NOW, 'state': 'connected', 'host': 'minerva', 'address': '192.0.2.43', 'path': 'wired'}


class Session:
    """A connection as the desk sees one."""

    def __init__(self, helm=None, leaders=None):
        self.helm, self.leaders_in, self.problem, self.left = helm, leaders, None, 0

    def leave(self):
        if self.leaders_in == 'session':
            return False
        self.left += 1
        return True


def offered(seen):
    return {row[0]: row[2] for row in menu(seen, log='x.log') if row is not None and row[0] is not None}


def test_the_icon_says_whether_the_bridge_runs_is_looking_or_is_connected():
    cable = view(CONNECTED, NOW)
    assert (cable['tone'], cable['title']) == ('good', 'Connected to Minerva by cable')
    assert cable['url'] == f'https://192.0.2.43:{HELM_PORT}/' and cable['lines'] == ['Leaders: not in use']
    wifi = view({**CONNECTED, 'path': 'wifi'}, NOW)
    assert (wifi['tone'], wifi['title']) == ('attention', 'Connected to Minerva over Wi-Fi')
    assert view({**CONNECTED, 'path': None}, NOW)['title'] == 'Connected to Minerva'  # An older Helm does not say.
    looking = view({'at': NOW, 'state': 'searching', 'problem': 'cannot reach\n Minerva at 192.0.2.1'}, NOW)
    assert (looking['tone'], looking['lines']) == ('attention', ['cannot reach Minerva at 192.0.2.1'])
    # Nothing written yet, the bridge said it ended, it went silent, or a clock set back: not running.
    for status, now in (
        (None, NOW),
        ({'at': NOW, 'state': 'stopped'}, NOW),
        (CONNECTED, NOW + STALE_S + 1),
        (CONNECTED, NOW - STALE_S - 1),
        ({'state': 'connected'}, NOW),
    ):
        assert (view(status, now)['tone'], view(status, now)['state']) == ('off', 'stopped')
        assert offered(view(status, now)) == {
            'helm': False, 'reconnect': False, 'pause': False, 'log': True, 'close': True,
        }  # fmt: skip


def test_the_menu_offers_what_the_bridge_would_do():
    assert offered(view(CONNECTED, NOW)) == {
        'helm': True, 'reconnect': True, 'pause': True, 'log': True, 'close': True,
    }  # fmt: skip
    driving = view({**CONNECTED, 'leaders': 'session', 'refused': BUSY}, NOW)
    assert driving['tone'] == 'session' and BUSY in driving['lines']
    assert not offered(driving)['reconnect'] and not offered(driving)['pause'] and offered(driving)['helm']
    paused = offered(view({'at': NOW, 'state': 'paused'}, NOW))
    assert paused['resume'] and 'pause' not in paused and not paused['reconnect']
    assert 'log' not in {row[0] for row in menu(view(CONNECTED, NOW)) if row}  # No log named: none offered.
    unplugged = view({**CONNECTED, 'problem': 'No serial port for leader left'}, NOW)
    assert unplugged['tone'] == 'attention' and 'No serial port for leader left' in unplugged['lines']


def test_helm_opens_only_at_an_address():
    assert helm_url('10.42.0.1') == f'https://10.42.0.1:{HELM_PORT}/'
    for wrong in (None, '', 'example.com', '192.0.2.1/x', 'file:///c:/x'):
        assert helm_url(wrong) is None


def test_every_tone_has_a_picture_of_its_own(tmp_path):
    assert set(COLORS) == set(GLYPHS)
    assert all(len(rows) == 16 and {len(row) for row in rows} == {16} for rows in GLYPHS.values())
    size = 40 + 32 * 32 * 4 + 32 * 4
    assert {len(icon_image(tone)) for tone in COLORS} == {size} and len({icon_image(tone) for tone in COLORS}) == 5
    write_ico(tmp_path / 'x.ico')
    found = (tmp_path / 'x.ico').read_bytes()
    assert struct.unpack('<HHH', found[:6]) == (0, 1, 1) and struct.unpack('<II', found[14:22]) == (size, 22)


def test_the_bridge_reports_and_does_what_the_icon_asks(tmp_path):
    desk = Desk(tmp_path, note=lambda: 'cannot reach Minerva at 192.0.2.1')
    desk.tick()
    said = read_json(tmp_path / STATUS)
    assert (said['state'], said['problem']) == ('searching', 'cannot reach Minerva at 192.0.2.1')

    session = Session({'host': 'minerva', 'path': 'wired'})
    assert desk.began(session, '192.0.2.43')
    desk.tick()
    said = read_json(tmp_path / STATUS)
    assert (said['state'], said['address'], said['path']) == ('connected', '192.0.2.43', 'wired')
    assert said['problem'] is None  # The last log line is not a problem once connected.

    ask(tmp_path, 'reconnect')
    desk.tick()
    assert session.left == 1 and not desk.paused and not (tmp_path / COMMAND).exists()
    ask(tmp_path, 'pause')
    desk.tick()
    assert session.left == 2 and read_json(tmp_path / STATUS)['state'] == 'paused'
    desk.finished()
    assert not desk.began(Session(), '192.0.2.43')  # A connection that opened just as it was paused.
    ask(tmp_path, 'resume')
    desk.tick()
    assert desk.began(Session(), '192.0.2.43')
    desk.close()
    assert read_json(tmp_path / STATUS)['state'] == 'stopped'


def test_a_session_is_never_cut_off_from_the_icon_and_old_or_unknown_requests_are_dropped(tmp_path):
    desk, driving = Desk(tmp_path), Session({'host': 'minerva'}, leaders='session')
    desk.began(driving, '192.0.2.43')
    for do in ('reconnect', 'pause', 'end'):
        ask(tmp_path, do)
        desk.tick()
        assert not driving.left and not desk.paused and not desk.stop.is_set()
        assert read_json(tmp_path / STATUS)['refused'] == BUSY
    driving.leaders_in = None
    ask(tmp_path, 'pause', clock=lambda: time.time() - COMMAND_STALE_S - 1)  # Asked before the bridge started again.
    desk.tick()
    for wrong in ({'do': 'stop', 'at': time.time()}, {'do': 'pause'}, {'do': 'pause', 'at': 'now'}):
        (tmp_path / COMMAND).write_text(json.dumps(wrong))
        desk.tick()
        assert not (tmp_path / COMMAND).exists()
    assert not driving.left and not desk.paused
    with pytest.raises(ValueError):
        ask(tmp_path, 'stop')


def test_the_installer_asks_the_bridge_to_end_and_it_does(tmp_path, monkeypatch):
    """The task's bridge runs outside the desktop: the installer cannot end it, and stopping the task leaves it."""
    monkeypatch.setattr(gello_bridge, 'LOG_FILE', None)
    monkeypatch.setattr(gello_bridge, 'reachable', lambda address: False)
    real, probed = gello_bridge.run, threading.Event()

    def run(**options):
        return real(**options, probe=lambda address: probed.set() or False, resolve=lambda name: name)

    monkeypatch.setattr(gello_bridge, 'run', run)
    codes = []
    arguments = ['--key', 'k', '--robot', '192.0.2.43', '--log', str(tmp_path / 'log'), '--control', str(tmp_path)]
    thread = threading.Thread(target=lambda: codes.append(gello_bridge.main(arguments)), daemon=True)
    thread.start()
    assert probed.wait(10.0)
    ask(tmp_path, 'end')
    thread.join(10.0)
    assert codes == [0] and read_json(tmp_path / STATUS)['state'] == 'stopped'


def test_the_bridge_leaves_when_asked_but_not_while_a_session_opens_or_uses_the_leaders():
    opening, opened = threading.Event(), threading.Event()
    ended = []

    class Link:
        def close(self):
            return {}

    def serve_link(*_args, **_options):
        opening.set()
        assert opened.wait(5.0)
        return Link()

    session = BridgeSession(
        io.BytesIO(),
        io.BytesIO(),
        machine_id='m',
        serve_link=serve_link,
        route=lambda address: '127.0.0.1',
        hangup=lambda: ended.append(True),
    )
    request = {'profile': {}, 'key': '00' * 32, 'robot': ['192.0.2.43', 5000]}
    thread = threading.Thread(target=session._link, args=(1, request))
    thread.start()
    assert opening.wait(5.0)
    assert session.leaders_in == 'session' and not session.leave()  # Opening the USB takes seconds.
    opened.set()
    thread.join(5.0)
    assert session.leaders_in == 'session' and not session.leave() and not ended
    session._link_stop(1)
    assert session.leaders_in is None and session.leave() and ended == [True]
    opening.clear()
    session._link(2, request)  # A session asked for as the operator paused the bridge opens nothing.
    assert not opening.is_set() and session.leaders_in is None


def test_a_paused_bridge_stays_away_until_it_is_resumed_and_reconnect_skips_the_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(gello_bridge, 'RECONNECT_S', (60.0,))
    desk, stop, runs = Desk(tmp_path), threading.Event(), []
    ran = threading.Semaphore(0)

    class Once:
        def __init__(self, reader, writer, **_options):
            self.addresses, self.helm, self.leaders_in, self.problem = [], None, None, None

        def run(self):
            runs.append(time.monotonic())
            ran.release()

    monkeypatch.setattr(gello_bridge, 'BridgeSession', Once)
    thread = threading.Thread(
        target=gello_bridge.run,
        kwargs={
            'profile': gello_bridge_profile(),
            'key': 'k',
            'robot': '192.0.2.43',
            'connect': lambda address: (None, None, lambda: None),
            'probe': lambda address: True,
            'resolve': lambda name: name,
            'stop': stop,
            'desk': desk,
        },
        daemon=True,
    )
    thread.start()
    try:
        assert ran.acquire(timeout=10.0)
        ask(tmp_path, 'reconnect')
        desk.tick()
        assert ran.acquire(timeout=10.0)  # Not a minute later.
        ask(tmp_path, 'pause')
        desk.tick()
        assert not ran.acquire(timeout=0.7) and desk.status()['state'] == 'paused'
        ask(tmp_path, 'resume')
        desk.tick()
        assert ran.acquire(timeout=10.0)
    finally:
        stop.set()
        thread.join(5.0)
    assert not thread.is_alive() and len(runs) == 3


def gello_bridge_profile():
    from robot_platform.ops.ssh import DEFAULT_PROFILE

    return DEFAULT_PROFILE

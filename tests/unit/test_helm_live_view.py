"""Helm's live view: the stopped reader runs whenever Minerva is online and nothing else holds the motors."""

from types import SimpleNamespace

from robot_platform.helm.live_view import LiveView


class Link:
    def __init__(self):
        self.running, self.connects, self.disconnects = False, 0, 0

    def connect(self):
        self.running, self.connects = True, self.connects + 1

    def disconnect(self):
        self.running, self.disconnects = False, self.disconnects + 1


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def setup():
    session = SimpleNamespace(connection='tether', feed={'state': 'disconnected'})
    link, clock, holder = Link(), Clock(), [None]
    view = LiveView(session, link, lambda: holder[0], clock=clock, retry_s=10.0, handoff_s=5.0)
    return view, session, link, clock, holder


def test_the_reader_starts_on_its_own_and_again_after_a_session_frees_the_motors():
    view, session, link, clock, holder = setup()
    assert view.tick() and link.connects == 1
    assert not view.tick()  # Running already.
    # A sweep takes the motors: the reader steps aside and stays off while the sweep holds them.
    view.yield_motors()
    holder[0] = 'the servo sweep'
    clock.now += 60
    assert not link.running and not view.tick()
    holder[0] = None  # It ended.
    assert view.tick() and link.connects == 2
    # A session that never took the motors (refused) lets it start again after the handoff.
    view.yield_motors()
    clock.now += 1
    assert not view.tick()
    clock.now += 5
    assert view.tick() and link.connects == 3


def test_offline_it_tries_again_every_while_and_only_over_the_tether():
    view, session, link, clock, _holder = setup()
    session.feed['state'] = 'fault'  # The last try failed: Minerva not reached.
    assert not view.tick()
    clock.now += 9
    assert not view.tick()
    clock.now += 2
    assert view.tick() and link.connects == 1
    link.running = False  # It failed again.
    assert not view.tick()
    clock.now += 11
    assert view.tick() and link.connects == 2
    link.running, session.feed['state'], session.connection = False, 'disconnected', 'wifi'
    assert not view.tick()  # Over Wi-Fi only on Connect.


def test_disconnect_turns_the_live_view_off_until_connect():
    view, _session, link, _clock, _holder = setup()
    view.set_enabled(False)
    assert not view.tick() and link.connects == 0
    assert view.snapshot() == {'enabled': False, 'owner': None}
    view.set_enabled(True)
    assert view.tick() and link.connects == 1


class FakeHeadSetup:
    def __init__(self, *, fail_starts=0):
        self.reading, self.starts, self.stops, self.fail_starts = False, 0, 0, fail_starts

    def start(self):
        self.starts += 1
        if self.starts <= self.fail_starts:
            raise OSError('head serial absent')
        self.reading = True

    def stop(self):
        self.stops += 1
        self.reading = False


def test_live_view_keeps_the_head_reader_running_and_yields_it_for_sessions():
    session = SimpleNamespace(connection='robot', feed={'state': 'disconnected'})
    link, clock = Link(), Clock()
    arm_holder, head_holder = [None], [None]
    head = FakeHeadSetup(fail_starts=1)
    view = LiveView(
        session,
        link,
        lambda: arm_holder[0],
        head_setup=head,
        head_owner=lambda: head_holder[0],
        clock=clock,
        retry_s=10.0,
        handoff_s=5.0,
    )
    # First tick starts arms; head serial absent backs off by retry_s.
    assert view.tick() and link.connects == 1 and head.starts == 1 and not head.reading
    assert not view.tick() and head.starts == 1
    clock.now += 11
    assert view.tick() and head.starts == 2 and head.reading
    # Head-only session takes the head while arms keep reading.
    view.yield_head()
    head_holder[0] = 'teleop'
    assert not head.reading and link.running
    clock.now += 20
    assert not view.tick() and head.starts == 2
    head_holder[0] = None
    assert view.tick() and head.starts == 3 and head.reading
    # Manual head stop stays stopped until re-enabled; arms remain live.
    view.set_head_enabled(False)
    head.stop()
    assert not view.tick() and not head.reading
    view.set_head_enabled(True)
    assert view.tick() and head.reading


def test_live_link_coalesces_repeated_unpowered_evidence_and_recovers_when_power_returns(tmp_path):
    from robot_platform.helm.link import LiveLink

    reference = {
        'asset_id': 'minerva-production-01',
        'motors': [
            {'name': 'left_arm_j1', 'bus': 'canL', 'id': 1, 'uid': 'u1', 'firmware': '1.0'},
            {'name': 'right_arm_j1', 'bus': 'canR', 'id': 1, 'uid': 'u2', 'firmware': '1.0'},
        ],
    }
    frames, states = [], []
    session = SimpleNamespace(
        device={'address': '127.0.0.1'},
        reference=reference,
        evidence=tmp_path,
        link_state=lambda state, message, reconnections=0: states.append((state, message, reconnections)),
        on_frame=frames.append,
    )
    unpowered = {
        'asset_id': 'minerva-production-01',
        'success': False,
        'error_code': 'motors_unresponsive',
        'error': 'Not answering: left_arm_j1, right_arm_j1',
        'unresponsive': ['left_arm_j1', 'right_arm_j1'],
        'enable_requested': False,
        'parameter_writes_requested': False,
        'cleanup_errors': [],
        'after': {'canL': {'flags': []}, 'canR': {'flags': []}},
    }
    calls = [0]

    class Client:
        def stream(self, receive, stop):
            calls[0] += 1
            if calls[0] <= 3:
                return dict(unpowered)
            receive({'sequence': 1})
            stop.set()
            return {
                'asset_id': 'minerva-production-01',
                'success': True,
                'identity_verified': True,
                'enable_requested': False,
                'parameter_writes_requested': False,
                'cleanup_errors': [],
                'after': {'canL': {'flags': []}, 'canR': {'flags': []}},
            }

        def close(self):
            pass

    link = LiveLink(session, Client, retry_delays=(0.01, 0.01), all_silent_retry_delays=(0.01, 0.02))
    link.connect()
    link._thread.join(5)
    assert calls[0] == 4 and len(frames) == 1
    assert (tmp_path / 'link-waiting.json').is_file()
    # First unpowered dropout + final recovery = 2 UUID files, NOT 4.
    uuid_files = [p for p in tmp_path.glob('link-*.json') if p.name != 'link-waiting.json']
    assert len(uuid_files) == 2
    assert any('Retrying in 0.02 s' in msg for state, msg, _ in states if state == 'waiting')

"""The task each episode records, in the operator's own words (data.task_text): named in Helm at any time, kept for
every later session, carried with each start of recording to the capture, and recorded as the episode's language
instruction. Never a list to choose from: on 2026-12-17 recordings named no task, and training knew only the cube
handoff."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_platform.data.task_text import MAX_CHARS, RECENT, clean, remember
from robot_platform.helm.task_capture import start_task

ROOT = Path(__file__).resolve().parents[2]
BIRD = 'put the red bird stuffed animal in the blue bin'


def test_a_task_is_the_operators_words_with_only_the_spacing_tidied():
    assert clean('  put the red bird stuffed animal\n\tin the blue bin  ') == BIRD
    assert clean('') == clean('   ') == ''
    assert clean('Put the RED bird in the blue bin.') == 'Put the RED bird in the blue bin.'  # Words kept as typed.
    assert clean('x' * MAX_CHARS) == 'x' * MAX_CHARS
    for wrong, said in ((None, 'is text'), (7, 'is text'), ('x' * (MAX_CHARS + 1), 'at most'), ('a\x00b', 'control')):
        with pytest.raises(ValueError, match=said):
            clean(wrong)


def test_earlier_tasks_come_back_newest_first_each_once():
    recent = remember([], BIRD)
    recent = remember(recent, 'put the toy in the bin')
    assert remember(recent, BIRD.upper()) == [BIRD.upper(), 'put the toy in the bin']  # The newest spelling stays.
    assert remember(recent, '') == recent  # Clearing the task forgets nothing.
    assert len(remember([f'task {n}' for n in range(20)], 'new')) == RECENT


def test_only_a_start_names_its_task_and_only_in_plain_text():
    assert start_task('start_record', None) == start_task('start_record', {}) == ''
    assert start_task('start_record', {'language_instruction': f'  {BIRD} '}) == BIRD
    for action, payload in (
        ('stop_record', {'language_instruction': BIRD}),
        ('start_record', {'task': BIRD}),
        ('start_record', {'language_instruction': BIRD, 'more': 1}),
        ('start_record', ['language_instruction']),
    ):
        with pytest.raises(ValueError, match='Only a start'):
            start_task(action, payload)
    with pytest.raises(ValueError, match='at most'):
        start_task('start_record', {'language_instruction': 'x' * (MAX_CHARS + 1)})


def test_the_capture_process_carries_a_starts_task_to_its_child(monkeypatch):
    from robot_platform.data.capture_process import ProcessCapture
    from robot_platform.helm.task_capture_process import LiveTaskCaptureProcess

    sent = []
    monkeypatch.setattr(
        ProcessCapture,
        'command',
        lambda self, action, payload=None: sent.append((action, payload)) or {'accepted': True, 'id': 'x'},
    )
    child = LiveTaskCaptureProcess.__new__(LiveTaskCaptureProcess)
    child._record_requested = False
    child.command('start_record', {'language_instruction': f' {BIRD}  '})
    child.command('start_record')
    child.command('stop_record')
    assert sent == [
        ('start_record', {'language_instruction': BIRD}),
        ('start_record', None),
        ('stop_record', None),
    ]
    with pytest.raises(ValueError, match='Only a start'):
        child.command('stop_record', {'language_instruction': BIRD})
    assert len(sent) == 3


class NamedCapture:
    """A task capture that takes a start's task, as LiveTaskCaptureProcess does."""

    def __init__(self):
        self.commands = []

    def health(self):
        recording = {'active': False, 'state': 'idle', 'error': None, 'complete': False}
        return {'available': True, 'failed': False, 'error': None, 'capture_ready': True, 'recording': recording}

    def snapshot(self):
        return self.health()

    def command(self, action, payload=None):
        self.commands.append((action, payload))
        return {'accepted': True, 'id': len(self.commands)}


def test_the_loop_names_the_task_with_each_start_and_takes_a_change_for_the_next(tmp_path):
    from tests.unit.test_teleop_recording import LifecycleReceiver, core

    instance = core(tmp_path)
    receiver = SimpleNamespace(directory=tmp_path, transport=SimpleNamespace(on_result=None))
    instance._start_recording(receiver, {'joints': [{'name': 'joint'}]})
    instance.session = LifecycleReceiver('HOLD', receiver.transport.on_result, [])
    capture = instance.task_capture = NamedCapture()
    try:
        assert instance.recording_task == '' and instance.view()['recording_task'] == ''  # Helm named none.
        instance.task_action('start_record')  # None named: the capture is asked as before.
        instance.task_action('stop_record')
        assert instance.set_recording_task(f'  {BIRD}\n') == BIRD
        assert instance.view()['recording_task'] == BIRD
        instance.task_action('start_record')
        instance.task_action('stop_record')  # A stop names no task.
        with pytest.raises(ValueError, match='control'):
            instance.set_recording_task('a\x07b')
        assert instance.recording_task == BIRD
    finally:
        instance.close()
    assert capture.commands == [
        ('start_record', None),
        ('stop_record', None),
        ('start_record', {'language_instruction': BIRD}),
        ('stop_record', None),
    ]
    events = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert [e['task'] for e in events if e['kind'] == 'recording_task'] == [BIRD]


def test_a_sessions_task_comes_from_helm(tmp_path):
    from robot_platform.helm import teleop

    instance = teleop.TeleopCore(
        {
            'teleop_profile': str(ROOT / 'config/devices/minerva-teleop-direct-tuning.json'),
            'asset_id': 'minerva-production-01',
            'route_edits': {},
            'recording_task': f' {BIRD} ',
        },
        clock=lambda: 10.0,
    )
    assert instance.recording_task == BIRD


def test_helm_keeps_the_task_for_every_later_session_and_gives_it_to_the_running_one(tmp_path):
    from robot_platform.helm.teleop import TeleopSession
    from tests.unit.test_grip_feedback import FakeCore

    helm = SimpleNamespace(
        profile_path=ROOT / 'config/devices/minerva-joint-calibration.json',
        bindings={},
        mapping={},
        saved_limits={'joints': {}},
        asset_id='minerva-production-01',
    )
    fake, asked, bundles = FakeCore(), [], []
    fake.set_recording_task = lambda text: asked.append(text) or text
    inner, records = fake.view, [True]
    # A session that records reports its task; a head-only one does not, and is never asked.
    fake.view = lambda: dict(inner(), **({'recording_task': asked[-1] if asked else ''} if records[0] else {}))
    leaders = SimpleNamespace(saved=None, missing=lambda routes: [], store_reference=lambda zero: None)
    make = lambda: TeleopSession(  # noqa: E731
        helm,
        ROOT / 'config/devices/minerva-teleop.json',
        runs=tmp_path,
        leaders=leaders,
        core_factory=lambda bundle: bundles.append(bundle) or fake,
    )
    session = make()
    view = session.snapshot()
    assert view['recording_task_saved'] == '' and view['recording_tasks'] == []
    assert session.recording_task_change({'task': 'put the toy in the bin'}) == 'put the toy in the bin'
    assert asked == []  # No session: for the next one.
    session.start()
    try:
        deadline = time.monotonic() + 5.0
        while session.snapshot()['phase'] != 'running':
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert bundles[-1]['recording_task'] == 'put the toy in the bin'
        assert session.recording_task_change({'task': f'  {BIRD} '}) == BIRD
        assert asked == [BIRD]
        for wrong in ({}, {'task': 7}, {'task': BIRD, 'more': 1}, BIRD, {'task': 'x' * (MAX_CHARS + 1)}):
            with pytest.raises(ValueError):
                session.recording_task_change(wrong)
        assert asked == [BIRD]
        records[0] = False
        deadline = time.monotonic() + 5.0
        while 'recording_task' in session.snapshot():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert session.recording_task_change({'task': 'put the toy in the bin'}) == 'put the toy in the bin'
        assert asked == [BIRD]  # Kept for the next session only.
        assert session.recording_task_change({'task': BIRD}) == BIRD
    finally:
        session.stop()
    view = make().snapshot()
    assert view['recording_task_saved'] == BIRD and view['recording_tasks'] == [BIRD, 'put the toy in the bin']
    session.recording_task_path.write_text('{"task": 7}', encoding='utf-8')
    assert make().snapshot()['recording_task_saved'] == ''  # Unreadable: none, until the next change rewrites it.


def test_helm_waits_for_a_starting_session_before_changing_its_task(tmp_path):
    from robot_platform.helm.teleop import TeleopSession

    session = TeleopSession.__new__(TeleopSession)
    session._worker = SimpleNamespace(is_alive=lambda: True)
    session._view = {'phase': 'starting'}
    session.recording_task_path = tmp_path / 'recording-task.json'
    session.recording_task, session.recording_tasks = '', []
    session._lock = threading.Lock()
    with pytest.raises(ValueError, match='once it runs'):
        session.recording_task_change({'task': BIRD})
    assert not session.recording_task_path.exists() and session.recording_task == ''

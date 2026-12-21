"""Live replay end to end on the virtual receiver: a recorded episode drives the actual Rust receiver through the
guarded lifecycle in place of the leaders. Engage aligns to the first frame, the arms then follow the recorded
commands, the end holds, and Engage again replays from the start."""

import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_platform.data.task_capture import TaskEpisodeWriter
from robot_platform.helm.session import HelmSession
from robot_platform.helm.teleop import REPLAY_SETTLE_S, TeleopCore, TeleopSession
from robot_platform.simulation.control_harness import default_binary
from robot_platform.simulation.native_collision import library_path

ROOT = Path(__file__).resolve().parents[2]
DEVICES = ROOT / 'config/devices'
SEED = ROOT / 'docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json'
SESSION = 'live-20261022T200000Z'
MOVING = {'left_arm_j1': 0.12, 'right_arm_j1': -0.12, 'left_arm_j4': 0.08}  # Peak offsets from the reference pose.
NAMES = tuple(f'{side}_arm_j{k}' for side in ('left', 'right') for k in range(1, 7)) + ('left_gripper', 'right_gripper')

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not default_binary().is_file() or not library_path().is_file(),
        reason='Build control_harness and the robot_collision library first',
    ),
]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def write_episode(root, names, home, *, seconds=1.5, hz=15.0, session=SESSION):
    """Each moving joint sways out from its reference and back over the episode; the others, and the neck, hold."""
    roster = (*names, 'head_pan', 'head_tilt')  # An episode records the whole robot; a replay drives the arms by name.
    writer = TaskEpisodeWriter(
        root / session / 'episodes', roster, {'data_source': 'real', 'camera_roles': ['head']}, hz=hz, max_pending=64
    )
    for i in range(int(seconds * hz) + 1):
        t = i / hz
        q = [home.get(name, 0.0) + MOVING.get(name, 0.0) * math.sin(math.pi * t / seconds) for name in roster]
        writer.append(
            q=q,
            qcmd=q,
            source_time=50.0 + t,
            scene_time=None,
            images={'head': np.zeros((4, 6, 3), np.uint8)},
            camera_times={'head': 50.0 + t - 0.01},
            task_state={'i': i},
            authority='human',
        )
    path = Path(writer.finish())
    return f'{session}/{path.name[: -len(".hdf5")]}'


# The guarded profile, and the direct profile with Motor tuning that Minerva's terminal runs (its lifecycle takes
# targets in its own joint order: a replay built with the tuning block's set of names faulted, 2026-10-22).
PROFILES = ('minerva-teleop.json', 'minerva-teleop-direct-tuning.json')


@pytest.fixture(scope='module', params=PROFILES)
def replay(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('replay')
    helm = HelmSession(
        DEVICES / 'minerva-joint-calibration.json',
        runs=tmp_path / 'runs',
        limits=DEVICES / 'minerva-production-01-joint-limits.json',
        seed=SEED,
    )
    assert helm.saved_limits is not None, helm.saved_limits_error
    session = TeleopSession(
        helm,
        DEVICES / request.param,
        runs=tmp_path / 'runs',
        leaders=SimpleNamespace(saved=None, missing=lambda routes: []),
    )
    if session.manual is not None:  # As the operator's preset for teleop: every joint follows, at its full speed.
        session.manual.accept(
            [
                dict(row, follow=True, travel_rad=None, speed=template['bounds']['speed'][1])
                for row, template in zip(session.manual.active, session.manual.rows)
            ]
        )
    bundle = session._bundle()
    # The probe: any complete episode with the joints, to build the receiver and learn its reference pose.
    probe = write_episode(tmp_path, NAMES, {name: 0.0 for name in NAMES})
    clock = Clock()
    core = TeleopCore(
        dict(bundle, source={'kind': 'episode', 'episode': probe, 'speed': 1.0, 'root': str(tmp_path)}), clock=clock
    )
    core.build()
    names = [joint['name'] for joint in core.derived['config']['joints']]
    home = {row['motor']: row['home'] for row in core.derived['report']}
    episode = write_episode(tmp_path, names, home)
    core.source_spec = dict(core.source_spec, episode=episode)
    core.source = core._open_source(names)
    yield SimpleNamespace(core=core, clock=clock, names=names, home=home, episode=episode)
    core.close()
    helm.close()


def run(core, clock, key=None, *, until=None, seconds=None, limit=4000):
    cycles = limit if seconds is None else max(1, round(seconds / core.period_s))
    for _ in range(cycles):
        core.tick(key, clock())
        key = None
        clock.now += core.period_s
        assert core.fault is None, core.fault
        if until is not None and until(core):
            return
    assert until is None, f'still {core.session.lifecycle.state}: {core.message}'


def measured(core):
    last = core.harness.last
    names = last['status'].get('joint_names') or [joint['name'] for joint in core.derived['config']['joints']]
    return {name: row['position'] for name, row in zip(names, last['feedback'])}


def test_engage_aligns_to_the_first_frame_then_the_arms_follow_the_recording_and_hold_at_its_end(replay):
    core, clock = replay.core, replay.clock
    state = lambda c: c.session.lifecycle.state
    run(core, clock, 'I', until=lambda c: state(c) == 'IDLE')
    run(core, clock, 'E', until=lambda c: state(c) == 'HOLD')
    assert core.status_view()['replay']['time_s'] == 0.0
    run(core, clock, 'T', until=lambda c: state(c) == 'TELEOP')  # Aligned to frame 0 at the alignment speed.
    start = core.source.position_at(0.0)
    assert all(abs(measured(core)[n] - q) < 0.02 for n, q in zip(replay.names, start))
    errors, peak = [], 0.0
    while state(core) == 'TELEOP':
        run(core, clock, seconds=0.1)
        if state(core) != 'TELEOP' or core.source.finished:
            break
        expected = dict(zip(replay.names, core.source.position_at(core.source.t)))
        errors.append(max(abs(measured(core)[n] - expected[n]) for n in MOVING))
        peak = max(peak, abs(measured(core)['left_arm_j1'] - replay.home['left_arm_j1']))
    assert (
        len(errors) >= 10 and max(errors) < 0.05
    )  # The arms track the recorded commands (within the lifecycle's lag).
    assert peak > 0.1  # And they moved: left J1 swung most of its recorded 0.12 rad out from the reference.
    run(core, clock, until=lambda c: state(c) == 'HOLD', limit=round((REPLAY_SETTLE_S + 2.0) / core.period_s))
    assert core.source.finished and 'Replay finished' in core.message
    end = dict(zip(replay.names, core.source.position_at(core.source.duration)))
    assert all(abs(measured(core)[n] - end[n]) < 0.02 for n in MOVING)  # Held at the last frame: back near home.
    assert core.status_view()['replay']['finished'] is True


def test_engage_after_the_end_replays_from_the_start_and_a_replay_is_never_recorded(replay):
    core, clock = replay.core, replay.clock
    state = lambda c: c.session.lifecycle.state
    if state(core) != 'HOLD':
        pytest.skip('needs the previous test to leave the replay held at its end')
    run(core, clock, 'T', until=lambda c: state(c) == 'TELEOP')
    assert not core.source.finished and core.source.t < 0.2  # Rewound to the first frame.
    run(core, clock, seconds=0.5)
    assert core.source.t > 0.3
    with pytest.raises(ValueError, match='has no leaders to zero'):
        core.set_zero()
    with pytest.raises(ValueError, match='no leader routes'):
        core.route('flip', 'left_arm_j1')
    core.task_capture = SimpleNamespace(command=lambda action: pytest.fail('a replay was recorded'))
    try:
        with pytest.raises(ValueError, match='not recorded'):
            core.task_action('start_record')
    finally:
        core.task_capture = None
    run(core, clock, 'X', until=lambda c: state(c) == 'DISABLED')  # Return lowers the arms as in teleop.


def test_a_replay_reads_its_episode_from_whichever_of_helms_folders_holds_it(replay, tmp_path):
    """helm --sim gives the loop several folders (the simulation's own recordings, then --episodes): the episode is
    read from the one holding it, here a generated run's own folder."""
    episode = write_episode(tmp_path, replay.names, replay.home, seconds=1.0, session='bench-3')
    before = replay.core.source_spec
    try:
        replay.core.source_spec = dict(before, root=[str(tmp_path / 'sim'), str(tmp_path / 'bench-3')], episode=episode)
        source = replay.core._open_source(replay.names)
        assert source.duration == pytest.approx(1.0) and len(source.times) == 16
    finally:
        replay.core.source_spec = before


# Replay's controls (helm.static.replay; TeleopCore.replay_control), on the direct profile Minerva runs: one press plays,
# the clock pauses and changes speed as it plays, a seek and another episode reach the arms at the alignment speed, and
# a loop plays on. Every move still goes through the lifecycle and the receiver.


@pytest.fixture
def transport(tmp_path):
    helm = HelmSession(
        DEVICES / 'minerva-joint-calibration.json',
        runs=tmp_path / 'runs',
        limits=DEVICES / 'minerva-production-01-joint-limits.json',
        seed=SEED,
    )
    session = TeleopSession(
        helm,
        DEVICES / PROFILES[1],
        runs=tmp_path / 'runs',
        leaders=SimpleNamespace(saved=None, missing=lambda routes: []),
    )
    session.manual.accept(
        [
            dict(row, follow=True, travel_rad=None, speed=template['bounds']['speed'][1])
            for row, template in zip(session.manual.active, session.manual.rows)
        ]
    )
    probe = write_episode(tmp_path, NAMES, {name: 0.0 for name in NAMES})
    clock = Clock()
    spec = {'kind': 'episode', 'episode': probe, 'speed': 1.0, 'play': True, 'root': str(tmp_path)}
    core = TeleopCore(dict(session._bundle(), source=spec), clock=clock)
    core.build()
    names = [joint['name'] for joint in core.derived['config']['joints']]
    home = {row['motor']: row['home'] for row in core.derived['report']}
    episode = write_episode(tmp_path, names, home, seconds=3.0)
    other = write_episode(
        tmp_path, names, {n: q + 0.04 for n, q in home.items()}, seconds=2.0, session=SESSION[:-2] + '1Z'
    )
    core.source_spec = dict(core.source_spec, episode=episode)
    core.source = core._open_source(names)
    yield SimpleNamespace(core=core, clock=clock, names=names, home=home, episode=episode, other=other)
    core.close()
    helm.close()


def state(core):
    return core.session.lifecycle.state


def near(core, positions, names, tolerance=0.02):
    at = measured(core)
    return all(abs(at[n] - q) < tolerance for n, q in zip(names, positions))


def test_one_press_powers_holds_engages_and_plays(transport):
    core, clock = transport.core, transport.clock
    seen = []
    run(core, clock, until=lambda c: seen.append(state(c)) or state(c) == 'TELEOP', limit=2000)
    assert [s for i, s in enumerate(seen) if i == 0 or s != seen[i - 1]] == [
        'DISABLED',
        'IDLE',
        'HOLD',
        'ENGAGING',
        'TELEOP',
    ]  # No key pressed: Idle, Enable and Engage in turn, each once the one before had held.
    assert near(core, core.source.position_at(0.0), transport.names)
    run(core, clock, seconds=0.5)
    assert core.source.t == pytest.approx(0.5, abs=0.03) and not core.status_view()['replay']['starting']


def test_a_pause_holds_the_frame_and_play_goes_on_at_the_speed_set_while_paused(transport):
    core, clock = transport.core, transport.clock
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    run(core, clock, seconds=0.6)
    view = core.replay_control({'action': 'pause'})
    assert view['paused'] is True
    t = core.source.t
    run(core, clock, seconds=0.5)
    assert core.source.t == t and state(core) == 'TELEOP'  # Paused, not held: the arms keep the frame.
    assert near(core, core.source.position_at(t), transport.names)
    core.replay_control({'action': 'speed', 'speed': 0.25})
    core.replay_control({'action': 'play'})
    run(core, clock, seconds=0.8)
    assert core.source.t - t == pytest.approx(0.2, abs=0.02)
    assert core.status_view()['replay']['speed'] == 0.25


def test_a_seek_holds_the_arms_then_engages_them_to_the_new_frame_at_the_alignment_speed(transport):
    core, clock = transport.core, transport.clock
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    run(core, clock, seconds=0.3)
    seen = []
    core.replay_control({'action': 'seek', 'time_s': 1.5})  # Mid-swing: left J1 out by its peak 0.12 rad.
    run(core, clock, until=lambda c: seen.append(state(c)) or (len(seen) > 3 and state(c) == 'TELEOP'), limit=2000)
    assert [s for i, s in enumerate(seen) if i == 0 or s != seen[i - 1]] == ['HOLD', 'ENGAGING', 'TELEOP']
    assert core.source.paused and core.source.t == 1.5
    assert near(core, core.source.position_at(1.5), transport.names)
    core.replay_control({'action': 'play'})
    run(core, clock, seconds=0.4)
    assert core.source.t == pytest.approx(1.9, abs=0.03)


def test_another_episode_is_read_off_the_loop_and_the_arms_align_to_its_first_frame(transport):
    core, clock = transport.core, transport.clock
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    run(core, clock, seconds=0.3)
    view = core.replay_control({'action': 'episode', 'episode': transport.other})
    assert view['loading'] == transport.other
    deadline = time.monotonic() + 30.0
    while core.source_spec['episode'] != transport.other and time.monotonic() < deadline:
        run(core, clock, seconds=0.05)  # The arms go on following the first while the second is read.
    assert core.source_spec['episode'] == transport.other, core.status_view()['replay']
    run(core, clock, until=lambda c: state(c) == 'TELEOP' and not c._replay['engage'], limit=2000)
    assert core.source.episode == transport.other and core.source.t < 0.05
    run(core, clock, seconds=0.2)
    assert near(core, core.source.position_at(core.source.t), transport.names, 0.03)
    with pytest.raises(ValueError, match='session>/<name'):
        core.replay_control({'action': 'episode', 'episode': '../evidence'})


def test_a_loop_plays_the_episode_again_and_a_list_moves_on_to_the_next(transport):
    core, clock = transport.core, transport.clock
    core.replay_control({'action': 'loop', 'loop': 'episode'})
    core.replay_control({'action': 'speed', 'speed': 1.0})
    run(core, clock, until=lambda c: c._replay['loops'] == 1, limit=2000)
    run(core, clock, until=lambda c: state(c) == 'TELEOP' and c.source.t > 0.2, limit=2000)
    assert not core.source.finished and core.status_view()['replay']['loops'] == 1
    core.replay_control({'action': 'loop', 'loop': 'list', 'playlist': [transport.episode, transport.other]})
    deadline = time.monotonic() + 30.0
    while core.source_spec['episode'] != transport.other and time.monotonic() < deadline:
        run(core, clock, seconds=0.05)
    assert core.source_spec['episode'] == transport.other
    run(core, clock, until=lambda c: state(c) == 'TELEOP' and c.source.t > 0.2, limit=2000)
    assert core.source.episode == transport.other and core.fault is None


def test_a_list_reads_its_episodes_ahead_and_takes_each_from_memory(transport, monkeypatch):
    # 2026-12-21: every stall of the arms' receiver in the replay soaks came within 0.25 s of an episode's end, while
    # the next one's reading process ran. A list's episodes are read ahead in one process; at each end the next comes
    # from memory and nothing is started or read.
    core, clock = transport.core, transport.clock
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    core.replay_control({'action': 'loop', 'loop': 'list', 'playlist': [transport.episode, transport.other]})
    deadline = time.monotonic() + 30.0
    while not {transport.episode, transport.other} <= set(core._replay['cache']) and time.monotonic() < deadline:
        run(core, clock, seconds=0.05)
    assert {transport.episode, transport.other} <= set(core._replay['cache']), core._replay
    reads = []
    monkeypatch.setattr(core, '_replay_read', lambda name, play: reads.append(name))
    run(core, clock, until=lambda c: c.source_spec['episode'] == transport.other, limit=4000)
    run(core, clock, until=lambda c: c.source_spec['episode'] == transport.episode, limit=4000)
    run(core, clock, until=lambda c: state(c) == 'TELEOP' and c.source.t > 0.2, limit=2000)
    assert reads == [] and core._replay['loops'] == 1 and core.fault is None
    assert near(core, core.source.position_at(core.source.t), transport.names, 0.03)


def test_a_session_started_on_a_list_reads_it_before_the_arms_are_powered(transport):
    core, clock = transport.core, transport.clock
    core.source_spec = dict(core.source_spec, episode=transport.episode, loop='list')
    core._replay.update(loop='list', playlist=[transport.episode, transport.other])
    core.source = core._open_source(transport.names)  # As build opens it.
    assert core.status_view()['replay']['loading'] == 'the playlist'
    seen = []
    deadline = time.monotonic() + 30.0
    while core._replay['loading'] is not None and time.monotonic() < deadline:
        seen.append(state(core))  # While the playlist is still being read.
        run(core, clock, seconds=0.01)
    assert seen and set(seen) == {'DISABLED'} and transport.other in core._replay['cache']  # Nothing powered.
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    assert core.source.episode == transport.episode


def test_an_operator_key_takes_over_from_the_one_press_and_return_still_lowers(transport):
    core, clock = transport.core, transport.clock
    run(core, clock, until=lambda c: state(c) == 'IDLE', limit=2000)
    run(core, clock, 'E', until=lambda c: state(c) == 'HOLD')
    run(core, clock, seconds=1.0)
    assert state(core) == 'HOLD' and not core.status_view()['replay']['starting']  # Yours now: no engage of its own.
    core.replay_control({'action': 'play'})
    run(core, clock, until=lambda c: state(c) == 'TELEOP', limit=2000)
    run(core, clock, 'X', until=lambda c: state(c) == 'DISABLED', limit=4000)  # Return lowers the arms as ever.

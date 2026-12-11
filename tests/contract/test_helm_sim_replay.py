"""Replay in helm --sim: a simulated episode is replayed in the scene it was recorded in, its cube where the recording
had it each time playback starts and its grippers driven as they were; a robot's recording leaves the scene as it is.
A stepped clock and the real receiver, scene and renderer: a correctness contract, not a timing one."""

from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from robot_platform.data.task_capture import TaskEpisodeWriter
from robot_platform.helm.teleop import TeleopCore
from robot_platform.simulation.workcell import SYNTHETIC

_spec = importlib.util.spec_from_file_location('helm_sim_replay_fixtures', Path(__file__).with_name('test_helm_sim.py'))
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)
helm, pytestmark, NAMES = fixtures.helm, fixtures.pytestmark, tuple(fixtures.NAMES)

DRIVE = {'inertia': 0.002, 'friction': 0.1, 'viscous': 0.0, 'max_effort': 14.0, 'source': 'test: nominal values'}
BENCH = replace(SYNTHETIC, name='the recorded bench')
CUBE = [0.25, -0.3, BENCH.table_top + BENCH.cube_half]  # Not where the bench's own cube starts.
TURN = [math.cos(0.2), 0.0, 0.0, math.sin(0.2)]


def write_episode(root, positions, *, hz=15.0, real=False):
    """An episode whose commands are `positions` ([{name: rad}], one a frame), as the simulation records one."""
    metadata = {'data_source': 'real' if real else 'simulation', 'camera_roles': ['head']}
    if not real:
        drives = {'left_gripper': DRIVE, 'right_gripper': DRIVE}
        metadata.update(evidence='synthetic', run_id='fixture')
        metadata['scene'] = {'workcell': BENCH.describe(), 'gripper_drives': drives}
    roster = (*NAMES, 'head_pan', 'head_tilt')
    session = 'live-20261022T200000Z' if real else 'sim-20261022T200000Z'
    writer = TaskEpisodeWriter(root / session / 'episodes', roster, metadata, hz=hz, max_pending=128)
    for i, row in enumerate(positions):
        q = [row.get(name, 0.0) for name in roster]
        writer.append(
            q=q,
            qcmd=q,
            source_time=50.0 + i / hz,
            scene_time=None if real else i / hz,
            images={'head': np.zeros((4, 6, 3), np.uint8)},
            camera_times={'head': 50.0 + i / hz - 0.01},
            # The cube where it started, then carried off: only the first frame says where it starts.
            task_state={'i': i}
            if real
            else {'cube_position': [CUBE[0], CUBE[1], CUBE[2] + i], 'cube_quaternion': TURN},
            authority='human' if real else 'policy',
        )
    path = Path(writer.finish())
    return f'{session}/{path.stem}'


def replay_bundle(helm, tmp_path, episode):
    session = fixtures.sim_session(helm, tmp_path, 'minerva-teleop-direct.json', task_scene=True, workcell='synthetic')
    root = [str(tmp_path / 'recordings')]
    return dict(session._bundle(), source={'kind': 'episode', 'episode': episode, 'speed': 1.0, 'root': root})


def test_a_robots_recording_is_replayed_in_the_scene_as_it_is(helm, tmp_path):
    episode = write_episode(tmp_path / 'recordings', [{}, {}], real=True)
    core = TeleopCore(replay_bundle(helm, tmp_path, episode), clock=fixtures.Clock())
    try:
        assert core.simulation['workcell'] == 'synthetic' and core.simulation.get('grippers') is None
        assert core._recorded_cube is None and core.status_view()['replay']['cube'] == 'own'
    finally:
        core.close()


@pytest.mark.serial  # Real rendering on a wall-clock wait: the gate runs it alone.
def test_a_simulated_episode_is_replayed_where_it_was_recorded(helm, tmp_path):
    probe = write_episode(tmp_path / 'recordings', [{}, {}])  # To build the receiver and learn its reference pose.
    clock = fixtures.Clock()
    bundle = replay_bundle(helm, tmp_path, probe)
    core = TeleopCore(bundle, clock=clock)
    assert bundle['simulation']['workcell'] == 'synthetic'  # The session's own is left alone.
    assert core.simulation['workcell']['name'] == BENCH.name
    view = None

    def tick(key=None):
        core.tick(key, clock())
        clock.now += core.period_s
        assert core.fault is None, core.fault
        assert view is None or not view.health()['error'], view.health()['error']
        time.sleep(0.02)  # Slow wall playback, as test_helm_sim_neck: never a source gap over the scene's bound.

    def wait(predicate, timeout=90.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            tick()
            if predicate():
                return
        pytest.fail(f'not reached: {view.snapshot()["task"] if view else core.message}')

    state = lambda: core.session.lifecycle.state
    task = lambda: view.snapshot()['task']

    def cube_at_its_start(since):
        """The scene started over since run `since`, its cube at rest where the recording had it."""
        now = task()
        if now['run_id'] == since:
            return False
        assert now['cube_position'] == pytest.approx(CUBE, abs=0.002)
        assert now['cube_quaternion'] == pytest.approx(TURN, abs=0.01)
        return True

    try:
        core.build()
        # Both arms hold still; the left gripper closes by half a radian and stays there.
        rows = {row['motor']: row for row in core.derived['report']}
        home = {name: row['home'] for name, row in rows.items()}
        middle = sum(rows['left_gripper']['usable']) / 2
        closed = home['left_gripper'] + math.copysign(0.5, middle - home['left_gripper'])
        positions = [
            dict(home, left_gripper=home['left_gripper'] + (closed - home['left_gripper']) * min(1.0, i / 12))
            for i in range(20)
        ]
        episode = write_episode(tmp_path / 'recordings', positions)
        core.source_spec = dict(core.source_spec, episode=episode)
        core.source = core._open_source(core.session.lifecycle.names)
        assert 'The cube starts where the recording had it' in core.message
        assert core.status_view()['replay']['cube'] == 'recorded'

        view = core.task_capture
        wait(lambda: view.health()['available'])
        capabilities = view.snapshot()['capabilities']
        assert capabilities['workcell']['name'] == BENCH.name
        assert capabilities['gripper_drives']['left_gripper']['max_effort'] == DRIVE['max_effort']
        wait(lambda: task()['cube_position'] == pytest.approx(CUBE, abs=0.002))  # From the start, to be seen.
        tick('I')
        wait(lambda: state() == 'IDLE')
        tick('E')
        wait(lambda: state() == 'HOLD')
        for _ in range(2):  # The second time from the end: played from the start again, the cube back too.
            before = task()['run_id']
            tick('T')
            wait(lambda: state() == 'TELEOP')
            wait(lambda: cube_at_its_start(before))
            wait(lambda: state() == 'HOLD')  # Its end.
            assert core.source.finished
            # The scene's own drive closed the gripper, as the receiver commanded it (within its friction band).
            assert task()['grippers']['left_gripper']['q'] == pytest.approx(closed, abs=0.15)
        # A pause goes on from where it stopped, with the cube where it is.
        tick('T')
        wait(lambda: state() == 'TELEOP' and core.source.t > 0.3)
        tick('T')
        wait(lambda: state() == 'HOLD')
        assert not core.source.finished
        before = task()['run_id']
        tick('T')
        wait(lambda: state() == 'TELEOP')
        wait(lambda: state() == 'HOLD')
        assert core.source.finished and task()['run_id'] == before
    finally:
        core.close()


def test_a_simulated_policys_grippers_stall_on_what_they_hold_and_it_feels_them_there(helm, tmp_path):
    """As its demonstrations' did: posed grippers close through the cube and throw it. No other session's change."""
    session = fixtures.sim_session(helm, tmp_path, 'minerva-teleop-direct.json', task_scene=True, workcell='synthetic')
    bundle = session._bundle()
    leaders = fixtures.Leaders(clock := fixtures.Clock())
    plain = TeleopCore(dict(bundle), open_leaders=lambda _profile: leaders, clock=clock)
    core = TeleopCore(dict(bundle, source={'kind': 'policy', 'policy': 'hold_still'}), clock=fixtures.Clock())
    try:
        assert plain.simulation.get('grippers') is None and core.simulation['grippers'] == 'driven'
        told = [0.1, 0.2, 5.0]
        names = ('left_arm_j1', 'left_gripper', 'right_gripper')
        assert core._felt(names, told) == told  # No scene yet.
        core.task_capture = SimpleNamespace(snapshot=lambda: {'task': {'grippers': {'left_gripper': {'q': 1.9}}}})
        assert core._felt(names, told) == [0.1, 1.9, 5.0]
    finally:
        core.task_capture = None
        core.close()
        plain.close()

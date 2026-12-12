"""Real demonstrations played open-loop in the simulator (real2sim.replay): the cube's start read off a head picture,
and a recording replayed as its commands, row by row."""

import json
from pathlib import Path

import numpy as np
import pytest

from robot_platform.data.task_capture import TaskEpisodeWriter
from robot_platform.evaluation.plants import derive_stack
from robot_platform.evaluation.policies import FixtureReplayPolicy, fixture_trajectory
from robot_platform.evaluation.runner import RunConfig, TrialRunner
from robot_platform.real2sim import replay
from robot_platform.real2sim.backdrop import camera_pinhole
from robot_platform.simulation.task_scene import MinervaTaskScene
from robot_platform.simulation.workcell import load_workcell

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']
REAL = {'data_source': 'real', 'evidence': 'real', 'run_id': 'bench-1', 'collection_mode': 'teleop'}


def fixture_map():
    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    return mapping


@pytest.mark.parametrize('turn', [0.0, 0.5])
def test_the_cubes_start_is_read_off_the_head_picture(turn):
    workcell = load_workcell(MEASURED)
    scene = MinervaTaskScene(fixture_map(), NAMES, width=320, height=240, workcell=MEASURED, visual_mode='cad')
    try:
        x, y, _yaw = workcell.cube_start
        z = workcell.table_top + workcell.cube_half + 0.002
        scene.reset(cube={'position': (x, y, z), 'quaternion': (np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2))})
        images, _ = scene.render(['head'])
        k, pose = camera_pinhole(scene.model, scene.data, 'head', 320, 240)
        found = replay.cube_from_head(images['head'], pose, k, workcell)
    finally:
        scene.close()
    assert found is not None
    assert found[:2] == pytest.approx((x, y), abs=0.006)
    wrapped = (turn + np.pi / 4) % (np.pi / 2) - np.pi / 4
    assert found[2] == pytest.approx(wrapped, abs=0.08)


def test_a_head_picture_with_no_block_on_the_table_gives_no_start():
    workcell = load_workcell(MEASURED)
    black = np.zeros((240, 320, 3), np.uint8)
    pose = np.eye(4)
    pose[:3, 3] = (0.0, -0.4, 1.2)
    k = np.array([[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]])
    assert replay.cube_from_head(black, pose, k, workcell) is None


def write_recording(folder, rows, hz, names, *, images=None, head=None):
    roster = tuple(names) + ('head_pan', 'head_tilt')
    roles = ('left_wrist', 'right_wrist', 'head')
    writer = TaskEpisodeWriter(folder, roster, dict(REAL, camera_roles=list(roles)), hz=hz, max_pending=4096)
    for i, row in enumerate(rows):
        t = 100.0 + i / hz
        q = list(row) + [3.1, 3.2]
        writer.append(
            q=q,
            qcmd=q,
            source_time=t,
            scene_time=None,
            torques=[0.0] * 16,
            velocities=[0.0] * 16,
            head=dict(time=t - 0.01, angles=[0.0, 0.0], camera_pose=head or [0.0, -0.1, 1.2, 1.0, 0.0, 0.0, 0.0]),
            images=images[i] if images else {role: np.zeros((6, 8, 3), np.uint8) for role in roles},
            camera_times={role: t - 0.02 for role in roles},
            task_state={'head': {'age_at_cutoff_s': 0.02}},
            authority='human',
        )
    return Path(writer.finish())


def test_a_recording_replays_as_its_commands_do(tmp_path):
    stack = derive_stack()
    rows, period = fixture_trajectory(stack['names'], stack['derived']['joint_map'])
    path = write_recording(tmp_path / 'episodes', rows, 1 / period, stack['names'])
    commands, step, first = replay.episode_commands(path, stack['names'])
    assert first == 0 and step == pytest.approx(period, rel=1e-3)
    # Every row the person drove with a command: the last row's command is the one after it, which never came.
    assert len(commands) >= len(rows) - 1 and np.allclose(commands, rows[: len(commands)], atol=1e-5)
    x, y, yaw = load_workcell(MEASURED).cube_start
    report = replay.replay(
        [path],
        MEASURED,
        tmp_path / 'out',
        plant='ideal',
        stack=stack,
        cubes={path.name: (x, y, yaw)},
        progress=lambda m: None,
    )
    runner = TrialRunner(
        RunConfig(plant='ideal', timeout_s=report['trials'][0]['seconds'] + 5.0, workcell=MEASURED), stack=stack
    )
    try:
        direct = runner.run_trial(
            FixtureReplayPolicy(), {'x': x, 'y': y, 'yaw': yaw, 'cell': 'recorded', 'index': 0}, 0
        )
    finally:
        runner.close()
    assert report['trials'][0]['outcome'] == direct['outcome']
    assert report['trials'][0]['stages'] == direct['stages']
    assert json.loads((tmp_path / 'out' / 'replay.json').read_text())['recordings'] == 1


def test_a_recording_whose_block_cannot_be_seen_needs_its_start_given(tmp_path):
    stack = derive_stack()
    rows, period = fixture_trajectory(stack['names'], stack['derived']['joint_map'])
    path = write_recording(tmp_path / 'episodes', rows[:20], 1 / period, stack['names'])
    with pytest.raises(replay.ReplayError, match='no block found'):
        replay.replay([path], MEASURED, tmp_path / 'out', plant='ideal', stack=stack, progress=lambda m: None)

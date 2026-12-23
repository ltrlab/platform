"""The scripted head of generated demonstrations (evaluation.gaze)."""

import json
from pathlib import Path

import numpy as np
import pytest

from robot_platform.evaluation.gaze import MAX_RATE, Gaze
from robot_platform.evaluation.runner import RunConfig
from robot_platform.simulation.neck import neck_spec
from robot_platform.simulation.task_scene import MinervaTaskScene, with_neck_head

ROOT = Path(__file__).parents[2]
HEAD = ROOT / 'config/devices/minerva-head.json'
FIXTURE = json.loads((ROOT / 'tests/fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


def fixture_map():
    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    return mapping


def off_axis(scene, point):
    """How far `point` is off the head camera's optical axis, rad."""
    x, y, z, qx, qy, qz, qw = scene.head_camera_pose()
    from scipy.spatial.transform import Rotation

    ray = Rotation.from_quat([qx, qy, qz, qw]).inv().apply(np.asarray(point) - [x, y, z])
    return float(np.arccos(ray[2] / np.linalg.norm(ray)))


def test_the_head_looks_at_the_block_then_turns_to_the_bucket_no_faster_than_its_rate():
    scene = MinervaTaskScene(fixture_map(), NAMES, width=64, height=48, neck=neck_spec(HEAD))
    try:
        scene._q = np.zeros(14)
        scene.reset()
        gaze = Gaze(scene, HEAD)
        gaze.reset()
        block = np.array(scene.data.xpos[scene.cube_id])
        assert off_axis(scene, block) < 1e-6
        w = scene.workcell
        bucket = np.array([*w.bucket_center, w.table_top + w.bucket_height])
        start = dict(gaze.angles)
        gaze.step(0.01, {'handoff': True})
        assert max(abs(gaze.angles[j] - start[j]) for j in start) <= MAX_RATE * 0.01 + 1e-12
        assert off_axis(scene, bucket) > 1e-3  # Not there in one cycle.
        for _ in range(400):
            gaze.step(0.01, {'handoff': True})
        assert off_axis(scene, bucket) < 1e-6
        # Its reading is the virtual head's: raw servo positions that pose the neck at these angles, also the command.
        reading = gaze.reading(12.5)
        assert reading['time'] == 12.5 and reading['angles'] == gaze.angles
        for motor, (joint, scale, offset) in gaze.axes.items():
            assert reading['position'][motor] * scale + offset == pytest.approx(gaze.angles[joint])
        frame = with_neck_head(
            dict(q=(0.0,) * 14, qcmd=(0.0,) * 14, source_time=12.5, head=reading, head_pose=scene.head_camera_pose())
        )
        assert len(frame['q']) == 16 and frame['q'][14:] == frame['qcmd'][14:]
        assert frame['head']['angles'] == [gaze.angles[j] for j in ('neck_z', 'neck_y')]
    finally:
        scene.close()


def test_a_gaze_needs_the_neck():
    with pytest.raises(ValueError, match='needs the simulated neck'):
        RunConfig(gaze='object_then_bucket')
    with pytest.raises(ValueError, match='gaze is one of'):
        RunConfig(gaze='wander', neck=str(HEAD))
    assert RunConfig().gaze == 'fixed'

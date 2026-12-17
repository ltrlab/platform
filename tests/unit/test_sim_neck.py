"""The simulated neck (simulation.neck) in the task scene: drawn only, its head camera exactly where the robot's
headset view puts it for the neck's angles, and recorded as the robot's head is (task_scene.with_neck_head)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robot_platform.neck.head_pose import pose7
from robot_platform.simulation.neck import Neck, neck_spec
from robot_platform.simulation.task_scene import NECK_GROUP, MinervaTaskScene, with_fixed_head, with_neck_head

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / 'tests/fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']
JOINT_MAP = {n: {'actuator': n, 'scale': 1.0, 'offset': 0.0} for n in NAMES if 'arm' in n}
SPEC = neck_spec(ROOT / 'config/devices/minerva-head.json')


@pytest.fixture(scope='module')
def scene():
    scene = MinervaTaskScene(JOINT_MAP, NAMES, width=64, height=48, neck=SPEC)
    yield scene
    scene.close()


def test_the_head_camera_rides_the_neck_where_the_robots_headset_view_puts_it(scene):
    mj = scene.mj
    camera = mj.mj_name2id(scene.model, mj.mjtObj.mjOBJ_CAMERA, 'head')
    for angles in ({'neck_z': 0.0, 'neck_y': 0.0}, {'neck_z': 0.5, 'neck_y': -0.4}, {'neck_z': -1.0, 'neck_y': 0.3}):
        scene.set_head(angles)
        mj.mj_forward(scene.model, scene.data)
        optical = scene.neck.camera.pose(angles)  # neck.head_pose.CameraPose: the headset view's camera.
        # MuJoCo looks along -z with y up; the optical frame along +z with y down.
        np.testing.assert_allclose(scene.data.cam_xpos[camera], optical[:3, 3], atol=1e-12)
        np.testing.assert_allclose(
            scene.data.cam_xmat[camera].reshape(3, 3), optical[:3, :3] @ np.diag([1, -1, -1]), atol=1e-12
        )
        assert scene.head_camera_pose() == pose7(optical)
    # At the neck's zero the camera is on the head, about 1.27 m up, not the workcell's fixed mount.
    scene.set_head({'neck_z': 0.0, 'neck_y': 0.0})
    assert scene.head_camera_pose()[2] == pytest.approx(1.27, abs=0.01)


def test_the_neck_is_drawn_only_and_hidden_from_its_own_camera(scene):
    mj = scene.mj
    neck = [
        g
        for g in range(scene.model.ngeom)
        if (mj.mj_id2name(scene.model, mj.mjtObj.mjOBJ_GEOM, g) or '').startswith('neck/')
    ]
    assert neck and all(scene.model.geom_group[g] == NECK_GROUP for g in neck)
    assert not any(scene.model.geom_contype[g] or scene.model.geom_conaffinity[g] for g in neck)
    assert not set(neck) & set(scene._collision_ids.tolist())  # Never audited, never in contact.
    assert scene.visual_groups[NECK_GROUP] == 1
    # The neck is seen from the wrists: drawing it changes their pictures, never the head camera's.
    scene.set_head({'neck_z': 0.0, 'neck_y': 0.0})
    mj.mj_forward(scene.model, scene.data)
    with_neck, _ = scene.render(('head', 'right_wrist'))
    groups = scene.visual_groups
    scene.model.geom_rgba[neck, 3] = 0.0  # The neck made invisible:
    try:
        without, _ = scene.render(('head', 'right_wrist'))
    finally:
        scene.model.geom_rgba[neck, 3] = 1.0
    assert np.array_equal(with_neck['head'], without['head'])
    assert groups == scene.visual_groups


def test_without_a_neck_the_scene_is_as_before():
    scene = MinervaTaskScene(JOINT_MAP, NAMES, width=32, height=24)
    try:
        mj = scene.mj
        names = [mj.mj_id2name(scene.model, mj.mjtObj.mjOBJ_BODY, b) or '' for b in range(scene.model.nbody)]
        assert not any(name.startswith('neck/') for name in names) and scene.neck is None
        assert scene.visual_groups == [1, 0, 0, 1, 0, 0] and scene.head_camera_pose() is None
        assert 'neck' not in scene.capabilities
        with pytest.raises(RuntimeError, match='no neck'):
            scene.set_head({'neck_z': 0.0, 'neck_y': 0.0})
    finally:
        scene.close()


def test_the_neck_is_the_head_models_two_links_on_the_stand_frame():
    neck = Neck(SPEC)
    assert neck.links == ('part_6', 'awg_rgb_camera_5') and neck.camera.joints == ['neck_z', 'neck_y']
    assert all(len(visuals) for visuals in neck.visuals.values())
    poses = neck.link_poses({'neck_z': math.pi / 2, 'neck_y': 0.0})
    # The pan turns the pan link about the stand's vertical, in place.
    np.testing.assert_allclose(poses['part_6'][:3, 3], neck.link_poses({})['part_6'][:3, 3], atol=1e-12)


def frame(source_time=10.0, head_time=9.99):
    return {
        'q': (0.1,) * 14,
        'qcmd': (0.2,) * 14,
        'source_time': source_time,
        'scene_time': 1.0,
        'images': {},
        'camera_times': {},
        'task_state': {},
        'authority': 'human',
        'head': {
            'time': head_time,
            'position': {'head_pan': 3.3, 'head_tilt': 2.9},
            'velocity': {'head_pan': 0.1, 'head_tilt': 0.0},
            'angles': {'neck_z': 0.16, 'neck_y': -0.24},
        },
        'head_pose': [0.03, -0.11, 1.27, 0.0, 0.7071, -0.7071, 0.0],
    }


def test_a_frame_records_the_virtual_head_as_the_robot_records_its_own():
    recorded = with_neck_head(frame())
    assert recorded['q'][14:] == (3.3, 2.9) and recorded['qcmd'][14:] == (3.3, 2.9)  # Raw servo radians, followed.
    assert recorded['head'] == {
        'time': 9.99,
        'angles': [0.16, -0.24],
        'camera_pose': [0.03, -0.11, 1.27, 0.0, 0.7071, -0.7071, 0.0],
    }
    assert 'head_pose' not in recorded
    # A head reading newer than the arms' sample would break causal pairing: the frame goes without a head sample.
    assert 'head' not in with_neck_head(frame(source_time=10.0, head_time=10.001))
    # No neck: the head at its zero, as before.
    fixed = with_fixed_head({key: value for key, value in frame().items() if key not in ('head', 'head_pose')})
    assert fixed['q'][14:] == (0.0, 0.0)


def test_the_head_depth_is_what_the_head_camera_sees_at_its_published_intrinsics(scene):
    """Each pixel's depth equals MuJoCo's own ray from the camera through that pixel's centre (workcell.head_pinhole),
    along the optical axis, against what the head camera draws: the neck hidden, as in its picture."""
    from robot_platform.simulation.workcell import head_pinhole

    mj = scene.mj
    scene.set_head({'neck_z': 0.3, 'neck_y': -1.0})  # Turned and looking down at the table.
    mj.mj_forward(scene.model, scene.data)
    depth = scene.render_depth('head')
    assert depth.shape == (scene.height, scene.width) and depth.dtype == np.float32
    fx, fy, cx, cy = head_pinhole(scene.workcell.head_camera, scene.width, scene.height)
    camera = mj.mj_name2id(scene.model, mj.mjtObj.mjOBJ_CAMERA, 'head')
    position = scene.data.cam_xpos[camera].copy()
    optical = scene.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    groups = np.array(scene.visual_groups, dtype=np.uint8)
    groups[NECK_GROUP] = 0
    found = np.zeros(1, dtype=np.int32)
    agree = checked = 0
    for v in range(2, scene.height, 5):
        for u in range(2, scene.width, 5):
            ray = optical @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])  # Its optical z is 1: distance is depth.
            distance = mj.mj_ray(scene.model, scene.data, position, ray, groups, 1, -1, found)
            if distance < 0:
                continue
            checked += 1
            agree += abs(depth[v, u] - distance) < 0.002
    # A pixel on a silhouette's edge may see past it; every other agrees to within 2 mm.
    assert checked > 80 and agree >= 0.9 * checked
    scene.set_head({'neck_z': 0.0, 'neck_y': 0.0})


def test_the_neck_looks_where_the_workcells_own_head_camera_does():
    """Without a headset the neck turns to the spot on the table the workcell's camera looks at: it is then in the
    middle of the head camera's picture. At the neck's zero that camera saw nothing of the task."""
    from robot_platform.simulation.workcell import head_camera_target, resolve

    neck, files = Neck(SPEC), ROOT / 'config/devices/simulation'
    for workcell in (resolve('synthetic'), resolve(files / 'minerva-production-01-workcell.json')):
        target = np.array(head_camera_target(workcell))
        assert target[2] == pytest.approx(workcell.table_top)
        frame = neck.camera.pose(neck.look_at(target))
        across, down, ahead = frame[:3, :3].T @ (target - frame[:3, 3])
        assert abs(across) < 1e-6 and abs(down) < 1e-6 and 0.3 < ahead < 1.5
    with pytest.raises(ValueError, match='cannot look at'):
        neck.look_at(neck.camera.pose({})[:3, 3])  # Where it is itself.


def test_the_head_profiles_table_is_where_the_measured_workcells_is():
    """Helm's Look at the table on the robot, whose releases leave the workcell file out: a workcell measured again
    needs the profile's angles written again."""
    from robot_platform.simulation.workcell import head_camera_target, resolve

    profile = json.loads((ROOT / 'config/devices/minerva-head.json').read_text(encoding='utf-8'))['table_look']
    workcell = resolve(str(ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'))
    looks = Neck(SPEC).look_at(head_camera_target(workcell))
    assert {joint: profile[joint] for joint in looks} == pytest.approx(looks, abs=1e-3)

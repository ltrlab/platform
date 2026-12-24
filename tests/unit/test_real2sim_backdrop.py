"""The scanned room behind the simulator's robot, cube and box (real2sim.backdrop): the pinhole a MuJoCo camera
renders with, the table and floor left out of the pictures but not the physics, and the composite by depth."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robot_platform.real2sim import splat as s
from robot_platform.real2sim.backdrop import Backdrop, camera_pinhole
from robot_platform.real2sim.geometry import apply, project
from robot_platform.real2sim.register import rectangle_frame
from robot_platform.simulation.task_scene import MinervaTaskScene
from robot_platform.simulation.workcell import load_workcell

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


def fixture_map():
    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    return mapping


@pytest.mark.parametrize(
    'camera',
    [
        'fovy="50"',
        'sensorsize=".00064 .00048" resolution="640 480" focalpixel="610 605" principalpixel="12 -7"',
    ],
)
def test_a_cameras_pinhole_puts_a_point_where_mujoco_draws_it(camera):
    import mujoco

    # Lit evenly (emission alone), so that its pixels' centre is its centre's projection, not its lit side's.
    xml = f"""<mujoco><visual><global offwidth="320" offheight="240"/><headlight active="0"/></visual>
      <asset><material name="glow" rgba="1 0 0 1" emission="1"/></asset><worldbody>
      <geom type="sphere" size=".015" pos=".05 .03 1.1" material="glow"/>
      <camera name="c" pos=".02 -.01 2" xyaxes="1 0 0 0 1 0" {camera}/></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 240, 320) as renderer:
        renderer.update_scene(data, camera='c')
        image = renderer.render().astype(float)
    v, u = np.nonzero((image[..., 0] > 128) & (image[..., 1] < 80))
    k, pose = camera_pinhole(model, data, 'c', 320, 240)
    (pixel,), _depth = project(k, pose, np.array([[0.05, 0.03, 1.1]]))
    assert len(u) > 10 and np.hypot(*(pixel - (u.mean(), v.mean()))) < 0.2


def table_splat(path, workcell, colour=(0.1, 0.8, 0.2)):
    """A green table top of Gaussians over the whole table, in the tags' rectangle, as the trainer would write it."""
    to_rectangle = np.linalg.inv(rectangle_frame(workcell))
    cx, cy = workcell.table_center[:2]
    w, d = workcell.table_size
    xs, ys = np.meshgrid(np.arange(-w / 2, w / 2, 0.012), np.arange(-d / 2, d / 2, 0.012))
    base = np.stack([cx + xs.ravel(), cy + ys.ravel(), np.full(xs.size, workcell.table_top)], 1)
    points = apply(to_rectangle, base)
    names = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity'] + [f'scale_{i}' for i in range(3)]
    names += [f'rot_{i}' for i in range(4)]
    data = np.zeros(len(points), dtype=[(n, '<f4') for n in names])
    data['x'], data['y'], data['z'] = points.T
    for i, value in enumerate(colour):
        data[f'f_dc_{i}'] = (value - 0.5) / s.C0
    data['opacity'] = 4.0
    data['scale_0'] = data['scale_1'] = math.log(0.01)
    data['scale_2'] = math.log(0.002)
    data['rot_0'] = 1.0
    s.write_ply(path, data)
    path.with_suffix('.json').write_text(json.dumps({'world': 'rectangle'}))
    return path


class Recording:
    """A backdrop that keeps what MuJoCo drew and hands it back."""

    def __init__(self):
        self.calls = []

    def describe(self):
        return {'map': 'recording'}

    def draw(self, role, pose, k, image, depth):
        self.calls.append((role, pose, k, image, depth))
        return image


def test_a_scanned_scene_leaves_the_table_out_of_its_pictures_not_out_of_its_physics():
    backdrop = Recording()
    scene = MinervaTaskScene(fixture_map(), NAMES, width=64, height=48, workcell=MEASURED, backdrop=backdrop)
    try:
        rgba = scene.model.geom_rgba.copy()
        plain = scene.render_depth('head')
        scene.render(['head'])
        ((_role, _pose, _k, _image, depth),) = backdrop.calls
        # The head camera looks down at the table: MuJoCo drew it everywhere before, and only the cube and box now.
        assert (plain > 0).mean() > 0.8
        assert (depth > 0).mean() < 0.3
        assert np.array_equal(scene.model.geom_rgba, rgba)  # The table is back for the next picture.
        assert scene.capabilities['scanned_backdrop'] == {'map': 'recording'}
        table = scene._id('geom', 'task/table')
        assert scene.model.geom_contype[table] or scene.model.geom_conaffinity[table]
    finally:
        scene.close()


def test_the_room_shows_where_mujoco_draws_nothing_and_the_cube_in_front_of_it(tmp_path):
    workcell = load_workcell(MEASURED)
    path = table_splat(tmp_path / 'room.ply', workcell)
    backdrop = Backdrop(path, workcell, backend='numpy')
    scene = MinervaTaskScene(fixture_map(), NAMES, width=96, height=72, workcell=MEASURED, backdrop=backdrop)
    try:
        images, _times = scene.render(['head'])
        head = images['head'].astype(float)
        k, pose = camera_pinhole(scene.model, scene.data, 'head', 96, 72)
        cube = scene.data.xpos[scene._id('body', 'task/cube')]
        (pixel,), _ = project(k, pose, cube[None])
        u, v = (int(round(c)) for c in pixel)
        green = (head[..., 1] > 150) & (head[..., 0] < 80)
        assert green.mean() > 0.4  # The scanned table top fills the view.
        assert not green[v, u]  # The cube stands in front of it.
        mujoco_only = MinervaTaskScene(fixture_map(), NAMES, width=96, height=72, workcell=MEASURED)
        try:
            plain, _ = mujoco_only.render(['head'])
            assert np.abs(plain['head'][v, u].astype(float) - head[v, u]).max() <= 2
        finally:
            mujoco_only.close()
    finally:
        scene.close()


def test_a_splat_not_trained_in_the_rectangle_is_not_a_backdrop(tmp_path):
    workcell = load_workcell(MEASURED)
    path = table_splat(tmp_path / 'room.ply', workcell)
    path.with_suffix('.json').write_text(json.dumps({'world': 'robot'}))
    with pytest.raises(ValueError, match='rectangle'):
        Backdrop(path, workcell, backend='numpy')

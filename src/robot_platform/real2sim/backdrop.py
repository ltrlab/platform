"""The scanned room behind the simulator's robot, cube and box (docs/simulation/REAL2SIM.md, Render).

MuJoCo draws what moves or is touched: the robot, the cube and the box. The splat draws the room, the table's top
included: MuJoCo's own table, floor and table tags stay in the physics and are left out of the pictures. The two are
put together per pixel by depth, as Re3Sim and YUBI-Real2Sim do: a MuJoCo pixel nearer than the splat's depth wins;
elsewhere the splat, and where the splat covers less than all of a pixel, MuJoCo's backdrop behind it.

The splat is in the tags' rectangle (real2sim.register); the workcell file puts the rectangle relative to the robot,
so measuring its robot_offsets moves the room with the table, as it moves the tags.

A colour fit per camera (real2sim.color), when given, turns the composite's colours toward the real camera's.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from robot_platform.real2sim.geometry import OPENGL_TO_OPENCV
from robot_platform.real2sim.register import WORLD, rectangle_frame
from robot_platform.real2sim.splat import Renderer, load


def camera_pinhole(model, data, name, width, height):
    """Camera `name`'s pinhole (3 x 3, pixel centres on integers) at width x height as MuJoCo renders it, and its pose
    (camera to world, OpenCV axes). A camera given pixel intrinsics (sensorsize, focal, principal) puts its principal
    point at ((W - 1) / 2 - px, (H - 1) / 2 - py) (simulation.workcell.head_pinhole); one given fovy, at the centre."""
    import mujoco

    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cam < 0:
        raise ValueError(f'no camera {name!r}')
    sensor = model.cam_sensorsize[cam]
    if sensor[0] > 0 and sensor[1] > 0:
        focal_x, focal_y, principal_x, principal_y = model.cam_intrinsic[cam]
        fx, fy = focal_x / sensor[0] * width, focal_y / sensor[1] * height
        cx = (width - 1) / 2 - principal_x / sensor[0] * width
        cy = (height - 1) / 2 - principal_y / sensor[1] * height
    else:
        fx = fy = height / 2 / math.tan(math.radians(model.cam_fovy[cam]) / 2)
        cx, cy = (width - 1) / 2, (height - 1) / 2
    pose = np.eye(4)
    pose[:3, :3] = data.cam_xmat[cam].reshape(3, 3) @ OPENGL_TO_OPENCV
    pose[:3, 3] = data.cam_xpos[cam]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), pose


def load_color_fit(path):
    """{camera role: 3 x 4 affine colour map} from real2sim.color's file, or {}."""
    if path is None:
        return {}
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    return {role: np.asarray(entry['map'], dtype=np.float64) for role, entry in document['cameras'].items()}


class Backdrop:
    def __init__(self, path, workcell, *, backend='auto', color_fit=None):
        self.path = Path(path)
        report = self.path.with_suffix('.json')
        world = json.loads(report.read_text(encoding='utf-8')).get('world') if report.exists() else None
        if world != WORLD:
            raise ValueError(
                f"{self.path}: a backdrop is a splat trained in the tags' rectangle (its report says world "
                f'{world!r}); train it from a placed phone capture (real2sim.register)'
            )
        self.to_base = rectangle_frame(workcell)
        self.from_base = np.linalg.inv(self.to_base)
        splat = load(self.path)
        self.count = len(splat)
        self.renderer = Renderer(splat, backend)
        self.color_fit_path = None if color_fit is None else Path(color_fit)
        self.color = load_color_fit(color_fit)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def describe(self):
        return {
            'map': self.path.name,
            'sha256': self.sha256,
            'world': WORLD,
            'gaussians': self.count,
            'renderer': self.renderer.ops.name,
            'color_fit': None if self.color_fit_path is None else self.color_fit_path.name,
            'drawn_by_mujoco': 'robot, cube, box; the table, floor and table tags collide but are drawn by the splat',
        }

    def draw(self, role, pose, k, image, depth):
        """The composite (H x W x 3 uint8): MuJoCo's `image` where its `depth` (metres, 0 for nothing) is nearer than
        the splat's, the splat elsewhere over MuJoCo's backdrop; `pose` the camera's in the robot's base frame."""
        height, width = image.shape[:2]
        rgb, scan_depth, cover = self.renderer.render(self.from_base @ pose, k, width, height)
        sim = image.astype(np.float32) / 255.0
        scan = rgb + (1.0 - cover)[..., None] * sim
        front = (depth > 0) & (depth < scan_depth)
        out = np.where(front[..., None], sim, scan)
        fit = self.color.get(role)
        if fit is not None:
            out = out @ fit[:, :3].T + fit[:, 3]
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

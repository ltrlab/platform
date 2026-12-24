"""The simulated neck (helm --sim): the head model's two neck links and the head camera on them, posed from the
virtual head's CAD angles (neck_z the pan, neck_y the tilt), as the task scene draws them.

Drawn only: the neck has no mass, no joint the physics steps and no contact, and the active model and its collision
geometry are untouched (docs/robots/minerva/HEAD_NECK_MODEL.md: the neck joins those only with measured collision
geometry). The links and their visual meshes are the head model's (ops.release.HEAD_MODEL, onshape-to-robot head v1),
whose stand frame is the active model's: the task scene's world frame. The head camera sits where the robot's
headset view puts it (neck.head_pose.CameraPose): the head profile's CAD mount, looking along the model's front.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robot_platform.neck.head_pose import CameraPose, pose7
from robot_platform.vision.geometry import rotation, rpy_matrix, transform

JOINTS = ('neck_z', 'neck_y')
# Optical axes (x right, y down, z ahead, neck.head_pose) to a MuJoCo camera's (x right, y up, looking along -z).
OPTICAL_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])


def neck_spec(head_profile):
    """What a scene needs to draw the neck, as plain data for its processes, from the head's teleop profile file
    (neck.head.load_profile: `model_profile`, `camera`): {'model_profile': path, 'camera': {link, origin_m}}."""
    from robot_platform.neck import head
    from robot_platform.ops.release import ROOT

    path = Path(head_profile)
    profile = head.load_profile(path if path.is_absolute() else ROOT / path)
    model = Path(profile['model_profile'])
    camera = profile.get('camera')
    if not camera:
        raise ValueError('the head profile names no camera')
    return {
        'model_profile': str(model if model.is_absolute() else ROOT / model),
        'camera': {'link': camera['link'], 'origin_m': [float(v) for v in camera['origin_m']]},
    }


def _chain(model, link):
    """The joints from the model's root to `link`: (name, origin 4x4, axis, type), root first."""
    by_child = {joint['child']: joint for joint in model.joints}
    chain = []
    while link != model.root:
        joint = by_child[link]
        chain.append(
            (
                joint['name'],
                transform(rpy_matrix(*joint['origin']['rpy']), joint['origin']['xyz']),
                joint['axis'],
                joint['type'],
            )
        )
        link = joint['parent']
    return chain[::-1]


def _pose(chain, angles):
    result = np.eye(4)
    for name, origin, axis, kind in chain:
        result = result @ origin
        if kind in ('revolute', 'continuous'):
            result = result @ transform(rotation(np.asarray(axis) * angles.get(name, 0.0)), (0.0, 0.0, 0.0))
    return result


class Neck:
    """The neck links' poses, their visual meshes and the head camera's pose for neck angles ({joint: rad})."""

    def __init__(self, spec):
        from robot_platform.models import ModelProfile, UrdfModel

        self.spec = {'model_profile': str(spec['model_profile']), 'camera': dict(spec['camera'])}
        self.model = UrdfModel(ModelProfile.load(self.spec['model_profile']))
        self.camera = CameraPose(self.model, self.spec['camera'])
        # The links that move with the neck: those below its first joint, the camera's last.
        moving = {joint['child'] for joint in self.model.joints if joint['name'] in JOINTS}
        if self.spec['camera']['link'] not in moving or not set(JOINTS) <= {j['name'] for j in self.model.joints}:
            raise ValueError(f'the head model needs joints {JOINTS} with the camera on one of their links')
        self.links = tuple(sorted(moving, key=lambda link: len(_chain(self.model, link))))
        self.chains = {link: _chain(self.model, link) for link in self.links}
        # Each link's visual meshes: (mesh file, scale, 4x4 in the link).
        self.visuals = {
            link: [
                (
                    str(self.model.assets[item['asset']]),
                    tuple(item.get('scale', (1.0, 1.0, 1.0))),
                    transform(rpy_matrix(*item['origin']['rpy']), item['origin']['xyz']),
                )
                for item in self.model.geometry
                if item['link'] == link and item['role'] == 'visual' and item['shape'] == 'mesh'
            ]
            for link in self.links
        }

    def look_at(self, point):
        """The neck's CAD angles ({joint: rad}) that put `point` (robot frame, m) in the middle of the head camera's
        picture; a ValueError where none do."""
        point, joints, angles = np.asarray(point, dtype=float), list(self.camera.joints), np.zeros(2)

        def bearing(values):  # The point's bearing off the camera's axis: (right, down), rad.
            frame = self.camera.pose(dict(zip(joints, values)))
            x, y, z = frame[:3, :3].T @ (point - frame[:3, 3])
            return np.array([math.atan2(x, z), math.atan2(y, math.hypot(x, z))])

        for _ in range(60):
            error = bearing(angles)
            if np.abs(error).max() < 1e-9:
                camera = self.camera.pose(dict(zip(joints, angles)))[:3, 3]
                if np.linalg.norm(point - camera) < 1e-3:
                    break  # Where the camera is: it looks at nothing.
                return dict(zip(joints, (float(a) for a in angles)))
            slope = np.column_stack([(bearing(angles + step) - error) / 1e-6 for step in 1e-6 * np.eye(2)])
            try:
                angles = angles + np.clip(np.linalg.solve(slope, -error), -0.3, 0.3)
            except np.linalg.LinAlgError:
                break
        raise ValueError(f'the head camera cannot look at {[round(float(v), 3) for v in point]}')

    def link_poses(self, angles):
        """{link: 4x4 in the robot frame} for the neck's CAD angles."""
        return {link: _pose(chain, angles) for link, chain in self.chains.items()}

    def camera_frame(self, angles):
        """The head camera's 4x4 MuJoCo frame (looking along -z, y up) in the robot frame for the neck's angles."""
        optical = self.camera.pose(angles)
        return transform(optical[:3, :3] @ OPTICAL_TO_MUJOCO, optical[:3, 3])

    def camera_pose7(self, angles):
        """The head camera's optical pose [x, y, z, qx, qy, qz, qw], as the robot's head pose feed gives it."""
        return pose7(self.camera.pose(angles))

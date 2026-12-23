"""A scripted head for generated demonstrations: it looks at the block, then at the bucket.

The simulated neck is drawn only (simulation.neck): nothing here is a head controller, and nothing here has run on the
robot. The head turns toward what it looks at no faster than MAX_RATE, a numerical choice and not a measurement of the
real neck, and its recorded servo positions are the virtual head's (neck.head.virtual_reference), each also its command,
as a simulated head's are (simulation.task_scene.SIMULATED_NECK).
"""

from __future__ import annotations

import math

import numpy as np

GAZES = ('fixed', 'object_then_bucket')
MAX_RATE = 1.0  # rad/s on each neck joint.
DESCRIPTION = (
    'scripted: looks at the block until it has changed hands, then at the middle of the bucket at its rim; each neck '
    f'joint turns at most {MAX_RATE} rad/s (a numerical choice); '
)


class Gaze:
    """Poses `scene`'s neck (MinervaTaskScene(neck=...)) every control cycle and gives the head's reading to record."""

    def __init__(self, scene, head_profile):
        from pathlib import Path

        from robot_platform.neck import head
        from robot_platform.ops.release import ROOT

        if scene.neck is None:
            raise ValueError('a gaze needs a scene with a neck (RunConfig.neck)')
        path = Path(head_profile)
        profile = head.load_profile(path if path.is_absolute() else ROOT / path)
        mapping = head.model_mapping(head.virtual_reference(profile))
        self.axes = {motor: (row['joint'], float(row['scale']), float(row['offset'])) for motor, row in mapping.items()}
        self.scene = scene
        self.joints = list(scene.neck.camera.joints)
        self.angles = {joint: 0.0 for joint in self.joints}

    def _point(self, state):
        scene, w = self.scene, self.scene.workcell
        if state and state.get('handoff'):
            return np.array([w.bucket_center[0], w.bucket_center[1], w.table_top + w.bucket_height])
        return np.array(scene.data.xpos[scene.cube_id], dtype=float)

    def _wanted(self, state):
        try:
            return self.scene.neck.look_at(self._point(state))
        except ValueError:
            return dict(self.angles)  # Nowhere the neck can look: it stays where it is.

    def reset(self):
        """At the start the head already looks at the block."""
        self.angles = self._wanted(None)
        self.scene.set_head(self.angles)

    def step(self, dt, state):
        """Turn toward what the head looks at for `dt` seconds of scene time."""
        wanted, reach = self._wanted(state), MAX_RATE * max(float(dt), 0.0)
        for joint in self.joints:
            change = wanted[joint] - self.angles[joint]
            self.angles[joint] += math.copysign(min(abs(change), reach), change)
        self.scene.set_head(self.angles)

    def reading(self, time):
        """The virtual head's reading at `time` (s), as helm.head_teleop.HeadTeleop.sample gives it."""
        position = {motor: (self.angles[joint] - offset) / scale for motor, (joint, scale, offset) in self.axes.items()}
        return {'time': float(time), 'position': position, 'angles': dict(self.angles)}

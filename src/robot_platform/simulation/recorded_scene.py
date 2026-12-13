"""The scene a simulated episode was recorded in, for replaying it there (helm.teleop, `helm --sim`): the workcell,
which the episode's metadata holds, how its grippers moved, and the cube's pose at its first frame. Only an episode
recorded in simulation says any of it; a robot's does not, and nothing is guessed for it.
"""

from __future__ import annotations

import json
import math

from .workcell import resolve


def cube_pose(cube):
    """{'position': (x, y, z), 'quaternion': (w, x, y, z)} from the same given as numbers; a ValueError for anything
    that is not a place and a turn."""
    try:
        position = tuple(float(v) for v in cube['position'])
        quaternion = tuple(float(v) for v in cube['quaternion'])
    except (KeyError, TypeError, ValueError):
        raise ValueError('a cube is placed by its position (x, y, z) and quaternion (w, x, y, z)') from None
    if len(position) != 3 or len(quaternion) != 4 or not all(math.isfinite(v) for v in (*position, *quaternion)):
        raise ValueError('a cube is placed by three and four finite numbers: its position and quaternion')
    if abs(math.hypot(*quaternion) - 1.0) > 1e-3:
        raise ValueError("the cube's quaternion must have length 1")
    return {'position': position, 'quaternion': quaternion}


def recorded_scene(path):
    """{'workcell': its description, 'cube': cube_pose at the first frame, 'grippers': its driven grippers'
    (MinervaTaskScene's `grippers`), or None where they were posed} of the episode file `path`; None for an episode
    that does not say (a robot's). A ValueError for one that does but cannot be used."""
    import h5py

    with h5py.File(path, 'r') as f:
        metadata = json.loads(_text(f.attrs.get('metadata_json', '{}')))
        states = f.get('task_state')
        first = json.loads(_text(states[0])) if states is not None and len(states) else {}
    scene = metadata.get('scene') or {}
    workcell = scene.get('workcell')
    if metadata.get('data_source') != 'simulation' or workcell is None or first.get('cube_position') is None:
        return None
    cube = cube_pose({'position': first['cube_position'], 'quaternion': first.get('cube_quaternion')})
    try:
        workcell = resolve(resolve(workcell))  # From its description, then checked as a workcell file's is.
    except (KeyError, TypeError) as exc:
        raise ValueError(f'its workcell is not one this version reads ({exc})') from None
    return {'workcell': workcell.describe(), 'cube': cube, 'grippers': scene.get('gripper_drives') or None}


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)

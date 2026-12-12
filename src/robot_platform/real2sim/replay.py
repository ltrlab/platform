"""The real demonstrations played open-loop in the simulator (docs/simulation/REAL2SIM.md, Replay).

The cheapest test of the simulator, and the one before any policy: each demonstration the robot recorded and
the operator kept is played back, its commands row by row, from the cube's place in its first head picture. A
simulator whose physics is right puts the cube in the box about as often as the robot did, which for kept
demonstrations is every time. Where it does not, the fault is the simulator's (friction, gripper force, the
cube's size or mass, the table's place), not a policy's: the replay is where those get fitted, as SIMPLER fitted its
arms to logged trajectories.

The cube's start: found in the demonstration's first head picture (the wood against the black table), its centre
and turn on the table top through the head camera's recorded pose and the workcell's head pinhole. Without a head
picture or a clear block, a start given by hand (`--cube x,y,yaw`) is used, and never a guess.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from robot_platform.real2sim.geometry import pose_matrix


class ReplayError(ValueError):
    pass


def episode_commands(path, names):
    """The commands (rows x joints, receiver coordinates in `names` order) the person drove in recording `path`, the
    row period (s), and the first row of that stretch. A row's action is the command that followed it, so the
    stretch starts at its first measured pose and then follows the actions: row k is the k-th command."""
    from robot_platform.data.lerobot_export import ExportError, read_episode, usable_span

    recording = read_episode(Path(path), joints=list(names))
    try:
        first, last = usable_span(recording['action_valid'], recording['authority'])
    except ExportError as exc:
        raise ReplayError(f'{Path(path).name}: {exc}') from exc
    times = recording['telem'][first : last + 1]
    period = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 15
    rows = np.vstack([recording['qpos'][first], recording['actions'][first : last + 1]])
    return rows.astype(np.float64), period, first


class EpisodeReplayPolicy:
    """A recording's commands, from its first row, open loop: the evaluator's policy interface (evaluation.policies)."""

    name = 'episode_replay'

    def __init__(self, path, rows, period):
        self.path = Path(path)
        self.rows = np.asarray(rows, dtype=np.float64)
        self.action_dt = float(period)

    def reset(self, context):
        if len(context.joint_names) != self.rows.shape[1]:
            raise ReplayError(
                f'{self.path.name} commands {self.rows.shape[1]} joints; the receiver has {len(context.joint_names)}'
            )

    def start_pose(self, context):
        return self.rows[0]

    def __call__(self, observation):
        index = min(int(round(observation['t'] / self.action_dt)), len(self.rows) - 1)
        return self.rows[index:]

    def describe(self):
        return {
            'kind': 'open-loop replay of a recording',
            'recording': self.path.name,
            'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else None,
            'rows': len(self.rows),
            'period_s': self.action_dt,
        }


# -- the cube's start from the head picture ---------------------------------------------------------------------------


def wood(image):
    """Pixels that look like the wood block against the black table and the grey robot: bright, warm (red over
    blue)."""
    rgb = np.asarray(image, dtype=np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 90) & (r - b > 25) & (r >= g - 10)


def cube_from_head(image, camera_pose, k, workcell):
    """The block's (x, y, yaw) on the table top (base frame), from one head picture: the largest warm blob whose
    pixels, cast onto the plane of the block's top face, lie on the table and cover about a face; None when there
    is no such blob."""
    from scipy import ndimage

    from robot_platform.real2sim.scan_check import min_area_rectangle
    from robot_platform.simulation.workcell import on_table

    mask = wood(image)
    labels, count = ndimage.label(mask)
    if not count:
        return None
    pose = np.asarray(camera_pose, dtype=np.float64)
    top = workcell.table_top + workcell.block[2]
    face = workcell.block[0] * workcell.block[1]
    best = None
    for label in range(1, count + 1):
        v, u = np.nonzero(labels == label)
        if len(u) < 6:
            continue
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u))], 1) @ pose[:3, :3].T
        if np.any(rays[:, 2] >= 0):
            continue
        along = (top - pose[2, 3]) / rays[:, 2]
        points = pose[:3, 3] + along[:, None] * rays
        if not all(on_table(workcell, x, y) for x, y in points[:, :2]):
            continue
        if len(points) < 3:
            continue
        centre, size, turn = min_area_rectangle(points[:, :2])
        area = float(size[0] * size[1])
        if not 0.3 * face <= area <= 3.0 * face:
            continue
        # The side faces the camera sees, cast onto the top face's plane, widen the blob toward the camera: each
        # side longer than the block's is trimmed from its camera end.
        away = np.asarray(centre) - pose[:2, 3]
        for axis, measured, true in zip(
            (np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])),
            size,
            sorted(workcell.block[:2], reverse=True),
        ):
            centre = np.asarray(centre) + axis * np.sign(axis @ away) * max(0.0, measured - true) / 2
        # Its turn again from the top face's points alone: those within the block's own size of the centre.
        axes = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
        local = np.abs((points[:, :2] - centre) @ axes.T)
        half = np.array(sorted(workcell.block[:2], reverse=True)) / 2 + 0.002
        top_face = points[np.all(local <= half, axis=1), :2]
        if len(top_face) >= 6:
            turn = edge_turn(top_face)
            if abs(workcell.block[0] - workcell.block[1]) > 0.004:  # Not square: which side is the block's x.
                along = np.ptp(top_face @ np.array([math.cos(turn), math.sin(turn)]))
                if abs(along - workcell.block[1]) < abs(along - workcell.block[0]):
                    turn += math.pi / 2
        if best is None or len(u) > best[0]:
            square = abs(workcell.block[0] - workcell.block[1]) <= 0.004
            period = math.pi / 2 if square else math.pi  # A square face's turn is known to a quarter turn.
            yaw = (turn + period / 2) % period - period / 2
            best = (len(u), (float(centre[0]), float(centre[1]), float(yaw)))
    return None if best is None else best[1]


def edge_turn(points):
    """The turn of a square's sides from points over it: its hull's edges' directions, each weighted by its length,
    averaged over a quarter turn (a pixel-stepped square's smallest box tilts; its edges do not)."""
    from scipy.spatial import ConvexHull

    hull = points[ConvexHull(points).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    length = np.hypot(edges[:, 0], edges[:, 1])
    angle = np.arctan2(edges[:, 1], edges[:, 0])
    return float(math.atan2((length * np.sin(4 * angle)).sum(), (length * np.cos(4 * angle)).sum()) / 4)


def head_picture(path, row):
    """Row `row`'s head picture (H x W x 3) and the head camera's pose then (4 x 4, base frame, OpenCV axes), or
    None when the recording has no head picture or pose on that row."""
    import h5py

    with h5py.File(path, 'r') as f:
        if 'observations/images/head' not in f or 'observations/head_camera_pose' not in f:
            return None
        pose = np.asarray(f['observations/head_camera_pose'][row], dtype=np.float64)
        if not np.all(np.isfinite(pose)):
            return None
        return np.asarray(f['observations/images/head'][row]), pose_matrix(pose[:3], pose[3:])


def cube_start(path, row, workcell):
    """The cube's (x, y, yaw) at row `row` of recording `path`, from its head picture; None when it cannot be told."""
    from robot_platform.simulation.workcell import head_pinhole

    found = head_picture(path, row)
    if found is None:
        return None
    image, pose = found
    fx, fy, cx, cy = head_pinhole(workcell.head_camera, image.shape[1], image.shape[0])
    return cube_from_head(image, pose, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), workcell)


# -- replaying ---------------------------------------------------------------------------------------------------------


def replay(episodes, workcell, out, *, plant='armplant', stack=None, cubes=None, slack_s=5.0, progress=print):
    """Play each recording in `episodes` open-loop in the simulator on `workcell`; write <out>/replay.json and return
    it: each recording's outcome in the simulator, and how many of them put the cube in the box."""
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.evaluation.runner import RunConfig, TrialRunner
    from robot_platform.simulation.workcell import resolve as resolve_workcell

    stack = stack or derive_stack()
    names = list(stack['names'])
    resolved = resolve_workcell(workcell)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plans = []
    for i, path in enumerate(episodes):
        rows, period, first = episode_commands(path, names)
        start = (cubes or {}).get(Path(path).name) or cube_start(path, first, resolved)
        if start is None:
            raise ReplayError(f'{Path(path).name}: no block found in its first head picture; give its start (cube)')
        plans.append((Path(path), rows, period, start))
    longest = max(len(rows) * period for _p, rows, period, _s in plans)
    runner = TrialRunner(
        RunConfig(
            plant=plant,
            timeout_s=longest + slack_s,
            workcell=workcell,
            grippers='driven' if plant == 'armplant' else 'kinematic',
        ),
        stack=stack,
        directory=out / 'receiver',
    )
    trials = []
    try:
        for i, (path, rows, period, (x, y, yaw)) in enumerate(plans):
            pose = {'x': x, 'y': y, 'yaw': yaw, 'cell': 'recorded', 'index': i}
            record = runner.run_trial(EpisodeReplayPolicy(path, rows, period), pose, i)
            trials.append(
                {
                    'recording': path.name,
                    'cube_start': [x, y, yaw],
                    'seconds': len(rows) * period,
                    'outcome': record['outcome'],
                    'stages': record['stages'],
                    'detail': record.get('detail'),
                }
            )
            progress(f'{path.name}: {record["outcome"]}')
    finally:
        runner.close()
    wins = sum(t['outcome'] == 'success' for t in trials)
    report = {
        'plant': plant,
        'workcell': getattr(resolved, 'name', str(workcell)),
        'placeholders': resolved.placeholders(),
        'recordings': len(trials),
        'in_the_box': wins,
        'trials': trials,
        'note': 'kept demonstrations all put the cube in the box on the robot; the simulator should too',
    }
    (out / 'replay.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report

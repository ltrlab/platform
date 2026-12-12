"""A placed phone scan as an independent check of the workcell file (docs/simulation/REAL2SIM.md, Measure).

From a capture placed on the tags (register.py), in the tags' rectangle:

- the table top's outline: the flat surface the tags lie on, its size, centre and turn;
- the floor: how far below the table top it is;
- the robot: where its torso stands relative to the tags, by fitting the simulator's own torso to the scan's points
  (turn and shift in the plane, from the workcell's present guess), as GSWorld places a scan by its robot.

Each is reported beside the workcell's value. None is written into the file: iPhone LiDAR is good to about a
centimetre and reads black, shiny surfaces (the table, the robot) worst. The fingertip touch-off and the bench are
the measurements; this says whether they and the file agree with the room.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import zlib

import numpy as np

from robot_platform.real2sim.geometry import apply, pose_matrix, rigid_2d
from robot_platform.real2sim.register import rectangle_frame

TOP_BAND_M = 0.006  # Points this near the rectangle's plane are the table top.
GRID_M = 0.01
FLOOR_BELOW_M = 0.2


def scene_points(folder, *, voxel=0.01, stride=2, max_range=3.0):
    """A placed capture's depth as points in its world (N x 3), one per `voxel`."""
    folder = Path(folder)
    scene = json.loads((folder / 'scene.json').read_text(encoding='utf-8'))
    scale = float(scene['depth_scale'])
    points = []
    for frame in scene['frames']:
        dk = frame.get('depth_intrinsics', scene['depth_intrinsics'])
        raw = np.frombuffer(zlib.decompress((folder / frame['depth']).read_bytes()), '<u2')
        depth = raw.reshape(dk['height'], dk['width']).astype(np.float64) * scale
        v, u = np.nonzero((depth[::stride, ::stride] > 0.1) & (depth[::stride, ::stride] < max_range))
        v, u = v * stride, u * stride
        z = depth[v, u]
        camera = np.stack([(u - dk['cx']) / dk['fx'] * z, (v - dk['cy']) / dk['fy'] * z, z], 1)
        points.append(apply(pose_matrix(frame['pose'][:3], frame['pose'][3:]), camera))
    points = np.concatenate(points)
    _keys, first = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(first)]


def _component(cells, start):
    """The cells (set of (i, j)) joined to `start` through their 8 neighbours."""
    if start not in cells:
        near = min(cells, key=lambda c: (c[0] - start[0]) ** 2 + (c[1] - start[1]) ** 2)
        start = near
    seen, todo = {start}, [start]
    while todo:
        i, j = todo.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (i + di, j + dj)
                if n in cells and n not in seen:
                    seen.add(n)
                    todo.append(n)
    return seen


def min_area_rectangle(points):
    """The smallest rectangle around 2D points: (centre (x, y), size (long, short), turn of the long side, rad)."""
    from scipy.spatial import ConvexHull

    hull = points[ConvexHull(points).vertices]
    best = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(angle), math.sin(angle)
        turned = hull @ np.array([[c, s], [-s, c]]).T
        low, high = turned.min(0), turned.max(0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            centre = np.array([[c, -s], [s, c]]) @ ((low + high) / 2)
            size = high - low
            turn = angle if size[0] >= size[1] else angle + math.pi / 2
            best = (area, centre, tuple(sorted(size, reverse=True)), math.atan2(math.sin(turn), math.cos(turn)))
    return best[1], best[2], best[3]


def table_top(points, rectangle_centre=(0.325, 0.22)):
    """The table top's outline in the rectangle's frame, from the points near its plane joined to the rectangle."""
    flat = points[np.abs(points[:, 2]) < TOP_BAND_M][:, :2]
    if len(flat) < 100:
        raise ValueError('the scan holds too little of the table top')
    cells = {tuple(c) for c in np.floor(flat / GRID_M).astype(int)}
    joined = _component(cells, tuple(np.floor(np.asarray(rectangle_centre) / GRID_M).astype(int)))
    keep = np.array([tuple(c) in joined for c in np.floor(flat / GRID_M).astype(int)])
    centre, size, turn = min_area_rectangle(flat[keep])
    # A rectangle's long side is the same line either way round: report its turn within a quarter turn of the tags'.
    turn = (turn + math.pi / 2) % math.pi - math.pi / 2
    return {'centre': [float(v) for v in centre], 'size': [float(v) for v in size], 'turn_deg': math.degrees(turn)}


def floor_below(points):
    """How far below the table top the floor is (m): the commonest height among the points well below it."""
    low = points[points[:, 2] < -FLOOR_BELOW_M][:, 2]
    if len(low) < 100:
        return None
    counts, edges = np.histogram(low, bins=np.arange(low.min(), low.max() + 0.02, 0.01))
    return float(-(edges[counts.argmax()] + 0.005))


def torso_points(scene):
    """Points on the simulated robot's own body (not its arms, head or the workcell), base frame: every vertex of
    those geoms."""
    model, data, mj = scene.model, scene.data, scene.mj
    mj.mj_kinematics(model, data)
    out = []
    for g in range(model.ngeom):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) or ''
        body = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ''
        if not body or name.startswith('task/') or body.startswith(('task/', 'neck/')) or scene._arm(body):
            continue
        if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        out.append(data.geom_xpos[g] + model.mesh_vert[start : start + count] @ data.geom_xmat[g].reshape(3, 3).T)
    if not out:
        raise ValueError('the scene has no torso meshes to fit')
    return np.concatenate(out)


def fit_torso(model_points, scan_points, *, iterations=40, start_m=0.10, end_m=0.012, min_pairs=50):
    """The turn and shift in the plane (theta, (x, y)) that moves the scan's robot points (base frame, as the
    workcell guesses it) onto the model's: point-to-point ICP, its reach shrinking from start_m to end_m."""
    from scipy.spatial import cKDTree

    tree = cKDTree(model_points)
    theta, shift = 0.0, np.zeros(2)
    for i in range(iterations):
        reach = start_m * (end_m / start_m) ** (i / max(iterations - 1, 1))
        c, s = math.cos(theta), math.sin(theta)
        moved = np.column_stack([scan_points[:, :2] @ np.array([[c, -s], [s, c]]).T + shift, scan_points[:, 2]])
        distance, nearest = tree.query(moved, distance_upper_bound=reach)
        ok = np.isfinite(distance)
        if ok.sum() < min_pairs:
            raise ValueError(f'only {int(ok.sum())} scan points lie near the robot: the scan does not show its torso')
        step, move = rigid_2d(moved[ok, :2], model_points[nearest[ok], :2])
        cs, ss = math.cos(step), math.sin(step)
        theta += step
        shift = np.array([[cs, -ss], [ss, cs]]) @ shift + move
    c, s = math.cos(theta), math.sin(theta)
    moved = np.column_stack([scan_points[:, :2] @ np.array([[c, -s], [s, c]]).T + shift, scan_points[:, 2]])
    distance, _nearest = tree.query(moved, distance_upper_bound=end_m)
    ok = np.isfinite(distance)
    return theta, shift, {'rms_m': float(np.sqrt((distance[ok] ** 2).mean())), 'inliers': float(ok.mean())}


def robot_place(points, workcell, model_points, *, reach_m=0.7):
    """Where the scan puts the rectangle relative to the robot: robot_offsets and yaw_deg, from fitting the robot's
    torso to the scan's points near where the workcell guesses the robot stands."""
    guess = rectangle_frame(workcell)
    base = apply(guess, points)
    near = (np.hypot(base[:, 0], base[:, 1]) < reach_m) & (base[:, 2] > workcell.table_top - 0.3)
    near &= ~((base[:, 1] < -0.29) & (base[:, 2] < workcell.table_top + 0.6))  # Not the table's edge or what is on it.
    theta, shift, quality = fit_torso(model_points, base[near])
    c, s = math.cos(theta), math.sin(theta)
    correction = np.eye(4)
    correction[:2, :2] = [[c, -s], [s, c]]
    correction[:2, 3] = shift
    placed = correction @ guess
    turn = math.atan2(placed[1, 0], placed[0, 0])
    yaw = math.degrees(math.atan2(math.sin(turn - math.pi), math.cos(turn - math.pi)))
    return {'robot_offsets': [float(placed[0, 3]), float(-placed[1, 3])], 'yaw_deg': yaw, **quality}


def workcell_table(workcell):
    """The workcell's table in the rectangle's frame: centre, size (long, short) and turn."""
    to_rectangle = np.linalg.inv(rectangle_frame(workcell))
    centre = apply(to_rectangle, np.array([[*workcell.table_center[:2], workcell.table_top]]))[0, :2]
    turn = workcell.table_yaw - math.atan2(to_rectangle[0, 1], to_rectangle[0, 0])
    turn = (turn + math.pi / 2) % math.pi - math.pi / 2
    return {
        'centre': [float(v) for v in centre],
        'size': sorted((float(v) for v in workcell.table_size[:2]), reverse=True),
        'turn_deg': math.degrees(turn),
    }

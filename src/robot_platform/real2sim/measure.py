"""The workcell file's placeholders filled from measurements (docs/simulation/REAL2SIM.md, Measure).

- `set_value`: a value read off the bench (calipers, a kitchen scale, a tape, a tilt test), written into the workcell
  file with where it came from. A value already measured is only replaced when asked, and what it replaced is kept in
  the file's history beside it (<file>.history.jsonl). The file must still load afterwards.
- `tilt_friction`: the friction coefficient a tilt test gives, tan of the angle at which the block starts to slide.
- `touchoff`: where the table's tag rectangle is relative to the robot, and the table top's height, from a recording
  in which one arm's fingertip touched tag centres and held still on each: the arm's own forward kinematics
  (the simulator's model, posed at the measured joints) against the tags' calipered places.

A scan is not a measurement here: register.py places a scan on the tags, it does not measure the tags.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from robot_platform.real2sim.geometry import rigid_2d

PLACEHOLDER = 'placeholder'
HISTORY_SUFFIX = '.history.jsonl'
STILL_RAD_S = 0.02  # An arm this slow in every joint is holding still.
STILL_S = 1.0
TOUCH_BAND_M = 0.015  # Holds whose fingertip is this near the lowest one are touches.


class MeasureError(ValueError):
    pass


def _leaf(document, key):
    node = document
    parts = key.split('.')
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            raise MeasureError(f'the workcell file has no {key}')
        node = node[part]
    if not isinstance(node, dict) or 'value' not in node or 'source' not in node:
        raise MeasureError(f'{key} is not a measured value ({{"value": ..., "source": ...}})')
    return node


def set_values(path, changes, *, replace=False, now=None):
    """Write each (key, value, source) of `changes` into workcell file `path` (keys dotted: cube.mass,
    fiducials.rectangle.robot_offsets), all or none; returns [(key, old, new)]. Refuses to replace a measured value
    unless `replace`, and any change that leaves the file unloadable."""
    from robot_platform.simulation.workcell import from_document

    path = Path(path)
    document = json.loads(path.read_text(encoding='utf-8'))
    done = []
    for key, value, source in changes:
        if not str(source).strip():
            raise MeasureError(f'say where {key} came from (source)')
        leaf = _leaf(document, key)
        old = {'value': leaf['value'], 'source': leaf['source']}
        if not str(old['source']).startswith(PLACEHOLDER) and not replace:
            raise MeasureError(f'{key} is measured already ({old["source"]}); replace it only on purpose (replace)')
        if isinstance(old['value'], list) and (not isinstance(value, list) or len(value) != len(old['value'])):
            raise MeasureError(f'{key} takes {len(old["value"])} numbers')
        leaf['value'], leaf['source'] = value, str(source)
        done.append((key, old, {'value': value, 'source': str(source)}))
    try:
        from_document(document, name=path.stem, origin=str(path))
    except ValueError as exc:
        raise MeasureError(f'{", ".join(key for key, _o, _n in done)} leave the workcell invalid: {exc}') from exc
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec='seconds')
    with open(path.with_name(path.name + HISTORY_SUFFIX), 'a', encoding='utf-8') as history:
        for key, old, new in done:
            history.write(json.dumps({'at': stamp, 'key': key, 'old': old, 'new': new}) + '\n')
    path.write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    return done


def set_value(path, key, value, source, *, replace=False, now=None):
    """One value: set_values with one change; returns (old, new)."""
    ((_key, old, new),) = set_values(path, [(key, value, source)], replace=replace, now=now)
    return old, new


def is_placeholder(path, key):
    return str(_leaf(json.loads(Path(path).read_text(encoding='utf-8')), key)['source']).startswith(PLACEHOLDER)


def tilt_friction(angle_deg):
    """The friction coefficient of a block that starts to slide when its surface tilts `angle_deg`: tan(angle)."""
    if not 0 < angle_deg < 80:
        raise MeasureError('a tilt test angle is between 0 and 80 degrees')
    return math.tan(math.radians(angle_deg))


# -- touch-off -------------------------------------------------------------------------------------------------------


def finger_geoms(scene, side):
    """The scene's finger collision pieces on arm `side`."""
    out = []
    for g in range(scene.model.ngeom):
        name = scene.mj.mj_id2name(scene.model, scene.mj.mjtObj.mjOBJ_GEOM, g) or ''
        body = scene.mj.mj_id2name(scene.model, scene.mj.mjtObj.mjOBJ_BODY, int(scene.model.geom_bodyid[g])) or ''
        if '/finger/' in name and scene._arm(body) == side:
            out.append(g)
    if not out:
        raise MeasureError(f'the scene has no finger pieces on the {side} arm')
    return out


def fingertip(scene, q, side, geoms=None):
    """The lowest point (base frame, m) of arm `side`'s fingers with the robot posed at receiver coordinates `q`: what
    touches a table first."""
    model, data = scene.model, scene.data
    scene._pose(np.asarray(q, dtype=np.float64))
    scene.mj.mj_kinematics(model, data)
    lowest = None
    for g in geoms or finger_geoms(scene, side):
        rotation = data.geom_xmat[g].reshape(3, 3)
        if model.geom_type[g] == scene.mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points = data.geom_xpos[g] + model.mesh_vert[start : start + count] @ rotation.T
        else:
            half = model.geom_aabb[g][3:]
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
            points = data.geom_xpos[g] + (corners + model.geom_aabb[g][:3]) @ rotation.T
        candidate = points[points[:, 2].argmin()]
        if lowest is None or candidate[2] < lowest[2]:
            lowest = candidate
    return lowest


def holds(times, q, *, still_rad_s=STILL_RAD_S, still_s=STILL_S):
    """(first, last) rows of each stretch at least `still_s` long in which every joint of `q` (rows x joints) moves
    slower than `still_rad_s`."""
    times, q = np.asarray(times, float), np.asarray(q, float)
    speed = np.abs(np.diff(q, axis=0)).max(axis=1) / np.maximum(np.diff(times), 1e-6)
    still = np.concatenate([[False], speed < still_rad_s])
    out, start = [], None
    for row, now in enumerate(still):
        if now and start is None:
            start = row - 1
        if (not now or row == len(still) - 1) and start is not None:
            last = row if now else row - 1
            if times[last] - times[start] >= still_s:
                out.append((start, last))
            start = None
    return out


def rectangle_centres(document, tags):
    """The calipered centres (x, y) of `tags` in the tags' rectangle, from the workcell document."""
    entries = document.get('fiducials', {}).get('tags', {})
    out = []
    for tag in tags:
        entry = entries.get(str(tag))
        if not isinstance(entry, dict) or entry.get('frame') != 'rectangle':
            raise MeasureError(f'tag {tag} is not placed in the rectangle')
        out.append(entry['center']['value'])
    return np.asarray(out, dtype=np.float64)


def fit_touches(points, centres):
    """The rectangle's place from fingertip points (base frame, N x 3) touching tag centres (rectangle frame, N x 2):
    robot_offsets (c, d), yaw (deg), the table top's height, and each touch's miss (m) in the plane."""
    points, centres = np.asarray(points, float), np.asarray(centres, float)
    if len(points) < 3:
        raise MeasureError('touch at least three tags')
    theta, shift = rigid_2d(centres, points[:, :2])
    c, s = math.cos(theta), math.sin(theta)
    placed = centres @ np.array([[c, -s], [s, c]]).T + shift
    miss = np.linalg.norm(placed - points[:, :2], axis=1)
    yaw = math.degrees(math.atan2(math.sin(theta - math.pi), math.cos(theta - math.pi)))
    return {
        'robot_offsets': [float(shift[0]), float(-shift[1])],
        'yaw_deg': yaw,
        'top_z': float(points[:, 2].mean()),
        'top_z_spread_m': float(np.ptp(points[:, 2])),
        'miss_m': [float(m) for m in miss],
        'rms_m': float(math.sqrt((miss**2).mean())),
    }


def touchoff(episode, tags, side, workcell_path, *, stack=None):
    """Fit the rectangle's place and the table top from `episode` (a recording in which arm `side`'s fingertip
    touched tag centres `tags`, in that order, holding still on each)."""
    from robot_platform.data.lerobot_export import read_episode
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.simulation.task_scene import MinervaTaskScene

    stack = stack or derive_stack()
    names = list(stack['names'])
    recording = read_episode(Path(episode), joints=names)
    arm = [i for i, name in enumerate(names) if name.startswith(f'{side}_') and 'gripper' not in name]
    found = holds(recording['telem'], recording['qpos'][:, arm])
    workcell_path = Path(workcell_path)
    document = json.loads(workcell_path.read_text(encoding='utf-8'))
    centres = rectangle_centres(document, tags)
    scene = MinervaTaskScene(stack['derived']['joint_map'], names, width=32, height=24, workcell=workcell_path)
    try:
        geoms = finger_geoms(scene, side)
        tips = [fingertip(scene, np.median(recording['qpos'][a : b + 1], axis=0), side, geoms) for a, b in found]
    finally:
        scene.close()
    if not tips:
        raise MeasureError(f'the {side} arm never held still for {STILL_S} s')
    lowest = min(t[2] for t in tips)
    touches = [(span, tip) for span, tip in zip(found, tips) if tip[2] - lowest <= TOUCH_BAND_M]
    if len(touches) != len(tags):
        raise MeasureError(
            f'{len(touches)} touches found (holds at the table, in rows {[s for s, _ in touches]}), but {len(tags)} '
            'tags were named: touch each once, holding still for a second'
        )
    result = fit_touches([tip for _span, tip in touches], centres)
    result.update(
        episode=Path(episode).name,
        side=side,
        tags=list(tags),
        rows=[list(span) for span, _tip in touches],
        fingertips=[[float(v) for v in tip] for _span, tip in touches],
    )
    return result


def write_touchoff(workcell_path, result, *, replace=False):
    """Put a touch-off's rectangle place and table top into the workcell file, each sourced to the recording, all or
    none; a value measured already is kept unless `replace`. Returns (what was written, the keys kept)."""
    note = (
        f'touch-off {result["episode"]} ({result["side"]} fingertip on tags {result["tags"]}): '
        f'{result["rms_m"] * 1000:.1f} mm RMS in the plane'
    )
    changes = [
        ('fiducials.rectangle.robot_offsets', [round(v, 4) for v in result['robot_offsets']], note),
        ('fiducials.rectangle.yaw_deg', round(result['yaw_deg'], 2), note),
        (
            'table.top_z',
            round(result['top_z'], 4),
            f"{note}; the touches' heights span {result['top_z_spread_m'] * 1000:.1f} mm",
        ),
    ]
    kept = [key for key, _v, _s in changes if not replace and not is_placeholder(workcell_path, key)]
    written = set_values(workcell_path, [c for c in changes if c[0] not in kept], replace=replace)
    return written, kept

"""Each simulated camera's colours fitted to the real camera's (docs/simulation/REAL2SIM.md, Render).

The research behind REAL2SIM.md found colour matching the largest single lever on whether a scanned simulator ranks
policies as the robot does. The fit is an affine map per camera (3 x 4: a colour matrix and an offset) from the
simulator's composite to the real picture, by least squares over pairs of pictures of the same moment, each first
averaged over BLOCK x BLOCK pixel blocks and only the flattest of them kept (an edge a pixel out of place blends two
colours, and pulls the map toward grey), the blocks that fit worst then dropped and the fit repeated.

The pairs come from a recording's first rows (pairs_from_recording), while the cube still stands where the head
picture shows it and the arms are where their joints say: the simulator posed there, its head camera at the
recorded head pose, renders each camera with the scanned backdrop.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

BLOCK = 4
DROP = 2.5  # Pixels whose miss is more than this many times the median are left out of the second fit.
DARK, BRIGHT = 6 / 255, 249 / 255  # Clipped pixels say nothing about the map.


FLAT = 0.6  # The flattest share of blocks is fitted: there a pixel of misplacement changes nothing.


def _blocks(image, block=BLOCK):
    a = np.asarray(image, dtype=np.float64) / (255.0 if np.asarray(image).dtype == np.uint8 else 1.0)
    h, w = (a.shape[0] // block) * block, (a.shape[1] // block) * block
    return a[:h, :w].reshape(h // block, block, w // block, block, 3).mean(axis=(1, 3))


def _edge(blocks):
    """Each block's largest colour step to a neighbour (an edge's blocks step most)."""
    step = np.zeros(blocks.shape[:2])
    for axis in (0, 1):
        d = np.abs(np.diff(blocks, axis=axis)).max(axis=2)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        step = np.maximum(step, np.pad(d, pad))
        pad[axis] = (0, 1)
        step = np.maximum(step, np.pad(d, pad))
    return step


def fit(pairs, *, block=BLOCK):
    """The affine map (3 x 4) taking simulated colours to real ones over `pairs` [(simulated, real) pictures], and
    the RMS miss (0-1 scale) before and after it."""
    sims, reals, steps = [], [], []
    for s, r in pairs:
        bs, br = _blocks(s, block), _blocks(r, block)
        sims.append(bs.reshape(-1, 3))
        reals.append(br.reshape(-1, 3))
        steps.append(np.maximum(_edge(bs), _edge(br)).reshape(-1))
    sim, real, step = np.concatenate(sims), np.concatenate(reals), np.concatenate(steps)
    usable = np.all((sim > DARK) & (sim < BRIGHT) & (real > DARK) & (real < BRIGHT), axis=1)
    usable &= step <= np.quantile(step[usable], FLAT) if usable.any() else usable
    sim, real = sim[usable], real[usable]
    if len(sim) < 50:
        raise ValueError('too few usable pixels to fit colours')
    design = np.column_stack([sim, np.ones(len(sim))])
    keep = np.ones(len(sim), dtype=bool)
    for _ in range(2):
        solution, *_ = np.linalg.lstsq(design[keep], real[keep], rcond=None)
        miss = np.linalg.norm(design @ solution - real, axis=1)
        keep = miss <= DROP * max(np.median(miss), 1e-6)
    mapped = design @ solution
    return solution.T, {
        'rms_before': float(np.sqrt(((sim - real) ** 2).sum(1).mean())),
        'rms_after': float(np.sqrt(((mapped - real) ** 2).sum(1).mean())),
        'pixels': int(len(sim)),
        'kept': int(keep.sum()),
    }


def apply(image, transform):
    """A picture (uint8) through an affine colour map."""
    out = np.asarray(image, dtype=np.float64) / 255.0 @ transform[:, :3].T + transform[:, 3]
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)


def save(path, maps, provenance):
    document = {
        'schema': 1,
        'kind': 'camera_colour_fit',
        'made': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'provenance': provenance,
        'cameras': {role: {'map': transform.tolist(), **quality} for role, (transform, quality) in maps.items()},
    }
    Path(path).write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    return document


def _set_head_camera(scene, pose):
    """Put the scene's head camera at `pose` (4 x 4, base frame, OpenCV axes)."""
    from robot_platform.real2sim.geometry import OPENGL_TO_OPENCV, matrix_quat

    cam = scene._id('camera', 'head')
    if scene.model.cam_bodyid[cam] != 0:
        raise ValueError("the head camera is not the workcell's fixed one: pose the neck instead")
    x, y, z, w = matrix_quat(pose[:3, :3] @ OPENGL_TO_OPENCV)
    scene.model.cam_pos[cam] = pose[:3, 3]
    scene.model.cam_quat[cam] = (w, x, y, z)


def pairs_from_recording(path, workcell, backdrop, *, stack=None, rows=(0, 3, 6, 9, 12), cube=None):
    """{camera role: [(simulated, real) pictures]} for `rows` of recording `path`: the simulator posed at each row's
    measured joints, its cube where the first head picture shows it (or `cube`), its head camera at the row's
    recorded head pose, drawn with `backdrop` and no colour fit."""
    import h5py

    from robot_platform.data.lerobot_export import read_episode
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.real2sim.geometry import pose_matrix
    from robot_platform.real2sim.replay import cube_start
    from robot_platform.simulation.task_scene import MinervaTaskScene
    from robot_platform.simulation.workcell import resolve

    stack = stack or derive_stack()
    names = list(stack['names'])
    recording = read_episode(Path(path), joints=names)
    resolved = resolve(workcell)
    start = cube or cube_start(path, rows[0], resolved)
    if start is None:
        raise ValueError(f'{Path(path).name}: no block in its first head picture; give the cube its start')
    height, width = recording['image_shape'][:2]
    saved = backdrop.color
    backdrop.color = {}
    scene = MinervaTaskScene(
        stack['derived']['joint_map'],
        names,
        width=width,
        height=height,
        workcell=workcell,
        backdrop=backdrop,
        visual_mode='cad',
    )
    out = {role: [] for role in recording['roles']}
    try:
        x, y, yaw = start
        z = resolved.table_top + resolved.cube_half + 0.002
        scene.reset(cube={'position': (x, y, z), 'quaternion': (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))})
        with h5py.File(path, 'r') as f:
            for row in rows:
                head = np.asarray(f['observations/head_camera_pose'][row], dtype=np.float64)
                if 'head' in out and np.all(np.isfinite(head)):
                    _set_head_camera(scene, pose_matrix(head[:3], head[3:]))
                scene._pose(np.asarray(recording['qpos'][row], dtype=np.float64))
                scene.mj.mj_forward(scene.model, scene.data)
                roles = [r for r in out if r != 'head' or np.all(np.isfinite(head))]
                images, _times = scene.render(roles)
                for role in roles:
                    out[role].append((images[role], np.asarray(f[f'observations/images/{role}'][row])))
    finally:
        backdrop.color = saved
        scene.close()
    return out


def fit_recordings(paths, workcell, backdrop, out, *, stack=None, rows=(0, 3, 6, 9, 12), cubes=None):
    """Fit every camera's colours over the first rows of each recording in `paths`; write `out` and return it.
    `cubes`: {recording name: (x, y, yaw)} for a recording whose head picture does not show its block clearly."""
    pairs = {}
    for path in paths:
        cube = (cubes or {}).get(Path(path).name)
        for role, found in pairs_from_recording(path, workcell, backdrop, stack=stack, rows=rows, cube=cube).items():
            pairs.setdefault(role, []).extend(found)
    maps = {role: fit(found) for role, found in pairs.items() if found}
    return save(
        out,
        maps,
        {'recordings': [Path(p).name for p in paths], 'rows': list(rows), 'backdrop': backdrop.describe()},
    )

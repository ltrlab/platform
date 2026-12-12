"""A trained splat drawn from the phone's own held-out frames, beside the pictures it never trained on: whether the
scan draws the room as the phone saw it, placed on the tags or not.

The splat trainer (scripts/splat/train_head_scene.py) trains on all but every HOLD_OUT-th frame and scores those
with gsplat and every spherical harmonic. Here they are drawn by the renderer the simulator uses (splat.Renderer:
the base colour only, no view-dependent colour), so the score is the one the simulator's cameras would get.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HOLD_OUT = 8  # As the splat trainer holds frames out.


def upright_turns(pose):
    """Quarter turns (np.rot90's k) that put the world's up (z: both the tags' rectangle and an unplaced phone world
    are level) at the top of a picture from a camera at `pose` (camera to world, OpenCV axes); 0 when it looks
    straight up or down. A phone held upright records its pictures on their side."""
    up = np.asarray(pose)[:3, :3].T @ [0.0, 0.0, 1.0]  # In the camera: x right, y down.
    if math.hypot(up[0], up[1]) < 0.3:
        return 0
    if abs(up[1]) >= abs(up[0]):
        return 0 if up[1] < 0 else 2
    return -1 if up[0] < 0 else 1


def held_out(count):
    """The frames of a scene the splat trainer did not train on."""
    return [i for i in range(count) if i % HOLD_OUT == HOLD_OUT - 1] if count >= HOLD_OUT else []


def compare(map_path, scene_folder, *, count=4, width=480, backend='auto'):
    """(sheet: the phone's pictures above, the splat's below, each turned upright, uint8; one score per frame: its
    picture, PSNR in dB and the share of pixels the splat covers) for up to `count` held-out frames, drawn about
    `width` wide."""
    from PIL import Image

    from robot_platform.real2sim import geometry as g
    from robot_platform.real2sim import splat as s

    scene_folder = Path(scene_folder)
    scene = json.loads((scene_folder / 'scene.json').read_text(encoding='utf-8'))
    report = Path(map_path).with_suffix('.json')
    trained = json.loads(report.read_text(encoding='utf-8')).get('world') if report.exists() else None
    if trained is not None and trained != scene.get('world'):
        raise ValueError(f'the splat is in the world {trained!r}, the scene in {scene.get("world")!r}')
    frames = scene['frames']
    held = held_out(len(frames))
    if not held:
        raise ValueError(f'{scene_folder} has fewer than {HOLD_OUT} frames: the trainer held none out')
    picked = [held[i] for i in np.linspace(0, len(held) - 1, min(count, len(held))).round().astype(int)]
    renderer = s.Renderer(s.load(map_path), backend)
    columns, scores = [], []
    for index in picked:
        frame = frames[index]
        lens = frame.get('color_intrinsics') or scene['color_intrinsics']
        with Image.open(scene_folder / frame['color']) as picture:
            shrink = min(1.0, width / picture.width)
            size = (round(picture.width * shrink), round(picture.height * shrink))
            photo = np.asarray(picture.convert('RGB').resize(size, Image.LANCZOS), dtype=np.float32) / 255.0
        k = np.array([[lens['fx'], 0.0, lens['cx']], [0.0, lens['fy'], lens['cy']], [0.0, 0.0, 1.0]])
        k = g.scaled_intrinsics(k, size[0] / lens['width'], size[1] / lens['height'])
        pose = g.pose_matrix(frame['pose'][:3], frame['pose'][3:])
        drawn, _, covered = renderer.render(pose, k, *size)
        drawn = np.clip(drawn, 0.0, 1.0)
        error = float(np.mean((drawn - photo) ** 2))
        scores.append(
            {
                'picture': frame['color'],
                'psnr_db': 10.0 * math.log10(1.0 / max(error, 1e-12)),
                'covered': float(covered.mean()),
            }
        )
        turns = upright_turns(pose)
        columns.append(np.concatenate([np.rot90(photo, turns), np.rot90(drawn, turns)], axis=0))
    tallest = max(column.shape[0] for column in columns)
    columns = [np.pad(c, ((0, tallest - c.shape[0]), (0, 0), (0, 0)), constant_values=1.0) for c in columns]
    sheet = (np.concatenate(columns, axis=1) * 255.0).round().astype(np.uint8)
    return sheet, scores

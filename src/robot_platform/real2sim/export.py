"""A trained splat as a compact .splat for a viewer: The Kitchen's 3D lab (a lab's room scan, its add-room-scan) and
Helm's headset read the 32-byte format the splat trainer writes (scripts/splat/train_head_scene.py, splat_bytes):
centre and scales (float32 x 3 each), colour and opacity (uint8 RGBA, the zeroth harmonic), rotation (uint8 x 4,
w x y z, each q * 128 + 128). The most visible come first (size times opacity), so a file cut to a size keeps what
shows most.

An unplaced scan (register.PHONE_WORLD) has its origin where the phone's session began, about a person's height up:
it is moved so that its floor is at z = 0 and its middle over the origin, so that a lab places it by its x, y and
turn. A scan placed on the tags keeps the tags' rectangle as its frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLAT_BYTES = 32
RECORD = np.dtype([('mean', '<f4', 3), ('scale', '<f4', 3), ('rgba', 'u1', 4), ('rot', 'u1', 4)])
MAX_MB = 44.0  # The Kitchen keeps a room scan of at most 45 MB.
MIN_OPACITY = 0.005  # As the trainer's .splat: fainter would not show.
MAX_SCALE_M = 1.0  # A bigger Gaussian is a floater, not the room.
SPREAD_MARGIN_M = 0.5  # Past the scan's 0.5th to 99.5th percentiles by more than this, a Gaussian is a floater.
FLOOR_BAND_M = 0.02


def splat_bytes(splat, keep=None):
    """The .splat of `splat` (splat.Gaussians), the Gaussians at `keep` (indices, in that order) or all."""
    keep = np.arange(len(splat.means)) if keep is None else np.asarray(keep)
    record = np.zeros(len(keep), dtype=RECORD)
    record['mean'] = splat.means[keep]
    record['scale'] = splat.scales[keep]
    record['rgba'][:, :3] = np.clip(np.round(splat.colors[keep] * 255), 0, 255)
    record['rgba'][:, 3] = np.clip(np.round(splat.opacity[keep] * 255), 0, 255)
    record['rot'] = np.clip(np.round(splat.quats[keep] * 128 + 128), 0, 255)
    return record.tobytes()


def read_splat(data):
    """A .splat's records (RECORD), as a viewer reads them."""
    if len(data) % SPLAT_BYTES:
        raise ValueError('not a .splat: its size is not a whole number of Gaussians')
    return np.frombuffer(data, dtype=RECORD)


def floor_height(means, opacity):
    """The floor's height: the densest FLOOR_BAND_M band of the Gaussians' centres (weighted by opacity) in the lowest
    40 % of the scan's height (its 1st to 99th percentiles)."""
    z = means[:, 2]
    low, high = np.percentile(z, [1, 99])
    lower = (z >= low) & (z <= low + 0.4 * (high - low))
    if lower.sum() < 10:
        raise ValueError('too few Gaussians low in the scan to find its floor')
    bins = np.arange(low, low + 0.4 * (high - low) + FLOOR_BAND_M, FLOOR_BAND_M)
    counts, edges = np.histogram(z[lower], bins=bins, weights=opacity[lower])
    best = int(np.argmax(counts))
    return float(0.5 * (edges[best] + edges[best + 1]))


def export(map_path, out, *, max_mb=MAX_MB, keep_origin=None):
    """Write `map_path` (a trained splat's PLY) as `out` (.splat) and its report beside it (.json); the report.
    `keep_origin`: None moves an unplaced scan (its floor to z = 0, its middle over the origin) and keeps a placed one
    where it is; True or False says so."""
    from robot_platform.real2sim import splat as s
    from robot_platform.real2sim.register import PHONE_WORLD

    map_path, out = Path(map_path), Path(out)
    trained = map_path.with_suffix('.json')
    world = json.loads(trained.read_text(encoding='utf-8')).get('world') if trained.exists() else None
    splat = s.load(map_path)
    means = splat.means.astype(np.float64)
    good = (splat.opacity >= MIN_OPACITY) & (splat.scales.max(axis=1) <= MAX_SCALE_M)
    low, high = np.percentile(means[good], [0.5, 99.5], axis=0)
    good &= np.all((means >= low - SPREAD_MARGIN_M) & (means <= high + SPREAD_MARGIN_M), axis=1)
    index = np.nonzero(good)[0]
    order = index[
        np.argsort(-(splat.scales[index].astype(np.float64).prod(axis=1) * splat.opacity[index]), kind='stable')
    ]
    limit = int(max_mb * 1e6) // SPLAT_BYTES
    kept = order[:limit]
    move = keep_origin is False or (keep_origin is None and world == PHONE_WORLD)
    shift = np.zeros(3)
    floor = None
    if move:
        floor = floor_height(means[kept], splat.opacity[kept])
        shift = np.array([-np.median(means[kept, 0]), -np.median(means[kept, 1]), -floor])
    moved = s.Gaussians((means + shift).astype(np.float32), splat.quats, splat.scales, splat.opacity, splat.colors)
    data = splat_bytes(moved, kept)
    out.write_bytes(data)
    report = {
        'map': map_path.name,
        'world': world,
        'gaussians': len(kept),
        'of': len(splat.means),
        'left_out': {
            'faint_huge_or_far': int(len(splat.means) - len(index)),
            'over_the_size': int(len(order) - len(kept)),
        },
        'bytes': len(data),
        'moved_by_m': shift.tolist(),
        'floor_z_m': floor,
        'frame': (
            'its floor at z = 0 and its middle over the origin: place it in a lab by its x, y and turn'
            if move
            else "the map's own frame"
        ),
    }
    out.with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report

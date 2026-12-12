"""Place a phone capture on the table: find the table's tags in its pictures, triangulate their corners from the
phone's own poses, and fit the one similarity (turn, shift and scale) that puts them on the tags' measured places.
The capture is then written as a scene the splat trainer reads (scripts/splat/train_head_scene.py), in the frame of
the tags' measured rectangle.

Why the rectangle and not the robot: the tags' places in the rectangle are measured (calipered, 2026-10), while the
rectangle's place relative to the robot (`fiducials.rectangle.robot_offsets`, `yaw_deg`) is still a placeholder.
A scan in the rectangle stays right when that is measured; the scene puts it where the workcell file says the
rectangle is (backdrop.py).

Why a similarity and not a rigid fit: the phone's scale is its own estimate, good to about a percent (the research
notes behind docs/simulation/REAL2SIM.md); the tags' 43 mm squares are a better ruler. The fitted scale is reported,
and a capture more than SCALE_LIMIT from 1 is refused.

The capture's camera axes are not documented (capture.py): its corners are triangulated under both ARKit's axes and
OpenCV's, and the one whose corners meet their pictures is used. When neither clearly does, the capture is refused.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import zlib

import numpy as np

from robot_platform.real2sim import geometry as g
from robot_platform.real2sim.capture import DEPTH_SIZE, read_capture, select, sharpness

SCENE_KIND = 'phone_scene'
WORLD = 'rectangle'
CONVENTIONS = {'opencv': np.eye(3), 'arkit': g.OPENGL_TO_OPENCV}
MIN_VIEWS = 3  # Pictures a corner is triangulated from, at least.
MIN_SPREAD_M = 0.1  # How far apart its viewpoints are, at least.
MIN_TAGS = 3
MAX_REPROJECTION_PX = 3.0  # The median reprojection error of the axes used.
CLEAR_RATIO = 2.0  # How much better the axes used fit than the other ones.
MAX_RMS_M = 0.010  # A fit worse than this is refused.
WARN_RMS_M = 0.004
SCALE_LIMIT = 0.05
BLUR_FRACTION = 0.35  # Pictures less sharp than this fraction of the median are left out.
MAX_WIDTH = 960  # The pictures the trainer gets, at most this wide.


class RegistrationError(ValueError):
    pass


def rectangle_frame(workcell):
    """The tags' rectangle in the robot's base frame (4 x 4): its origin on the table top, its z up."""
    rectangle = workcell.fiducials.get('rectangle') if workcell.fiducials else None
    if not rectangle:
        raise RegistrationError('the workcell has no measured tag rectangle (fiducials.rectangle)')
    m = np.eye(4)
    m[:3, :3] = g.turn_z(math.pi + rectangle['yaw'])
    m[:3, 3] = (rectangle['origin'][0], rectangle['origin'][1], workcell.table_top)
    return m


def rectangle_tags(document):
    """The ids of the tags the workcell document places in the rectangle (`"frame": "rectangle"`)."""
    tags = document.get('fiducials', {}).get('tags', {})
    return sorted(
        int(key) for key, entry in tags.items() if isinstance(entry, dict) and entry.get('frame') == 'rectangle'
    )


def tag_corners(workcell, ids):
    """{tag id: its black square's four corners (4 x 3), OpenCV's order, in the rectangle's frame}."""
    from robot_platform.simulation.fiducials import corners

    to_rectangle = np.linalg.inv(rectangle_frame(workcell))
    square = workcell.fiducials['square']
    out = {}
    for tag_id, x, y, z, yaw, tilt in workcell.fiducials['tags']:
        if tag_id in ids:
            if tilt != 0.0:
                raise RegistrationError(f'tag {tag_id} is not flat on the table')
            out[tag_id] = g.apply(to_rectangle, corners(square, x, y, z, yaw, tilt))
    missing = sorted(set(ids) - set(out))
    if missing:
        raise RegistrationError(f'the workcell places no tags {missing}')
    return out


def detector(family):
    """gray (H x W uint8) -> ({tag id: 4 x 2 corners, OpenCV's order}): OpenCV's ArUco detector, corners refined to
    sub-pixel."""
    import cv2

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, family))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    found = aruco.ArucoDetector(dictionary, params)

    def detect(gray):
        corners, ids, _rejected = found.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): np.asarray(c, dtype=np.float64).reshape(4, 2) for c, i in zip(corners, ids.reshape(-1))}

    return detect


def triangulate_corners(frames, detections, axes):
    """{(tag, corner): (point, reprojection errors)} under camera axes `axes` (3 x 3, recorded axes to OpenCV's),
    for each corner seen in MIN_VIEWS pictures at least, from viewpoints MIN_SPREAD_M apart."""
    seen = {}
    for index, tags in detections.items():
        frame = frames[index]
        pose = frame.pose.copy()
        pose[:3, :3] = pose[:3, :3] @ axes
        p = g.projection(frame.k, pose)
        for tag_id, quad in tags.items():
            for corner in range(4):
                seen.setdefault((tag_id, corner), []).append((p, quad[corner], pose[:3, 3]))
    out = {}
    for key, views in seen.items():
        places = np.array([v[2] for v in views])
        if len(views) < MIN_VIEWS or np.ptp(places, axis=0).max() < MIN_SPREAD_M:
            continue
        point, errors = g.triangulate([v[0] for v in views], [v[1] for v in views])
        out[key] = (point, errors)
    return out


def choose_axes(frames, detections):
    """The camera axes the capture's poses use ('opencv' or 'arkit'), the corners triangulated under them, and the
    median reprojection error (px) under each."""
    results, medians = {}, {}
    for name, axes in CONVENTIONS.items():
        corners = triangulate_corners(frames, detections, axes)
        results[name] = corners
        errors = np.concatenate([e for _p, e in corners.values()]) if corners else np.array([math.inf])
        medians[name] = float(np.median(errors))
    best = min(medians, key=medians.get)
    other = max(medians, key=medians.get)
    if medians[best] > MAX_REPROJECTION_PX or medians[other] < CLEAR_RATIO * medians[best]:
        raise RegistrationError(
            'the tags do not triangulate cleanly under either camera axes '
            f'(median reprojection {", ".join(f"{k} {v:.1f} px" for k, v in medians.items())}): '
            'too few clear views of the tags, or the poses drifted'
        )
    return best, results[best], medians


def fit(corners, measured):
    """The similarity from the capture's world to the rectangle, from triangulated corners and their measured places,
    with its errors: each corner's, each tag's mean, and each tag's when it is left out of the fit."""
    tags = sorted({tag for tag, _corner in corners if tag in measured})
    whole = [t for t in tags if all((t, c) in corners for c in range(4))]
    if len(whole) < MIN_TAGS:
        raise RegistrationError(f'{len(whole)} tags were seen well enough; {MIN_TAGS} are needed: {whole}')
    keys = [(t, c) for t in whole for c in range(4)]
    source = np.array([corners[k][0] for k in keys])
    target = np.array([measured[t][c] for t, c in keys])
    s, r, t = g.umeyama(source, target)
    residual = np.linalg.norm(s * source @ r.T + t - target, axis=1)
    per_tag = {tag: float(residual[i * 4 : i * 4 + 4].mean()) for i, tag in enumerate(whole)}
    held_out = {}
    if len(whole) > MIN_TAGS:
        for i, tag in enumerate(whole):
            rest = [j for j in range(len(keys)) if keys[j][0] != tag]
            s2, r2, t2 = g.umeyama(source[rest], target[rest])
            mine = slice(i * 4, i * 4 + 4)
            held_out[tag] = float(np.linalg.norm(s2 * source[mine] @ r2.T + t2 - target[mine], axis=1).mean())
    return {
        'similarity': g.similarity_matrix(s, r, t),
        'scale': s,
        'rms_m': float(math.sqrt((residual**2).mean())),
        'max_m': float(residual.max()),
        'tags': whole,
        'per_tag_m': per_tag,
        'held_out_m': held_out,
    }


def lidar_agreement(capture, frames, detections, corners, axes):
    """The LiDAR's depth over the triangulated depth at each tag corner it read surely, as a median ratio (1: they
    agree), or None when it read none."""
    ratios = []
    for index, tags in detections.items():
        frame = frames[index]
        pose = frame.pose.copy()
        pose[:3, :3] = pose[:3, :3] @ axes
        dk = capture.depth_k(frame)
        depth = capture.depth(index)
        sx, sy = DEPTH_SIZE[0] / capture.color_size[0], DEPTH_SIZE[1] / capture.color_size[1]
        for tag_id, quad in tags.items():
            for corner in range(4):
                if (tag_id, corner) not in corners:
                    continue
                _px, z = g.project(dk, pose, corners[(tag_id, corner)][0][None])
                u, v = int(round((quad[corner][0] + 0.5) * sx - 0.5)), int(round((quad[corner][1] + 0.5) * sy - 0.5))
                if 0 <= u < DEPTH_SIZE[0] and 0 <= v < DEPTH_SIZE[1] and depth[v, u] > 0 and z[0] > 0:
                    ratios.append(depth[v, u] / z[0])
    return float(np.median(ratios)) if ratios else None


def _resize(image, width):
    from PIL import Image

    picture = Image.fromarray(image)
    if picture.width <= width:
        return picture, 1.0
    scale = width / picture.width
    return picture.resize((width, round(picture.height * scale)), Image.LANCZOS), scale


def import_capture(
    folder,
    workcell_path,
    out,
    *,
    detect=None,
    step_m=0.05,
    step_deg=5.0,
    limit=400,
    max_width=MAX_WIDTH,
    max_rms_m=MAX_RMS_M,
    progress=print,
):
    """Register the capture in `folder` on the workcell's tags and write it to `out` as a splat trainer's scene
    (scene.json, color/, depth/) in the rectangle's frame, with registration.json beside it. Returns the report."""
    from robot_platform.simulation.workcell import load_workcell

    workcell_path = Path(workcell_path)
    workcell = load_workcell(workcell_path)
    document = json.loads(workcell_path.read_text(encoding='utf-8'))
    ids = rectangle_tags(document)
    measured = tag_corners(workcell, ids)
    detect = detect or detector(workcell.fiducials['family'])
    capture = read_capture(folder)
    chosen = select(capture.frames, step_m=step_m, step_deg=step_deg, limit=limit)
    progress(f'{len(capture.frames)} frames recorded; {len(chosen)} kept for moving {step_m} m or {step_deg} deg')

    out = Path(out)
    (out / 'color').mkdir(parents=True, exist_ok=True)
    (out / 'depth').mkdir(parents=True, exist_ok=True)
    kept, detections, sharp = {}, {}, {}
    for index, image in capture.colors([f.index for f in chosen]):
        grey = np.asarray(image, dtype=np.float32).mean(axis=2).astype(np.uint8)
        found = {t: q for t, q in detect(grey).items() if t in measured}
        if found:
            detections[index] = found
        sharp[index] = sharpness(image)
        small, scale = _resize(image, max_width)
        small.save(out / 'color' / f'{index:06d}.jpg', quality=92)
        kept[index] = (small.size, scale)
    median = float(np.median(list(sharp.values())))
    blurred = {i for i, value in sharp.items() if value < BLUR_FRACTION * median}
    for index in blurred:
        (out / 'color' / f'{index:06d}.jpg').unlink()
        kept.pop(index)
        detections.pop(index, None)
    progress(f'{len(blurred)} blurred pictures left out; tags seen in {len(detections)} of {len(kept)}')

    frames = capture.by_index
    name, corners, medians = choose_axes(frames, detections)
    result = fit(corners, measured)
    if result['rms_m'] > max_rms_m:
        raise RegistrationError(
            f'the tags fit {result["rms_m"] * 1000:.1f} mm RMS, worse than {max_rms_m * 1000:.0f} mm: capture again, '
            'more slowly, with each tag seen from several places'
        )
    if abs(result['scale'] - 1) > SCALE_LIMIT:
        raise RegistrationError(f"the phone's scale is {result['scale']:.3f} of the tags': something is wrong")
    axes = CONVENTIONS[name]
    agreement = lidar_agreement(capture, frames, detections, corners, axes)

    similarity = result['similarity']
    s = result['scale']
    rotation = similarity[:3, :3] / s
    scene_frames = []
    for index, ((width, height), scale) in sorted(kept.items()):
        frame = frames[index]
        pose = np.eye(4)
        pose[:3, :3] = rotation @ frame.pose[:3, :3] @ axes
        pose[:3, 3] = g.apply(similarity, frame.pose[:3, 3][None])[0]
        color_k = g.scaled_intrinsics(frame.k, scale, scale)
        raw = np.round(capture.depth(index) * 1000).astype('<u2')
        (out / 'depth' / f'{index:06d}.u16.z').write_bytes(zlib.compress(raw.tobytes()))
        scene_frames.append(
            {
                'color': f'color/{index:06d}.jpg',
                'depth': f'depth/{index:06d}.u16.z',
                'pose': g.pose_list(pose),
                'color_intrinsics': g.intrinsics_dict(color_k, width, height),
                'depth_intrinsics': g.intrinsics_dict(capture.depth_k(frame), *DEPTH_SIZE),
                'time': frame.time,
            }
        )
    first = scene_frames[0]
    scene = {
        'schema': 1,
        'kind': SCENE_KIND,
        'world': WORLD,
        'color_intrinsics': first['color_intrinsics'],
        'depth_intrinsics': first['depth_intrinsics'],
        'to_color': {'rotation': np.eye(3).tolist(), 'translation': [0.0, 0.0, 0.0]},
        'depth_scale': s / 1000.0,  # A depth unit (a phone millimetre) in the rectangle's metres.
        'frames': scene_frames,
    }
    (out / 'scene.json').write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    report = {
        'capture': str(Path(folder).name),
        'workcell': workcell_path.name,
        'world': WORLD,
        'camera_axes': name,
        'reprojection_median_px': medians,
        'frames': {
            'recorded': len(capture.frames),
            'kept': len(kept),
            'blurred': len(blurred),
            'with_tags': len(detections),
        },
        'scale': s,
        'rms_mm': result['rms_m'] * 1000,
        'max_mm': result['max_m'] * 1000,
        'tags': result['tags'],
        'per_tag_mm': {str(k): v * 1000 for k, v in result['per_tag_m'].items()},
        'held_out_mm': {str(k): v * 1000 for k, v in result['held_out_m'].items()},
        'lidar_over_tags': agreement,
        'similarity': similarity.tolist(),
        'warning': (
            f'the tags fit {result["rms_m"] * 1000:.1f} mm RMS: usable for pictures, not as a measurement'
            if result['rms_m'] > WARN_RMS_M
            else None
        ),
    }
    (out / 'registration.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    progress(
        f'placed on tags {result["tags"]} ({name} axes): {report["rms_mm"]:.1f} mm RMS, scale {s:.4f}'
        + (f', LiDAR/tags {agreement:.3f}' if agreement else '')
    )
    return report

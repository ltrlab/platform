"""A phone capture placed on the table's tags (real2sim.capture, real2sim.register), from synthetic captures whose
true placement is known: Stray Scanner's files, written as the app writes them."""

import json
import math
from pathlib import Path
import zlib

import numpy as np
from PIL import Image
import pytest

from robot_platform.real2sim import geometry as g
from robot_platform.real2sim import register
from robot_platform.real2sim.capture import CaptureError, read_capture, select

ROOT = Path(__file__).resolve().parents[2]
WORKCELL = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
SIZE = (320, 240)
K = np.array([[250.0, 0.0, 159.5], [0.0, 250.0, 119.5], [0.0, 0.0, 1.0]])


def test_a_similarity_and_a_triangulated_point_come_back():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(12, 3))
    turn = g.quat_matrix(rng.normal(size=4))
    s, r, t = g.umeyama(source, 1.02 * source @ turn.T + (0.3, -0.2, 0.1))
    assert s == pytest.approx(1.02) and np.allclose(r, turn) and np.allclose(t, (0.3, -0.2, 0.1))
    point = np.array([0.1, 0.2, 2.0])
    poses = [g.pose_matrix((x, 0.0, 0.0), (0, 0, 0, 1)) for x in (-0.3, 0.0, 0.4)]
    pixels = [g.project(K, pose, point[None])[0][0] for pose in poses]
    found, errors = g.triangulate([g.projection(K, pose) for pose in poses], pixels)
    assert np.allclose(found, point) and errors.max() < 1e-6
    assert np.allclose(g.quat_matrix(g.matrix_quat(turn)), turn)


def look_at(eye, target):
    """A camera at `eye` looking at `target`, OpenCV axes, the rectangle's z up."""
    ahead = np.asarray(target, float) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, ahead], 1)
    pose[:3, 3] = eye
    return pose


def write_capture(folder, *, axes='arkit', scale=1.01, frames=24, hide=(), noise_px=0.2, seed=0):
    """A capture circling the tags' rectangle, its world the rectangle's turned, moved and scaled by 1/scale; returns
    (true phone-world -> rectangle similarity, true rectangle poses by frame, its fake detector)."""
    from robot_platform.simulation.workcell import load_workcell

    rng = np.random.default_rng(seed)
    workcell = load_workcell(WORKCELL)
    ids = register.rectangle_tags(json.loads(WORKCELL.read_text()))
    corners = register.tag_corners(workcell, ids)
    centre = np.mean([c.mean(0) for c in corners.values()], 0)
    # The phone's world: y up (ARKit's), turned and moved from the rectangle's.
    to_rectangle = g.similarity_matrix(scale, g.quat_matrix((0.5, 0.5, 0.5, 0.5)) @ g.turn_z(0.4), (1.0, -2.0, 0.3))
    to_world = np.linalg.inv(to_rectangle)
    folder = Path(folder)
    for name in ('rgb', 'depth', 'confidence'):
        (folder / name).mkdir(parents=True)
    rows, truth, seen = [], {}, {}
    for i in range(frames):
        angle = 2 * math.pi * i / frames
        eye = centre + (0.75 * math.cos(angle), 0.75 * math.sin(angle), 0.55 + 0.1 * math.sin(3 * angle))
        rect_pose = look_at(eye, centre + rng.normal(scale=0.02, size=3))
        truth[i] = rect_pose
        world_pose = np.eye(4)
        world_pose[:3, :3] = to_world[:3, :3] * scale @ rect_pose[:3, :3]
        world_pose[:3, 3] = g.apply(to_world, rect_pose[:3, 3][None])[0]
        recorded = world_pose.copy()
        if axes == 'arkit':
            recorded[:3, :3] = recorded[:3, :3] @ g.OPENGL_TO_OPENCV
        x, y, z, qx, qy, qz, qw = g.pose_list(recorded)
        rows.append(f'{i * 0.1:.3f}, {i}, {x}, {y}, {z}, {qx}, {qy}, {qz}, {qw}, 250.0, 250.0, 159.5, 119.5, , ')
        quads = {}
        for tag_id, quad in corners.items():
            if tag_id in hide:
                continue
            pixels, depth = g.project(K, rect_pose, quad)
            if (
                (depth > 0).all()
                and (pixels >= 0).all()
                and (pixels[:, 0] < SIZE[0]).all()
                and (pixels[:, 1] < SIZE[1]).all()
            ):
                quads[tag_id] = pixels + rng.normal(scale=noise_px, size=pixels.shape)
        seen[i] = quads
        picture = rng.integers(0, 255, size=(SIZE[1], SIZE[0]), dtype=np.uint8)
        picture[0, 0] = i
        Image.fromarray(np.repeat(picture[..., None], 3, 2)).save(folder / 'rgb' / f'{i:06d}.png')
        # The table top (the rectangle's z = 0) in millimetres of the phone's own scale.
        dk = g.scaled_intrinsics(K, 256 / SIZE[0], 192 / SIZE[1])
        v, u = np.mgrid[0:192, 0:256]
        rays = np.stack([(u - dk[0, 2]) / dk[0, 0], (v - dk[1, 2]) / dk[1, 1], np.ones_like(u, float)], -1)
        down = rays @ rect_pose[:3, :3].T
        z = -rect_pose[2, 3] / down[..., 2]
        depth_mm = np.where(z > 0, z / scale * 1000, 0).round().astype(np.uint16)
        Image.fromarray(depth_mm).save(folder / 'depth' / f'{i:06d}.png')
        Image.fromarray(np.full((192, 256), 2, np.uint8)).save(folder / 'confidence' / f'{i:06d}.png')
    header = 'timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y'
    (folder / 'odometry.csv').write_text('\n'.join([header, *rows]) + '\n')

    def detect(grey):
        return seen[int(grey[0, 0])]

    return to_rectangle, truth, detect


@pytest.mark.parametrize('axes', ['arkit', 'opencv'])
def test_a_capture_is_placed_on_the_tags_whichever_axes_its_poses_use(tmp_path, axes):
    to_rectangle, truth, detect = write_capture(tmp_path / 'capture', axes=axes)
    report = register.import_capture(
        tmp_path / 'capture',
        WORKCELL,
        tmp_path / 'scene',
        detect=detect,
        step_m=0.0,
        step_deg=0.0,
        progress=lambda m: None,
    )
    assert report['camera_axes'] == axes
    assert report['scale'] == pytest.approx(1.01, abs=2e-3)
    assert report['rms_mm'] < 1.5 and report['tags'] == [0, 1, 2, 3, 4, 5]
    assert set(report['held_out_mm']) == {'0', '1', '2', '3', '4', '5'}
    assert report['lidar_over_tags'] == pytest.approx(1.0, abs=0.01)
    scene = json.loads((tmp_path / 'scene' / 'scene.json').read_text())
    assert scene['kind'] == 'phone_scene' and scene['world'] == 'rectangle'
    assert scene['depth_scale'] == pytest.approx(report['scale'] / 1000)
    for frame in scene['frames']:
        index = int(Path(frame['color']).stem)
        pose = g.pose_matrix(frame['pose'][:3], frame['pose'][3:])
        assert np.allclose(pose[:3, 3], truth[index][:3, 3], atol=3e-3)
        assert np.allclose(pose[:3, :3], truth[index][:3, :3], atol=3e-3)
        raw = np.frombuffer(zlib.decompress((tmp_path / 'scene' / frame['depth']).read_bytes()), '<u2')
        assert raw.size == 256 * 192 and frame['color_intrinsics']['width'] == SIZE[0]
    # A point of the table back-projected from a depth reading lands on the table top (z = 0).
    frame = scene['frames'][3]
    depth = np.frombuffer(zlib.decompress((tmp_path / 'scene' / frame['depth']).read_bytes()), '<u2').reshape(192, 256)
    dk = frame['depth_intrinsics']
    z = depth[96, 128] * scene['depth_scale']
    point = np.array([(128 - dk['cx']) / dk['fx'] * z, (96 - dk['cy']) / dk['fy'] * z, z])
    pose = g.pose_matrix(frame['pose'][:3], frame['pose'][3:])
    assert abs(g.apply(pose, point[None])[0, 2]) < 0.004


def test_a_capture_that_sees_too_few_tags_is_refused(tmp_path):
    _truth, _poses, detect = write_capture(tmp_path / 'capture', hide=(0, 1, 2, 4))
    with pytest.raises(register.RegistrationError, match='2 tags were seen'):
        register.import_capture(
            tmp_path / 'capture', WORKCELL, tmp_path / 'scene', detect=detect, step_m=0.0, progress=lambda m: None
        )


def test_poses_that_do_not_meet_their_pictures_are_refused(tmp_path):
    _truth, _poses, detect = write_capture(tmp_path / 'capture', noise_px=40.0)
    with pytest.raises(register.RegistrationError, match='do not triangulate cleanly'):
        register.import_capture(
            tmp_path / 'capture', WORKCELL, tmp_path / 'scene', detect=detect, step_m=0.0, progress=lambda m: None
        )


def test_a_capture_is_read_by_its_header_and_turned_pictures_are_refused(tmp_path):
    write_capture(tmp_path / 'capture', frames=6)
    capture = read_capture(tmp_path / 'capture')
    assert [f.index for f in capture.frames] == list(range(6)) and capture.color_size == SIZE
    assert len(select(capture.frames, step_m=10.0, step_deg=360.0)) == 1
    odometry = tmp_path / 'capture' / 'odometry.csv'
    odometry.write_text(odometry.read_text().replace('159.5, 119.5', '119.5, 159.5'))
    with pytest.raises(CaptureError, match='does not fit'):
        read_capture(tmp_path / 'capture')


def test_the_splat_trainer_reads_a_placed_phone_capture_with_its_own_lens_per_frame(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / 'scripts/splat'))
    import train_head_scene

    _truth, _poses, detect = write_capture(tmp_path / 'capture', frames=12)
    register.import_capture(
        tmp_path / 'capture',
        WORKCELL,
        tmp_path / 'scene',
        detect=detect,
        step_m=0.0,
        step_deg=0.0,
        progress=lambda m: None,
    )
    frames, world = train_head_scene.load_frames([tmp_path / 'scene'])
    assert world == 'rectangle' and len(frames) == 12
    images, poses, ks, depths = zip(*frames)
    points, colours = train_head_scene.starting_points(images, np.stack(poses), list(ks), depths)
    # The synthetic table top is the rectangle's z = 0: the starting Gaussians lie on it.
    assert len(points) > 500 and np.percentile(np.abs(points[:, 2]), 95) < 0.005
    with pytest.raises(ValueError, match='different worlds'):
        import synthetic_scene

        train_head_scene.load_frames([tmp_path / 'scene', synthetic_scene.write(tmp_path / 'head', frames=2)])


def test_an_iphone_video_whose_first_frame_is_hidden_keeps_each_picture_on_its_own_odometry_row():
    from fractions import Fraction

    from robot_platform.real2sim import capture

    # A Stray Scanner HEVC video (2026-12-12): its first packet at pts -1, hidden by an edit list, is odometry row 0;
    # the picture shown at pts p is row p + 1 (the image's motion between frames fits the rows' turns best there).
    first, shown = capture.shown_numbers([-1, 0, 1, 2, 3], 0, Fraction(1, 60), 60)
    assert first == -1 and shown == {1, 2, 3, 4}
    assert capture.frame_number(0, first, Fraction(1, 60), 60) == 1
    # A video with nothing hidden, in a finer time base, numbers its frames from 0.
    first, shown = capture.shown_numbers([0, 10, 20], 0, Fraction(1, 600), 60)
    assert first == 0 and shown == {0, 1, 2}


def write_room_capture(folder, *, axes, frames=30):
    """A capture of a textured floor in a room without tags, its world ARKit's (y up, the floor at y = -1.2), its
    pictures and depth drawn from the floor; returns each frame's true pose (OpenCV axes, the phone's world)."""
    folder = Path(folder)
    for name in ('rgb', 'depth', 'confidence'):
        (folder / name).mkdir(parents=True)
    size, k = (160, 120), np.array([[120.0, 0.0, 79.5], [0.0, 120.0, 59.5], [0.0, 0.0, 1.0]])
    depth_k = g.scaled_intrinsics(k, 256 / size[0], 192 / size[1])

    def floor(eye, rotation, lens, width, height):
        v, u = np.mgrid[0:height, 0:width]
        rays = np.stack([(u - lens[0, 2]) / lens[0, 0], (v - lens[1, 2]) / lens[1, 1], np.ones(u.shape)], -1)
        down = rays @ rotation.T
        with np.errstate(divide='ignore'):
            along = np.where(down[..., 1] < -1e-3, (-1.2 - eye[1]) / down[..., 1], 0.0)  # z = along: rays' z is 1
        x, z = eye[0] + along * down[..., 0], eye[2] + along * down[..., 2]
        texture = np.sin(7 * x) + np.sin(5 * z + 1) + 0.6 * np.sin(4 * (x + z)) + 0.4 * np.sin(17 * x - 11 * z)
        return along, np.where(along > 0, 128 + 40 * texture, 128).clip(0, 255)

    truth, rows = {}, []
    for i in range(frames):
        eye = np.array([-0.9 + 0.06 * i, 0.3, 0.2 * math.sin(i / 4)])
        yaw, pitch = 0.25 * math.sin(i / 5), -0.6
        ahead = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
        right = np.cross(ahead, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(ahead, right), ahead], 1)  # OpenCV: x right, y down, z ahead
        truth[i] = g.pose_matrix(eye, g.matrix_quat(rotation))
        recorded = rotation @ g.OPENGL_TO_OPENCV if axes == 'arkit' else rotation
        x, y, z, qx, qy, qz, qw = g.pose_list(g.pose_matrix(eye, g.matrix_quat(recorded)))
        rows.append(f'{i / 60:.4f}, {i}, {x}, {y}, {z}, {qx}, {qy}, {qz}, {qw}, 120.0, 120.0, 79.5, 59.5, , ')
        _, picture = floor(eye, rotation, k, *size)
        Image.fromarray(np.repeat(picture.astype(np.uint8)[..., None], 3, 2)).save(folder / 'rgb' / f'{i:06d}.png')
        along, _ = floor(eye, rotation, depth_k, 256, 192)
        Image.fromarray((along * 1000).round().astype(np.uint16)).save(folder / 'depth' / f'{i:06d}.png')
        Image.fromarray(np.full((192, 256), 2, np.uint8)).save(folder / 'confidence' / f'{i:06d}.png')
    header = 'timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y'
    (folder / 'odometry.csv').write_text('\n'.join([header, *rows]) + '\n')
    return truth


@pytest.mark.parametrize('axes', ['arkit', 'opencv'])
def test_a_room_without_tags_is_kept_upright_in_the_phones_world_its_axes_told_by_its_depth(tmp_path, axes):
    truth = write_room_capture(tmp_path / 'capture', axes=axes)
    report = register.import_capture(
        tmp_path / 'capture', WORKCELL, tmp_path / 'scene', tags=False, progress=lambda *_: None
    )
    assert report['placed'] is False and report['world'] == register.PHONE_WORLD == 'phone'
    assert report['camera_axes'] == axes and report['axes_from_depth']['ratio'] > 2
    scene = json.loads((tmp_path / 'scene' / 'scene.json').read_text())
    assert scene['world'] == 'phone' and scene['depth_scale'] == 0.001
    for frame in scene['frames']:
        index = int(Path(frame['color']).stem)
        pose = g.pose_matrix(frame['pose'][:3], frame['pose'][3:])
        assert np.allclose(pose[:3, :3], register.UPRIGHT @ truth[index][:3, :3], atol=1e-6)
        assert np.allclose(pose[:3, 3], register.UPRIGHT @ truth[index][:3, 3], atol=1e-6)
        assert pose[2, 3] == pytest.approx(truth[index][1, 3])  # ARKit's up is the scene's z.


def test_pictures_that_do_not_belong_to_their_poses_tell_no_camera_axes(tmp_path):
    write_room_capture(tmp_path / 'capture', axes='opencv')
    capture = read_capture(tmp_path / 'capture')
    greys = {
        f.index: np.asarray(Image.open(tmp_path / 'capture' / 'rgb' / f'{f.index:06d}.png'), np.float32)[..., 0]
        for f in capture.frames
    }
    assert register.axes_from_depth(capture, greys)[0] == 'opencv'
    order = sorted(greys)
    shuffled = dict(zip(order, [greys[i] for i in np.random.default_rng(3).permutation(order)]))
    with pytest.raises(register.RegistrationError, match='either camera axes'):
        register.axes_from_depth(capture, shuffled)

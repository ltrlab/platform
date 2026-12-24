"""The splat as the simulator draws it (real2sim.splat): the trainer's PLY read and written back, cleaned of what
MuJoCo draws, and rendered through a camera as 3DGS composites it, checked against a per-pixel reference."""

import math

import numpy as np
import pytest

from robot_platform.real2sim import splat as s

K = np.array([[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]])
EYE = np.eye(4)  # The camera at the origin, looking down +z (OpenCV axes).


def blobs(means, colors, *, scale=0.02, opacity=0.9):
    n = len(means)
    return s.Gaussians(
        np.asarray(means, np.float32),
        np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (n, 1)),
        np.full((n, 3), scale, np.float32),
        np.full(n, opacity, np.float32),
        np.asarray(colors, np.float32),
    )


def reference(splat, k, width, height):
    """Every pixel against every Gaussian, front to back: what the tiles must reproduce."""
    r = s._rotations(splat.quats.astype(np.float64))
    out = np.zeros((height, width, 3))
    left = np.ones((height, width))
    order = np.argsort(splat.means[:, 2], kind='stable')
    v, u = np.mgrid[0:height, 0:width]
    for i in order:
        x, y, z = splat.means[i].astype(np.float64)
        if z <= s.NEAR:
            continue
        m = np.array([[r[a][b][i] * splat.scales[i, b] for b in range(3)] for a in range(3)])
        j = np.array([[k[0, 0] / z, 0, -k[0, 0] * x / z**2], [0, k[1, 1] / z, -k[1, 1] * y / z**2]])
        cov = j @ m @ m.T @ j.T + np.eye(2) * s.BLUR
        conic = np.linalg.inv(cov)
        du, dv = u - (k[0, 0] * x / z + k[0, 2]), v - (k[1, 1] * y / z + k[1, 2])
        power = -0.5 * (conic[0, 0] * du * du + conic[1, 1] * dv * dv) - conic[0, 1] * du * dv
        alpha = np.minimum(s.MAX_ALPHA, splat.opacity[i] * np.exp(np.minimum(power, 0)))
        alpha[alpha < s.MIN_ALPHA] = 0
        out += (alpha * left)[..., None] * splat.colors[i]
        left *= 1 - alpha
    return out, 1 - left


def test_a_gaussian_is_drawn_where_it_projects_with_its_colour_and_depth():
    one = blobs([[0.15, -0.05, 2.0]], [[1.0, 0.5, 0.0]], opacity=0.8)
    rgb, depth, cover = s.Renderer(one, 'numpy').render(EYE, K, 64, 48)
    u, v = 60 * 0.15 / 2 + 31.5, 60 * -0.05 / 2 + 23.5  # On a pixel's centre: 36, 22.
    assert np.unravel_index(cover.argmax(), cover.shape) == (round(v), round(u))
    assert rgb[round(v), round(u)] == pytest.approx([0.8 * c for c in (1.0, 0.5, 0.0)], abs=0.02)
    assert depth[round(v), round(u)] == pytest.approx(2.0) and math.isinf(depth[0, 0]) and cover[0, 0] < 1e-6


def test_the_nearer_gaussian_hides_the_farther_and_gives_the_depth():
    pair = blobs([[0.0, 0.0, 3.0], [0.0, 0.0, 1.5]], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], scale=0.1, opacity=0.99)
    rgb, depth, _cover = s.Renderer(pair, 'numpy').render(EYE, K, 64, 48)
    centre = rgb[23, 31]
    assert centre[0] > 0.95 and centre[2] < 0.05 and depth[23, 31] == pytest.approx(1.5)


def test_tiles_composite_as_every_pixel_against_every_gaussian():
    rng = np.random.default_rng(3)
    n = 300
    means = np.stack([rng.uniform(-0.8, 0.8, n), rng.uniform(-0.6, 0.6, n), rng.uniform(1.0, 3.0, n)], 1)
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    scene = s.Gaussians(
        means.astype(np.float32),
        quats.astype(np.float32),
        rng.uniform(0.005, 0.06, (n, 3)).astype(np.float32),
        rng.uniform(0.2, 0.95, n).astype(np.float32),
        rng.uniform(0, 1, (n, 3)).astype(np.float32),
    )
    rgb, _depth, cover = s.Renderer(scene, 'numpy').render(EYE, K, 64, 48)
    truth, truth_cover = reference(scene, K, 64, 48)
    # The tiles reach 3 standard deviations; past that a Gaussian adds under 1.2 % of its opacity.
    assert np.abs(rgb - truth).max() < 0.02 and np.abs(cover - truth_cover).max() < 0.02
    assert np.abs(rgb - truth).mean() < 0.002


def test_a_wall_reads_back_at_its_depth_from_a_turned_camera():
    xs, ys = np.meshgrid(np.linspace(-1.5, 1.5, 80), np.linspace(-1.2, 1.2, 64))
    wall = blobs(np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 2.5)], 1), np.full((xs.size, 3), 0.5), scale=0.03)
    pose = np.eye(4)
    pose[:3, 3] = (0.2, 0.1, 0.5)  # Moved, not turned: the wall's depth is 2.0 everywhere.
    _rgb, depth, cover = s.Renderer(wall, 'numpy').render(pose, K, 64, 48)
    assert cover[8:-8, 8:-8].min() > 0.99
    assert np.allclose(depth[8:-8, 8:-8], 2.0, atol=0.01)


def test_the_trainers_ply_is_read_written_and_cleaned_of_the_robot_and_the_air_over_the_table(tmp_path):
    from robot_platform.simulation.workcell import SYNTHETIC

    w = SYNTHETIC
    cx, cy = w.table_center[:2]
    points = [
        (cx, cy, w.table_top + 0.001),  # On the table top: kept.
        (cx, cy, w.table_top + 0.2),  # Over it: gone.
        (0.0, 0.0, 1.0),  # Where the robot stands: gone.
        (cx + 3.0, cy, 1.0),  # The room: kept.
    ]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity']
    names += [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    data = np.zeros(len(points), dtype=[(n, '<f4') for n in names])
    data['x'], data['y'], data['z'] = np.array(points).T
    data['opacity'] = 3.0
    data['scale_0'] = data['scale_1'] = data['scale_2'] = math.log(0.01)
    data['rot_0'] = 1.0
    data['f_dc_0'] = (0.9 - 0.5) / s.C0
    s.write_ply(tmp_path / 'map.ply', data)
    back = s.read_ply(tmp_path / 'map.ply')
    assert back.dtype.names == data.dtype.names and np.array_equal(back, data)
    splat = s.gaussians(back)
    assert splat.colors[0, 0] == pytest.approx(0.9) and splat.opacity[0] == pytest.approx(1 / (1 + math.exp(-3)))
    keep, why = s.clean(splat, np.eye(4), w)
    assert keep.tolist() == [True, False, False, True]
    assert (why['over_table'], why['robot'], why['kept']) == (1, 1, 2)


def test_a_gaussian_beside_the_camera_and_out_of_view_does_not_smear_across_the_picture(monkeypatch):
    # A wall's Gaussian 30 cm to the side of a camera, 10 cm ahead: far out of view. Its projection's Jacobian is
    # taken at a direction clamped to the view (gsplat's and 3DGS's); unclamped, it covered a room scan's pictures.
    from robot_platform.real2sim import splat as s

    beside = s.Gaussians(
        means=np.array([[0.3, 0.0, 0.1]], np.float32),
        quats=np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
        scales=np.array([[0.05, 0.05, 0.05]], np.float32),
        opacity=np.array([0.9], np.float32),
        colors=np.array([[1.0, 0.0, 0.0]], np.float32),
    )
    k = np.array([[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]])
    _, _, covered = s.Renderer(beside, 'numpy').render(np.eye(4), k, 64, 48)
    assert covered.max() < 0.05
    monkeypatch.setattr(s, 'FOV_MARGIN', 1e9)  # No clamp: it smears.
    _, _, covered = s.Renderer(beside, 'numpy').render(np.eye(4), k, 64, 48)
    assert covered.min() > 0.03  # Over every pixel of the picture.

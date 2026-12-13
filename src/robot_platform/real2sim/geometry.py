"""The geometry the real-to-sim tools share: poses, rigid and similarity fits, triangulation and projection.

Cameras here use OpenCV's optical axes (x right, y down, z ahead) and pixel centres on integers, as
simulation.workcell.head_pinhole and the splat trainer do. A pose is camera to world (4 x 4) unless named otherwise.
Quaternions are (x, y, z, w).
"""

from __future__ import annotations

import math

import numpy as np

# The axes of a camera that looks down its -z with y up (OpenGL, ARKit, MuJoCo), turned into OpenCV's.
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def quat_matrix(quat):
    """The rotation of a unit quaternion (x, y, z, w); it is normalised first."""
    x, y, z, w = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(rotation):
    """The unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def pose_matrix(position, quat):
    """A 4 x 4 pose from a position and a quaternion (x, y, z, w)."""
    m = np.eye(4)
    m[:3, :3] = quat_matrix(quat)
    m[:3, 3] = position
    return m


def pose_list(matrix):
    """[x, y, z, qx, qy, qz, qw] of a 4 x 4 pose, as the splat trainer's scene.json holds one."""
    m = np.asarray(matrix, dtype=np.float64)
    return [float(v) for v in m[:3, 3]] + [float(v) for v in matrix_quat(m[:3, :3])]


def turn_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def umeyama(source, target, *, scale=True):
    """The similarity (s, R, t) with target ~ s R source + t, least squares over matched points (N x 3, N >= 3, not
    all on one line); s is 1 with scale=False. Umeyama (1991)."""
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3:
        raise ValueError('a similarity needs at least 3 matched 3D points')
    ma, mb = a.mean(0), b.mean(0)
    da, db = a - ma, b - mb
    covariance = db.T @ da / len(a)
    u, d, vt = np.linalg.svd(covariance)
    if d[1] < 1e-12 * max(d[0], 1e-30):
        raise ValueError('the points lie on a line: no unique turn fits them')
    flip = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[2, 2] = -1
    rotation = u @ flip @ vt
    s = float(np.trace(np.diag(d) @ flip) / (da**2).sum() * len(a)) if scale else 1.0
    return s, rotation, mb - s * rotation @ ma


def similarity_matrix(s, rotation, translation):
    m = np.eye(4)
    m[:3, :3] = s * np.asarray(rotation)
    m[:3, 3] = translation
    return m


def apply(similarity, points):
    """Points (N x 3) through a 4 x 4 similarity or rigid transform."""
    p = np.asarray(points, dtype=np.float64)
    return p @ similarity[:3, :3].T + similarity[:3, 3]


def rigid_2d(source, target):
    """The turn and shift (theta, (tx, ty)) with target ~ R(theta) source + t, least squares over matched (N x 2)
    points, N >= 2."""
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 2:
        raise ValueError('a 2D fit needs at least 2 matched points')
    ma, mb = a.mean(0), b.mean(0)
    da, db = a - ma, b - mb
    theta = math.atan2(float((da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]).sum()), float((da * db).sum()))
    c, s = math.cos(theta), math.sin(theta)
    return theta, mb - np.array([[c, -s], [s, c]]) @ ma


def projection(k, pose):
    """The 3 x 4 matrix taking world points to pixels for a camera at `pose` (camera to world, OpenCV axes)."""
    world_to_camera = np.linalg.inv(pose)
    return np.asarray(k, dtype=np.float64) @ world_to_camera[:3]


def project(k, pose, points):
    """Pixels (N x 2) and depths (N) of world points seen from a camera at `pose` (camera to world, OpenCV axes)."""
    camera = apply(np.linalg.inv(pose), points)
    z = camera[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = k[0, 0] * camera[:, 0] / z + k[0, 2]
        v = k[1, 1] * camera[:, 1] / z + k[1, 2]
    return np.stack([u, v], 1), z


def triangulate(projections, pixels):
    """The world point that projects nearest each pixel through its 3 x 4 matrix (linear least squares, DLT), and its
    reprojection errors (px). Two views at least, seen from different places."""
    rows = []
    for p, (u, v) in zip(projections, pixels):
        rows += [u * p[2] - p[0], v * p[2] - p[1]]
    a = np.asarray(rows, dtype=np.float64)
    if len(a) < 4:
        raise ValueError('a point needs two views to triangulate')
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    _u, _s, vt = np.linalg.svd(a)
    h = vt[-1]
    point = h[:3] / h[3]
    errors = []
    for p, (u, v) in zip(projections, pixels):
        x = p @ np.append(point, 1.0)
        errors.append(math.hypot(x[0] / x[2] - u, x[1] / x[2] - v) if x[2] > 0 else math.inf)
    return point, np.asarray(errors)


def intrinsics_dict(k, width, height):
    return {
        'fx': float(k[0, 0]),
        'fy': float(k[1, 1]),
        'cx': float(k[0, 2]),
        'cy': float(k[1, 2]),
        'width': int(width),
        'height': int(height),
    }


def scaled_intrinsics(k, sx, sy):
    """A pinhole for an image resized by (sx, sy), pixel centres on integers: c' = (c + 0.5) s - 0.5."""
    out = np.array(k, dtype=np.float64)
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
    return out

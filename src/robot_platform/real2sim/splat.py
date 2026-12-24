"""A trained splat (scripts/splat/train_head_scene.py's PLY) as the simulator uses it: read, cleaned of what MuJoCo
draws itself, and rendered through any camera.

Rendering follows 3D Gaussian Splatting (Kerbl et al. 2023) as gsplat does it, for drawing only: each Gaussian's
covariance projected to the picture (EWA, with gsplat's 0.3 px blur), the Gaussians composited front to back in
16 x 16 pixel tiles, a pixel's colour the sum of colour x alpha x what is left, its depth where what is left falls to
half (robust to a faint floater in front). Colour is the zeroth harmonic alone: the view-dependent rest is left out.
The same code runs on numpy (the platform, the tests) and on torch (the training PC's GPU), `backend`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

C0 = 0.28209479177387814
TILE = 16
NEAR = 0.02  # m: Gaussians nearer the camera are not drawn.
BATCH = 64  # Gaussians per tile composited at once.
DONE = 1e-4  # A pixel with this little left to fill is finished.
BLUR = 0.3  # px^2, gsplat's.
FOV_MARGIN = 0.3  # gsplat's: the Jacobian's direction is clamped to the field of view and this much of it more.
MIN_ALPHA = 1 / 255
MAX_ALPHA = 0.99


@dataclass
class Gaussians:
    means: np.ndarray  # N x 3, the splat's frame
    quats: np.ndarray  # N x 4, w x y z, unit
    scales: np.ndarray  # N x 3, m
    opacity: np.ndarray  # N, in (0, 1)
    colors: np.ndarray  # N x 3, in [0, 1]

    def __len__(self):
        return len(self.means)

    def subset(self, keep):
        return Gaussians(*(getattr(self, name)[keep] for name in ('means', 'quats', 'scales', 'opacity', 'colors')))


# -- the PLY ---------------------------------------------------------------------------------------------------------

_TYPES = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'uchar': 'u1', 'uint8': 'u1', 'int': 'i4', 'uint': 'u4'}


def read_ply(path):
    """A binary little-endian PLY's vertices, as a structured array of its properties."""
    raw = Path(path).read_bytes()
    end = raw.find(b'end_header\n')
    if not raw.startswith(b'ply') or end < 0:
        raise ValueError(f'{path} is not a PLY')
    header = raw[:end].decode('ascii').splitlines()
    if 'format binary_little_endian 1.0' not in header:
        raise ValueError(f'{path}: only binary little-endian PLY is read')
    count, fields, element = None, [], None
    for line in header:
        words = line.split()
        if words[:1] == ['element']:
            element = words[1]
            if element == 'vertex':
                count = int(words[2])
        elif words[:1] == ['property'] and element == 'vertex':
            if words[1] == 'list' or words[1] not in _TYPES:
                raise ValueError(f'{path}: vertex property {line!r} is not read')
            fields.append((words[2], '<' + _TYPES[words[1]]))
    if count is None:
        raise ValueError(f'{path} has no vertices')
    return np.frombuffer(raw, dtype=fields, count=count, offset=end + len(b'end_header\n')).copy()


def write_ply(path, data):
    """Vertices (a structured array of float32 properties) as a binary little-endian PLY."""
    names = {'f4': 'float', 'f8': 'double', 'u1': 'uchar', 'i4': 'int', 'u4': 'uint'}
    lines = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(data)}']
    lines += [f'property {names[data.dtype[name].str[1:]]} {name}' for name in data.dtype.names]
    lines.append('end_header')
    Path(path).write_bytes(
        ('\n'.join(lines) + '\n').encode('ascii') + data.astype(data.dtype.newbyteorder('<')).tobytes()
    )


def gaussians(data):
    """The Gaussians of a 3DGS PLY's vertices (the trainer's: x y z, f_dc, opacity logit, scale log, rot w x y z)."""
    means = np.stack([data['x'], data['y'], data['z']], 1).astype(np.float32)
    quats = np.stack([data[f'rot_{i}'] for i in range(4)], 1).astype(np.float64)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    scales = np.exp(np.stack([data[f'scale_{i}'] for i in range(3)], 1).astype(np.float64))
    opacity = 1 / (1 + np.exp(-data['opacity'].astype(np.float64)))
    colors = np.clip(0.5 + C0 * np.stack([data[f'f_dc_{i}'] for i in range(3)], 1), 0, 1)
    return Gaussians(
        means,
        quats.astype(np.float32),
        scales.astype(np.float32),
        opacity.astype(np.float32),
        colors.astype(np.float32),
    )


def load(path):
    return gaussians(read_ply(path))


# -- cleaning -------------------------------------------------------------------------------------------------------

# Where the robot stands in its base frame (x left, y back, z up; the table in front, its near edge about 0.31 m
# ahead): (low, high). The scan is taken with the robot in the room; MuJoCo draws it, so its Gaussians go. A box, not
# the robot's shape: where the robot stands relative to the tags is itself still a placeholder (robot_offsets).
ROBOT_BOX = ((-0.45, -0.29, -0.1), (0.45, 0.35, 2.2))
CLEAR_ABOVE_TABLE_M = 0.6  # What hangs over the table top up to here goes: only MuJoCo's box and cube belong there.
TABLE_SKIN_M = 0.004  # The top's own Gaussians, and the tags', within this of it, stay.
MIN_OPACITY = 0.02
MAX_SCALE_M = 0.3


def clean(splat, to_base, workcell, *, robot_box=ROBOT_BOX, clear_m=CLEAR_ABOVE_TABLE_M):
    """Which Gaussians (bool mask) to keep, and why the rest went (counts): the splat's frame placed in the robot's
    base frame by `to_base` (4 x 4). Gone: what stands where the robot does, what floats over the table top, the
    faintest, and the huge ones (a background smear that would cover the room)."""
    from robot_platform.simulation.workcell import on_table

    base = splat.means.astype(np.float64) @ to_base[:3, :3].T + to_base[:3, 3]
    low, high = np.asarray(robot_box[0]), np.asarray(robot_box[1])
    robot = np.all((base >= low) & (base <= high), axis=1)
    top = workcell.table_top
    table = np.array([on_table(workcell, x, y, margin=-0.01) for x, y in base[:, :2]], dtype=bool)
    over = table & (base[:, 2] > top + TABLE_SKIN_M) & (base[:, 2] < top + clear_m)
    faint = splat.opacity < MIN_OPACITY
    huge = splat.scales.max(axis=1) > MAX_SCALE_M
    keep = ~(robot | over | faint | huge)
    return keep, {
        'robot': int(robot.sum()),
        'over_table': int(over.sum()),
        'faint': int(faint.sum()),
        'huge': int(huge.sum()),
        'kept': int(keep.sum()),
        'of': len(keep),
    }


# -- rendering -------------------------------------------------------------------------------------------------------


class _Numpy:
    name = 'numpy'

    def __init__(self):
        self.np = np

    def asarray(self, value, dtype=np.float32):
        return np.asarray(value, dtype=dtype)

    def numpy(self, value):
        return np.asarray(value)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def full(self, shape, value):
        return np.full(shape, value, dtype=np.float32)

    def floor_int(self, value):
        return np.floor(value).astype(np.int64)

    def clip(self, value, low, high):
        return np.clip(value, low, high)

    def cumsum(self, value):
        return np.cumsum(value)

    def cumprod(self, value, axis):
        return np.cumprod(value, axis=axis)

    def argsort(self, value):
        return np.argsort(value, kind='stable')

    def searchsorted(self, sorted_values, values, right=False):
        return np.searchsorted(sorted_values, values, side='right' if right else 'left')

    def repeat(self, value, counts):
        return np.repeat(value, counts)

    def concatenate(self, values, axis):
        return np.concatenate(values, axis=axis)

    def gather_last(self, value, index):
        return np.take_along_axis(value, index[..., None], axis=-1)[..., 0]

    def first_true(self, value):
        return np.argmax(value, axis=-1)

    def permute(self, value, axes):
        return value.transpose(axes)

    def where(self, condition, a, b):
        return np.where(condition, a, b)

    def exp(self, value):
        return np.exp(value)

    def broadcast(self, value, shape):
        return np.broadcast_to(value, shape)

    def rowmax(self, value):
        return value.max(1)


class _Torch:
    name = 'torch'

    def __init__(self, device):
        import torch

        self.t = torch
        self.device = device

    def asarray(self, value, dtype=np.float32):
        kind = self.t.int64 if np.dtype(dtype).kind == 'i' else self.t.float32
        if isinstance(value, self.t.Tensor):
            return value.to(self.device, kind)
        return self.t.as_tensor(np.asarray(value), dtype=kind, device=self.device)

    def numpy(self, value):
        return value.detach().cpu().numpy()

    def arange(self, n):
        return self.t.arange(n, device=self.device, dtype=self.t.int64)

    def full(self, shape, value):
        return self.t.full(shape, value, device=self.device, dtype=self.t.float32)

    def floor_int(self, value):
        return self.t.floor(value).to(self.t.int64)

    def clip(self, value, low, high):
        return self.t.clamp(value, low, high)

    def cumsum(self, value):
        return self.t.cumsum(value, 0)

    def cumprod(self, value, axis):
        return self.t.cumprod(value, dim=axis)

    def argsort(self, value):
        return self.t.argsort(value, stable=True)

    def searchsorted(self, sorted_values, values, right=False):
        return self.t.searchsorted(sorted_values, values, right=right)

    def repeat(self, value, counts):
        return self.t.repeat_interleave(value, counts)

    def concatenate(self, values, axis):
        return self.t.cat(values, dim=axis)

    def gather_last(self, value, index):
        return self.t.gather(value, -1, index[..., None])[..., 0]

    def first_true(self, value):
        return self.t.argmax(value.to(self.t.int8), dim=-1)

    def permute(self, value, axes):
        return value.permute(*axes)

    def where(self, condition, a, b):
        return self.t.where(condition, a, b)

    def exp(self, value):
        return self.t.exp(value)

    def broadcast(self, value, shape):
        return value.expand(*shape)

    def rowmax(self, value):
        return value.amax(1)


def backend(name='auto', device='cuda'):
    """'numpy', 'torch' (on `device`), or 'auto': torch on a CUDA GPU when there is one, else numpy."""
    if name == 'numpy':
        return _Numpy()
    try:
        import torch
    except ImportError:
        if name == 'torch':
            raise
        return _Numpy()
    if name == 'auto' and not torch.cuda.is_available():
        return _Numpy()
    return _Torch(device if torch.cuda.is_available() else 'cpu')


def _rotations(quats):
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return rows  # rows[i][j]: N each


class Renderer:
    """Draws one splat through cameras: render(pose, k, width, height) -> (rgb H x W x 3 float32 in [0, 1], depth
    H x W float32 metres along the optical axis, inf where under half covered, coverage H x W float32 in [0, 1])."""

    def __init__(self, splat, backend_name='auto', device='cuda'):
        self.ops = ops = backend(backend_name, device)
        self.count = len(splat)
        self.means = ops.asarray(splat.means)
        self.colors = ops.asarray(splat.colors)
        self.opacity = ops.asarray(splat.opacity)
        # Each Gaussian's covariance factor M = R diag(s), its 3 x 3 entries as N-vectors (backend-neutral).
        rotation = _rotations(np.asarray(splat.quats, dtype=np.float64))
        scales = np.asarray(splat.scales, dtype=np.float64)
        self.factor = [[ops.asarray(rotation[i][j] * scales[:, j]) for j in range(3)] for i in range(3)]

    def render(self, pose, k, width, height):
        ops = self.ops
        world_to_camera = np.linalg.inv(np.asarray(pose, dtype=np.float64))
        r, t = world_to_camera[:3, :3], world_to_camera[:3, 3]
        fx, fy, cx, cy = float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])
        tiles_x, tiles_y = math.ceil(width / TILE), math.ceil(height / TILE)
        out = self._composite(r, t, fx, fy, cx, cy, width, height, tiles_x, tiles_y)
        color, depth, left = (ops.numpy(value) for value in out)
        image = color.reshape(tiles_y, tiles_x, TILE, TILE, 3).transpose(0, 2, 1, 3, 4).reshape(tiles_y * TILE, -1, 3)
        depth = depth.reshape(tiles_y, tiles_x, TILE, TILE).transpose(0, 2, 1, 3).reshape(tiles_y * TILE, -1)
        left = left.reshape(tiles_y, tiles_x, TILE, TILE).transpose(0, 2, 1, 3).reshape(tiles_y * TILE, -1)
        return image[:height, :width], depth[:height, :width], 1.0 - left[:height, :width]

    def _composite(self, r, t, fx, fy, cx, cy, width, height, tiles_x, tiles_y):
        ops = self.ops
        m = self.means
        cam = [
            m[:, 0] * float(r[i, 0]) + m[:, 1] * float(r[i, 1]) + m[:, 2] * float(r[i, 2]) + float(t[i])
            for i in range(3)
        ]
        x, y, z = cam
        tile_count = tiles_x * tiles_y
        pixels = TILE * TILE
        color = ops.full((tile_count, pixels, 3), 0.0)
        depth = ops.full((tile_count, pixels), math.inf)
        left = ops.full((tile_count, pixels), 1.0)
        zs = ops.where(z > NEAR, z, ops.full(z.shape, 1.0))
        # The covariance in the camera: Mc = r M; J Mc's two rows.
        mc = [[sum(float(r[i, a]) * self.factor[a][j] for a in range(3)) for j in range(3)] for i in range(3)]
        u = fx * x / zs + cx
        v = fy * y / zs + cy
        # The projection's Jacobian at the Gaussian, its direction clamped to a little outside the picture, as gsplat
        # and 3DGS do: unclamped, a Gaussian beside the camera and just out of view smears across the whole picture.
        margin_x, margin_y = FOV_MARGIN * 0.5 * width / fx, FOV_MARGIN * 0.5 * height / fy
        tx = zs * ops.clip(x / zs, -(cx / fx + margin_x), (width - cx) / fx + margin_x)
        ty = zs * ops.clip(y / zs, -(cy / fy + margin_y), (height - cy) / fy + margin_y)
        j0 = [fx / zs * mc[0][j] - fx * tx / (zs * zs) * mc[2][j] for j in range(3)]
        j1 = [fy / zs * mc[1][j] - fy * ty / (zs * zs) * mc[2][j] for j in range(3)]
        a = sum(q * q for q in j0) + BLUR
        b = sum(p * q for p, q in zip(j0, j1))
        c = sum(q * q for q in j1) + BLUR
        det = a * c - b * b
        mid = 0.5 * (a + c)
        spread = mid * mid - det
        radius = 3.0 * (mid + ops.where(spread > 0.1, spread, ops.full(spread.shape, 0.1)) ** 0.5) ** 0.5
        visible = (
            (z > NEAR)
            & (det > 0)
            & (u + radius >= 0)
            & (u - radius <= width - 1)
            & (v + radius >= 0)
            & (v - radius <= height - 1)
        )
        index = ops.arange(self.count)[visible]
        if len(index) == 0:
            return color, depth, left
        order = index[ops.argsort(z[visible])]
        n = len(order)
        u, v, z, radius = u[order], v[order], z[order], radius[order]
        det = det[order]
        ia, ib, ic = c[order] / det, -b[order] / det, a[order] / det
        opacity, colors = self.opacity[order], self.colors[order]
        tx0 = ops.clip(ops.floor_int((u - radius) / TILE), 0, tiles_x - 1)
        tx1 = ops.clip(ops.floor_int((u + radius) / TILE), 0, tiles_x - 1)
        ty0 = ops.clip(ops.floor_int((v - radius) / TILE), 0, tiles_y - 1)
        ty1 = ops.clip(ops.floor_int((v + radius) / TILE), 0, tiles_y - 1)
        across = tx1 - tx0 + 1
        counts = across * (ty1 - ty0 + 1)
        pairs = int(counts.sum())
        gauss = ops.repeat(ops.arange(n), counts)
        start = ops.cumsum(counts) - counts
        local = ops.arange(pairs) - ops.repeat(start, counts)
        tile = (ty0[gauss] + local // across[gauss]) * tiles_x + tx0[gauss] + local % across[gauss]
        key = tile * n + gauss
        key = key[ops.argsort(key)]
        tile_of, gauss_of = key // n, key % n
        everything = ops.arange(tile_count)
        first = ops.searchsorted(tile_of, everything)
        number = ops.searchsorted(tile_of, everything, right=True) - first
        offsets = ops.arange(pixels)
        px = (everything % tiles_x)[:, None] * TILE + (offsets % TILE)[None, :]
        py = (everything // tiles_x)[:, None] * TILE + (offsets // TILE)[None, :]
        px, py = ops.asarray(px), ops.asarray(py)
        batch = ops.arange(BATCH)
        active = everything[number > 0]
        done = 0
        while len(active):
            slot = done + batch
            valid = slot[None, :] < number[active][:, None]
            g = gauss_of[(first[active][:, None] + slot[None, :]) * valid]
            dx = px[active][:, :, None] - u[g][:, None, :]
            dy = py[active][:, :, None] - v[g][:, None, :]
            power = -0.5 * (ia[g][:, None, :] * dx * dx + ic[g][:, None, :] * dy * dy) - ib[g][:, None, :] * dx * dy
            alpha = opacity[g][:, None, :] * ops.exp(ops.clip(power, -1e30, 0.0))
            alpha = ops.where(alpha > MAX_ALPHA, ops.full(alpha.shape, MAX_ALPHA), alpha)
            keep = (power <= 0) & valid[:, None, :] & (alpha >= MIN_ALPHA)
            alpha = ops.where(keep, alpha, ops.full(alpha.shape, 0.0))
            through = ops.cumprod(1.0 - alpha, axis=2)
            ones = ops.full((len(active), pixels, 1), 1.0)
            before = left[active][:, :, None] * ops.concatenate([ones, through[:, :, :-1]], 2)
            weight = alpha * before
            color[active] = color[active] + (weight[..., None] * colors[g][:, None, :, :]).sum(2)
            after = left[active][:, :, None] * through
            crossed = after <= 0.5
            reached = crossed[:, :, -1] & (depth[active] == math.inf)
            nearest = ops.gather_last(ops.broadcast(z[g][:, None, :], after.shape), ops.first_true(crossed))
            depth[active] = ops.where(reached, nearest, depth[active])
            left[active] = after[:, :, -1]
            done += BATCH
            active = active[(number[active] > done) & (ops.rowmax(left[active]) > DONE)]
        return color, depth, left

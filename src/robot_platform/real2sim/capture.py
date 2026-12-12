"""A phone's raw capture, as Stray Scanner records it on an iPhone with LiDAR: colour frames, LiDAR depth with its
confidence, and each frame's camera pose and pinhole (https://github.com/strayrobots/scanner, docs/format.md).

A capture is a folder:

- rgb.mp4: the colour video (HEVC), one frame per odometry row; or rgb/<frame>.jpg|.png, one picture per frame (what
  the tests write);
- depth/<frame:06d>.png: 16-bit depth in millimetres, 256 x 192, registered to the colour picture;
- confidence/<frame:06d>.png: 0, 1 or 2 per depth pixel, 2 the surest;
- odometry.csv: a header, then timestamp, frame, x, y, z, qx, qy, qz, qw[, fx, fy, cx, cy, ...]: the camera's pose in
  the session's world (metres from where it started) and, in newer captures, the frame's pinhole;
- camera_matrix.csv: the last frame's 3 x 3 pinhole, for captures whose odometry has none.

The format does not say which way the pose's camera axes point (ARKit's x right, y up, z back, or OpenCV's x right, y
down, z ahead): register.py tells them apart by which one the table's tags triangulate under. The pinhole is for the
colour picture as recorded (landscape); a capture whose pictures do not match it is refused, not guessed at.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path

import numpy as np

KIND = 'stray_scanner'
DEPTH_SIZE = (256, 192)  # width, height
SURE = 2  # The confidence a depth reading needs to be used.
POSE_COLUMNS = ('timestamp', 'frame', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
PINHOLE_COLUMNS = ('fx', 'fy', 'cx', 'cy')


class CaptureError(ValueError):
    pass


@dataclass
class Frame:
    index: int  # The frame's number: its row in the video, its depth/<index:06d>.png.
    time: float  # s
    pose: np.ndarray  # Camera to the session's world, 4 x 4, its camera axes as recorded.
    k: np.ndarray  # Its pinhole, for the colour picture as recorded.


class PhoneCapture:
    def __init__(self, folder, frames, color_size):
        self.folder = Path(folder)
        self.frames = frames
        self.color_size = color_size  # (width, height)
        self.by_index = {frame.index: frame for frame in frames}

    def colors(self, indices):
        """(index, H x W x 3 uint8) for each wanted frame, in frame order."""
        wanted = sorted(set(int(i) for i in indices))
        pictures = self.folder / 'rgb'
        if pictures.is_dir():
            from PIL import Image

            for index in wanted:
                path = _picture(pictures, index)
                yield index, np.asarray(Image.open(path).convert('RGB'))
            return
        yield from _video_frames(self.folder / 'rgb.mp4', wanted)

    def depth(self, index, sure=SURE):
        """Frame `index`'s depth (metres, float32, 0 for none or for a reading less sure than `sure`), 256 x 192."""
        from PIL import Image

        path = self.folder / 'depth' / f'{index:06d}.png'
        if not path.exists():
            raise CaptureError(f'{path} is missing')
        depth = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
        if depth.shape != (DEPTH_SIZE[1], DEPTH_SIZE[0]):
            raise CaptureError(f'{path} is {depth.shape[1]}x{depth.shape[0]}, not {DEPTH_SIZE[0]}x{DEPTH_SIZE[1]}')
        confidence = self.folder / 'confidence' / f'{index:06d}.png'
        if confidence.exists():
            depth[np.asarray(Image.open(confidence)) < sure] = 0.0
        return depth

    def depth_k(self, frame):
        """The pinhole of frame's depth picture: its colour pinhole scaled to 256 x 192."""
        from robot_platform.real2sim.geometry import scaled_intrinsics

        width, height = self.color_size
        return scaled_intrinsics(frame.k, DEPTH_SIZE[0] / width, DEPTH_SIZE[1] / height)


def _picture(folder, index):
    for suffix in ('.jpg', '.jpeg', '.png'):
        for name in (f'{index:06d}{suffix}', f'{index}{suffix}'):
            if (folder / name).exists():
                return folder / name
    raise CaptureError(f'no picture for frame {index} in {folder}')


def frame_number(pts, first, time_base, rate):
    """The odometry row of a video frame shown at `pts`: rows count from the stream's first packet, `first`."""
    return round(float((pts - first) * time_base * rate))


def shown_numbers(packet_pts, start, time_base, rate):
    """The odometry rows the video has a picture for. A packet before the stream's start (an iPhone's first frame,
    at pts -1, which an edit list hides) is a row with no picture: the rows after it keep their own numbers."""
    first = min(packet_pts)
    return first, {frame_number(pts, first, time_base, rate) for pts in packet_pts if pts >= start}


def _video_stream(container):
    stream = container.streams.video[0]
    # The decoder's default slice threads stall on an iPhone's HEVC (PyAV 14, a 1920 x 1440 Stray Scanner video,
    # 2026-12-12); frame threads read it whole in seconds.
    stream.thread_type = 'FRAME'
    return stream


def _video_layout(path):
    """(first packet's pts, the rows with a picture, time base, rate)."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        packets = [packet.pts for packet in container.demux(stream) if packet.size and packet.pts is not None]
        if not packets:
            raise CaptureError(f'{path} has no pictures')
        start = stream.start_time if stream.start_time is not None else min(packets)
        rate = stream.average_rate or stream.guessed_rate
        first, shown = shown_numbers(packets, start, stream.time_base, rate)
        return first, shown, stream.time_base, rate


def _video_frames(path, wanted):
    if not path.exists():
        raise CaptureError(f'{path.parent} has neither rgb.mp4 nor rgb/')
    try:
        import av
    except ImportError as exc:  # The training PC's environment has PyAV (scripts/training_pc).
        raise CaptureError('reading rgb.mp4 needs PyAV: run this in the training environment') from exc
    first, _, time_base, rate = _video_layout(path)
    left = set(wanted)
    with av.open(str(path)) as container:
        for frame in container.decode(_video_stream(container)):
            if not left:
                return
            number = frame_number(frame.pts, first, time_base, rate)
            if number in left:
                left.discard(number)
                yield number, frame.to_ndarray(format='rgb24')
    if left:
        raise CaptureError(f'{path} has no picture for frame {min(left)}')


def _video_size(path):
    try:
        import av
    except ImportError as exc:
        raise CaptureError('reading rgb.mp4 needs PyAV: run this in the training environment') from exc
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return int(stream.codec_context.width), int(stream.codec_context.height)


def _rows(path):
    text = path.read_text(encoding='utf-8')
    reader = csv.reader(io.StringIO(text))
    header = [name.strip() for name in next(reader)]
    missing = [name for name in POSE_COLUMNS if name not in header]
    if missing:
        raise CaptureError(f'{path} lacks the columns {missing}')
    for row in reader:
        if row and any(cell.strip() for cell in row):
            yield {name: cell.strip() for name, cell in zip(header, row)}


def read_capture(folder):
    """The capture in `folder` (a Stray Scanner dataset): its frames, in order, with poses and pinholes."""
    from robot_platform.real2sim.geometry import pose_matrix

    folder = Path(folder)
    odometry = folder / 'odometry.csv'
    if not odometry.exists():
        raise CaptureError(f'{folder} has no odometry.csv: not a Stray Scanner capture')
    fallback = None
    if (folder / 'camera_matrix.csv').exists():
        fallback = np.loadtxt(folder / 'camera_matrix.csv', delimiter=',').reshape(3, 3)
    frames = []
    for row in _rows(odometry):
        position = [float(row[name]) for name in ('x', 'y', 'z')]
        quat = [float(row[name]) for name in ('qx', 'qy', 'qz', 'qw')]
        if not all(math.isfinite(v) for v in position + quat) or not 0.9 < np.linalg.norm(quat) < 1.1:
            raise CaptureError(f'odometry.csv frame {row["frame"]}: not a pose')
        if all(row.get(name) for name in PINHOLE_COLUMNS):
            fx, fy, cx, cy = (float(row[name]) for name in PINHOLE_COLUMNS)
            k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        elif fallback is not None:
            k = fallback.copy()
        else:
            raise CaptureError('odometry.csv has no pinhole columns and there is no camera_matrix.csv')
        frames.append(Frame(int(float(row['frame'])), float(row['timestamp']), pose_matrix(position, quat), k))
    if not frames:
        raise CaptureError(f'{odometry} has no frames')
    if (folder / 'rgb').is_dir():
        from PIL import Image

        with Image.open(_picture(folder / 'rgb', frames[0].index)) as picture:
            size = picture.size
    else:
        size = _video_size(folder / 'rgb.mp4')
        _, shown, _, _ = _video_layout(folder / 'rgb.mp4')
        frames = [frame for frame in frames if frame.index in shown]  # An iPhone's first row has none.
        if not frames:
            raise CaptureError(f'{folder / "rgb.mp4"} has a picture for none of the odometry rows')
    width, height = size
    cx, cy = frames[0].k[0, 2], frames[0].k[1, 2]
    if abs(cx - (width - 1) / 2) > 0.1 * width or abs(cy - (height - 1) / 2) > 0.1 * height:
        raise CaptureError(
            f'the pinhole (centre {cx:.0f}, {cy:.0f}) does not fit the {width}x{height} pictures: '
            'a capture turned or resized after recording is not read'
        )
    return PhoneCapture(folder, frames, size)


def select(frames, *, step_m=0.05, step_deg=5.0, limit=400):
    """The frames to use: the first, then each that moved `step_m` or turned `step_deg` from the last one kept; when
    there are more than `limit`, every n-th of them."""
    kept = [frames[0]]
    for frame in frames[1:]:
        last = kept[-1].pose
        moved = np.linalg.norm(frame.pose[:3, 3] - last[:3, 3])
        cosine = (np.trace(last[:3, :3].T @ frame.pose[:3, :3]) - 1) / 2
        turned = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        if moved >= step_m or turned >= step_deg:
            kept.append(frame)
    if len(kept) > limit:
        kept = [kept[i] for i in np.linspace(0, len(kept) - 1, limit).round().astype(int)]
    return kept


def sharpness(image):
    """How sharp a picture is: the variance of its grey's Laplacian, at most 640 wide (blur scores low)."""
    grey = np.asarray(image, dtype=np.float32).mean(axis=2)
    step = max(1, grey.shape[1] // 640)
    grey = grey[::step, ::step]
    lap = -4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    return float(lap.var())

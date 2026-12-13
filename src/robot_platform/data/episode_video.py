"""What the cameras saw, as a video a browser plays: an episode's, or one try of a policy's score.

One H.264 MP4, the cameras side by side (left wrist, head, right wrist), with a still from the head camera for a
list. It needs PyAV, which the training environment has (scripts/training_pc) and the development one does not.
"""

from pathlib import Path

ROLES = ('left_wrist', 'head', 'right_wrist')
KEYFRAME_S = 0.5  # A browser seeks to a key frame: one this often.


def strip(images, roles=ROLES):
    """The named cameras' pictures ({role: (H, W, 3) uint8}) side by side."""
    import numpy as np

    return np.concatenate([np.asarray(images[role], dtype=np.uint8) for role in roles if role in images], axis=1)


class Video:
    """An MP4 written a picture at a time. It appears at `path` only when `close` finishes it."""

    def __init__(self, path, hz):
        from fractions import Fraction

        if not 0 < hz <= 60:
            raise ValueError('a video runs at up to 60 pictures a second')
        self.path, self.hz = Path(path), Fraction(float(hz)).limit_denominator(1000)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_suffix('.partial.mp4')
        self._container = self._stream = None
        self.frames = 0

    def add(self, image):
        import av

        if self._container is None:
            height, width = image.shape[:2]
            self._container = av.open(str(self.partial), 'w', options={'movflags': 'faststart'})
            self._stream = self._container.add_stream('libx264', rate=self.hz)
            self._stream.width, self._stream.height = width - width % 2, height - height % 2
            self._stream.pix_fmt = 'yuv420p'
            self._stream.options = {
                'crf': '23',
                'preset': 'veryfast',
                'g': str(max(1, round(float(self.hz) * KEYFRAME_S))),
            }
        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.frames += 1

    def close(self):
        """Finish the file; its path, or None if it never had a picture."""
        if self._container is None:
            return None
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()
        self._container = None
        self.partial.replace(self.path)
        return self.path

    def abort(self):
        if self._container is not None:
            self._container.close()
            self._container = None
        self.partial.unlink(missing_ok=True)


def save_still(image, path):
    """A JPEG, whole or not at all."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    Image.fromarray(image).save(partial, format='JPEG', quality=88)
    partial.replace(path)
    return path


def episode_video(episode, path):
    """The task capture `episode` (HDF5, formats 8 and 9) as a video at its own recorded rate."""
    import h5py

    with h5py.File(episode, 'r') as f:
        images = {role: f[f'observations/images/{role}'] for role in ROLES if f'observations/images/{role}' in f}
        telem = f['timestamps/telem'][:]
        if not images or len(telem) < 2 or telem[-1] <= telem[0]:
            raise ValueError(f'{Path(episode).name}: no pictures to show')
        video = Video(path, (len(telem) - 1) / float(telem[-1] - telem[0]))
        try:
            for row in range(len(telem)):
                video.add(strip({role: data[row] for role, data in images.items()}))
            return video.close()
        except BaseException:
            video.abort()
            raise


def episode_still(episode, path, at=0.28):
    """One head camera picture from the episode, `at` of the way through."""
    import h5py

    with h5py.File(episode, 'r') as f:
        roles = [role for role in ('head',) + ROLES if f'observations/images/{role}' in f]
        if not roles:
            raise ValueError(f'{Path(episode).name}: no pictures to show')
        data = f[f'observations/images/{roles[0]}']
        return save_still(data[min(len(data) - 1, int(len(data) * at))], path)

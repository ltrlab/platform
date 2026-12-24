"""A recorded episode's commands as the teleop loop's target, in place of the leaders (Helm's live replay).

The source gives the lifecycle what the leader mapper gives it: one row per actuator, its position in receiver motor
radians, the time it was sampled and a sequence that advances every cycle. The positions are the episode's recorded
receiver commands (`observations/qcmd`), taken by joint name in the receiver's order, interpolated linearly between
recorded frames and never extrapolated.

Its playback clock runs only while the lifecycle follows (TELEOP) and the replay is not paused, at any speed from
0.1x to 1x, changed at any time. Engage therefore first aligns the arms to the current frame at the lifecycle's
alignment speed (the first frame, or where a pause or a seek left it), and a pause holds the frame. At the end the last
frame holds; `finished_at` lets the loop disengage once the arms have had a moment to reach it. Rewinding returns to the
first frame. Everything the arms then do is the lifecycle's and the receiver's: alignment and joint speed limits, the
collision mode, Hold, Return and Disable.

Run as a module (`python -m robot_platform.teleop.episode_source <file> <joint,...>`) it writes an episode's times and
commands to stdout (`encode`): Helm's loop reads the next episode of a running replay that way, in another process, so
that reading the file never holds up a control cycle. They go as raw float64, not text: the loop's process parsed a
replay's JSON in one call that held its interpreter, and the loop's own cycles waited on it (a 344 kB parse held a
real-time thread 10 ms on the Jetson, 2026-12-21; a command lives 20 ms and the loop's cycle is 10 ms).
"""

import json
import math
import sys

SPEED_RANGE = (0.1, 1.0)  # On the arms; faster than recorded is refused.
SPEEDS = (0.1, 0.25, 0.5, 0.75, 1.0)  # The page's choices.
LOOPS = ('off', 'episode', 'list')  # Stop at the end; this episode again; the next of a list, round again.
MAX_PLAYLIST = 500


def check_speed(speed):
    """A replay speed on the arms, as a float (SPEED_RANGE)."""
    if type(speed) not in (int, float) or not math.isfinite(speed) or not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise ValueError(f'Replay runs at {SPEED_RANGE[0]:g}x to {SPEED_RANGE[1]:g}x')
    return float(speed)


def check_episode(name):
    """'<session>/<name>', each a plain name (Replay's own check, helm.episode_worker, finds the file)."""
    parts = name.split('/') if isinstance(name, str) else []
    if len(parts) != 2 or not all(parts) or any(part in ('.', '..') or '\\' in part for part in parts):
        raise ValueError('An episode is named <session>/<name>')
    return name


class EpisodeSource:
    def __init__(self, names, times, positions, *, speed=1.0, episode=None):
        import numpy as np

        speed = check_speed(speed)
        times = np.asarray(times, dtype=np.float64)
        positions = np.asarray(positions, dtype=np.float64)
        if times.ndim != 1 or len(times) < 2 or positions.shape != (len(times), len(names)):
            raise ValueError('An episode needs at least two frames with a position for every joint')
        if not np.all(np.diff(times) > 0) or not np.all(np.isfinite(times)) or not np.all(np.isfinite(positions)):
            raise ValueError("The episode's times must increase and its positions be finite")
        self.names, self.episode, self.speed = tuple(names), episode, float(speed)
        self.times, self.positions = times - times[0], positions
        self.duration = float(self.times[-1])
        self.t, self.sequence = 0.0, 0
        self.paused = False  # The clock stops; the arms hold the frame (and follow a seek at the alignment speed).
        self.finished_at = None  # The loop clock when playback reached the end.
        self._last = None  # The loop clock at the last following cycle.

    @staticmethod
    def read(path, names):
        """(times, positions) of `names` (the receiver's joints) from a complete task capture episode."""
        import h5py
        import numpy as np

        def text(value):
            return value.decode(errors='replace') if isinstance(value, bytes) else str(value)

        with h5py.File(path, 'r') as f:
            attrs = f.attrs
            if text(attrs.get('complete', False)) != 'True':
                raise ValueError('Only a complete episode can be replayed')
            joints = [name for name in text(attrs.get('minerva_joints', '')).split(',') if name]
            missing = [name for name in names if name not in joints]
            if missing:
                raise ValueError(f'The episode has no {", ".join(missing)}: it cannot drive this receiver')
            columns = [joints.index(name) for name in names]
            positions = np.asarray(f['observations/qcmd'][:], dtype=np.float64)[:, columns]
            times = np.asarray(f['timestamps/telem'][:], dtype=np.float64)
        return times, positions

    @classmethod
    def load(cls, path, names, *, speed=1.0, episode=None):
        """The source for `names` (the receiver's joints) from a complete task capture episode."""
        times, positions = cls.read(path, names)
        return cls(names, times, positions, speed=speed, episode=episode)

    @property
    def finished(self):
        return self.finished_at is not None

    def rewind(self):
        self.t, self.finished_at, self._last = 0.0, None, None

    def seek(self, t):
        """Move the playhead to `t` seconds (kept within the episode) and pause there: the arms go there at the
        alignment speed, as after a pause."""
        if type(t) not in (int, float) or not math.isfinite(t):
            raise ValueError('A seek names a time in seconds')
        self.t, self.paused = min(max(float(t), 0.0), self.duration), True
        self.finished_at = None
        self._last = None

    def set_speed(self, speed):
        self.speed = check_speed(speed)

    def position_at(self, t):
        import numpy as np

        t = min(max(t, 0.0), self.duration)
        i = int(np.searchsorted(self.times, t, side='right') - 1)
        if i >= len(self.times) - 1:
            return self.positions[-1]
        fraction = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        return self.positions[i] + fraction * (self.positions[i + 1] - self.positions[i])

    def target(self, state, now):
        """This cycle's target rows; the clock advances only between consecutive following (TELEOP) cycles."""
        running = state == 'TELEOP' and not self.paused
        if running and self._last is not None and self.finished_at is None:
            self.t = min(self.duration, self.t + (now - self._last) * self.speed)
            if self.t >= self.duration:
                self.finished_at = now
        self._last = now if running else None
        self.sequence += 1
        return [
            dict(name=name, position=float(q), sampled_at=now, sequence=self.sequence)
            for name, q in zip(self.names, self.position_at(self.t))
        ]

    def snapshot(self):
        import numpy as np

        frame = int(np.searchsorted(self.times, self.t, side='right') - 1)
        return dict(
            episode=self.episode,
            time_s=round(self.t, 3),
            duration_s=round(self.duration, 3),
            frame=min(frame, len(self.times) - 1),
            frames=len(self.times),
            speed=self.speed,
            paused=self.paused,
            finished=self.finished,
        )


def check_loop(loop, playlist):
    """(loop, playlist): 'off', 'episode' (this one again) or 'list' (the named episodes in turn, round again)."""
    if loop not in LOOPS:
        raise ValueError(f'A replay loops {", ".join(LOOPS)}')
    if loop != 'list':
        if playlist not in (None, []):
            raise ValueError('Only a list loop names episodes')
        return loop, []
    if not isinstance(playlist, list) or not 1 <= len(playlist) <= MAX_PLAYLIST:
        raise ValueError(f'A list loop names 1 to {MAX_PLAYLIST} episodes')
    return loop, [check_episode(name) for name in playlist]


def validate_request(payload):
    """Helm's replay request: {'episode': '<session>/<name>', 'speed': 0.1 to 1, 'play': bool, 'loop': LOOPS,
    'playlist': [names]}. With `play` Helm powers, holds and engages the arms itself (one press), then plays."""
    keys = {'episode', 'speed', 'play', 'loop', 'playlist'}
    if not isinstance(payload, dict) or set(payload) - keys or 'episode' not in payload:
        raise ValueError('A replay names its episode, and optionally its speed, play, loop and playlist')
    play = payload.get('play', False)
    if type(play) is not bool:
        raise ValueError('play is true or false')
    loop, playlist = check_loop(payload.get('loop', 'off'), payload.get('playlist'))
    return {
        'kind': 'episode',
        'episode': check_episode(payload['episode']),
        'speed': check_speed(payload.get('speed', 1.0)),
        'play': play,
        'loop': loop,
        'playlist': playlist,
    }


def validate_control(payload):
    """A change to a running replay: {'action': 'play' | 'pause'}, {'action': 'seek', 'time_s'}, {'action': 'speed',
    'speed'}, {'action': 'episode', 'episode'} or {'action': 'loop', 'loop', 'playlist'}."""
    if not isinstance(payload, dict) or not isinstance(payload.get('action'), str):
        raise ValueError('A replay change names its action')
    action = payload['action']
    fields = {
        'play': set(),
        'pause': set(),
        'seek': {'time_s'},
        'speed': {'speed'},
        'episode': {'episode'},
        'loop': {'loop', 'playlist'},
    }
    if action not in fields:
        raise ValueError(f'A replay plays, pauses, seeks, sets its speed, its episode or its loop, not {action!r}')
    extra = set(payload) - {'action'} - fields[action]
    if extra:
        raise ValueError(f'{action} takes no {", ".join(sorted(extra))}')
    if action == 'seek':
        t = payload.get('time_s')
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError('A seek names a time in seconds from the start')
        return {'action': 'seek', 'time_s': float(t)}
    if action == 'speed':
        return {'action': 'speed', 'speed': check_speed(payload.get('speed'))}
    if action == 'episode':
        return {'action': 'episode', 'episode': check_episode(payload.get('episode'))}
    if action == 'loop':
        loop, playlist = check_loop(payload.get('loop'), payload.get('playlist'))
        return {'action': 'loop', 'loop': loop, 'playlist': playlist}
    return {'action': action}


def encode(times, positions):
    """An episode's (times, positions) as bytes: a JSON line with their shape, then both as little-endian float64."""
    import numpy as np

    times = np.ascontiguousarray(times, dtype='<f8')
    positions = np.ascontiguousarray(positions, dtype='<f8')
    if times.ndim != 1 or positions.ndim != 2 or len(positions) != len(times):
        raise ValueError('An episode has one time per row of positions')
    head = json.dumps({'frames': len(times), 'joints': positions.shape[1]}).encode() + b'\n'
    return head + times.tobytes() + positions.tobytes()


def decode(data):
    """`encode`'s bytes -> (times, positions), as numpy arrays over those bytes: no parse of every value."""
    import numpy as np

    head, _, body = bytes(data).partition(b'\n')
    shape = json.loads(head)
    frames, joints = int(shape['frames']), int(shape['joints'])
    if frames < 0 or joints < 0 or len(body) != 8 * frames * (1 + joints):
        raise ValueError('The episode came back cut short')
    times = np.frombuffer(body, dtype='<f8', count=frames)
    positions = np.frombuffer(body, dtype='<f8', offset=8 * frames).reshape(frames, joints)
    return times, positions


def encode_many(results):
    """Several episodes' (times, positions), or an error's text in place of one, as bytes: a JSON line with each one's
    shape or error, then each one's `encode` body in turn."""
    import numpy as np

    shapes, bodies = [], []
    for result in results:
        if isinstance(result, str):
            shapes.append({'error': result})
            continue
        times = np.ascontiguousarray(result[0], dtype='<f8')
        positions = np.ascontiguousarray(result[1], dtype='<f8')
        shapes.append({'frames': len(times), 'joints': positions.shape[1] if positions.ndim == 2 else 0})
        bodies.append(times.tobytes() + positions.tobytes())
    return json.dumps({'episodes': shapes}).encode() + b'\n' + b''.join(bodies)


def decode_many(data):
    """`encode_many`'s bytes -> a list of (times, positions) or error texts, in order."""
    import numpy as np

    head, _, body = bytes(data).partition(b'\n')
    out, offset = [], 0
    for shape in json.loads(head)['episodes']:
        if 'error' in shape:
            out.append(str(shape['error']))
            continue
        frames, joints = int(shape['frames']), int(shape['joints'])
        size = 8 * frames * (1 + joints)
        if frames < 0 or joints < 0 or offset + size > len(body):
            raise ValueError('The episodes came back cut short')
        times = np.frombuffer(body, dtype='<f8', count=frames, offset=offset)
        positions = np.frombuffer(body, dtype='<f8', count=frames * joints, offset=offset + 8 * frames)
        out.append((times, positions.reshape(frames, joints)))
        offset += size
    return out


def main(argv=None):
    """`<file> <joint,...>`: the episode's times and those joints' commands on stdout (`encode`); an error on stderr.
    `--many <joint,...> <file>...`: each file's the same way (`encode_many`), an unreadable one as its error."""
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv[:1] == ['--many']:
        names = argv[1].split(',')
        results = []
        for path in argv[2:]:
            try:
                results.append(EpisodeSource.read(path, names))
            except Exception as exc:
                results.append(str(exc) or type(exc).__name__)
        sys.stdout.buffer.write(encode_many(results))
        sys.stdout.buffer.flush()
        return 0
    path, names = argv[:2]
    try:
        times, positions = EpisodeSource.read(path, names.split(','))
    except Exception as exc:
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1
    sys.stdout.buffer.write(encode(times, positions))
    sys.stdout.buffer.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

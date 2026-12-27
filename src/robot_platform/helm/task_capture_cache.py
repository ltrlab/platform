"""Read-only task capture beside Helm's existing whole-robot receiver.

Only this worker opens camera SUB sockets, decodes images and closes episode files.
The control callback publishes one immutable, paired receiver row. No motor or camera
control socket exists here. Same-host publisher clocks are an explicit profile claim.
"""

from collections import deque
from copy import deepcopy
from io import BytesIO
import math
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlparse

from robot_platform.transport.wire import unpack_camera
from robot_platform.data.capture_process import RECORDING_HEALTH, STATUS_TIMEOUT_S
from robot_platform.data.roster import ARM_AXES, HEAD_AXES, HEAD_JOINTS
from robot_platform.data.task_text import clean

CAMERAS = ('left_wrist', 'right_wrist', 'head')
EPISODE_CLOSE_S = 5.0  # A failed episode's partial file closes within this, as a capture's teardown budget.
START_WAIT_S = 1.0  # A start waits this long for samples that line up, then is refused with the reason.


class HeadStale(ValueError):
    """No head pose sample within the head's age bound (head.max_age_s) of an observation's cutoff."""


class CameraLate(ValueError):
    """No set of frames within the cameras' skew bound yet: one camera's newest frame has fallen behind the others'."""


# A frame that finds a camera behind the others waits this many periods past its tick for that camera's next frame.
# The head D435 delivers a frame up to about 85 ms late a few times an hour (its publisher's own age_ms, 2026-12-23,
# with every frame published): its newest frame is then about 150 ms older than the wrists', whose 8 cached frames no
# longer reach back to it, and the episode ended (6 of about 125 episodes that day, the arms holding mid-carry). Two
# periods keep the gap between recorded frames inside the writer's max_source_gap_s; the export still refuses an
# episode whose gap passes its own bound.
CAMERA_WAIT_PERIODS = 2


class AdmissionExpired(ValueError):
    """A receiver sample older than the capture's age bound (max_receiver_age_s) where a frame would be admitted."""


def validate_config(value):
    if not isinstance(value, dict) or value.get('schema') != 1:
        raise ValueError('Task capture needs a schema 1 camera profile')
    roles = value.get('camera_roles')
    if (
        not isinstance(roles, list)
        or len(roles) not in (2, 3)
        or any(not isinstance(role, str) or role not in CAMERAS for role in roles)
        or len(set(roles)) != len(roles)
    ):
        raise ValueError('Task capture requires an explicit list of two or three distinct supported camera_roles')
    cameras = value.get('cameras')
    if not isinstance(cameras, dict) or set(cameras) != set(roles):
        raise ValueError('Camera configuration must match the declared camera_roles exactly')
    result = deepcopy(value)
    for name, camera in cameras.items():
        if not isinstance(camera, dict):
            raise ValueError(f'{name}: camera endpoint, identity and clock are required')
        endpoint = urlparse(camera.get('endpoint', ''))
        if (
            endpoint.scheme != 'tcp'
            or endpoint.hostname not in ('127.0.0.1', 'localhost')
            or endpoint.port is None
            or endpoint.path
            or endpoint.username
        ):
            raise ValueError(f'{name}: live capture runs on the Jetson and requires a loopback camera endpoint')
        if not isinstance(camera.get('camera_id'), str) or not camera['camera_id']:
            raise ValueError(f'{name}: explicit publisher camera_id required')
        if camera.get('timestamp_clock') != 'local_unix':
            raise ValueError(f'{name}: verify publisher timestamps use this Jetson clock before capture')
        if camera.get('timestamp_semantics') != 'host_read_complete':
            raise ValueError(f'{name}: declare the existing publisher host_read_complete timestamp semantics')
    for field, default, high in (
        ('hz', 20.0, 50.0),
        ('max_camera_age_s', 0.2, 0.5),
        ('max_receiver_age_s', 0.03, 0.03),
        ('max_camera_skew_s', 0.02, 0.02),
    ):
        v = value.get(field, default)
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or not 0 < v <= high:
            raise ValueError(f'{field} must be finite and in (0, {high}]')
        result[field] = float(v)
    size = value.get('recording_image_size')
    if size is not None and (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(v) is not int for v in size)
        or not 0 < size[0] <= 1280
        or not 0 < size[1] <= 960
    ):
        raise ValueError('recording_image_size must be [width, height] within 1280x960, or null')
    result['recording_image_size'] = list(size) if size is not None else None
    result['head'] = validate_head(value.get('head'))
    return result


def validate_head(value):
    """The head's pose feed (neck.head_pose.ENDPOINT): every episode frame records the neck's two axes and the head
    camera's pose from it, so a capture without it is refused."""
    if not isinstance(value, dict):
        raise ValueError('Task capture records the head: configure its pose feed (head.endpoint, head.motors)')
    endpoint = urlparse(value.get('endpoint', ''))
    if (
        endpoint.scheme != 'tcp'
        or endpoint.hostname not in ('127.0.0.1', 'localhost')
        or endpoint.port is None
        or endpoint.path
        or endpoint.username
    ):
        raise ValueError('head: the pose feed is local to the Jetson and needs a loopback endpoint')
    motors = value.get('motors')
    if list(motors or ()) != list(HEAD_AXES):
        raise ValueError(f'head: motors must be {list(HEAD_AXES)}, in the order the head service reports them')
    age = value.get('max_age_s', 0.1)
    if isinstance(age, bool) or not isinstance(age, (float, int)) or not math.isfinite(age) or not 0 < age <= 0.1:
        raise ValueError('head.max_age_s must be finite and in (0, 0.1]')
    return {'endpoint': value['endpoint'], 'motors': list(motors), 'max_age_s': float(age)}


class HeadCache:
    """The head's recent samples from its pose feed, on the capture's clock. Each sample is one head service row: the
    two servos' position, velocity, effort and command, the neck's CAD angles and the camera's pose. Like a camera
    frame, a sample is admitted only once received and never restamped."""

    def __init__(self, config):
        self.config = config
        self.samples = deque(maxlen=64)
        self.error = None

    def ingest(self, message, *, received_at, wall_time):
        import json

        try:
            data = json.loads(message)
            if data.get('motors') != self.config['motors']:
                raise ValueError('the head pose feed reports other motors than the capture profile')
            joints = list(data.get('joints') or ())
            if len(joints) != len(HEAD_JOINTS) or set(joints) != set(HEAD_JOINTS):
                raise ValueError(f'the head pose feed needs the {" and ".join(HEAD_JOINTS)} angles')
            samples, raw = data.get('samples') or [], data.get('raw') or []
            if len(samples) != len(raw):
                raise ValueError('the head pose feed rows and their motor readings disagree')
            width = 4 * len(self.config['motors'])
            for sample, row in zip(samples, raw):
                if len(sample) != 1 + len(joints) + 7 or len(row) != width:
                    raise ValueError('a head pose feed row has the wrong width')
                values = [float(v) for v in (*sample, *row)]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError('a head pose feed row is not finite')
                stamp = values[0]
                age = wall_time - stamp
                if not -0.005 <= age <= 1.0:
                    raise ValueError('a head pose sample is stale or in the future')
                if self.samples and stamp <= self.samples[-1]['publisher_time']:
                    continue  # Rows already seen never renew freshness.
                angles = dict(zip(joints, sample[1 : 1 + len(joints)]))
                n = len(self.config['motors'])
                self.samples.append(
                    dict(
                        publisher_time=stamp,
                        sampled_at=received_at - max(age, 0.0),
                        received_at=received_at,
                        q=[row[4 * i] for i in range(n)],
                        qvel=[row[4 * i + 1] for i in range(n)],
                        effort=[row[4 * i + 2] for i in range(n)],
                        qcmd=[row[4 * i + 3] for i in range(n)],
                        angles=[angles[j] for j in HEAD_JOINTS],
                        camera_pose=list(sample[1 + len(joints) :]),
                    )
                )
            self.error = None
            return True
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.error = str(exc)
            return False

    def select(self, cutoff):
        """The newest head sample received by cutoff and within the head's age bound."""
        if self.error:
            raise ValueError(f'head: {self.error}')
        for sample in reversed(self.samples):
            if sample['received_at'] <= cutoff and sample['sampled_at'] <= cutoff:
                if cutoff - sample['sampled_at'] > self.config['max_age_s']:
                    break
                return sample
        raise HeadStale('head: no fresh head pose sample at the observation cutoff (is a live head running?)')

    def status(self, now):
        row = self.samples[-1] if self.samples else None
        age = now - row['sampled_at'] if row else None
        return dict(
            fresh=bool(row and not self.error and 0 <= age <= self.config['max_age_s']),
            age_s=age,
            error=self.error,
            publisher_time=row['publisher_time'] if row else None,
        )


def recording_images(frames, size):
    """Transform only an admitted coherent set; preserve cached RGB and its clocks.

    This is spatial downsampling, not lossless image preservation. The episode
    stores the transformed RGB losslessly; no stored-image intrinsics are known.
    """
    import numpy as np
    import PIL
    from PIL import Image

    images, provenance = {}, {}
    for name, frame in frames.items():
        source = frame['image']
        height, width = source.shape[:2]
        target = tuple(size) if size is not None else (width, height)
        if frame.get('decoded_from') is not None:
            # CameraCache decoded this JPEG at the recording size, so there is nothing left to transform.
            if target != (width, height):
                raise ValueError(f'{name}: frame was decoded for a different recording size')
            images[name] = source
            provenance[name] = {k: v for k, v in frame.items() if k not in ('image', 'decoded_from')}
            provenance[name]['image_transform'] = dict(
                operation='jpeg_dct_scale',
                source_shape=list(frame['decoded_from']),
                stored_shape=list(source.shape),
                algorithm='Pillow.Image.draft',
                pillow_version=PIL.__version__,
                color_order='RGB',
                stored_image_intrinsics=None,
                factor=[frame['decoded_from'][1] // width, frame['decoded_from'][0] // height],
            )
            continue
        if target[0] > width or target[1] > height or target[0] * height != target[1] * width:
            raise ValueError(f'{name}: recording_image_size must downsample without changing aspect ratio')
        changed = target != (width, height)
        integer_reduce = width == target[0] * 2 and height == target[1] * 2
        if changed:
            image = Image.fromarray(source)
            # Exact integer reduction avoids the general BOX filter overhead.
            # Its rounding differs from BOX, so record the actual algorithm.
            image = image.reduce(2) if integer_reduce else image.resize(target, getattr(Image, 'Resampling', Image).BOX)
            images[name] = np.asarray(image).copy()
        else:
            images[name] = source
        provenance[name] = {k: v for k, v in frame.items() if k != 'image'}
        provenance[name]['image_transform'] = dict(
            operation='integer_reduce' if integer_reduce else 'resize' if changed else 'identity',
            source_shape=list(source.shape),
            stored_shape=list(images[name].shape),
            algorithm='Pillow.Image.reduce' if integer_reduce else 'Pillow.BOX' if changed else 'identity',
            pillow_version=PIL.__version__,
            color_order='RGB',
            stored_image_intrinsics=None,
        )
        if integer_reduce:
            provenance[name]['image_transform']['factor'] = [2, 2]
    return images, provenance


def skew_error(candidates, bound):
    """Why no coherent set exists, naming a camera whose newest frame fell behind the others' (stalling, or dropping
    off USB: the left wrist 6 s into an episode on 2026-11-08 gave only the bound). `candidates`: each camera's fresh
    frames, newest first."""
    newest = {name: rows[0]['sampled_at'] for name, rows in candidates.items()}
    behind = min(newest, key=newest.get)
    lag = max(newest.values()) - newest[behind]
    reason = 'camera publisher timestamp skew exceeds the capture profile'
    if lag > bound:
        return (
            f"{reason}: {behind}'s newest frame is {lag * 1000:.0f} ms older than the others' (stalling, or off USB?)"
        )
    return f'{reason}: no frame from each camera within {bound * 1000:.0f} ms of the others'


class CameraCache:
    """Bounded decoded camera history; duplicate publisher stamps never renew freshness."""

    def __init__(self, config):
        self.config = validate_config(config)
        self.roles = tuple(self.config['camera_roles'])
        self.frames = {name: deque(maxlen=8) for name in self.roles}
        self.errors = {}
        self.sequence = 0

    def ingest(self, name, parts, *, received_at, wall_time, mapped_at=None):
        import numpy as np
        from PIL import Image

        try:
            msg = unpack_camera(parts)
            expected = self.config['cameras'][name]
            if msg.get('camera_id') != expected['camera_id']:
                raise ValueError('publisher camera_id does not match the configured role')
            stamp = msg.get('timestamp')
            if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
                raise ValueError('publisher timestamp is missing or invalid')
            age = wall_time - stamp
            if not 0 <= age <= self.config['max_camera_age_s']:
                raise ValueError('publisher timestamp is stale or in the future')
            previous = self.frames[name][-1] if self.frames[name] else None
            if previous and stamp == previous['publisher_time']:
                return False
            if previous and stamp < previous['publisher_time']:
                raise ValueError('publisher clock moved backwards; restart capture after checking its clock')
            rotation = msg.get('image_rotation_deg')
            if rotation is not None and (type(rotation) is not int or rotation not in (0, 180)):
                raise ValueError('publisher image_rotation_deg must be 0 or 180 when supplied')
            color = msg.get('color') or {}
            raw = color.get('data_bytes')
            if color.get('format') != 'jpeg' or not isinstance(raw, bytes) or not 0 < len(raw) <= 16 * 1024 * 1024:
                raise ValueError('camera needs a bounded JPEG payload')
            size = self.config['recording_image_size']
            with Image.open(BytesIO(raw)) as image:
                if image.size != (color.get('width'), color.get('height')):
                    raise ValueError('JPEG dimensions disagree with the camera header')
                if image.width * image.height > 4096 * 4096:
                    raise ValueError('camera image exceeds the capture size bound')
                source_shape = [image.height, image.width, 3]
                # Recording keeps only the configured size, so a JPEG of exactly twice that size is decoded straight
                # to it (the decoder's DCT scaling): a quarter of the decoding, and no resize left between pairing a
                # receiver sample and admitting the frame. Decoding full frames and reducing the recorded triplet
                # inside the 30 ms receiver bound failed every live recording within seconds (2026-10-19).
                if size is not None and image.size == (2 * size[0], 2 * size[1]):
                    image.draft('RGB', tuple(size))
                rgb = np.asarray(image.convert('RGB')).copy()
            rgb.setflags(write=False)
            self.sequence += 1
            frame = dict(
                image=rgb,
                publisher_time=float(stamp),
                sampled_at=received_at - age,
                received_at=received_at,
                mapping_uncertainty_s=max(0.0, (mapped_at or received_at) - received_at),
                receive_id=self.sequence,
                publisher_frame_number=msg.get('frame_number'),
                image_rotation_deg=rotation,
                timestamp_semantics=expected['timestamp_semantics'],
                exposure_time_known=False,
            )
            if list(rgb.shape) != source_shape:
                frame['decoded_from'] = source_shape  # The JPEG's own shape, before the decoder scaled it.
            self.frames[name].append(frame)
            self.errors.pop(name, None)
            return True
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.errors[name] = str(exc)
            return False

    def select(self, cutoff):
        """Newest coherent set already received by cutoff, within the existing age/skew limits.

        Publishers need not run at the same rate. The most recent wrist frame can
        be too new for the head even when a valid wrist frame is in bounded history.
        Never wait, synthesize a frame or move a timestamp to make a set admissible.
        """
        candidates = {}
        for name in self.roles:
            if name in self.errors:
                raise ValueError(f'{name}: {self.errors[name]}')
            candidates[name] = sorted(
                (
                    f
                    for f in self.frames[name]
                    if f['received_at'] <= cutoff and 0 <= cutoff - f['sampled_at'] <= self.config['max_camera_age_s']
                ),
                key=lambda f: f['sampled_at'],
                reverse=True,
            )
            if not candidates[name]:
                raise ValueError(f'{name}: no fresh camera frame available at the observation cutoff')
        # Descending lower edges maximize the oldest timestamp in the chosen set;
        # each role then takes its newest frame inside that window. At most 24
        # bounded windows are examined for the supported three-camera roster.
        lower_edges = sorted({f['sampled_at'] for rows in candidates.values() for f in rows}, reverse=True)
        for lower in lower_edges:
            chosen = {
                name: next((f for f in rows if 0 <= f['sampled_at'] - lower <= self.config['max_camera_skew_s']), None)
                for name, rows in candidates.items()
            }
            if all(chosen.values()):
                return chosen
        raise CameraLate(skew_error(candidates, self.config['max_camera_skew_s']))

    def status(self, now):
        result = {}
        for name in self.roles:
            row = self.frames[name][-1] if self.frames[name] else None
            age = now - row['sampled_at'] if row else None
            result[name] = dict(
                fresh=bool(row and name not in self.errors and 0 <= age <= self.config['max_camera_age_s']),
                age_s=age,
                error=self.errors.get(name),
                publisher_time=row['publisher_time'] if row else None,
                image_rotation_deg=row['image_rotation_deg'] if row else None,
                receive_id=row['receive_id'] if row else None,
            )
        return result


def paired_receiver_sample(result, rows, names, config, *, dropped=0, started_at, received_at):
    """Bounded scalar snapshot shared by the thread worker and its process adapter."""
    try:
        if not rows or started_at is None:
            return
        if (
            type(started_at) not in (int, float)
            or type(received_at) not in (int, float)
            or not math.isfinite(started_at)
            or not math.isfinite(received_at)
            or received_at < started_at
        ):
            raise ValueError('Receiver exchange timestamps are invalid')
        status = result.get('status') or {}
        feedback = result.get('feedback') or []
        if (
            dropped
            or len(feedback) != len(names)
            or status.get('set_aside')
            or tuple(status.get('joint_names', ())) != names
            or any(f.get('fault') is True for f in feedback)
        ):
            raise ValueError('Receiver capture lost rows or a required motor is unavailable')
        now_ms = status['now_ms']
        if type(now_ms) not in (int, float) or not math.isfinite(now_ms) or now_ms < 0 or now_ms != math.floor(now_ms):
            raise ValueError('Receiver status clock must be a finite nonnegative integer millisecond')
        # Rust status floors elapsed milliseconds; its later recorder sample retains
        # fractions. Admit only the same half-open bucket, and use its upper bound
        # for every age/cutoff calculation rather than adding grace to the timeout.
        status_upper_ms = now_ms + 1
        max_age_ms = config['max_receiver_age_s'] * 1000
        stamps = [f['sampled_at_ms'] for f in feedback]
        if any(
            type(stamp) not in (int, float)
            or not math.isfinite(stamp)
            or not 0 <= stamp <= now_ms
            or status_upper_ms - stamp > max_age_ms
            for stamp in stamps
        ):
            raise ValueError('Required motor feedback is stale or in the future')
        row = rows[-1]
        if (
            type(row[0]) not in (int, float)
            or not math.isfinite(row[0])
            or not 0 <= row[0] < status_upper_ms
            or status_upper_ms - row[0] > max_age_ms
        ):
            raise ValueError('Receiver recorder row is stale or in the future')
        # The receiver's recorder row: its ms, then per joint the measured position, velocity and effort (N m) and the
        # emitted command (control.servo_sweep.recorder_columns).
        n = len(names)
        q, qcmd = tuple(row[1 + 4 * i] for i in range(n)), tuple(row[4 + 4 * i] for i in range(n))
        qvel, effort = tuple(row[2 + 4 * i] for i in range(n)), tuple(row[3 + 4 * i] for i in range(n))
        if not all(math.isfinite(v) for v in q + qcmd):
            raise ValueError('Receiver positions or emitted commands are not finite')
        if not all(math.isfinite(v) for v in qvel + effort):
            raise ValueError('Receiver velocities or efforts are not finite')
        sampled_ms = min(row[0], *stamps)
        cutoff = started_at - (status_upper_ms - sampled_ms) / 1000
        rpc_round_trip_s = received_at - started_at
        return dict(
            q=q,
            qcmd=qcmd,
            qvel=qvel,
            effort=effort,
            source_time=cutoff,
            received_at=received_at,
            receiver_ms=row[0],
            receiver_feedback_ms=stamps,
            receiver_status_ms=now_ms,
            receiver_status_upper_ms=status_upper_ms,
            status_clock_quantization_s=0.001,
            rpc_round_trip_s=rpc_round_trip_s,
            clock_uncertainty_s=rpc_round_trip_s + 0.001,
            error=None,
            command_valid=result.get('hardware_enabled') is True and status.get('state') in ('holding', 'executing'),
            hardware_enabled=result.get('hardware_enabled'),
            receiver_state=status.get('state'),
        )
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return dict(error=str(exc), received_at=received_at)


def start_task(action, payload):
    """The task a start names ({'language_instruction': the operator's words}, data.task_text), tidied; '' for none.
    Only a start names one: any other payload is refused."""
    if not payload:
        return ''
    if action != 'start_record' or not isinstance(payload, dict) or set(payload) != {'language_instruction'}:
        raise ValueError('Only a start of recording names its task ({"language_instruction": text})')
    return clean(payload['language_instruction'])

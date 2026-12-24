"""A language-conditioned policy served over LAN (SmolVLA, Isaac GR00T, LeRobot) and driven from Minerva.

Minerva's Jetson Orin Nano (8 GB) runs the guarded receiver, camera cache and policy worker locally, while heavy
vision-language-action models (SmolVLA first, then Isaac GR00T) run on a LAN GPU machine (such as a 10 GB RTX 3080).
Both models speak this one ZeroMQ + MessagePack wire protocol, so Minerva switches models or tasks without changing
robot-side control or safety code.

1. Start the LAN policy server on the GPU machine:

    python -m robot_platform.data.remote_policy serve --bind tcp://0.0.0.0:5580 \\
        --backend smolvla --model <pretrained_model dir> [--dtype bfloat16] [--device cuda:0]

   or for NVIDIA Isaac GR00T (in-process checkpoint, or proxying to an Isaac-GR00T inference_service):

    python -m robot_platform.data.remote_policy serve --bind tcp://0.0.0.0:5580 \\
        --backend groot --model <groot checkpoint dir> [--embodiment-tag new_embodiment]

2. Write a policy directory for Minerva (`~/minerva/policies/<name>/minerva_policy.json`):

    python -m robot_platform.data.remote_policy write-config policies/smolvla-handoff \\
        --endpoint tcp://<server-address>:5580 --policy-type smolvla --joints left,right \\
        --task "Pick up the cube with the left hand, hand it to the right hand, and put it in the box."

3. Check latency and chunk shape before opening Helm:

    python -m robot_platform.data.remote_policy ping policies/smolvla-handoff
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

from robot_platform.data.lerobot_export import ExportError, TASK, clean_task, modality_slices, resolve_joints
from robot_platform.transport.wire import pack_msg, unpack_msg

KIND = 'minerva_remote_policy'
WIRE_SCHEMA = 1
ENCODINGS = ('jpeg', 'raw')
DEFAULT_CAMERAS = ('left_wrist', 'right_wrist', 'head')
DEFAULT_IMAGE_CHW = (3, 240, 320)
DEFAULT_TIMEOUT_MS = 800  # Below PolicySource.max_age_s (1.0 s), so a stalled network holds safely.
# How long an answer is followed before the next is asked for, as the training PC's own packages say
# (training.steps.REPLAN_S). Asked again at once, a policy that learned to wait a moment waits for ever, and each new
# answer replaces the last before its 0.2 s crossfade is over.
DEFAULT_REPLAN_S = 0.7
REPLAN_LIMIT_S = 1.0  # Helm follows no chunk older than this (teleop.policy_source, max_age_s).


def validate_endpoint(endpoint):
    """Require an explicit `tcp://<host>:<port>` ZeroMQ endpoint."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError('A remote policy needs a tcp://<host>:<port> endpoint')
    parsed = urlparse(endpoint.strip())
    if (
        parsed.scheme != 'tcp'
        or not parsed.hostname
        or parsed.port is None
        or not (1 <= parsed.port <= 65535)
        or parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
        or parsed.username
    ):
        raise ValueError(f'Invalid remote policy endpoint {endpoint!r}; expected tcp://<host>:<port>')
    return endpoint.strip()


def validate_meta(meta):
    """Validate a `minerva_policy.json` describing a LAN remote policy."""
    if not isinstance(meta, dict) or meta.get('kind') != KIND or meta.get('schema') != 1:
        raise ValueError('Not a Minerva remote policy (minerva_policy.json)')
    endpoint = validate_endpoint(meta.get('endpoint'))
    policy_type = meta.get('policy_type')
    if not isinstance(policy_type, str) or not policy_type.strip():
        raise ValueError('A remote policy names its policy_type (e.g. smolvla or groot)')
    joints, roles, shape = meta.get('joints'), meta.get('camera_roles'), meta.get('image_shape_chw')
    fps = meta.get('fps')
    if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
        raise ValueError('A remote policy names the joints it drives')
    if len(set(joints)) != len(joints):
        raise ValueError('A remote policy names each joint once')
    if not isinstance(roles, list) or not all(isinstance(r, str) and r for r in roles) or len(set(roles)) != len(roles):
        raise ValueError('A remote policy names its cameras once each')
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[0] != 3
        or not all(type(v) is int and v > 0 for v in shape)
    ):
        raise ValueError('A remote policy takes RGB images of one size (3, H, W)')
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('A remote policy says its chunk rate (fps)')
    encoding = meta.get('image_encoding', 'jpeg')
    if encoding not in ENCODINGS:
        raise ValueError(f'image_encoding must be one of {ENCODINGS}')
    quality = meta.get('jpeg_quality', 90)
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError('jpeg_quality must be an integer in 1..100')
    timeout_ms = meta.get('timeout_ms', DEFAULT_TIMEOUT_MS)
    if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or not 0 < timeout_ms <= 10000:
        raise ValueError('timeout_ms must be in (0, 10000]')
    replan = meta.get('replan_s', DEFAULT_REPLAN_S)
    if type(replan) not in (int, float) or not 0 <= replan < REPLAN_LIMIT_S:
        raise ValueError(f'replan_s must be at least 0 and under {REPLAN_LIMIT_S:g} s')
    try:
        task = clean_task(meta.get('task', ''))
    except ExportError as exc:
        raise ValueError(str(exc)) from None
    normalized = dict(meta)
    normalized.update(
        endpoint=endpoint,
        policy_type=policy_type.strip(),
        fps=float(fps),
        image_encoding=encoding,
        jpeg_quality=quality,
        timeout_ms=int(round(timeout_ms)),
        replan_s=float(replan),
        task=task,
    )
    return normalized


def encode_images(frames, shape, encoding='jpeg', jpeg_quality=90):
    """Encode `(H, W, 3)` uint8 frames into wire payloads matching `encoding`."""
    import numpy as np

    if encoding == 'raw':
        return [np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames]
    from PIL import Image

    payloads = []
    for frame in frames:
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.shape != shape:
            raise ValueError(f'Expected {shape} RGB frame, got {arr.shape}')
        buf = BytesIO()
        Image.fromarray(arr).save(buf, format='JPEG', quality=jpeg_quality)
        payloads.append(buf.getvalue())
    return payloads


def decode_images(payloads, roles, shape, encoding):
    """Decode wire image payloads back into `{role: (H, W, 3) uint8}`."""
    import numpy as np

    if len(payloads) != len(roles):
        raise ValueError(f'Expected {len(roles)} camera frames, received {len(payloads)}')
    h, w, c = (int(v) for v in shape)
    if c != 3 or h <= 0 or w <= 0 or h * w > 4096 * 4096:
        raise ValueError(f'Invalid image_shape {shape}')
    images = {}
    if encoding == 'raw':
        expected = h * w * 3
        for role, raw in zip(roles, payloads):
            if not isinstance(raw, (bytes, bytearray)) or len(raw) != expected:
                raise ValueError(f'{role}: expected {expected} raw RGB bytes, got {len(raw) if raw is not None else 0}')
            images[role] = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
        return images
    if encoding != 'jpeg':
        raise ValueError(f'Unsupported image_encoding {encoding!r}')
    from PIL import Image

    for role, raw in zip(roles, payloads):
        if not isinstance(raw, (bytes, bytearray)) or not (0 < len(raw) <= 16 * 1024 * 1024):
            raise ValueError(f'{role}: invalid JPEG payload')
        with Image.open(BytesIO(raw)) as img:
            rgb = np.asarray(img.convert('RGB'), dtype=np.uint8).copy()
        if rgb.shape != (h, w, 3):
            raise ValueError(f'{role}: decoded JPEG shape {rgb.shape} != expected {(h, w, 3)}')
        images[role] = rgb
    return images


def pack_request(
    state,
    frames,
    *,
    joints,
    camera_roles,
    image_shape,
    task='',
    image_encoding='jpeg',
    jpeg_quality=90,
    reset=False,
    step=0,
):
    """Pack one observation into multipart frames `[msgpack_header, image_0, ...]`."""
    import numpy as np

    q = np.asarray(state, dtype=np.float32)
    if q.ndim != 1 or len(q) != len(joints) or not np.all(np.isfinite(q)):
        raise ValueError(f'Expected finite ({len(joints)},) state vector')
    slices = modality_slices(joints)
    header = {
        'schema': WIRE_SCHEMA,
        'op': 'infer',
        'joints': list(joints),
        'state': q.tolist(),
        'modality_state': {group: q[start:end].tolist() for group, start, end in slices},
        'camera_roles': list(camera_roles),
        'image_shape': list(image_shape),
        'image_encoding': image_encoding,
        'task': clean_task(task),
        'reset': bool(reset),
        'step': int(step),
    }
    bodies = encode_images(frames, tuple(image_shape), encoding=image_encoding, jpeg_quality=jpeg_quality)
    return [pack_msg(header), *bodies]


def unpack_reply(parts, joint_count):
    """Unpack a server reply `[msgpack_header, float32_chunk_bytes?]` into `(chunk, meta)`."""
    import numpy as np

    if not parts:
        raise RuntimeError('Empty reply from remote policy server')
    header = unpack_msg(parts[0])
    if not isinstance(header, dict):
        raise RuntimeError('Malformed reply header from remote policy server')
    if not header.get('ok'):
        raise RuntimeError(str(header.get('error') or 'Remote policy server refused the request'))
    shape = header.get('shape')
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or type(shape[0]) is not int
        or type(shape[1]) is not int
        or shape[0] < 1
        or shape[1] != joint_count
    ):
        raise ValueError(f'Remote policy answered shape {shape}, expected (rows, {joint_count})')
    if len(parts) < 2:
        raise ValueError('Remote policy reply is missing its action chunk payload')
    raw = parts[1]
    expected = shape[0] * shape[1] * 4
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != expected:
        raise ValueError(f'Remote policy chunk byte length {len(raw) if raw is not None else 0} != {expected}')
    chunk = np.frombuffer(raw, dtype='<f4').reshape((shape[0], shape[1])).astype(np.float64)
    if not np.all(np.isfinite(chunk)):
        raise ValueError('Remote policy returned non-finite joint commands')
    return chunk, header


class ZmqPolicyClient:
    """Self-healing ZeroMQ REQ transport: recreates its socket after any timeout so the worker never wedges."""

    def __init__(self, endpoint, *, timeout_ms=DEFAULT_TIMEOUT_MS, context=None):
        self.endpoint = validate_endpoint(endpoint)
        self.timeout_ms = int(timeout_ms)
        self._owns_context = context is None
        self._context = context
        self._socket = None

    def _open(self):
        import zmq

        if self._context is None:
            self._context = zmq.Context()
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        self._socket = socket
        return socket

    def _reset_socket(self):
        if self._socket is not None:
            try:
                self._socket.close(0)
            except Exception:
                pass
            self._socket = None

    def request(self, parts):
        import zmq

        socket = self._socket or self._open()
        try:
            socket.send_multipart(parts)
            return socket.recv_multipart()
        except zmq.Again as exc:
            self._reset_socket()
            raise TimeoutError(
                f'Remote policy server at {self.endpoint} did not answer within {self.timeout_ms} ms'
            ) from exc
        except zmq.ZMQError as exc:
            self._reset_socket()
            raise RuntimeError(f'Remote policy transport error ({self.endpoint}): {exc}') from exc

    def close(self):
        self._reset_socket()
        if self._owns_context and self._context is not None:
            try:
                self._context.term()
            except Exception:
                pass
            self._context = None


class RemotePolicy:
    """Robot-side policy adapter for Helm's PolicyWorker and the simulation evaluation runner."""

    def __init__(self, path, *, task=None, warmup=1, transport=None):
        import numpy as np

        self.path = Path(path)
        self.meta = validate_meta(json.loads((self.path / 'minerva_policy.json').read_text(encoding='utf-8')))
        self.joints = tuple(self.meta['joints'])
        self.camera_roles = tuple(self.meta['camera_roles'])
        self.action_dt = 1.0 / float(self.meta['fps'])
        self.replan_s = self.meta['replan_s']
        self.image_shape = tuple(self.meta['image_shape_chw'][1:]) + (3,)
        self.image_encoding = self.meta['image_encoding']
        self.jpeg_quality = self.meta['jpeg_quality']
        self.endpoint = self.meta['endpoint']
        self.default_task = self.meta['task']
        self.task = clean_task(task) if task is not None else self.default_task
        self.name = f'remote:{self.meta["policy_type"]}:{self.path.name}'
        self._transport = transport or ZmqPolicyClient(self.endpoint, timeout_ms=self.meta['timeout_ms'])
        self._to_policy = self._to_receiver = None
        self._needs_reset = True
        self._step = 0
        self.last_server_ms = None
        blank = np.zeros(self.image_shape, dtype=np.uint8)
        for _ in range(max(0, int(warmup))):
            self._infer(np.zeros(len(self.joints), dtype=np.float32), [blank] * len(self.camera_roles), self.task)
        self._needs_reset = True
        self._step = 0

    def _infer(self, state, frames, task):
        parts = pack_request(
            state,
            frames,
            joints=self.joints,
            camera_roles=self.camera_roles,
            image_shape=self.image_shape,
            task=task,
            image_encoding=self.image_encoding,
            jpeg_quality=self.jpeg_quality,
            reset=self._needs_reset,
            step=self._step,
        )
        reply = self._transport.request(parts)
        chunk, header = unpack_reply(reply, len(self.joints))
        self._needs_reset = False
        self._step += 1
        self.last_server_ms = header.get('server_ms')
        return chunk

    def set_task(self, task):
        """Switch the active language task instruction; resets episode step tracking for the next query."""
        try:
            cleaned = clean_task(task)
        except ExportError as exc:
            raise ValueError(str(exc)) from None
        self.task = cleaned or self.default_task
        self._needs_reset = True
        self._step = 0
        return self.task

    def reset(self, context):
        """Match the receiver's joints by name (refusing any other set) and take any session task override."""
        names = tuple(context.joint_names)
        if len(set(names)) != len(names) or set(names) != set(self.joints):
            raise ValueError(
                f'The policy was configured for the joints {list(self.joints)}, '
                f"not this receiver's {list(context.joint_names)}"
            )
        self._to_policy = [names.index(joint) for joint in self.joints]
        self._to_receiver = [self.joints.index(name) for name in names]
        context_task = getattr(context, 'task', None)
        if context_task is not None:
            self.set_task(context_task)
        else:
            self._needs_reset = True
            self._step = 0

    def __call__(self, observation):
        import numpy as np

        images = observation.get('images') or {}
        frames = []
        for role in self.camera_roles:
            image = images.get(role)
            if image is None:
                raise ValueError(f'The policy needs the {role} camera')
            image = np.asarray(image)
            if image.shape != self.image_shape or image.dtype != np.uint8:
                raise ValueError(
                    f'The {role} camera gave {image.shape} {image.dtype}, the policy takes '
                    f'{self.image_shape} uint8 as the recording stores them'
                )
            frames.append(image)
        q = np.asarray(observation['q'], dtype=np.float64)
        if q.shape != (len(self.joints),) or not np.all(np.isfinite(q)):
            raise ValueError("The policy needs every joint's measured position")
        if self._to_policy is not None:
            q = q[self._to_policy]
        obs_task = observation.get('task')
        if obs_task is not None:
            try:
                cleaned = clean_task(obs_task)
            except ExportError as exc:
                raise ValueError(str(exc)) from None
            active_task = cleaned or self.task
        else:
            active_task = self.task
        chunk = self._infer(q, frames, active_task)
        return chunk if self._to_receiver is None else chunk[:, self._to_receiver]

    def describe(self):
        return {
            'kind': 'remote LAN policy',
            'path': str(self.path),
            'endpoint': self.endpoint,
            'policy_type': self.meta['policy_type'],
            'fps': self.meta['fps'],
            'joints': list(self.joints),
            'camera_roles': list(self.camera_roles),
            'image_shape_chw': list(self.meta['image_shape_chw']),
            'image_encoding': self.image_encoding,
            'timeout_ms': self.meta['timeout_ms'],
            'replan_s': self.replan_s,
            'task': self.task,
        }

    def close(self):
        self._transport.close()


# -- LAN server & model backends (run on the GPU machine, e.g. 10 GB RTX 3080) ----------------------------------------


class HoldStillBackend:
    """Zero-dependency LAN smoke backend: repeats the incoming joint state as an action chunk."""

    def __init__(self, *, chunk_size=15):
        self.chunk_size = max(1, int(chunk_size))

    def __call__(self, state, images, *, task='', joints=(), modality_state=None, reset=False):
        import numpy as np

        _ = (images, task, joints, modality_state, reset)
        q = np.asarray(state, dtype=np.float32)
        return np.tile(q[None, :], (self.chunk_size, 1))


class SmolVlaBackend:
    """Serve a Hugging Face LeRobot policy (SmolVLA, ACT, Diffusion, etc.) returning full unnormalized action chunks.

    Supports both modern LeRobot (`lerobot.policies.*` with `make_pre_post_processors` and `predict_action_chunk`)
    and earlier LeRobot revisions (`lerobot.common.policies.*` with `normalize_inputs` / `unnormalize_outputs`).
    """

    def __init__(self, model_path, *, device=None, dtype='bfloat16', policy_type=None):
        import torch

        self._torch = torch
        self.model_path = str(model_path)
        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.dtype = {
            'bfloat16': torch.bfloat16,
            'float16': torch.float16,
            'float32': torch.float32,
        }.get(dtype)
        if self.dtype is None:
            raise ValueError("dtype must be 'bfloat16', 'float16' or 'float32'")
        if self.device.type == 'cpu' and self.dtype == torch.float16:
            self.dtype = torch.float32
        self.policy, self.preprocess, self.postprocess = self._load(policy_type)

    def _load(self, policy_type):
        ckpt = Path(self.model_path)
        detected = policy_type
        if detected is None and (ckpt / 'config.json').is_file():
            cfg = json.loads((ckpt / 'config.json').read_text(encoding='utf-8'))
            detected = cfg.get('type') or cfg.get('policy_type')
        detected = (detected or 'smolvla').lower()
        cls = self._resolve_policy_class(detected)
        policy = cls.from_pretrained(self.model_path).to(self.device).eval()
        preprocess = postprocess = None
        try:
            from lerobot.policies.factory import make_pre_post_processors

            preprocess, postprocess = make_pre_post_processors(
                policy.config,
                self.model_path,
                preprocessor_overrides={'device_processor': {'device': str(self.device)}},
            )
        except ImportError:
            pass
        return policy, preprocess, postprocess

    @staticmethod
    def _resolve_policy_class(policy_type):
        import importlib

        candidates = {
            'smolvla': (
                ('lerobot.policies.smolvla.modeling_smolvla', 'SmolVLAPolicy'),
                ('lerobot.common.policies.smolvla.modeling_smolvla', 'SmolVLAPolicy'),
            ),
            'act': (
                ('lerobot.policies.act.modeling_act', 'ACTPolicy'),
                ('lerobot.common.policies.act.modeling_act', 'ACTPolicy'),
            ),
            'diffusion': (
                ('lerobot.policies.diffusion.modeling_diffusion', 'DiffusionPolicy'),
                ('lerobot.common.policies.diffusion.modeling_diffusion', 'DiffusionPolicy'),
            ),
            'pi0': (
                ('lerobot.policies.pi0.modeling_pi0', 'PI0Policy'),
                ('lerobot.common.policies.pi0.modeling_pi0', 'PI0Policy'),
            ),
        }.get(policy_type, ())
        for module_name, attr in candidates:
            try:
                return getattr(importlib.import_module(module_name), attr)
            except ImportError:
                continue
        raise ImportError(
            f'Could not import a LeRobot policy class for {policy_type!r}. '
            'Install lerobot (with smolvla extras) in the server environment.'
        )

    def __call__(self, state, images, *, task='', joints=(), modality_state=None, reset=False):
        import numpy as np

        _ = (joints, modality_state)
        torch = self._torch
        if reset and hasattr(self.policy, 'reset'):
            self.policy.reset()
        batch = {
            'observation.state': torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device)[None],
            'task': [task or TASK],
        }
        for role, image in images.items():
            tensor = (
                torch.as_tensor(np.ascontiguousarray(image), device=self.device)
                .permute(2, 0, 1)[None]
                .float()
                .div_(255.0)
            )
            batch[f'observation.images.{role}'] = tensor
        use_autocast = self.device.type == 'cuda' and self.dtype in (torch.bfloat16, torch.float16)
        with (
            torch.inference_mode(),
            torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_autocast),
        ):
            if self.preprocess is not None:
                processed = self.preprocess(batch)
            elif hasattr(self.policy, 'normalize_inputs'):
                processed = dict(self.policy.normalize_inputs(batch))
            else:
                processed = batch
            if hasattr(self.policy, 'predict_action_chunk'):
                chunk = self.policy.predict_action_chunk(processed)
            elif hasattr(self.policy, 'model') and hasattr(self.policy, 'unnormalize_outputs'):
                image_keys = [f'observation.images.{role}' for role in images]
                if image_keys:
                    processed['observation.images'] = [processed[k] for k in image_keys]
                chunk = self.policy.model(processed)[0]
            else:
                single = self.policy.select_action(processed)
                chunk = single.unsqueeze(1) if single.ndim == 2 else single
            if self.postprocess is not None:
                chunk = self._unnormalize_chunk(chunk)
            elif hasattr(self.policy, 'unnormalize_outputs'):
                chunk = self.policy.unnormalize_outputs({'action': chunk})['action']
        arr = chunk[0].detach().float().cpu().numpy() if chunk.ndim == 3 else chunk.detach().float().cpu().numpy()
        return np.asarray(arr, dtype=np.float32)

    def _unnormalize_chunk(self, chunk):
        torch = self._torch
        try:
            out = self.postprocess(chunk)
            if isinstance(out, dict):
                out = out['action']
            if out.shape == chunk.shape:
                return out
        except Exception:
            pass
        # Fallback if postprocess expects 2-D `(B, action_dim)` steps instead of 3-D `(B, H, action_dim)`.
        steps = []
        for index in range(chunk.shape[1]):
            step = self.postprocess(chunk[:, index, :])
            if isinstance(step, dict):
                step = step['action']
            steps.append(step)
        return torch.stack(steps, dim=1)


def assemble_groot_observation(state, images, joints, task):
    """Build an Isaac-GR00T observation dictionary from Minerva's flat state, RGB frames and task text."""
    import numpy as np

    q = np.asarray(state, dtype=np.float32)
    obs = {f'video.{role}': np.asarray(image, dtype=np.uint8)[None, ...] for role, image in images.items()}
    for group, start, end in modality_slices(joints):
        obs[f'state.{group}'] = q[start:end][None, :]
    obs['annotation.human.action.task_description'] = [task or TASK]
    return obs


def extract_groot_chunk(raw_action, joints):
    """Reassemble Isaac-GR00T's `action.<group>` slices into a flat `(chunk_len, len(joints))` float32 array."""
    import numpy as np

    if isinstance(raw_action, tuple):  # GR00T N1.6+ returns (action_dict, info).
        raw_action = raw_action[0]
    if not isinstance(raw_action, dict):
        raise ValueError(f'Expected dict of action modalities from GR00T, got {type(raw_action).__name__}')
    slices = modality_slices(joints)
    columns = []
    horizon = None
    for group, start, end in slices:
        key = f'action.{group}' if f'action.{group}' in raw_action else group
        if key not in raw_action:
            raise ValueError(f'GR00T output is missing modality {f"action.{group}"!r} (got {sorted(raw_action)})')
        part = np.asarray(raw_action[key], dtype=np.float32)
        if part.ndim == 3 and part.shape[0] == 1:
            part = part[0]
        elif part.ndim == 1:
            part = part[:, None] if end - start == 1 else part[None, :]
        if part.ndim != 2 or part.shape[1] != end - start:
            raise ValueError(f'GR00T modality {key!r} has shape {part.shape}, expected (H, {end - start})')
        if horizon is None:
            horizon = part.shape[0]
        elif part.shape[0] != horizon:
            raise ValueError(f'GR00T modality {key!r} horizon {part.shape[0]} != {horizon}')
        columns.append(part)
    return np.concatenate(columns, axis=1)


class GrootBackend:
    """Serve NVIDIA Isaac GR00T either in-process (`--model`) or by proxying to `RobotInferenceClient`."""

    def __init__(
        self,
        model_path=None,
        *,
        embodiment_tag='new_embodiment',
        denoising_steps=4,
        device=None,
        joints=None,
        camera_roles=DEFAULT_CAMERAS,
        groot_host=None,
        groot_port=5555,
    ):
        self._policy = None
        if groot_host:
            from gr00t.eval.service import RobotInferenceClient

            self._policy = RobotInferenceClient(host=groot_host, port=int(groot_port))
            return
        if not model_path:
            raise ValueError('GrootBackend needs either --model <checkpoint> or --groot-host <host>')
        import torch
        from gr00t.data.dataset import ModalityConfig
        from gr00t.model.policy import Gr00tPolicy

        resolved_joints = resolve_joints(joints or 'left,right')
        slices = [group for group, _s, _e in modality_slices(resolved_joints)]
        modality_config = {
            'video': ModalityConfig(delta_indices=[0], modality_keys=[f'video.{r}' for r in camera_roles]),
            'state': ModalityConfig(delta_indices=[0], modality_keys=[f'state.{g}' for g in slices]),
            'action': ModalityConfig(delta_indices=list(range(16)), modality_keys=[f'action.{g}' for g in slices]),
            'language': ModalityConfig(delta_indices=[0], modality_keys=['annotation.human.action.task_description']),
        }
        self._policy = Gr00tPolicy(
            model_path=str(model_path),
            modality_config=modality_config,
            modality_transform=None,
            embodiment_tag=embodiment_tag,
            denoising_steps=int(denoising_steps),
            device=device or ('cuda' if torch.cuda.is_available() else 'cpu'),
        )

    def __call__(self, state, images, *, task='', joints=(), modality_state=None, reset=False):
        _ = (modality_state, reset)
        obs = assemble_groot_observation(state, images, joints, task)
        raw = self._policy.get_action(obs)
        return extract_groot_chunk(raw, joints)


class RemotePolicyServer:
    """ZeroMQ REP server answering `RemotePolicy` requests using any callable `backend`."""

    def __init__(self, backend):
        self.backend = backend

    def handle_frames(self, parts):
        """Process one multipart request and return the multipart reply; never raises."""
        import numpy as np

        started = time.perf_counter()
        try:
            if not parts:
                raise ValueError('Empty request')
            header = unpack_msg(parts[0])
            if not isinstance(header, dict) or header.get('schema') != WIRE_SCHEMA:
                raise ValueError(
                    f'Unsupported wire schema {header.get("schema") if isinstance(header, dict) else None}'
                )
            op = header.get('op')
            if op == 'ping':
                return [pack_msg({'ok': True, 'op': 'pong'})]
            if op != 'infer':
                raise ValueError(f'Unsupported remote policy op {op!r}')
            joints = header.get('joints')
            if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
                raise ValueError('Request must list joint names')
            state = np.asarray(header.get('state'), dtype=np.float32)
            if state.shape != (len(joints),) or not np.all(np.isfinite(state)):
                raise ValueError(f'State must be {len(joints)} finite floats')
            roles = header.get('camera_roles') or []
            if not isinstance(roles, list) or not all(isinstance(r, str) and r for r in roles):
                raise ValueError('Invalid camera_roles')
            shape = header.get('image_shape') or [240, 320, 3]
            if not isinstance(shape, list) or len(shape) != 3:
                raise ValueError('Invalid image_shape')
            images = decode_images(parts[1:], roles, shape, header.get('image_encoding', 'jpeg'))
            task = clean_task(header.get('task', ''))
            chunk = np.asarray(
                self.backend(
                    state,
                    images,
                    task=task,
                    joints=tuple(joints),
                    modality_state=header.get('modality_state'),
                    reset=bool(header.get('reset')),
                ),
                dtype=np.float32,
            )
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2 or chunk.shape[1] != len(joints) or chunk.shape[0] < 1 or not np.all(np.isfinite(chunk)):
                raise ValueError(f'Backend returned invalid chunk shape {chunk.shape} for {len(joints)} joints')
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return [
                pack_msg({'ok': True, 'shape': [int(chunk.shape[0]), int(chunk.shape[1])], 'server_ms': elapsed_ms}),
                np.ascontiguousarray(chunk, dtype='<f4').tobytes(),
            ]
        except Exception as exc:  # noqa: BLE001 - report every failure to the robot client without dying.
            return [pack_msg({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})]

    def serve_forever(self, bind='tcp://0.0.0.0:5580', *, stop_event=None, ready_event=None):
        import zmq

        validate_endpoint(bind)
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(bind)
        if ready_event is not None:
            ready_event.set()
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        try:
            while stop_event is None or not stop_event.is_set():
                events = dict(poller.poll(100))
                if socket not in events:
                    continue
                parts = socket.recv_multipart()
                socket.send_multipart(self.handle_frames(parts))
        finally:
            socket.close(0)
            context.term()


def write_config(
    out,
    *,
    endpoint,
    policy_type,
    dataset_info=None,
    joints='left,right',
    camera_roles=DEFAULT_CAMERAS,
    image_shape_chw=DEFAULT_IMAGE_CHW,
    fps=15.0,
    image_encoding='jpeg',
    jpeg_quality=90,
    timeout_ms=DEFAULT_TIMEOUT_MS,
    replan_s=DEFAULT_REPLAN_S,
    task=TASK,
):
    """Write a validated `minerva_policy.json` directory ready to copy to `~/minerva/policies/<name>`."""
    if dataset_info is not None:
        info = json.loads(Path(dataset_info).read_text(encoding='utf-8'))
        features = info['features']
        joint_list = list(features['observation.state']['names'])
        image_keys = [k for k in features if k.startswith('observation.images.')]
        roles = [k.split('observation.images.', 1)[1] for k in image_keys]
        if image_keys:
            raw_shape = list(features[image_keys[0]]['shape'])
            names = features[image_keys[0]].get('names') or []
            if names == ['height', 'width', 'channels'] or raw_shape[-1] == 3:
                shape_chw = [raw_shape[2], raw_shape[0], raw_shape[1]]
            else:
                shape_chw = raw_shape
        else:
            shape_chw = list(image_shape_chw)
        fps = float(info.get('fps', fps))
    else:
        joint_list = list(resolve_joints(joints)) if isinstance(joints, str) else list(joints)
        roles = [r.strip() for r in camera_roles.split(',')] if isinstance(camera_roles, str) else list(camera_roles)
        shape_chw = list(image_shape_chw)
    meta = validate_meta(
        {
            'kind': KIND,
            'schema': 1,
            'policy_type': policy_type,
            'endpoint': endpoint,
            'fps': float(fps),
            'joints': joint_list,
            'camera_roles': roles,
            'image_shape_chw': [int(v) for v in shape_chw],
            'image_encoding': image_encoding,
            'jpeg_quality': int(jpeg_quality),
            'timeout_ms': int(timeout_ms),
            'replan_s': replan_s,
            'task': task,
        }
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'minerva_policy.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    return meta


def ping(target, *, task=None, count=5):
    """Measure `count` round-trips against a `minerva_policy.json` directory."""
    import numpy as np

    policy = RemotePolicy(Path(target), task=task, warmup=0)
    try:
        frames = {role: np.zeros(policy.image_shape, dtype=np.uint8) for role in policy.camera_roles}
        q = np.zeros(len(policy.joints), dtype=np.float64)
        rtt_ms, server_ms, shape = [], [], None
        for _ in range(max(1, int(count))):
            t0 = time.perf_counter()
            chunk = policy({'q': q, 'images': frames})
            rtt_ms.append((time.perf_counter() - t0) * 1000.0)
            if policy.last_server_ms is not None:
                server_ms.append(float(policy.last_server_ms))
            shape = chunk.shape
        rtt_ms.sort()
        return {
            'endpoint': policy.endpoint,
            'policy_type': policy.meta['policy_type'],
            'task': policy.task,
            'chunk_shape': list(shape),
            'count': len(rtt_ms),
            'rtt_min_ms': round(rtt_ms[0], 2),
            'rtt_median_ms': round(rtt_ms[len(rtt_ms) // 2], 2),
            'rtt_max_ms': round(rtt_ms[-1], 2),
            'server_median_ms': round(sorted(server_ms)[len(server_ms) // 2], 2) if server_ms else None,
        }
    finally:
        policy.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.data.remote_policy',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', required=True)

    writing = commands.add_parser('write-config', help='Write a minerva_policy.json folder for a LAN policy server')
    writing.add_argument('out', type=Path, help='Policy directory to create (e.g. policies/smolvla-handoff)')
    writing.add_argument('--endpoint', required=True, help='LAN server endpoint, e.g. tcp://<server-address>:5580')
    writing.add_argument('--policy-type', required=True, help='Model label shown in Helm (e.g. smolvla or groot)')
    writing.add_argument('--dataset-info', type=Path, help="Optional dataset's meta/info.json for joints/cameras/fps")
    writing.add_argument('--joints', default='left,right', help='Robot joints or groups when --dataset-info is omitted')
    writing.add_argument('--cameras', default=','.join(DEFAULT_CAMERAS), help='Comma-separated camera roles')
    writing.add_argument('--fps', type=float, default=15.0)
    writing.add_argument('--image-encoding', choices=ENCODINGS, default='jpeg')
    writing.add_argument('--jpeg-quality', type=int, default=90)
    writing.add_argument('--timeout-ms', type=int, default=DEFAULT_TIMEOUT_MS)
    writing.add_argument(
        '--replan-s', type=float, default=DEFAULT_REPLAN_S, help='Seconds each answer is followed before the next'
    )
    writing.add_argument('--task', default=TASK, help='Default language task instruction')

    pinging = commands.add_parser('ping', help='Run round-trip inference checks against a remote policy directory')
    pinging.add_argument('policy_dir', type=Path, help='Directory containing minerva_policy.json')
    pinging.add_argument('--task', help='Optional task override for the ping calls')
    pinging.add_argument('--count', type=int, default=5)

    serving = commands.add_parser('serve', help='Run the LAN ZeroMQ policy server on the GPU host')
    serving.add_argument('--bind', default='tcp://0.0.0.0:5580', help='ZeroMQ REP bind address')
    serving.add_argument('--backend', choices=('smolvla', 'lerobot', 'groot', 'hold_still'), required=True)
    serving.add_argument('--model', help='Checkpoint directory or Hugging Face repo id')
    serving.add_argument('--policy-type', help='Explicit LeRobot policy type when --backend lerobot')
    serving.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    serving.add_argument('--device', help='Torch device (default cuda:0 when available)')
    serving.add_argument('--embodiment-tag', default='new_embodiment', help='GR00T embodiment tag')
    serving.add_argument('--denoising-steps', type=int, default=4, help='GR00T denoising steps')
    serving.add_argument('--joints', default='left,right', help='Robot joints/groups for in-process GR00T')
    serving.add_argument('--cameras', default=','.join(DEFAULT_CAMERAS), help='Comma-separated camera roles for GR00T')
    serving.add_argument('--groot-host', help='Proxy to an external Isaac-GR00T inference_service at this host')
    serving.add_argument('--groot-port', type=int, default=5555)
    serving.add_argument('--chunk-size', type=int, default=15, help='Chunk rows for --backend hold_still')

    args = parser.parse_args(argv)
    if args.command == 'write-config':
        meta = write_config(
            args.out,
            endpoint=args.endpoint,
            policy_type=args.policy_type,
            dataset_info=args.dataset_info,
            joints=args.joints,
            camera_roles=args.cameras,
            fps=args.fps,
            image_encoding=args.image_encoding,
            jpeg_quality=args.jpeg_quality,
            timeout_ms=args.timeout_ms,
            replan_s=args.replan_s,
            task=args.task,
        )
        print(
            f'wrote {args.out / "minerva_policy.json"}: {meta["policy_type"]} -> {meta["endpoint"]} '
            f'({len(meta["joints"])} joints, {meta["camera_roles"]}, {meta["fps"]:g} fps)'
        )
        return 0
    if args.command == 'ping':
        report = ping(args.policy_dir, task=args.task, count=args.count)
        print(json.dumps(report, indent=2))
        return 0
    if args.backend == 'hold_still':
        backend = HoldStillBackend(chunk_size=args.chunk_size)
    elif args.backend in ('smolvla', 'lerobot'):
        if not args.model:
            parser.error(f'--backend {args.backend} requires --model <checkpoint>')
        chosen_type = 'smolvla' if args.backend == 'smolvla' else args.policy_type
        backend = SmolVlaBackend(args.model, device=args.device, dtype=args.dtype, policy_type=chosen_type)
    else:
        roles = tuple(r.strip() for r in args.cameras.split(',') if r.strip())
        backend = GrootBackend(
            args.model,
            embodiment_tag=args.embodiment_tag,
            denoising_steps=args.denoising_steps,
            device=args.device,
            joints=args.joints,
            camera_roles=roles,
            groot_host=args.groot_host,
            groot_port=args.groot_port,
        )
    print(f'serving {args.backend} on {args.bind}', flush=True)
    RemotePolicyServer(backend).serve_forever(args.bind)
    return 0


if __name__ == '__main__':
    sys.exit(main())

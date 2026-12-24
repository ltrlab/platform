"""A LeRobot policy trained on Minerva's exported demonstrations, exported for the robot, and loaded there.

Export (where LeRobot is installed, e.g. coolserver's `.venv-lerobot`):

    python -m robot_platform.data.lerobot_policy export <pretrained_model dir> <out dir> \\
        --dataset-info <dataset>/meta/info.json [--fps 15] [--device cuda:0]

writes `<out>/policy.pt`: LeRobot's input normalization, the network and its output unnormalization traced into one
TorchScript module (inputs: the state (1, J) and one (1, 3, H, W) 0..1 RGB image per camera; output: the whole
(1, chunk, J) chunk, row k meant for k / fps after the observation). `minerva_policy.json` beside it names the
joints, fps, cameras and image shape, and `sample.pt` holds one input and its output for checking another machine.
The export refuses a module whose chunk does not start with LeRobot's own `select_action` or that differs from
LeRobot by more than 1 mrad.

Load (`ExportedPolicy`, evaluation.policies `lerobot:<dir>`): plain torch, no LeRobot, so the Jetson keeps its own
Python environment. On the Jetson (torch 2.8, Orin): 37 ms a chunk once warm; the first two calls take seconds
while TorchScript optimizes, so loading warms the module up before the policy reports ready.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

KIND = 'minerva_torchscript_policy'
REPLAN_LIMIT_S = 1.0  # Helm follows no chunk older than this (teleop.policy_source, max_age_s).
EXPORT_TOLERANCE_RAD = 1e-3  # GPU kernels of the traced graph differ from LeRobot's by ~1e-4 rad.


def validate_meta(meta):
    """An exported policy's description, checked: joints, fps, cameras and image shape."""
    if not isinstance(meta, dict) or meta.get('kind') != KIND or meta.get('schema') != 1:
        raise ValueError('Not an exported Minerva policy (minerva_policy.json)')
    joints, roles, shape = meta.get('joints'), meta.get('camera_roles'), meta.get('image_shape_chw')
    fps = meta.get('fps')
    if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
        raise ValueError('An exported policy names the joints it was trained on')
    if len(set(joints)) != len(joints):
        raise ValueError('An exported policy names each joint it was trained on once')
    if not isinstance(roles, list) or not all(isinstance(r, str) and r for r in roles) or len(set(roles)) != len(roles):
        raise ValueError('An exported policy names its cameras once each')
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[0] != 3
        or not all(type(v) is int and v > 0 for v in shape)
    ):
        raise ValueError('An exported policy takes RGB images of one size (3, H, W)')
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('An exported policy says its chunk rate (fps)')
    start = meta.get('start_pose')
    if start is not None and (
        not isinstance(start, list)
        or len(start) != len(joints)
        or not all(type(v) in (int, float) and math.isfinite(v) for v in start)
    ):
        raise ValueError("An exported policy's start pose is a position for each of its joints")
    replan = meta.get('replan_s')
    if replan is not None and (type(replan) not in (int, float) or not 0 < replan < REPLAN_LIMIT_S):
        raise ValueError(f'An exported policy is followed for less than {REPLAN_LIMIT_S:g} s before it is asked again')
    return meta


def typical_start(starts):
    """The demonstration start pose nearest all the others (`starts`: one row of joint positions each): a pose one
    really began at. Their mean can be one none did: a wrist turned either way round, half a turn from both."""
    import numpy as np

    starts = np.asarray(starts, dtype=float)
    distances = np.abs(starts[:, None] - starts[None]).sum(axis=2).sum(axis=1)
    return [float(v) for v in starts[int(distances.argmin())]]


def torchscript_runner(path, device=None):
    """`run(state, images) -> chunk` for a TorchScript export: state (J,), images {role: (H, W, 3) uint8}."""
    import numpy as np
    import torch

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    module = torch.jit.load(str(path), map_location=device).eval()

    def run(state, images):
        with torch.inference_mode():
            q = torch.as_tensor(np.asarray(state, dtype=np.float32), device=device)[None]
            frames = [
                torch.as_tensor(np.ascontiguousarray(image), device=device).permute(2, 0, 1)[None].float().div_(255.0)
                for image in images
            ]
            return module(q, frames)[0].float().cpu().numpy()

    run.device = str(device)
    return run


class ExportedPolicy:
    """An exported policy as the evaluation harness and the teleop loop's policy worker call it."""

    def __init__(self, path, *, device=None, warmup=3, runner=None):
        import numpy as np

        runner = runner or torchscript_runner
        self.path = Path(path)
        self.meta = validate_meta(json.loads((self.path / 'minerva_policy.json').read_text(encoding='utf-8')))
        self.joints, self.camera_roles = tuple(self.meta['joints']), tuple(self.meta['camera_roles'])
        self.action_dt = 1.0 / float(self.meta['fps'])
        self.image_shape = tuple(self.meta['image_shape_chw'][1:]) + (3,)
        # How long each chunk is followed before the next is asked for: Helm takes it in seconds, the harness in rows.
        self.replan_s = self.meta.get('replan_s')
        if self.replan_s is not None:
            self.execute_steps = max(1, round(self.replan_s / self.action_dt))
        self.name = f'lerobot:{self.meta.get("policy_type", "policy")}:{self.path.name}'
        self._run = runner(self.path / 'policy.pt', device)
        # reset matches the receiver's joints to these by name: positions into the policy's order, the chunk back out.
        self._to_policy = self._to_receiver = None
        # TorchScript optimizes on its first calls (seconds on the Jetson): do them now, not in the first rollout.
        blank = np.zeros(self.image_shape, dtype=np.uint8)
        for _ in range(warmup):
            self._check(self._run(np.zeros(len(self.joints)), [blank] * len(self.camera_roles)))

    def _check(self, chunk):
        import numpy as np

        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != len(self.joints) or not np.all(np.isfinite(chunk)):
            raise ValueError(
                f'The exported policy answered {chunk.shape}, not a finite (rows, {len(self.joints)}) chunk'
            )
        return chunk

    def reset(self, context):
        """Take the receiver's joints: the policy's own, matched by name in whatever order the receiver lists them.
        Any other set (a joint more, one fewer, or one named twice) is refused."""
        names = tuple(context.joint_names)
        if len(set(names)) != len(names) or set(names) != set(self.joints):
            raise ValueError(
                f'The policy was trained on the joints {list(self.joints)}, '
                f"not this receiver's {list(context.joint_names)}"
            )
        self._to_policy = [names.index(joint) for joint in self.joints]
        self._to_receiver = [self.joints.index(name) for name in names]

    def start_pose(self, context):
        """Where an evaluation's trial starts this policy (evaluation.runner): where its demonstrations began
        (`start_pose`, train_policy.py's `package`), within the receiver's limits and after `reset`. None, the
        receiver's own start, for a policy whose description gives none."""
        import numpy as np

        pose = self.meta.get('start_pose')
        if pose is None:
            return None
        return np.clip(np.asarray(pose, dtype=float)[self._to_receiver], context.lower, context.upper)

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
        if self._to_policy is not None:  # The receiver's order (reset) into the policy's.
            q = q[self._to_policy]
        chunk = self._check(self._run(q, frames))
        return chunk if self._to_receiver is None else chunk[:, self._to_receiver]

    def describe(self):
        return {
            'kind': 'exported LeRobot policy (TorchScript)',
            'path': str(self.path),
            'device': getattr(self._run, 'device', None),
            **{
                key: self.meta.get(key)
                for key in (
                    'policy_type',
                    'fps',
                    'joints',
                    'camera_roles',
                    'image_shape_chw',
                    'chunk_size',
                    'replan_s',
                    'checkpoint_sha256',
                    'traced_max_abs_error',
                )
            },
        }


def export(checkpoint, out, *, dataset_info, fps=15.0, device=None):
    """Trace a LeRobot ACT checkpoint into `out` (see the module docs); returns its minerva_policy.json."""
    import torch
    from lerobot.common.policies.act.modeling_act import ACTPolicy

    class Chunked(torch.nn.Module):
        """select_action's steps at the pinned LeRobot revision, without its action queue: the whole chunk."""

        def __init__(self, policy, keys):
            super().__init__()
            self.policy, self.keys = policy, list(keys)

        def forward(self, state, images):
            batch = {'observation.state': state}
            for key, image in zip(self.keys, images):
                batch[key] = image
            batch = dict(self.policy.normalize_inputs(batch))
            batch['observation.images'] = [batch[key] for key in self.keys]
            return self.policy.unnormalize_outputs({'action': self.policy.model(batch)[0]})['action']

    checkpoint, out = Path(checkpoint), Path(out)
    config = json.loads((checkpoint / 'config.json').read_text(encoding='utf-8'))
    if config['type'] != 'act':
        raise ValueError(f'Only ACT exports so far, not {config["type"]}')
    device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    policy = ACTPolicy.from_pretrained(str(checkpoint)).to(device).eval()
    features = policy.config.image_features
    keys = list(features)
    roles = [key.split('observation.images.', 1)[1] for key in keys]
    channels, height, width = tuple(features[keys[0]].shape)
    joints = json.loads(Path(dataset_info).read_text(encoding='utf-8'))['features']['observation.state']['names']
    torch.manual_seed(0)
    state = torch.randn(1, len(joints), device=device) * 0.3
    images = [torch.rand(1, channels, height, width, device=device) for _ in keys]
    module = Chunked(policy, keys).eval()
    with torch.inference_mode():
        eager = module(state, images)
        policy.reset()
        first = policy.select_action({'observation.state': state, **dict(zip(keys, images))})
    if not torch.allclose(first, eager[:, 0], atol=1e-5):
        raise ValueError("The chunk does not start with LeRobot's select_action")
    with torch.no_grad():
        traced = torch.jit.freeze(torch.jit.trace(module, (state, images), check_trace=False).eval())
        error = float((traced(state, images) - eager).abs().max())
    if error > EXPORT_TOLERANCE_RAD:
        raise ValueError(f'The traced module differs from LeRobot by {error:.2e} rad')
    out.mkdir(parents=True, exist_ok=True)
    traced.save(str(out / 'policy.pt'))
    torch.save(
        {'state': state.cpu(), 'images': [image.cpu() for image in images], 'chunk': eager.cpu()}, out / 'sample.pt'
    )
    weights = checkpoint / 'model.safetensors'
    meta = validate_meta(
        {
            'kind': KIND,
            'schema': 1,
            'policy_type': 'act',
            'fps': float(fps),
            'joints': joints,
            'camera_roles': roles,
            'image_shape_chw': [channels, height, width],
            'image_scale': '0..1 float RGB, as LeRobot decodes the dataset videos',
            'chunk_size': int(eager.shape[1]),
            'checkpoint': str(checkpoint),
            'checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None,
            'traced_max_abs_error': error,
            'torch': torch.__version__,
        }
    )
    (out / 'minerva_policy.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.data.lerobot_policy',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', required=True)
    exporting = commands.add_parser('export', help='Trace a LeRobot ACT checkpoint for the robot')
    exporting.add_argument('checkpoint', type=Path, help='The pretrained_model directory a training run saved')
    exporting.add_argument('out', type=Path)
    exporting.add_argument('--dataset-info', type=Path, required=True, help="The dataset's meta/info.json")
    exporting.add_argument('--fps', type=float, default=15.0)
    exporting.add_argument('--device')
    args = parser.parse_args(argv)
    meta = export(args.checkpoint, args.out, dataset_info=args.dataset_info, fps=args.fps, device=args.device)
    print(
        json.dumps(
            {key: meta[key] for key in ('policy_type', 'fps', 'camera_roles', 'chunk_size', 'traced_max_abs_error')},
            indent=1,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

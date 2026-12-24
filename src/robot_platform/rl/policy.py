"""What RL learned (rl.learn), run in the task scene by the evaluation harness: `rl:<folder>` (evaluation.policies).

It is told where the cube is, which nothing on the robot knows: it scores RL and makes demonstrations for a policy
that sees, and never runs on the arms (teleop.policy_source takes only trained checkpoints and exports there).
"""

import json
from pathlib import Path

import numpy as np

from .practice import ARM, GRIP, HZ, JAWS_OPEN, JAWS_SHUT, LEAD, NAMES, REACH, Body, Table, seen

ACTIONS, AHEAD, FOLLOW, HOLD, PLAN_RAD = 14, 24, 15, 3, 0.1  # As rl.learn has them, which needs torch.
HIDDEN = slice(12, 24)
NUDGE = np.where(np.isin(np.arange(ACTIONS), GRIP), 0.6, 0.06)


class Arrays:
    """A network saved by rl.learn, in numpy."""

    def __init__(self, path):
        with np.load(path) as f:
            self.about = json.loads(str(f['about']))
            self.mean, self.std = f['mean'], f['std']
            count = sum(1 for key in f.files if key.startswith('w'))
            self.layers = [(f[f'w{k}'], f[f'b{k}']) for k in range(count)]

    def __call__(self, x):
        x = np.clip((x - self.mean) / self.std, -8, 8)
        for k, (weight, bias) in enumerate(self.layers):
            x = x @ weight.T + bias
            if k < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class RlPolicy:
    privileged = True  # The harness gives it the scene's own state (evaluation.runner).
    action_dt, execute_steps = 1 / HZ, 1

    def __init__(self, folder):
        self.folder = folder = Path(folder)
        self.meta = json.loads((folder / 'rl.json').read_text(encoding='utf-8'))
        self.plan = Arrays(folder / 'plan.npz')
        nudge = next((folder / name for name in ('best.npz', 'newest.npz') if (folder / name).is_file()), None)
        self.nudge = Arrays(nudge) if nudge else None  # None: the prior alone.
        self.body = Body(self.meta['scene'], (folder / 'scene.xml').read_text(encoding='utf-8'))
        self.data = self.body.mj.MjData(self.body.model)
        self.low, self.high, self.start = (np.array(self.meta[key]) for key in ('low', 'high', 'start'))
        self.name = f'rl:{folder.name}'

    def reset(self, context):
        from .model import lay_out

        names = tuple(context.joint_names)
        if set(names) != set(NAMES) or len(names) != len(NAMES):
            raise ValueError(f'RL practised with the joints {list(NAMES)}, not {list(names)}')
        self.mine = np.array([names.index(name) for name in NAMES])  # The receiver's order into this one,
        self.theirs = np.array([NAMES.index(name) for name in names])  # and back.
        self.table = Table(context.workcell)
        lay_out(self.body.model, self.table.workcell, self.table.environment)
        self.limits = np.maximum(self.low, context.lower[self.mine]), np.minimum(self.high, context.upper[self.mine])
        self.command, self.at, self.push = None, FOLLOW, np.zeros(ACTIONS)

    def start_pose(self, context):
        return np.clip(self.start[self.theirs], context.lower, context.upper)

    def __call__(self, observation):
        b, scene = self.body, observation['scene']
        q = np.asarray(observation['q'], dtype=float)[self.mine]
        command = q.copy() if self.command is None else self.command
        cube = [*scene['cube_position'], *scene['cube_quaternion']]
        b.place(self.data, q, cube)
        b.mj.mj_kinematics(b.model, self.data)
        touch = np.array([[float(jaw in scene['jaw_contacts'][side]) for jaw in (0, 1)] for side in ('left', 'right')])
        t = self.table
        saw = seen(
            q[None],
            command[None],
            self.data.site_xpos[b.pads].mean(axis=1)[None],
            self.data.xmat[b.hands].reshape(1, 2, 3, 3),
            np.array(cube[:3])[None],
            self.data.xmat[b.cube_body].reshape(1, 3, 3),
            (t.size[None], t.bucket[None], t.known[None]),
            np.array([scene['first_gripper'] == 'left']),
            np.array([bool(scene['handoff'])]),
            touch.reshape(1, 4),
        )
        if self.at >= FOLLOW:
            blind = saw.copy()
            blind[:, HIDDEN] = 0.0
            self.rows, self.origin, self.at = self.plan(blind).reshape(AHEAD, ACTIONS), q, 0
        wanted, later = self._planned(self.at), self._planned(self.at + 8)
        if self.nudge is not None and self.at % HOLD == 0:
            watched = np.concatenate(
                (
                    saw[0],
                    np.clip(10 * (wanted[ARM] - q[ARM]), -10, 10),
                    wanted[GRIP],
                    np.clip(10 * (later[ARM] - q[ARM]), -10, 10),
                    [self.at / FOLLOW],
                )
            )
            self.push = NUDGE * np.clip(self.nudge(watched[None])[0], -1, 1)
        wanted = wanted + self.push
        self.at += 1
        new = np.empty(ACTIONS)
        step = REACH * np.clip((wanted[ARM] - command[ARM]) / REACH, -1, 1)
        new[ARM] = np.clip(command[ARM] + step, q[ARM] - LEAD, q[ARM] + LEAD)
        new[GRIP] = JAWS_SHUT + (np.clip(wanted[GRIP], -1, 1) + 1) / 2 * (JAWS_OPEN - JAWS_SHUT)
        new = np.clip(new, *self.limits)
        self.command = new
        return np.stack([command, new])[:, self.theirs]

    def _planned(self, step):
        row = self.rows[min(step, AHEAD - 1)].copy()
        row[ARM] = self.origin[ARM] + PLAN_RAD * row[ARM]
        return row

    def describe(self):
        return {
            'kind': 'RL on a motion prior (privileged: the cube and the workcell)',
            'folder': str(self.folder),
            'prior_only': self.nudge is None,
            'rl': None if self.nudge is None else self.nudge.about,
        }


def describe(practice, folder):
    """Write what RlPolicy needs besides the networks: the scene, and where the demonstrations began."""
    folder, a = Path(folder), practice.demos.arrays
    folder.mkdir(parents=True, exist_ok=True)
    starts = a['q'][practice.firsts]
    typical = starts[np.abs(starts[:, None] - starts[None]).sum(axis=2).sum(axis=1).argmin()]
    (folder / 'scene.xml').write_text(practice.body.xml, encoding='utf-8')
    words = {
        'scene': {k: practice.demos.scene[k] for k in ('motor_to_model_joint_map', 'gripper_drives')},
        'low': practice.low.tolist(),
        'high': practice.high.tolist(),
        'start': typical.tolist(),
    }
    (folder / 'rl.json').write_text(json.dumps(words, indent=1) + '\n', encoding='utf-8')

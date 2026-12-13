"""Practising the cube handoff in the light scene (rl.model): the demonstrations as places to start from, what a policy
sees and does each step, and what it is paid for.

A policy here sees the cube itself, where the cameras' policy must find it: it is a teacher, not one for the robot.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path

import numpy as np

from robot_platform.simulation.task_scene import JAW_BODIES

from .model import ARMS, FOLLOW, GHOST, NEAR_M, STEP_S, build, environment_of, lay_out, workcell_of

HZ = 15.0
SUBSTEPS, RAMPS = (
    round(1 / HZ / STEP_S),
    3,
)  # Physics steps a control step; the command moves to its new place in three.
NAMES = tuple(
    f'{side}_{joint}' for side in ('left', 'right') for joint in (*(f'arm_j{k}' for k in range(1, 7)), 'gripper')
)
ARM = np.array([i for i, name in enumerate(NAMES) if name in ARMS])
GRIP = np.array([NAMES.index('left_gripper'), NAMES.index('right_gripper')])
# One unit of action moves an arm joint's command by this much (rad a step): a little over its top speed.
REACH = np.array([v * 1.1 / HZ for side in ('left', 'right') for v in FOLLOW[side][1]])
JAWS_SHUT, JAWS_OPEN = 0.5, 5.3  # Motor radians: the grippers' action runs from one to the other.
VARIED = 0.2
LEAD = 0.15  # rad: a command further ahead of its joint than this is no faster.
HANDOFF = np.array([0.0, -0.30, 0.12])  # About where the demonstrations hand over: x, y, and height over the table.
DEEP_M = -0.0015  # This deep in the table, the box or the other arm ends a try (the task scene: 2 mm).
OBSERVED = 89
KEPT_EVERY, KEPT = 10, 6  # steps, and moments: each robot's last four seconds, to go back to when it fails.
TROUBLES = 400

STAGES = ('reach', 'hold', 'pass', 'drop')


class Demonstrations:
    """What generated recordings hold that practice needs, read once: every frame's joints, command, cube and stage,
    and each one's table. `read` makes it from recordings; `save`/`load` keep it in one file."""

    def __init__(self, arrays, layouts, scene):
        self.arrays, self.layouts, self.scene = arrays, layouts, scene

    @classmethod
    def read(cls, paths, progress=None):
        import h5py

        rows = {key: [] for key in ('q', 'command', 'cube', 'picked', 'passed', 'demo', 'step', 'steps')}
        layouts, scene = [], None
        for path in paths:
            with h5py.File(path, 'r') as f:
                metadata = json.loads(f.attrs['metadata_json'])
                joints = str(f.attrs['minerva_joints']).split(',')
                columns = [joints.index(name) for name in NAMES]
                q, command = f['observations/qpos'][:][:, columns], f['actions'][:][:, columns]
                states = [json.loads(value) for value in f['task_state'][:]]
            scene = scene or metadata['scene']
            n = len(q)
            q = q.astype(np.float64)
            for i, state in enumerate(states):
                for k, name in zip(GRIP, ('left_gripper', 'right_gripper')):
                    q[i, k] = state['grippers'][name]['q']
            rows['q'].append(q)
            rows['command'].append(command.astype(np.float64))
            rows['cube'].append([state['cube_position'] + state['cube_quaternion'] for state in states])
            rows['picked'].append([state['first_gripper'] == 'left' for state in states])
            rows['passed'].append([bool(state['handoff']) for state in states])
            rows['demo'].append(np.full(n, len(layouts)))
            rows['step'].append(np.arange(n))
            rows['steps'].append(np.full(n, n))
            layouts.append(metadata['scene']['workcell'])
            if progress:
                progress(len(layouts))
        if not layouts:
            raise ValueError('There are no demonstrations to practise from')
        return cls({key: np.concatenate([np.asarray(v) for v in value]) for key, value in rows.items()}, layouts, scene)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        words = json.dumps({'layouts': self.layouts, 'scene': self.scene})
        np.savez_compressed(path, words=np.array(words), **self.arrays)

    @classmethod
    def join(cls, many):
        """Several as one."""
        arrays, layouts = {}, []
        for each in many:
            for key, value in each.arrays.items():
                arrays.setdefault(key, []).append(value + len(layouts) if key == 'demo' else value)
            layouts += list(each.layouts)
        return cls({key: np.concatenate(value) for key, value in arrays.items()}, layouts, many[0].scene)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            words = json.loads(str(f['words']))
            return cls({key: f[key] for key in f.files if key != 'words'}, words['layouts'], words['scene'])


class Body:
    """The light scene compiled, and where in it everything is."""

    def __init__(self, scene, xml=None):
        import mujoco

        self.mj, self.scene = mujoco, scene
        self.xml = xml or build(scene)[0]
        self.model = m = mujoco.MjModel.from_xml_string(self.xml)
        one = lambda kind, name: mujoco.mj_name2id(m, getattr(mujoco.mjtObj, f'mjOBJ_{kind}'), name)  # noqa: E731
        joints = scene['motor_to_model_joint_map']
        by_motor = {row['actuator']: (joint, row) for joint, row in joints.items()}
        self.scale = np.array([by_motor[name][1]['scale'] for name in NAMES])
        self.offset = np.array([by_motor[name][1]['offset'] for name in NAMES])
        ids = [one('JOINT', by_motor[name][0]) for name in NAMES]
        self.qpos, self.qvel = m.jnt_qposadr[ids].copy(), m.jnt_dofadr[ids].copy()
        self.ctrl = np.array([one('ACTUATOR', name) for name in NAMES])
        self.gain = m.actuator_gainprm[self.ctrl, 0].copy()
        self.force = m.actuator_forcerange[self.ctrl, 1].copy()
        self.mimic = [
            (int(m.jnt_qposadr[one('JOINT', f'{side}_gripper_finger_b_slide')]), NAMES.index(f'{side}_gripper'))
            for side in ('left', 'right')
        ]
        cube = one('JOINT', 'task/cube/free')
        self.cube, self.cube_v = int(m.jnt_qposadr[cube]), int(m.jnt_dofadr[cube])
        self.cube_geom, self.cube_body = one('GEOM', 'task/cube/geom'), one('BODY', 'task/cube')
        self.pads = np.array([[one('SITE', f'{body}/pad') for body in JAW_BODIES[side]] for side in ('left', 'right')])
        self.hands = np.array([one('BODY', JAW_BODIES[side][0]) for side in ('left', 'right')])
        # What each geom is: 0 the table, the box or the floor; 1-4 the left's jaws and the right's; 5, 6 the rest of
        # the left arm and of the right; 7 the cube; 8, 9 a ghost of the table or box, and of the right arm.
        self.kind = np.zeros(m.ngeom, dtype=int)
        jaws = {
            body: 1 + 2 * s + k for s, side in enumerate(('left', 'right')) for k, body in enumerate(JAW_BODIES[side])
        }
        for geom in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom) or ''
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[geom])) or ''
            if geom == self.cube_geom:
                self.kind[geom] = 7
            elif name.endswith(GHOST):
                self.kind[geom] = 8 if name.startswith('task/') else 9
            elif body in jaws:
                self.kind[geom] = jaws[body]
            elif m.geom_contype[geom] == 2:
                self.kind[geom] = 5
            elif m.geom_contype[geom] == 4:
                self.kind[geom] = 6
        self.table = np.array(
            [
                (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom) or '').startswith(('task/table', 'task/floor'))
                for geom in range(m.ngeom)
            ]
        )

    def place(self, data, q, cube):
        data.qpos[self.qpos] = self.offset + self.scale * q
        for address, k in self.mimic:
            data.qpos[address] = data.qpos[self.qpos[k]]
        data.qpos[self.cube : self.cube + 7] = cube


class Table:
    """One layout, as practice needs it."""

    def __init__(self, workcell):
        self.workcell, self.environment = workcell, environment_of(workcell)
        w = workcell
        self.size = np.array(w.block)
        self.bucket = np.array([*w.bucket_center, w.table_top + w.bucket_height])
        c, s = np.cos(w.bucket_yaw), np.sin(w.bucket_yaw)
        self.turn = np.array([[c, s], [-s, c]])  # World to box.
        self.inner = np.array(w.bucket_inner)
        self.top = w.table_top
        self.known = np.array([*w.bucket_center, c, s, *w.bucket_inner, w.bucket_height, *w.table_center, w.table_yaw])


def seen(q, command, pads, hands, cube, turn, table, picked, passed, touch):
    """What a policy sees, for many at once: (n, OBSERVED). `pads` (n, 2, 3) are between each gripper's jaws, `hands`
    (n, 2, 3, 3) its frame, `cube` (n, 3) and `turn` (n, 3, 3) the cube's, `touch` (n, 4) which jaws bear on it."""
    n = len(q)
    size, bucket, known = table
    away = cube[:, None] - pads
    local = np.einsum('nsji,nsj->nsi', hands, away)
    facing = np.einsum('nsji,njk->nsik', hands, turn)[..., :2]
    over = cube - bucket
    grips = (q[:, GRIP] - JAWS_SHUT) / (JAWS_OPEN - JAWS_SHUT)
    asked = (command[:, GRIP] - JAWS_SHUT) / (JAWS_OPEN - JAWS_SHUT)
    parts = (
        q[:, ARM],
        10 * (command[:, ARM] - q[:, ARM]),
        grips,
        asked,
        pads.reshape(n, 6),
        10 * away.reshape(n, 6),
        10 * local.reshape(n, 6),
        facing.reshape(n, 12),
        cube,
        turn[..., :2].reshape(n, 6),
        10 * size,
        3 * over,
        known,
        picked[:, None],
        passed[:, None],
        touch,
    )
    return np.clip(np.concatenate(parts, axis=1), -10, 10).astype(np.float32)


def fresh_tables(count, seed, workcell, randomization):
    """`count` tables drawn as the generator draws them, (Table, the cube's start as a pose), less its slow check that
    the scripted demonstrator can do each: some cannot be done."""
    from robot_platform.simulation.layouts import LayoutSampler

    sampler, made, k = LayoutSampler(workcell, randomization), [], 0
    while len(made) < count:
        k += 1
        try:
            layout = sampler.draw(np.random.default_rng([seed, k]), seed=[seed, k])
        except ValueError:
            continue
        start, w = layout.cube_start, layout.workcell
        half = start['yaw'] / 2
        pose = [start['x'], start['y'], w.table_top + w.cube_half + 0.001, np.cos(half), 0.0, 0.0, np.sin(half)]
        made.append((Table(w), np.array(pose)))
    return made


class Practice:
    """`count` robots practising at once, each from a moment of a demonstration (or its start), on its table, or, the
    `fresh` share of the time, from the start on one of `tables` (fresh_tables), or, the `trouble` share, from a
    second or a few before one of them last failed."""

    def __init__(
        self,
        demonstrations,
        count,
        *,
        threads=4,
        seed=0,
        starts=0.2,
        limit=300,
        body=None,
        tables=(),
        fresh=0.0,
        trouble=0.0,
    ):
        self.demos, self.count = demonstrations, int(count)
        self.body = body or Body(demonstrations.scene)
        mj = self.mj = self.body.mj
        self.models = [copy.copy(self.body.model) for _ in range(count)]
        self.data = [mj.MjData(m) for m in self.models]
        self.tables = [Table(workcell_of({'workcell': layout})) for layout in demonstrations.layouts]
        self.known_tables, self.cubes = len(self.tables), [pose for _, pose in tables]
        self.tables += [table for table, _ in tables]
        self.fresh, self.trouble = float(fresh) if tables else 0.0, float(trouble)
        self.kept, self.troubles = [deque(maxlen=KEPT) for _ in range(count)], deque(maxlen=TROUBLES)
        a = demonstrations.arrays
        left = a['steps'] - a['step']
        # Anywhere but the very end; a hand mid-grasp is a fine place to start.
        self.places, self.firsts = np.flatnonzero(left > 12), np.flatnonzero(a['step'] == 0)
        self.starts, self.limit = float(starts), int(limit)
        self.rng = np.random.default_rng(seed)
        self.pool, self.threads = ThreadPoolExecutor(threads), max(1, int(threads))
        n, j = self.count, len(NAMES)
        self.q, self.command = np.zeros((n, j)), np.zeros((n, j))
        self.low = a['q'].min(axis=0) - 0.15
        self.high = a['q'].max(axis=0) + 0.15
        self.pad, self.hand = np.zeros((n, 2, 3)), np.zeros((n, 2, 3, 3))
        self.cube, self.turn = np.zeros((n, 3)), np.zeros((n, 3, 3))
        self.size, self.bucket, self.known = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 10))
        self.picked, self.passed = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        self.both = np.zeros(n, dtype=bool)
        self.touch = np.zeros((n, 4))
        self.near, self.deep, self.tabled, self.lost = (np.zeros(n) for _ in range(4))
        self.age, self.full = np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
        self.demo, self.top = np.zeros(n, dtype=int), np.zeros(n)
        self.worth = np.zeros(n)
        self.settled = np.zeros(n, dtype=int)
        self.where = [None] * n
        self._last_action = np.zeros((n, j))

    def close(self):
        self.pool.shutdown()

    # -- starting ----------------------------------------------------------------------------------------------

    def begin(self, i, row, q=None):
        """Robot `i` at a demonstration's frame `row`, or (-1 and down) at the start on a fresh table, or at a moment
        kept (_keep). `q`: with its joints there instead."""
        a, mj, m, d = self.demos.arrays, self.mj, self.models[i], self.data[i]
        self.kept[i].clear()
        if isinstance(row, dict):
            return self._back(i, row)
        demo, cube = int(a['demo'][row]), a['cube'][row]
        if row < 0:  # A fresh table, numbered from -1 down, from a demonstration's start.
            demo, cube, row = self.known_tables - 1 - row, self.cubes[-1 - row], self.firsts[0]
        table = self.tables[demo]
        self._set_up(i, demo)
        q = a['q'][row] if q is None else q
        self.body.place(d, q, cube)
        self.command[i] = a['command'][max(0, row - 1)] if a['step'][row] else q
        d.ctrl[self.body.ctrl] = self.body.offset + self.body.scale * self.command[i]
        mj.mj_forward(m, d)
        self.size[i], self.bucket[i], self.known[i] = table.size, table.bucket, table.known
        self.picked[i], self.passed[i] = a['picked'][row], a['passed'][row]
        self.demo[i], self.age[i], self.settled[i], self.top[i] = demo, 0, 0, table.top
        self.full[i] = a['step'][row] == 0
        self._read(i)
        self.both[i] = self.picked[i] and (self.passed[i] or self.touch[i].all())
        self._last_action[i] = 0
        self.worth[i] = self._worth(np.array([i]))[0]

    def _set_up(self, i, demo):
        m, d, table = self.models[i], self.data[i], self.tables[demo]
        if self.where[i] != demo:
            lay_out(m, table.workcell, table.environment)
            self.where[i] = demo
        self.mj.mj_resetData(m, d)
        # No two robots' joints quite alike: up to VARIED quicker or slower, so that what is learned is not of one.
        pace, speed = 1 + VARIED * self.rng.uniform(-1, 1, (2, len(NAMES)))
        pace[GRIP], speed[GRIP] = 1.0, 1.0
        gain, limit = self.body.gain * pace * speed, self.body.force * speed
        m.actuator_gainprm[self.body.ctrl, 0], m.actuator_biasprm[self.body.ctrl, 1] = gain, -gain
        m.actuator_forcerange[self.body.ctrl] = np.stack([-limit, limit], axis=1)

    def _keep(self, i):
        """This moment of robot `i`'s try, to begin again from."""
        m, d, what = self.models[i], self.data[i], self.mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(self.mj.mj_stateSize(m, what))
        self.mj.mj_getState(m, d, state, what)
        flags = {key: getattr(self, key)[i].copy() for key in ('demo', 'command', 'picked', 'passed', 'both')}
        self.kept[i].append({'age': int(self.age[i]), 'state': state, **flags})

    def _back(self, i, moment):
        demo = int(moment['demo'])
        self._set_up(i, demo)
        m, d, table = self.models[i], self.data[i], self.tables[demo]
        self.mj.mj_setState(m, d, moment['state'], self.mj.mjtState.mjSTATE_INTEGRATION)
        self.mj.mj_forward(m, d)
        for key in ('demo', 'command', 'picked', 'passed', 'both'):
            getattr(self, key)[i] = moment[key]
        self.size[i], self.bucket[i], self.known[i] = table.size, table.bucket, table.known
        self.age[i], self.settled[i], self.top[i], self.full[i] = 0, 0, table.top, False
        self._read(i)
        self._last_action[i] = 0
        self.worth[i] = self._worth(np.array([i]))[0]

    def reset(self):
        for i in range(self.count):
            self.begin(i, self._draw())
        return self.seen()

    def _draw(self):
        if self.troubles and self.rng.random() < self.trouble:
            return self.troubles[int(self.rng.integers(len(self.troubles)))]
        if self.rng.random() < self.fresh:
            return -1 - int(self.rng.integers(len(self.cubes)))
        return int(self.rng.choice(self.firsts if self.rng.random() < self.starts else self.places))

    # -- a step --------------------------------------------------------------------------------------------------

    def _read(self, i):
        b, d = self.body, self.data[i]
        self.q[i] = (d.qpos[b.qpos] - b.offset) / b.scale
        self.pad[i] = d.site_xpos[b.pads].mean(axis=1)
        self.hand[i] = d.xmat[b.hands].reshape(2, 3, 3)
        self.cube[i], self.turn[i] = d.xpos[b.cube_body], d.xmat[b.cube_body].reshape(3, 3)
        n = d.ncon
        touch, near, deep, tabled = np.zeros(4), 1.0, 1.0, 0.0
        if n:
            pairs, dist = d.contact.geom[:n], d.contact.dist[:n]
            kinds = b.kind[pairs]
            low, high = kinds.min(axis=1), kinds.max(axis=1)
            on = (high == 7) & (dist < 0.0005)
            for k in low[on & (low >= 1) & (low <= 4)]:
                touch[k - 1] = 1.0
            tabled = float(b.table[pairs[on & (low == 0)].min(axis=1)].any()) if (on & (low == 0)).any() else 0.0
            ghostly = high >= 8
            if ghostly.any():
                near = deep = float(dist[ghostly].min())
        self.touch[i], self.near[i], self.deep[i], self.tabled[i] = touch, near, deep, tabled
        self.lost[i] = not self.cube[i, 2] > self.top[i] - 0.05  # Off the table, or nowhere at all.

    def _advance(self, indices, before):
        mj, b = self.mj, self.body
        for i in indices:
            m, d = self.models[i], self.data[i]
            for part in range(1, RAMPS + 1):
                here = before[i] + (self.command[i] - before[i]) * part / RAMPS
                d.ctrl[b.ctrl] = b.offset + b.scale * here
                mj.mj_step(m, d, SUBSTEPS // RAMPS)

    def step(self, action):
        """(what is seen next, reward, ended for good, cut short, how it ended) after `action` (count, 14)."""
        action = np.clip(np.asarray(action, dtype=float), -3, 3)
        before = self.command.copy()
        q = self.q
        arms = np.clip(before[:, ARM] + REACH * np.clip(action[:, ARM], -1, 1), q[:, ARM] - LEAD, q[:, ARM] + LEAD)
        self.command[:, ARM] = np.clip(arms, self.low[ARM], self.high[ARM])
        self.command[:, GRIP] = JAWS_SHUT + (np.clip(action[:, GRIP], -1, 1) + 1) / 2 * (JAWS_OPEN - JAWS_SHUT)
        chunks = [range(k, self.count, self.threads) for k in range(self.threads)]
        list(self.pool.map(lambda chunk: self._advance(chunk, before), chunks))
        for i in range(self.count):
            self._read(i)
        self.age += 1
        raised = self.cube[:, 2] > self.top + self.size[:, 2] / 2 + 0.025
        left, right = self.touch[:, :2].all(axis=1), self.touch[:, 2:].all(axis=1)
        self.picked |= left & raised
        self.both |= self.picked & left & right & raised
        passed_now = self.both & right & ~self.touch[:, :2].any(axis=1) & raised & ~self.passed
        self.passed |= passed_now
        hit = self.deep < DEEP_M
        inside = np.einsum(
            'nij,nj->ni', np.stack([self.tables[k].turn for k in self.demo]), self.cube[:, :2] - self.bucket[:, :2]
        )
        inner = np.stack([self.tables[k].inner for k in self.demo]) / 2 - self.size.min(axis=1)[:, None] / 2
        within = np.all(np.abs(inside) < inner, axis=1) & (self.cube[:, 2] < self.bucket[:, 2])
        dropped = self.picked & (self.tabled > 0) & ~within
        resting = within & (self.cube[:, 2] < self.bucket[:, 2] - 0.05) & ~self.touch.any(axis=1)
        self.settled = np.where(resting, self.settled + 1, 0)
        won = (self.settled >= 4) & self.passed
        early = (self.settled >= 4) & ~self.passed
        bad = ~np.isfinite(self.q).all(axis=1) | ~np.isfinite(self.cube).all(axis=1)
        failed = (dropped | hit | (self.lost > 0) | early | bad) & ~won
        worth = self._worth(np.arange(self.count))
        smooth = np.square(action[:, ARM] - self._last_action[:, ARM]).mean(axis=1)
        self._last_action = action
        close = np.clip(1 - self.near / NEAR_M, 0, 1)  # And coming within NEAR_M of one costs.
        reward = (worth - self.worth) - 0.004 - 0.01 * smooth - 0.03 * close
        reward = np.where(won, reward + 6.0, reward)
        reward = np.where(failed, -3.0, reward)
        self.worth = worth
        ended = won | failed
        cut = (self.age >= np.where(self.full, 1000, self.limit)) & ~ended
        how = np.where(won, 1, np.where(hit, 2, np.where(dropped | early | (self.lost > 0), 3, np.where(cut, 4, 0))))
        last = self.seen()
        stages, whole, started = self.stage(), self.full.copy(), ended | cut
        if self.trouble:
            for i in np.flatnonzero(failed & ~bad):
                before = [moment for moment in self.kept[i] if moment['age'] <= self.age[i] - KEPT_EVERY]
                if before:
                    self.troubles.append(before[int(self.rng.integers(len(before)))])
            for i in np.flatnonzero(~(ended | cut) & (self.age % KEPT_EVERY == 0)):
                self._keep(int(i))
        for i in np.flatnonzero(ended | cut):
            self.begin(int(i), self._draw())
        again = self.seen() if (ended | cut).any() else last
        return again, last, reward, ended, cut, {'how': how, 'stage': stages, 'whole': whole, 'began': started}

    def stage(self):
        """How far along each is: 0 reaching for the cube, 1 holding it, 2 both hands on it, 3 passed over."""
        return self.picked.astype(int) + (self.picked & self.both) + (self.picked & self.both & self.passed)

    def _worth(self, indices):
        """How far along the task each is, as a number that rises all the way to the box. Its rise is the reward."""
        i = np.asarray(indices)
        cube, touch, far = self.cube[i], self.touch[i], lambda v: np.linalg.norm(v, axis=1)
        up = np.clip(cube[:, 2] - self.top[i] - self.size[i, 2] / 2, 0.0, 0.06)
        reaching = 1.5 * (1 - np.tanh(6 * far(cube - self.pad[i, 0]))) + touch[:, :2].all(axis=1) * (0.5 + 8 * up)
        meet = HANDOFF + np.stack([0 * up, 0 * up, self.top[i]], axis=1)
        holding = (
            2.5
            + (1 - np.tanh(4 * far(cube - meet)))
            + (1 - np.tanh(5 * far(cube - self.pad[i, 1])))
            + 0.7 * touch[:, 2:].all(axis=1)
            - ~touch.any(axis=1)
        )
        bucket = self.bucket[i]
        within = (cube[:, 2] < bucket[:, 2]) & (far(cube[:, :2] - bucket[:, :2]) < 0.15)
        carrying = 6.0 + np.where(within, 2.5, 2.0 * (1 - np.tanh(3 * far(cube - bucket - [0, 0, 0.08]))))
        return np.where(self.passed[i], carrying, np.where(self.picked[i], holding, reaching))

    def seen(self):
        return seen(
            self.q,
            self.command,
            self.pad,
            self.hand,
            self.cube,
            self.turn,
            (self.size, self.bucket, self.known),
            self.picked,
            self.passed,
            self.touch,
        )


def taught(demonstrations, body, *, every=1, progress=None):
    """What each demonstration's frame saw and did, as a policy sees and acts here: (seen, action, row numbers). The
    jaws' touch is the scene's own, a step of physics from the recorded frame."""
    mj, a = body.mj, demonstrations.arrays
    model, data = copy.copy(body.model), mj.MjData(body.model)
    rows = np.flatnonzero((a['step'] > 0) & (a['step'] < a['steps'] - 1))[::every]
    env = Practice.__new__(Practice)  # Its reading of one robot, not its stepping.
    env.body, env.data, env.models, env.count = body, [data], [model], 1
    for key, shape in (('q', 14), ('command', 14), ('touch', 4), ('size', 3), ('bucket', 3), ('known', 10)):
        setattr(env, key, np.zeros((1, shape)))
    env.pad, env.hand, env.cube, env.turn = (
        np.zeros((1, 2, 3)),
        np.zeros((1, 2, 3, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3, 3)),
    )
    env.near, env.deep, env.tabled, env.lost = (np.zeros(1) for _ in range(4))
    env.picked, env.passed, env.top = np.zeros(1, dtype=bool), np.zeros(1, dtype=bool), np.zeros(1)
    env.tables = [Table(workcell_of({'workcell': layout})) for layout in demonstrations.layouts]
    out, acts, last = (
        np.empty((len(rows), OBSERVED), dtype=np.float32),
        np.empty((len(rows), 14), dtype=np.float32),
        None,
    )
    for n, row in enumerate(rows):
        demo = int(a['demo'][row])
        if demo != last:
            lay_out(model, env.tables[demo].workcell, env.tables[demo].environment)
            last = demo
        mj.mj_resetData(model, data)
        body.place(data, a['q'][row], a['cube'][row])
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_collision(model, data)
        table = env.tables[demo]
        env.top[0], env.picked[0], env.passed[0] = table.top, a['picked'][row], a['passed'][row]
        env.size[0], env.bucket[0], env.known[0] = table.size, table.bucket, table.known
        env.command[0] = a['command'][row - 1]
        env._read(0)
        out[n] = Practice.seen(env)[0]
        acts[n, ARM] = (a['command'][row, ARM] - a['command'][row - 1, ARM]) / REACH
        acts[n, GRIP] = 2 * (a['command'][row, GRIP] - JAWS_SHUT) / (JAWS_OPEN - JAWS_SHUT) - 1
        if progress and n % 20000 == 0:
            progress(n, len(rows))
    return out, np.clip(acts, -1.5, 1.5), rows

"""The light scene RL practises in (robot_platform.rl): laid out as a drawn table, its arms hitting what the task
scene's hit, and what was learned run as the evaluator's policy. No recording, training or receiver: a demonstration
here is a few frames of the arms held still."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('mujoco')

from robot_platform.rl import policy as learned, practice as rl  # noqa: E402
from robot_platform.rl.model import GHOST, environment_of, lay_out, workcell_of  # noqa: E402
from robot_platform.simulation.workcell import load_workcell  # noqa: E402
from robot_platform.teleop.policy_source import validate_request  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WORKCELL = load_workcell(ROOT / 'config/devices/simulation/minerva-production-01-workcell.json')
DRIVE = {'inertia': 0.002, 'friction': 0.1, 'viscous': 0.0, 'max_effort': 14.0}
TURNED = ('right_arm_j1', 'right_arm_j3', 'right_arm_j4')  # Motors that turn the other way from the model.
SCENE = {
    'motor_to_model_joint_map': {
        **{n: {'actuator': n, 'scale': -1.0 if n in TURNED else 1.0, 'offset': 0.0} for n in rl.ARMS},
        'left_gripper_finger_a_slide': {'actuator': 'left_gripper', 'scale': 0.0092, 'offset': 0.0},
        'right_gripper_finger_a_slide': {'actuator': 'right_gripper', 'scale': -0.0092, 'offset': 0.0},
    },
    'gripper_drives': {'left_gripper': {**DRIVE, 'scale': 0.0092}, 'right_gripper': {**DRIVE, 'scale': -0.0092}},
    'workcell': WORKCELL.describe(),
}
# A demonstration's start (2026-12-11), in rl.NAMES's order.
READY = [-0.627, -0.997, -1.766, 0.809, 3.137, 0.622, 4.72, 1.344, 1.222, 1.394, -1.401, -0.007, 0.555, 4.58]
FRAMES = 30


@pytest.fixture(scope='module')
def demonstrations():
    cube = [*WORKCELL.cube_start[:2], WORKCELL.table_top + WORKCELL.cube_half, 1.0, 0.0, 0.0, 0.0]
    rows = lambda value: np.tile(np.asarray(value, dtype=float), (FRAMES, 1))  # noqa: E731
    arrays = {
        'q': rows(READY),
        'command': rows(READY),
        'cube': rows(cube),
        'picked': np.zeros(FRAMES, dtype=bool),
        'passed': np.zeros(FRAMES, dtype=bool),
        'demo': np.zeros(FRAMES, dtype=int),
        'step': np.arange(FRAMES),
        'steps': np.full(FRAMES, FRAMES),
    }
    return rl.Demonstrations(arrays, [SCENE['workcell']], SCENE)


@pytest.fixture(scope='module')
def practice(demonstrations):
    made = rl.Practice(demonstrations, 2, threads=1)
    yield made
    made.close()


def still(practice):
    """The action that leaves every command where it is."""
    action = np.zeros((practice.count, 14))
    shut, wide = rl.JAWS_SHUT, rl.JAWS_OPEN
    action[:, rl.GRIP] = 2 * (practice.command[:, rl.GRIP] - shut) / (wide - shut) - 1
    return action


def test_demonstrations_are_kept_and_read_back(demonstrations, tmp_path):
    demonstrations.save(tmp_path / 'demos.npz')
    again = rl.Demonstrations.load(tmp_path / 'demos.npz')
    assert again.layouts == json.loads(json.dumps(demonstrations.layouts)) and set(again.arrays) == set(
        demonstrations.arrays
    )
    with pytest.raises(ValueError, match='no demonstrations'):
        rl.Demonstrations.read([])


def test_a_robot_holds_still_where_a_demonstration_began(practice):
    for i in range(practice.count):
        practice.begin(i, 0)
    for _ in range(15):
        seen, reward, ended, cut, info = (lambda out: (out[1], *out[2:]))(practice.step(still(practice)))
        assert not ended.any() and not cut.any()
    assert seen.shape == (2, rl.OBSERVED) and np.isfinite(seen).all()
    assert np.abs(practice.q - READY).max() < 0.02 and (info['stage'] == 0).all()
    assert np.all(reward < 0)  # Standing still earns nothing, and time costs.
    both = practice.q - practice.command  # The right arm's turned motors are read as the receiver reads them.
    assert np.abs(both).max() < 0.02


def test_the_table_the_box_and_the_cube_go_where_a_layout_has_them(demonstrations):
    body = rl.Body(SCENE)
    layout = replace(
        WORKCELL,
        bucket_center=(WORKCELL.bucket_center[0] + 0.1, WORKCELL.bucket_center[1]),
        cube_size=(0.03, 0.05, 0.04),
        cube_mass=0.08,
    )
    lay_out(body.model, layout)
    mj = body.mj
    for name, (position, _, size) in environment_of(layout).items():
        geom = mj.mj_name2id(body.model, mj.mjtObj.mjOBJ_GEOM, name)
        assert np.allclose(body.model.geom_size[geom], size), name
        if name != 'task/cube/geom':
            assert np.allclose(body.model.body_pos[body.model.geom_bodyid[geom]], position), name
            assert mj.mj_name2id(body.model, mj.mjtObj.mjOBJ_GEOM, name + GHOST) == geom + 1
    assert body.model.body_mass[body.cube_body] == 0.08
    assert (
        workcell_of({'workcell': json.loads(json.dumps(WORKCELL.describe()))}).bucket_center == WORKCELL.bucket_center
    )


def test_an_arm_through_the_table_ends_the_try_and_the_table_does_not_hold_it_up(practice):
    """Held up by it, a policy learned to lean on the table: none of eight tries in the task scene survived that."""
    practice.begin(0, 0)
    practice.begin(1, 0)
    reach, drop = rl.NAMES.index('left_arm_j2'), rl.NAMES.index('left_arm_j4')
    kept = practice.low, practice.high, practice._draw
    practice.low, practice.high = practice.low - 2.0, practice.high + 2.0  # Further than its demonstrations ever went.
    practice._draw = lambda: 0
    lowest = np.inf
    try:
        for k in range(100):
            action = still(practice)
            action[0, reach if k < 20 else drop] = 1.0 if k < 20 else -1.0  # Out over the table, then down.
            _, _, reward, ended, _, info = practice.step(action)
            lowest = min(lowest, practice.pad[0, 0, 2])
            if ended[0]:
                break
    finally:
        practice.low, practice.high, practice._draw = kept
    assert ended[0] and info['how'][0] == 2 and reward[0] < -2 and not ended[1], (k, lowest)


def test_a_failed_try_is_taken_up_again_from_shortly_before(demonstrations):
    made = rl.Practice(demonstrations, 1, threads=1, trouble=1.0)
    try:
        made.begin(0, 0)
        for _ in range(rl.KEPT_EVERY * 2):
            made.step(still(made))
        kept = {moment['age']: moment for moment in made.kept[0]}
        assert set(kept) == {rl.KEPT_EVERY, rl.KEPT_EVERY * 2}
        made.data[0].qpos[made.body.cube + 2] = 0.1  # The cube is on the floor.
        _, _, _, ended, _, info = made.step(still(made))
        assert ended[0] and info['how'][0] == 3
        assert [moment['age'] for moment in made.troubles] == [rl.KEPT_EVERY]  # Not the last moment: too late.
        assert made.age[0] == 0 and not made.full[0] and not made.kept[0]  # And it is back there.
        assert made.cube[0, 2] > WORKCELL.table_top and np.allclose(made.command[0], kept[rl.KEPT_EVERY]['command'])
        _, _, _, ended, _, _ = made.step(still(made))
        assert not ended[0]
    finally:
        made.close()


def test_a_scripted_demonstration_is_run_in_the_light_scene(demonstrations, tmp_path, monkeypatch):
    """One that never gets to the box is no demonstration; several files of them are one."""
    from robot_platform.rl import scripted

    asked = []

    class Waits:
        taught = None

        def start_pose(self, context):
            return np.asarray(READY[7:] + READY[:7])

        def __call__(self, observation):
            asked.append(observation)
            return np.asarray(READY[7:] + READY[:7])[None, :]

    monkeypatch.setattr(scripted, 'LONGEST', 5)
    context = SimpleNamespace(joint_names=rl.NAMES[7:] + rl.NAMES[:7], workcell=WORKCELL)
    made = rl.Practice(demonstrations, 1, threads=1)
    cube = np.array([*WORKCELL.cube_start[:2], WORKCELL.table_top + WORKCELL.cube_half, 1.0, 0.0, 0.0, 0.0])
    try:
        assert scripted.run(made, Waits(), context, cube) == (None, 'ran out of time')
    finally:
        made.close()
    assert [round(o['t'] * 15) for o in asked] == list(range(5))
    assert np.abs(asked[-1]['q'] - (READY[7:] + READY[:7])).max() < 0.02  # In the receiver's order.
    both = rl.Demonstrations.join([demonstrations, demonstrations])
    assert len(both.layouts) == 2 and sorted(set(both.arrays['demo'])) == [0, 1]
    assert len(both.arrays['q']) == 2 * FRAMES


def network(path, inputs, outputs, seed):
    rng = np.random.default_rng(seed)
    sizes = [inputs, 8, outputs]
    arrays = {'mean': np.zeros(inputs), 'std': np.ones(inputs)}
    for k in range(2):
        arrays[f'w{k}'], arrays[f'b{k}'] = 0.01 * rng.normal(size=(sizes[k + 1], sizes[k])), np.zeros(sizes[k + 1])
    np.savez(path, about='{}', **arrays)


def test_what_was_learned_runs_as_the_evaluators_policy(practice, tmp_path):
    from robot_platform.evaluation.policies import load_policy

    learned.describe(practice, tmp_path)
    network(tmp_path / 'plan.npz', rl.OBSERVED, learned.AHEAD * 14, 1)
    network(tmp_path / 'best.npz', rl.OBSERVED + 27, 14, 2)
    policy = load_policy(f'rl:{tmp_path}')
    assert policy.privileged and policy.execute_steps == 1 and policy.action_dt == pytest.approx(1 / 15)
    names = rl.NAMES[7:] + rl.NAMES[:7]  # The receiver lists them in an order of its own.
    context = SimpleNamespace(joint_names=names, workcell=WORKCELL, lower=np.full(14, -4.0), upper=np.full(14, 5.2))
    policy.reset(context)
    start = policy.start_pose(context)
    assert start[7:] == pytest.approx(READY[:7]) and start[:7] == pytest.approx(READY[7:])
    scene = {
        'cube_position': [*WORKCELL.cube_start[:2], 0.53],
        'cube_quaternion': [1.0, 0.0, 0.0, 0.0],
        'jaw_contacts': {'left': [0, 1], 'right': []},
        'first_gripper': 'left',
        'handoff': False,
    }
    last = start
    for _ in range(20):  # Through a plan's end and into the next.
        rows = policy({'q': last, 'scene': scene})
        assert rows.shape == (2, 14) and np.allclose(rows[0], last, atol=1e-9) or _ > 0
        moved = np.abs(rows[1] - rows[0])
        assert np.all(moved[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] < 0.06)  # No joint is asked to jump.
        last = rows[1]
    with pytest.raises(ValueError, match='RL practised'):
        policy.reset(SimpleNamespace(joint_names=names[:-1], workcell=WORKCELL))
    assert 'privileged' in policy.describe()['kind']
    # It is told where the cube is, which nothing on the robot knows: never a policy for the arms.
    with pytest.raises(ValueError, match='trained checkpoint'):
        validate_request({'kind': 'policy', 'policy': f'rl:{tmp_path}'}, live=True)

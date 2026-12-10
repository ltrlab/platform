"""The task scene's speed-ups take the same values as the steps they replace (scripts/sim/scene_step_cost.py checks
whole runs, every physics step, bit for bit): the posed steps worked out ahead, the audit's shortcut while the robot
is clear of everything, and the joint map applied by array."""

import json
from pathlib import Path

import mujoco
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
import pytest

from robot_platform.simulation.minerva_sim import ModelPose
from robot_platform.simulation.task_scene import MinervaTaskScene

FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


def fixture_map():
    mapping = {n: {'actuator': n, 'scale': 1.0, 'offset': 0.0} for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = {'actuator': f'{side}_gripper', 'scale': 0.01, 'offset': 0.0}
    return mapping


def contact_updates(seconds):
    """The contact fixture's updates for its first `seconds`: the cube picked up, and the arms into each other."""
    waypoints, step_s, updates = FIXTURE['waypoints'], FIXTURE['step_s'], []
    q = np.array(waypoints[0]['q'])
    for point in waypoints[1:]:
        target = np.array(point['q'])
        updates += [q + (target - q) * (k + 1) / point['steps'] for k in range(point['steps'])]
        q = target
    return np.array(waypoints[0]['q']), updates[: round(seconds / step_s)], step_s


def free_updates(seconds=0.5, step_s=0.0335):
    """Small moves of both arms from hanging, clear of the table, bucket and each other."""
    start = np.zeros(len(NAMES))
    k = np.arange(len(NAMES))
    return start, [start + 0.05 * np.sin(4 * t + 0.4 * k) for t in np.arange(1, round(seconds / step_s) + 1) * step_s]


def play(start, updates, step_s, ahead):
    """Every update's state after it (time, qpos, qvel, mocap, surface velocities) and the events, the posed steps
    taken ahead or one at a time."""
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24)
    if not ahead:
        scene._posed_steps_ahead = scene._posed_steps
    trace = []
    try:
        scene._q = start.copy()
        scene.reset()
        for q in updates:
            scene.update(q, step_s)
            trace.append(
                np.concatenate(
                    (
                        [scene.data.time],
                        scene.data.qpos,
                        scene.data.qvel,
                        scene.data.mocap_pos.ravel(),
                        scene.data.mocap_quat.ravel(),
                        scene.model.geom_surfacevel.ravel(),
                    )
                )
            )
        events = [dict(e) for e in scene.events]
        invalid = dict(scene._invalid_contacts)
    finally:
        scene.close()
    return np.array(trace), events, invalid


@pytest.mark.parametrize('motion', ['free', 'contact'])
def test_posed_steps_worked_out_ahead_take_the_same_values_as_one_at_a_time(motion):
    start, updates, step_s = free_updates() + (0.0335,) if motion == 'free' else contact_updates(3.2)
    ahead, ahead_events, ahead_invalid = play(start, updates, step_s, ahead=True)
    stepped, stepped_events, stepped_invalid = play(start, updates, step_s, ahead=False)
    assert np.array_equal(ahead, stepped)  # Bit for bit, at every update.
    assert ahead_events == stepped_events and ahead_invalid == stepped_invalid
    if motion == 'contact':  # The fixture's pickup, and its arms passing into each other (the audit's slow path).
        kinds = [e['kind'] for e in ahead_events]
        assert 'pickup' in kinds and 'forbidden_robot_robot_penetration' in kinds


@pytest.fixture(scope='module')
def scene():
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24)
    yield scene
    scene.close()


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.floats(-1.2, 1.2), min_size=len(NAMES), max_size=len(NAMES)), st.floats(-0.03, 0.03))
def test_bounds_found_clear_hide_no_pair_the_cull_would_find(scene, q, nudge):
    """Wherever the audit's shortcut says the robot is clear (_clear_of_everything), the bounds cull it skips finds
    no pair, at any margin it uses, and in poses nudged off the ones the clear bounds were found at."""
    q = np.array(q)
    scene._clear_bounds, scene._clear_wait = None, 0
    scene._pose(q)
    scene.mj.mj_forward(scene.model, scene.data)
    clear = scene._clear_of_everything(*scene._body_world_bounds())
    if clear:
        assert scene._overlapping(1e-12) == []
    scene._pose(q + nudge)
    scene.mj.mj_forward(scene.model, scene.data)
    if scene._clear_of_everything(*scene._body_world_bounds()):
        assert scene._overlapping(1e-12) == []


def test_changed_table_bounds_drop_the_bounds_found_clear_of_them(scene):
    scene._clear_bounds, scene._clear_wait = None, 0
    scene._pose(np.zeros(len(NAMES)))
    scene.mj.mj_forward(scene.model, scene.data)
    assert scene._clear_of_everything(*scene._body_world_bounds())  # Hanging: clear of everything.
    before = scene.model.geom_aabb[scene._environment_ids].copy()
    try:
        scene.model.geom_aabb[scene._environment_ids, 3:] = 10.0  # The table and bucket now reach the robot.
        assert not scene._clear_of_everything(*scene._body_world_bounds())
        assert scene._overlapping(1e-12)
    finally:
        scene.model.geom_aabb[scene._environment_ids] = before
        scene._environment_kept = None


def test_the_joint_map_by_array_poses_as_one_joint_at_a_time(scene):
    rng = np.random.default_rng(3)
    pose, stepwise = ModelPose(scene.fk_model, fixture_map(), NAMES), ModelPose(scene.fk_model, fixture_map(), NAMES)
    stepwise._arrays = None  # One row at a time, as before.
    assert pose._arrays is not None
    first, second = mujoco.MjData(scene.fk_model), mujoco.MjData(scene.fk_model)
    for _ in range(50):
        q = rng.uniform(-3, 3, len(NAMES))
        pose.apply(first, q)
        stepwise.apply(second, list(q))  # A list too, as receiver rows come.
        assert np.array_equal(first.qpos, second.qpos) and np.array_equal(first.xpos, second.xpos)


@pytest.mark.parametrize('lean', [0.0, 0.35])
def test_the_audits_worked_out_ahead_query_the_pairs_each_steps_own_audit_does(lean):
    """_audits_ahead against _audit_penetration, step by step: the same pairs in the same order, for the arms handing
    the cube over and, leaning, driven into the table and each other. Near the table the per-step audit cost more than
    the physics and ran helm --sim's scene slower than real time, which ended it."""
    start, updates, step_s = contact_updates(6.0)
    tilt = np.array([lean if name.endswith(('j2', 'j4')) else 0.0 for name in NAMES])
    asked = {}
    for ahead in (True, False):
        scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24)
        if not ahead:
            scene._posed_steps_ahead = scene._posed_steps
        asked[ahead], audit = [], scene._audit_pairs
        scene._audit_pairs = lambda pairs: (
            asked[ahead].extend((round(scene.data.time, 6), *pair) for pair in pairs),
            audit(pairs),
        )
        try:
            scene._q = start + tilt
            scene.reset()
            for q in updates:
                scene.update(q + tilt, step_s)
            asked[ahead].append([(e['kind'], e.get('geoms'), e.get('depth_m')) for e in scene.events])
        finally:
            scene.close()
    assert len(asked[True]) > 100  # Pairs were near: this is not the clear case.
    assert asked[True] == asked[False]

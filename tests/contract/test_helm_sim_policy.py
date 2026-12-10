"""Policy mode in helm --sim: the policy reads the simulated cameras the robot's way (the capture profile's bounds and
roles on the simulation's endpoints: simulation.live_cameras.capture_profile), and its rollout is recorded with each
frame labelled as the robot's capture labels it (policy, in TELEOP). Scripted leaders, a scripted policy, a stepped
clock and the real receiver, scene, renderer and cameras: a correctness contract, not a timing one."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import h5py
import numpy as np
import pytest

from robot_platform.helm.teleop import TeleopCore
from robot_platform.simulation.live_cameras import CAMERA_ROLES, free_endpoints

_spec = importlib.util.spec_from_file_location('helm_sim_policy_fixtures', Path(__file__).with_name('test_helm_sim.py'))
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)
helm, pytestmark = fixtures.helm, fixtures.pytestmark


class Still:
    """A policy that holds the arms where they are (its chunks repeat the reference pose) and looks at every camera
    each time it is asked, as a camera policy does."""

    name = 'still'
    action_dt = 0.1

    def __init__(self, reader):
        self.reader, self.seen, self.failures = reader, [], 0

    def reset(self, context):
        self.home = np.asarray(context.home, dtype=float)

    def __call__(self, observation):
        try:
            images, ages = self.reader.latest()
            self.seen.append(({role: image.shape for role, image in images.items()}, ages))
        except ValueError:
            self.failures += 1  # No fresh coherent set yet: a real policy's chunk would go stale.
        return np.tile(self.home, (20, 1))


class Worker:
    """PolicyWorker's interface, answering each observation on the next poll."""

    def __init__(self, policy, names, context):
        self.policy, self.closed, self.queue = policy, False, []
        policy.reset(SimpleNamespace(joint_names=tuple(names), index=0, **context))
        self.info = {'name': policy.name, 'action_dt': policy.action_dt, 'camera_roles': list(CAMERA_ROLES)}

    def ready(self, timeout_s=None):
        return self.info

    def ask(self, request, obs_time, state):
        self.queue.append({'request': request, 'chunk': self.policy(dict(state, t=obs_time)), 'inference_ms': 1.0})

    def poll(self):
        ready, self.queue = self.queue, []
        return ready

    def close(self):
        self.policy.reader.close()
        self.closed = True


@pytest.mark.serial  # Real rendering on a wall-clock wait: the gate runs it alone.
def test_a_policy_sees_the_simulated_cameras_and_its_rollout_is_recorded_as_the_policys(helm, tmp_path):
    live = free_endpoints((*CAMERA_ROLES, 'head_pose'))  # As helm --sim gives them.
    session = fixtures.sim_session(
        helm, tmp_path, 'minerva-teleop-direct.json', task_scene=True, workcell='synthetic', live=live
    )
    cameras_profile = session._policy_cameras(True)
    assert {role: camera['endpoint'] for role, camera in cameras_profile['cameras'].items()} == {
        role: live[role] for role in CAMERA_ROLES
    }
    clock = fixtures.Clock()
    leaders = fixtures.Leaders(clock)
    opened = []

    def open_policy(spec, names, context, cameras=None):
        assert spec == 'still' and cameras is not None  # The simulated cameras, as the robot's are given.
        policy = Still(cameras.open(list(CAMERA_ROLES)))
        opened.append(Worker(policy, names, context))
        return opened[-1]

    bundle = dict(session._bundle(), source={'kind': 'policy', 'policy': 'still'}, policy_cameras=cameras_profile)
    core = TeleopCore(bundle, open_leaders=lambda _profile: leaders, clock=clock, open_policy=open_policy)
    view = None

    def tick(key=None):
        core.tick(key, clock())
        clock.now += core.period_s
        assert core.fault is None, core.fault
        time.sleep(0.02)  # Slow wall playback, as test_helm_sim_neck: never a source gap over the scene's bound.

    def wait(predicate, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            tick()
            if predicate():
                return
        pytest.fail(f'not reached: {view.snapshot() if view else core.message}')

    try:
        core.build()
        view = core.task_capture
        wait(lambda: view.health()['available'])
        tick('I')
        wait(lambda: core.session.lifecycle.state == 'IDLE')
        tick('E')
        wait(lambda: core.session.lifecycle.state == 'HOLD')
        tick('T')
        wait(lambda: core.session.lifecycle.state == 'TELEOP')
        policy = opened[0].policy
        wait(lambda: policy.seen)  # The policy saw every simulated camera, at the recording size.
        shapes, ages = policy.seen[-1]
        assert shapes == {role: (240, 320, 3) for role in CAMERA_ROLES}
        assert all(age <= cameras_profile['max_camera_age_s'] for age in ages.values())
        wait(lambda: view.health()['capture_ready'])
        core.task_action('start_record')
        wait(lambda: (view.snapshot().get('recording') or {}).get('frames', 0) >= 16)
        core.task_action('stop_record')
        wait(lambda: (view.snapshot().get('recording') or {}).get('complete', False))
        with h5py.File(view.snapshot()['recording']['path']) as file:
            authority = [value.decode() if isinstance(value, bytes) else value for value in file['authority'][:]]
            states = [json.loads(value)['lifecycle'] for value in file['task_state'][:]]
            head = file['observations/qpos'][:, 14:]
        # No headset: the head looked at the task throughout, as Helm aims it, not straight ahead at the wall.
        assert core.head.look is not None and abs(core.head.look['head_tilt'] - core.head.zero['head_tilt']) > 0.5
        np.testing.assert_allclose(
            head, np.tile([core.head.look[m] for m in ('head_pan', 'head_tilt')], (len(head), 1)), atol=0.01
        )
        assert set(authority) == {'policy'} and set(states) == {'TELEOP'}
    finally:
        core.close()
    assert opened and opened[0].closed

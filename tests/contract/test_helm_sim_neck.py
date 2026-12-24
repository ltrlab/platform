"""helm --sim with its neck: the virtual head, steered as a headset steers it, turns the task scene's head camera, the
episodes record the head as the robot's do (simulation.neck, simulation.task_scene.with_neck_head), and the robot's
camera relay hands a headset the head's depth with the pose it was drawn at. Scripted leaders, a stepped clock and the
real receivers, scene, renderer and relay: a correctness contract, not a timing one."""

import importlib.util
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pytest

from robot_platform.helm.camera_video import DEPTH_ROLE, CameraVideo, local_relay
from robot_platform.helm.teleop import TeleopCore
from robot_platform.simulation.live_cameras import CAMERA_ROLES, free_endpoints, relay_roles
from robot_platform.simulation.neck import Neck
from robot_platform.simulation.task_scene import SIMULATED_NECK

_spec = importlib.util.spec_from_file_location('helm_sim_neck_fixtures', Path(__file__).with_name('test_helm_sim.py'))
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)
helm, pytestmark = fixtures.helm, fixtures.pytestmark


@pytest.mark.serial  # Real rendering on a wall-clock wait: the gate runs it alone.
def test_the_headset_turns_the_simulated_head_camera_and_episodes_record_the_head(helm, tmp_path):
    live = free_endpoints((*CAMERA_ROLES, 'head_pose'))  # As helm --sim gives them.
    session = fixtures.sim_session(
        helm, tmp_path, 'minerva-teleop-direct.json', task_scene=True, workcell='synthetic', live=live
    )
    bundle = session._bundle()
    assert bundle.get('head')  # A virtual session has a virtual head.
    clock = fixtures.Clock()
    leaders = fixtures.Leaders(clock)
    core = TeleopCore(bundle, open_leaders=lambda _profile: leaders, clock=clock)
    yaw, view = [0.0], None
    roles = relay_roles(live)
    video = CameraVideo(None, address=lambda: None, open_relay=local_relay(roles, live['head_pose']), roles=roles)

    def tick(key=None):
        core.head_pose(yaw[0], 0.0)  # The headset's latest pose, every cycle.
        core.tick(key, clock())
        clock.now += core.period_s
        assert core.fault is None, core.fault
        # Slow wall playback, from the scene's start as in Helm: its updates (paced on the wall clock) each take a few
        # of these 10 ms source steps, never a source gap over its 250 ms bound. Its times stay the source's.
        time.sleep(0.02)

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
        assert view is not None and core.harness.head_sample is not None
        deadline = time.monotonic() + 60
        while not view.health()['available']:
            assert not view.health()['error'], view.health()['error']
            assert time.monotonic() < deadline, 'scene and renderer did not start'
            tick()
        neck = view.snapshot()['capabilities']['neck']
        neck_spec = core._simulated_neck()
        assert neck['drawn_only'] and 'awg_rgb_camera_5' in neck['links']
        tick('I')
        for _ in range(10):
            tick()
        tick('E')
        for _ in range(40):
            tick()
        tick('T')
        wait(lambda: core.session.lifecycle.state == 'TELEOP')
        wait(lambda: view.health()['capture_ready'])
        core.task_action('start_record')
        yaw[0] = 0.4  # The headset turns: the head follows it.
        wait(lambda: (view.snapshot().get('recording') or {}).get('frames', 0) >= 16)
        core.task_action('stop_record')
        wait(lambda: (view.snapshot().get('recording') or {}).get('complete', False))
        path = Path(view.snapshot()['recording']['path'])
        with h5py.File(path) as file:
            q, qcmd = file['observations/qpos'][:], file['observations/qcmd'][:]
            pose, valid = file['observations/head_camera_pose'][:], file['timestamps/head_valid'][:]
            head_time, source_time = file['timestamps/head'][:], file['timestamps/telem'][:]
            metadata = json.loads(file.attrs['metadata_json'])
            roles, hz = set(file['observations/images']), float(file.attrs['hz'])
        assert roles == {'left_wrist', 'right_wrist', 'head'} and hz == 15.0  # As the robot's capture records.
        assert metadata['head'] == SIMULATED_NECK
        assert valid.all() and np.isfinite(pose).all() and (head_time <= source_time).all()  # Paired causally.
        assert np.array_equal(q[:, 14:], qcmd[:, 14:])  # The head's harness follows its commands exactly.
        assert np.ptp(q[:, 14]) > 0.05  # The pan turned with the headset,
        assert np.ptp(pose[:, :3], axis=0).max() > 0.005  # and the head camera moved with it.

        # A headset's 3D picture: the head's depth through the robot's relay, with the pose it was drawn at.
        token = video.subscribe(depth=True)
        frames = {}

        def depth_frame():
            nonlocal frames
            _status, frames = video.snapshot()
            return DEPTH_ROLE in frames and frames[DEPTH_ROLE][0]['depth'].get('head')

        wait(depth_frame)
        meta = frames[DEPTH_ROLE][0]['depth']
        head = meta['head']
        assert head['skew_ms'] == 0.0 and abs(head['joints']['neck_z']) > 0.05  # The turned head's, exactly.
        assert head['pose'] == Neck(neck_spec).camera_pose7(head['joints'])
        assert meta['to_color'] == {'rotation': np.eye(3).tolist(), 'translation': [0.0, 0.0, 0.0]}
        video.unsubscribe(token)
    finally:
        video.close()
        core.close()

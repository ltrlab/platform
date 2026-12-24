"""Generic LAN remote policy client and server: wire protocol, joint-name remapping, runtime task switching, GR00T
modality packing/unpacking, and ZeroMQ timeout recovery."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import zmq

from robot_platform.data import remote_policy
from robot_platform.data.lerobot_export import resolve_joints
from robot_platform.data.remote_policy import (
    KIND,
    HoldStillBackend,
    RemotePolicy,
    RemotePolicyServer,
    assemble_groot_observation,
    extract_groot_chunk,
    ping,
    validate_meta,
    write_config,
)
from robot_platform.evaluation.policies import load_policy
from robot_platform.helm.episode_worker import list_policies
from robot_platform.teleop.policy_source import validate_request
from robot_platform.teleop.policy_worker import PolicyWorker

JOINTS = list(resolve_joints('left,right'))
CAMERAS = ['left_wrist', 'right_wrist', 'head']


class TaskConditionedBackend:
    """Test backend that encodes the active task, camera pixel levels and reset flag into the returned chunk."""

    def __init__(self):
        self.calls = []

    def __call__(self, state, images, *, task='', joints=(), modality_state=None, reset=False):
        self.calls.append(
            {
                'state': state.copy(),
                'roles': list(images),
                'levels': {role: int(img[0, 0, 0]) for role, img in images.items()},
                'task': task,
                'joints': joints,
                'modality_state': modality_state,
                'reset': reset,
            }
        )
        if task == 'fail':
            raise RuntimeError('backend task failure')
        bias = 0.5 if 'reverse' in task else 0.1
        return np.tile(state + bias, (8, 1))


def start_zmq_server(backend, *, endpoint='tcp://127.0.0.1:*'):
    """Run RemotePolicyServer on an ephemeral or fixed loopback port in a background thread."""
    if endpoint.endswith(':*'):
        context = zmq.Context()
        probe = context.socket(zmq.REP)
        probe.setsockopt(zmq.LINGER, 0)
        probe.bind(endpoint)
        endpoint = probe.getsockopt(zmq.LAST_ENDPOINT).decode()
        probe.close(0)
        context.term()

    stop, ready = threading.Event(), threading.Event()
    server = RemotePolicyServer(backend)
    thread = threading.Thread(
        target=server.serve_forever,
        args=(endpoint,),
        kwargs={'stop_event': stop, 'ready_event': ready},
        daemon=True,
    )
    thread.start()
    assert ready.wait(5.0), 'server thread did not bind in time'
    return endpoint, stop, thread


class StubCameras:
    def __init__(self, frames):
        self.frames = frames

    def open(self, roles):
        chosen = {role: self.frames[role] for role in roles}
        ages = {role: 0.01 for role in roles}
        return SimpleNamespace(latest=lambda: (chosen, ages), close=lambda: None)


def test_write_config_validation_and_helm_policy_listing(tmp_path):
    policy_dir = tmp_path / 'policies' / 'smolvla-handoff'
    meta = write_config(
        policy_dir,
        endpoint='tcp://127.0.0.1:5580',
        policy_type='smolvla',
        joints='left,right',
        task='Pick up the cube and hand it over.',
        image_encoding='raw',
    )
    assert meta['kind'] == KIND and meta['joints'] == JOINTS and meta['camera_roles'] == CAMERAS
    listed = list_policies(tmp_path / 'policies')
    assert len(listed) == 1
    row = listed[0]
    assert row['error'] is None
    assert row['kind'] == KIND and row['spec'] == f'remote:{policy_dir}'
    assert row['endpoint'] == 'tcp://127.0.0.1:5580' and row['task'] == 'Pick up the cube and hand it over.'
    assert row['joints'] == 14 and row['policy_type'] == 'smolvla'

    for bad, match in (
        ({'endpoint': 'http://127.0.0.1:5580'}, 'tcp://'),
        ({'policy_type': ''}, 'policy_type'),
        ({'image_encoding': 'png'}, 'image_encoding'),
        ({'timeout_ms': 0}, 'timeout_ms'),
        ({'replan_s': 1.0}, 'replan_s'),  # Helm follows no answer that old.
        ({'replan_s': '0.7'}, 'replan_s'),
        ({'joints': ['a', 'a']}, 'each joint once'),
    ):
        with pytest.raises(ValueError, match=match):
            validate_meta(dict(meta, **bad))


def test_remote_policy_over_zmq_handles_joint_remapping_task_switching_and_worker_lifecycle(tmp_path):
    backend = TaskConditionedBackend()
    endpoint, stop, thread = start_zmq_server(backend)
    try:
        policy_dir = tmp_path / 'smolvla-01'
        write_config(
            policy_dir,
            endpoint=endpoint,
            policy_type='smolvla',
            joints='left,right',
            image_shape_chw=(3, 24, 32),
            image_encoding='raw',
            task='handoff cube into box',
        )
        assert validate_request({'policy': f'remote:{policy_dir}', 'task': '  reverse   handoff '}, live=True) == {
            'kind': 'policy',
            'policy': f'remote:{policy_dir}',
            'task': 'reverse handoff',
        }
        policy = load_policy(f'remote:{policy_dir}')
        assert isinstance(policy, RemotePolicy)
        assert len(backend.calls) == 1 and backend.calls[0]['reset'] is True  # Warmup call on load.

        # Receiver lists grippers after both arms instead of after each arm.
        receiver = tuple(JOINTS[:6] + JOINTS[7:13] + [JOINTS[6], JOINTS[13]])
        policy.reset(SimpleNamespace(joint_names=receiver))
        pos = {name: idx / 100.0 for idx, name in enumerate(JOINTS)}
        frames = {role: np.full((24, 32, 3), 20 * (i + 1), dtype=np.uint8) for i, role in enumerate(reversed(CAMERAS))}
        chunk = policy({'q': np.array([pos[name] for name in receiver]), 'images': frames})
        assert chunk.shape == (8, 14)
        assert np.allclose(chunk[0], [pos[name] + 0.1 for name in receiver])
        last_call = backend.calls[-1]
        assert last_call['reset'] is True and last_call['task'] == 'handoff cube into box'
        assert np.allclose(last_call['state'], [pos[name] for name in JOINTS])
        assert last_call['levels'] == {'head': 20, 'right_wrist': 40, 'left_wrist': 60}
        assert set(last_call['modality_state']) == {'left_arm', 'left_gripper', 'right_arm', 'right_gripper'}

        # Switching task mid-session updates conditioning and flags reset=True on the next step.
        policy.set_task('reverse task')
        chunk2 = policy({'q': np.array([pos[name] for name in receiver]), 'images': frames})
        assert np.allclose(chunk2[0], [pos[name] + 0.5 for name in receiver])
        assert backend.calls[-1]['task'] == 'reverse task' and backend.calls[-1]['reset'] is True
        policy.close()

        # PolicyWorker integration: runtime ('task', ...) switches task without restarting the worker.
        worker = PolicyWorker(
            f'remote:{policy_dir}',
            receiver,
            context={'period_s': 0.02, 'task': 'initial worker task'},
            cameras=StubCameras(frames),
            in_process=True,
        )
        try:
            info = worker.ready(10.0)
            assert info['task'] == 'initial worker task' and info['camera_roles'] == CAMERAS
            worker.set_task('reverse worker task')
            worker.ask(1, 1.0, {'q': [pos[n] for n in receiver], 'qcmd': [pos[n] for n in receiver]})
            deadline = time.monotonic() + 5.0
            replies = []
            while not replies and time.monotonic() < deadline:
                replies = worker.poll()
                time.sleep(0.01)
            assert len(replies) == 1 and 'chunk' in replies[0]
            assert np.allclose(replies[0]['chunk'][0], [pos[n] + 0.5 for n in receiver])

            # Server-side failure is reported cleanly without killing the worker or server.
            worker.set_task('fail')
            worker.ask(2, 2.0, {'q': [pos[n] for n in receiver], 'qcmd': [pos[n] for n in receiver]})
            replies = []
            deadline = time.monotonic() + 5.0
            while not replies and time.monotonic() < deadline:
                replies = worker.poll()
                time.sleep(0.01)
            assert 'backend task failure' in replies[0]['error']
        finally:
            worker.close()

        # Ping helper verifies latency and chunk shape.
        report = ping(policy_dir, count=3)
        assert report['chunk_shape'] == [8, 14] and report['count'] == 3 and report['rtt_median_ms'] >= 0
    finally:
        stop.set()
        thread.join(2.0)


def test_zmq_client_recovers_after_timeout_without_wedging(tmp_path):
    """If the LAN server stalls once, ZmqPolicyClient resets its REQ socket so the next cycle succeeds."""
    context = zmq.Context()
    probe = context.socket(zmq.REP)
    probe.setsockopt(zmq.LINGER, 0)
    probe.bind('tcp://127.0.0.1:*')
    endpoint = probe.getsockopt(zmq.LAST_ENDPOINT).decode()
    probe.close(0)
    context.term()

    policy_dir = tmp_path / 'hold'
    write_config(
        policy_dir,
        endpoint=endpoint,
        policy_type='hold_still',
        joints='left,right',
        image_shape_chw=(3, 12, 16),
        timeout_ms=200,
    )
    policy = RemotePolicy(policy_dir, warmup=0)
    frames = {role: np.zeros((12, 16, 3), dtype=np.uint8) for role in CAMERAS}
    with pytest.raises(TimeoutError, match='did not answer within 200 ms'):
        policy({'q': np.zeros(14), 'images': frames})

    # Now start the server on that endpoint; the same RemotePolicy instance must recover on the next call.
    _, stop, thread = start_zmq_server(HoldStillBackend(chunk_size=5), endpoint=endpoint)
    try:
        policy._transport.timeout_ms = 2000
        chunk = policy({'q': np.full(14, 0.25), 'images': frames})
        assert chunk.shape == (5, 14) and np.allclose(chunk, 0.25)
    finally:
        policy.close()
        stop.set()
        thread.join(2.0)


def test_groot_observation_and_action_chunk_modality_roundtrip():
    state = np.arange(14, dtype=np.float32) / 10.0
    images = {role: np.full((24, 32, 3), idx, dtype=np.uint8) for idx, role in enumerate(CAMERAS)}
    obs = assemble_groot_observation(state, images, JOINTS, 'place cube in box')
    assert obs['state.left_arm'].shape == (1, 6) and np.allclose(obs['state.left_arm'][0], state[:6])
    assert obs['state.left_gripper'].shape == (1, 1) and np.allclose(obs['state.left_gripper'][0], state[6:7])
    assert obs['state.right_arm'].shape == (1, 6) and np.allclose(obs['state.right_arm'][0], state[7:13])
    assert obs['state.right_gripper'].shape == (1, 1) and np.allclose(obs['state.right_gripper'][0], state[13:14])
    assert obs['video.head'].shape == (1, 24, 32, 3)
    assert obs['annotation.human.action.task_description'] == ['place cube in box']

    raw_n16_tuple = (
        {
            'action.left_arm': np.ones((1, 16, 6), dtype=np.float32) * 0.1,
            'action.left_gripper': np.ones((1, 16, 1), dtype=np.float32) * 0.2,
            'action.right_arm': np.ones((1, 16, 6), dtype=np.float32) * 0.3,
            'action.right_gripper': np.ones((1, 16, 1), dtype=np.float32) * 0.4,
        },
        {'denoising_steps': 4},
    )
    chunk = extract_groot_chunk(raw_n16_tuple, JOINTS)
    assert chunk.shape == (16, 14)
    assert np.allclose(chunk[0, :6], 0.1) and np.allclose(chunk[0, 6], 0.2)
    assert np.allclose(chunk[0, 7:13], 0.3) and np.allclose(chunk[0, 13], 0.4)


def test_write_config_reads_dataset_info_json(tmp_path):
    info = tmp_path / 'info.json'
    info.write_text(
        json.dumps(
            {
                'fps': 15,
                'features': {
                    'observation.state': {'names': JOINTS},
                    'observation.images.left_wrist': {
                        'shape': [240, 320, 3],
                        'names': ['height', 'width', 'channels'],
                    },
                    'observation.images.head': {
                        'shape': [240, 320, 3],
                        'names': ['height', 'width', 'channels'],
                    },
                },
            }
        ),
        encoding='utf-8',
    )
    out = tmp_path / 'groot-policy'
    assert (
        remote_policy.main(
            [
                'write-config',
                str(out),
                '--endpoint',
                'tcp://127.0.0.1:5581',
                '--policy-type',
                'groot',
                '--dataset-info',
                str(info),
            ]
        )
        == 0
    )
    written = json.loads((out / 'minerva_policy.json').read_text(encoding='utf-8'))
    assert written['camera_roles'] == ['left_wrist', 'head']
    assert written['image_shape_chw'] == [3, 240, 320]


def test_a_remote_policy_is_followed_for_a_while_before_it_is_asked_again(tmp_path):
    """Without it Helm asks again as soon as an answer arrives, as it did the first ACT on the arms (2026-12-21)."""
    options = dict(endpoint='tcp://127.0.0.1:5580', policy_type='act', task='Pick up the bird.')
    assert write_config(tmp_path / 'new', **options)['replan_s'] == 0.7
    assert write_config(tmp_path / 'own', **options, replan_s=0.4)['replan_s'] == 0.4
    for name, follow in (('new', 0.7), ('own', 0.4)):
        policy = RemotePolicy(tmp_path / name, warmup=0, transport=object())
        assert policy.replan_s == follow and policy.describe()['replan_s'] == follow
    path = tmp_path / 'new' / 'minerva_policy.json'  # As the policies already on the robot: written without it.
    meta = json.loads(path.read_text(encoding='utf-8'))
    del meta['replan_s']
    path.write_text(json.dumps(meta), encoding='utf-8')
    assert RemotePolicy(tmp_path / 'new', warmup=0, transport=object()).replan_s == 0.7

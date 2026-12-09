"""The simulated cameras' live pictures (simulation.live_cameras) and the robot's own relay run locally for them
(helm.camera_video.local_relay): loopback only, never the robot's ports, drawn only while someone watches, and no
SSH anywhere."""

import json
import time

import numpy as np
import pytest
import zmq

from robot_platform.helm import camera_video_worker
from robot_platform.helm.camera_video import CameraVideo, local_relay
from robot_platform.simulation import live_cameras
from robot_platform.simulation.live_cameras import LivePublisher, free_endpoints, port, relay_roles


def until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError('condition not reached in time')


def picture(value, shape=(48, 64, 3)):
    return np.full(shape, value, dtype=np.uint8)


def test_live_endpoints_are_loopback_and_never_the_robots():
    endpoints = free_endpoints(('left_wrist', 'right_wrist', 'head', 'head_pose'))
    ports = [port(endpoint) for endpoint in endpoints.values()]
    assert len(set(ports)) == 4 and not set(ports) & live_cameras.ROBOT_PORTS
    assert all(endpoint.startswith('tcp://127.0.0.1:') for endpoint in endpoints.values())
    for refused in ('tcp://127.0.0.1:5564', 'tcp://127.0.0.1:5596', 'tcp://0.0.0.0:7000', 'tcp://192.0.2.1:7000', 7000):
        with pytest.raises(ValueError):
            port(refused)
    assert relay_roles(endpoints) == {
        'left_wrist': (port(endpoints['left_wrist']), 'left_wrist'),
        'right_wrist': (port(endpoints['right_wrist']), 'right_wrist'),
        'head': (port(endpoints['head']), 'scene_cam'),  # The identity the robot's capture profile names.
    }


def test_the_robots_relay_launch_takes_no_arguments_and_a_local_one_names_its_ports():
    assert camera_video_worker._arguments([]) == {}  # The robot's `python3 -u -c` launch: ROLES and HEAD_POSE.
    options = camera_video_worker._arguments(
        ['--roles', json.dumps({'head': [7001, 'scene_cam']}), '--head-pose', 'tcp://127.0.0.1:7002']
    )
    assert options == {'roles': {'head': (7001, 'scene_cam')}, 'head_pose': 'tcp://127.0.0.1:7002'}
    for argv in (
        ['--roles', json.dumps({'tail': [7001, 'x']})],
        ['--roles', json.dumps({'head': ['7001', 'scene_cam']})],
        ['--roles', '[]'],
        ['--head-pose', 'tcp://192.0.2.1:7002'],
        ['--anything', 'x'],
    ):
        with pytest.raises(ValueError):
            camera_video_worker._arguments(argv)


def test_the_publisher_draws_only_while_someone_subscribes_and_at_most_at_its_rate():
    endpoints = free_endpoints(('head',))
    clock = [100.0]
    publisher = LivePublisher(endpoints, rate_hz=10.0, clock=lambda: clock[0])
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.LINGER, 0)
    try:
        assert publisher.error is None and publisher.wanted() == () and publisher.due() == ()
        subscriber.setsockopt(zmq.SUBSCRIBE, b'')
        subscriber.connect(endpoints['head'])
        until(lambda: publisher.wanted() == ('head',))
        assert publisher.due() == ('head',)
        assert publisher.due() == ()  # Within a tenth of a second of the last.
        clock[0] += 0.1
        assert publisher.due() == ('head',)
        stamp = time.time()
        publisher.offer({'head': picture(90), 'left_wrist': picture(10)}, stamp)  # No left wrist endpoint: dropped.
        until(lambda: subscriber.poll(50))
        parts = subscriber.recv_multipart()
        header, jpeg = camera_video_worker.camera_packet(parts, 'scene_cam', time.time())  # The relay's own check.
        assert header['source_timestamp'] == stamp and jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9')
        subscriber.close(0)
        until(lambda: publisher.wanted() == ())  # The last subscriber gone: nothing more is drawn.
    finally:
        subscriber.close(0)
        publisher.close()
        context.term()


def test_a_taken_port_leaves_the_publisher_failed_and_quiet():
    context = zmq.Context()
    holder = context.socket(zmq.PUB)
    holder.setsockopt(zmq.LINGER, 0)
    taken = holder.bind_to_random_port('tcp://127.0.0.1')
    try:
        publisher = LivePublisher({'head': f'tcp://127.0.0.1:{taken}'})
        assert publisher.error and publisher.wanted() == () and publisher.due() == ()
        publisher.offer({'head': picture(1)})  # Never raises.
        publisher.close()
    finally:
        holder.close(0)
        context.term()


def test_a_simulations_relay_runs_here_on_its_own_endpoints_and_never_opens_ssh(monkeypatch):
    import robot_platform.ops.ssh as ssh

    opened = []
    monkeypatch.setattr(ssh, 'connect', lambda *args, **kwargs: opened.append(args))
    monkeypatch.setattr(ssh, 'open_command', lambda *args, **kwargs: opened.append(args))
    endpoints = free_endpoints(('left_wrist', 'right_wrist', 'head', 'head_pose'))
    roles = relay_roles(endpoints)
    publisher = LivePublisher({role: endpoints[role] for role in roles})
    video = CameraVideo(None, address=lambda: None, open_relay=local_relay(roles, endpoints['head_pose']), roles=roles)
    try:
        assert '-I' in video.open_relay.command  # The worker's folder is not on its import path.
        token = video.subscribe()
        until(lambda: set(publisher.wanted()) == set(roles), timeout=10)  # The relay follows every simulated camera.

        def fresh():
            publisher.offer({role: picture(40 * k + 20) for k, role in enumerate(roles)})
            status, frames = video.snapshot()
            return set(frames) == set(roles) and all(status['cameras'][role]['fresh'] for role in roles)

        until(fresh, timeout=10)
        _status, frames = video.snapshot()
        assert all(jpeg.startswith(b'\xff\xd8') for _header, jpeg in frames.values())
        video.unsubscribe(token)
        until(lambda: publisher.wanted() == (), timeout=10)  # The last viewer gone, the relay is gone too.
    finally:
        video.close()
        publisher.close()
    assert not opened

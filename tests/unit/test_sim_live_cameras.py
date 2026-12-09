"""The simulated cameras' live pictures (simulation.live_cameras) and the robot's own relay run locally for them
(helm.camera_video.local_relay): loopback only, never the robot's ports, drawn only while someone watches, and no
SSH anywhere."""

import json
from pathlib import Path
import time

import numpy as np
import pytest
import zmq

from robot_platform.helm import camera_video_worker
from robot_platform.helm.camera_video import CameraVideo, local_relay
from robot_platform.simulation import live_cameras
from robot_platform.simulation.live_cameras import (
    DEFAULT_VIEW,
    OVERVIEW_SIZE,
    OVERVIEW_TTL_S,
    LivePublisher,
    OverviewCamera,
    ViewControl,
    free_endpoints,
    port,
    relay_roles,
    view_request,
)


ROOT = Path(__file__).resolve().parents[2]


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


def test_a_view_request_is_held_to_what_the_overview_draws():
    assert view_request({'azimuth': -30, 'elevation': -120, 'distance': 9}) == {
        'azimuth': 330.0,
        'elevation': -89.0,
        'distance': 6.0,
    }
    assert view_request({'azimuth': 725, 'elevation': 120, 'distance': 0.01}) == {
        'azimuth': 5.0,
        'elevation': 89.0,
        'distance': 0.3,
    }
    for refused in (None, [], {}, {**DEFAULT_VIEW, 'azimuth': 'east'}, {**DEFAULT_VIEW, 'distance': float('nan')}):
        with pytest.raises(ValueError):
            view_request(refused)
    # The relay takes the overview only as a simulation's role, given locally.
    options = camera_video_worker._arguments(['--roles', json.dumps({'overview': [7003, 'sim_overview']})])
    assert options == {'roles': {'overview': (7003, 'sim_overview')}}
    assert 'overview' not in camera_video_worker.ROLES


def test_the_overview_is_drawn_where_the_page_aims_it_and_only_while_asked():
    from robot_platform.simulation.task_scene import MinervaTaskScene

    fixture = json.loads((ROOT / 'tests/fixtures/minerva_task_contact_path.json').read_text())
    names = fixture['joint_names']
    joint_map = {n: {'actuator': n, 'scale': 1.0, 'offset': 0.0} for n in names if 'arm' in n}
    scene = MinervaTaskScene(joint_map, names, width=32, height=24)
    endpoint = free_endpoints(('view',))['view']
    clock = [100.0]
    control, overview = ViewControl(endpoint), None
    try:
        overview = OverviewCamera(scene, endpoint, clock=lambda: clock[0])
        assert not overview.wanted()  # Nobody asked.
        view = {'azimuth': 45.0, 'elevation': -30.0, 'distance': 2.0}
        until(lambda: control.send(view) and overview.wanted())  # The SUB joins asynchronously: ask until it hears.
        assert overview.view == view
        picture = overview.render()
        assert picture.shape == (OVERVIEW_SIZE[1], OVERVIEW_SIZE[0], 3) and picture.std() > 5
        assert (overview.camera.azimuth, overview.camera.elevation, overview.camera.distance) == (45.0, -30.0, 2.0)
        time.sleep(0.2)
        overview.wanted()  # Take any request still on its way: each one renews the overview.
        clock[0] += OVERVIEW_TTL_S + 0.1
        assert not overview.wanted()  # The page stopped asking: no more overview.
    finally:
        if overview is not None:
            overview.close()
        control.close()
        scene.close()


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


def test_the_head_picture_carries_its_depth_and_pose_as_the_robots_head_camera_does():
    """The simulated head camera's frame as the robot's camera node publishes it (a depth part with the colour
    camera's registration) and the head's pose on the feed the relay joins to it (neck.head_pose.HeadPoseFeed): the
    robot's relay reads both unchanged, the pose exactly the picture's (no skew)."""
    from robot_platform.neck.head_pose import pose7
    from robot_platform.simulation.neck import Neck, neck_spec

    assert live_cameras.RELAY_CAPTURE_LAG_S == camera_video_worker.CAPTURE_LAG_S
    neck = Neck(neck_spec(ROOT / 'config/devices/minerva-head.json'))
    angles = {'neck_z': 0.3, 'neck_y': -0.2}
    head = {
        'joints': list(neck.camera.joints),
        'zero': pose7(neck.camera.zero),
        'angles': [angles[joint] for joint in neck.camera.joints],
        'pose': neck.camera_pose7(angles),
    }
    intrinsics = {'fx': 50.0, 'fy': 50.0, 'cx': 31.5, 'cy': 23.5, 'width': 64, 'height': 48}
    endpoints = free_endpoints(('head', 'head_pose'))
    publisher = LivePublisher({'head': endpoints['head']}, head_pose=endpoints['head_pose'], head_intrinsics=intrinsics)
    context = zmq.Context()
    frames, poses = context.socket(zmq.SUB), context.socket(zmq.SUB)
    try:
        for socket, endpoint in ((frames, endpoints['head']), (poses, endpoints['head_pose'])):
            socket.setsockopt(zmq.SUBSCRIBE, b'')
            socket.setsockopt(zmq.LINGER, 0)
            socket.connect(endpoint)
        until(lambda: publisher.wanted() == ('head',))
        depth = np.full((48, 64), 0.8, dtype=np.float32)
        depth[:, :8] = 0.0  # Nothing seen there.
        depth[0, 8] = 0.8004  # Rounded to the millimetre.

        def received():
            publisher.offer({'head': picture(90)}, depth={'head': depth}, head=head)
            return frames.poll(50) and frames.recv_multipart()

        parts = until(received)
        message = until(lambda: poses.poll(50) and poses.recv())
        header, _jpeg = camera_video_worker.camera_packet(parts, 'scene_cam', time.time())
        meta, packed = camera_video_worker.head_depth(parts)
        assert meta['scale'] == 0.001 and meta['to_color'] == live_cameras.SAME_CAMERA
        assert meta['color_intrinsics'] == intrinsics
        import zlib

        half = np.frombuffer(zlib.decompress(packed), dtype='<u2').reshape(24, 32)
        assert (half[:, :4] == 0).all() and (half[:, 4:] == 800).all()
        feed = camera_video_worker.HeadPoses()
        feed.add(message)
        sample = feed.at(header['source_timestamp'] - camera_video_worker.CAPTURE_LAG_S)
        assert sample == {'joints': angles, 'pose': head['pose'], 'zero': head['zero'], 'skew_ms': 0.0}
    finally:
        frames.close(0)
        poses.close(0)
        context.term()
        publisher.close()


def test_a_policy_in_simulation_reads_the_robots_capture_profile_on_the_simulations_endpoints():
    """simulation.live_cameras.capture_profile: the robot's rate, bounds, roles and recording size, with the
    simulation's endpoints in place of the camera nodes' and the head feed's; the robot's profile is left as it was."""
    from robot_platform.helm.task_capture import validate_config

    path = ROOT / 'config/devices/minerva-task-capture.json'
    robot = json.loads(path.read_text(encoding='utf-8'))
    live = free_endpoints(('left_wrist', 'right_wrist', 'head', 'head_pose'))
    simulated = validate_config(live_cameras.capture_profile(robot, live))
    assert robot == json.loads(path.read_text(encoding='utf-8'))
    assert {role: camera['endpoint'] for role, camera in simulated['cameras'].items()} == {
        role: live[role] for role in ('left_wrist', 'right_wrist', 'head')
    }
    assert simulated['head']['endpoint'] == live['head_pose']
    for key in ('hz', 'max_camera_age_s', 'max_camera_skew_s', 'camera_roles', 'recording_image_size'):
        assert simulated[key] == validate_config(robot)[key]
    robot['cameras']['head']['camera_id'] = 'another_camera'
    with pytest.raises(ValueError, match="publishes it as 'scene_cam'"):
        live_cameras.capture_profile(robot, live)

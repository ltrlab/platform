"""The simulated cameras' live pictures, published the way Minerva's camera nodes publish theirs, so Helm's own
camera relay (helm.camera_video_worker, run locally instead of over SSH) carries them to the browser and the
headset unchanged.

Each role is a ZMQ XPUB on a loopback endpoint `helm --sim` chose at start-up (`simulation['live']`, never one of
the robot's ports), sending transport.wire.pack_camera frames: a JPEG, the camera identity the robot's capture
profile names, and a wall-clock timestamp, which the relay checks against its own clock. XPUB reports when the first
subscriber arrives and when the last one leaves, so the renderer draws live pictures only while Helm's relay runs,
which is while some viewer watches. One thread owns the sockets: it follows the subscriptions, JPEG-encodes the
newest pictures offered and sends them without blocking. A picture it cannot send is dropped; an error stops the
live pictures and never reaches the renderer's loop. These are pictures to look at: recording takes its frames from
the renderer's shared memory, as before.

The head camera's frames also carry its depth, as the robot's D435 node sends it (a uint16 part with the colour
camera's registration), and the head's pose at each goes out on the head pose endpoint in the robot's head pose feed
format (neck.head_pose.HeadPoseFeed): the relay joins the two for a headset's world-locked 3D picture, as on the robot.
"""

from __future__ import annotations

import io
import json
import math
import socket as sockets
import threading
import time

LIVE_HZ = 15.0  # The head D435's rate. The relay forwards at most 10 a second per role, as it does on the robot.
# The robot's cameras, with the identities its capture profile names (config/devices/minerva-task-capture.json),
# which the relay checks (camera_video_worker.ROLES).
CAMERA_ROLES = ('left_wrist', 'right_wrist', 'head')
# The overview: the whole scene from a free camera that Helm's page orbits (OverviewCamera), the simulation's own.
OVERVIEW = 'overview'
IDENTITIES = {'left_wrist': 'left_wrist', 'right_wrist': 'right_wrist', 'head': 'scene_cam', OVERVIEW: 'sim_overview'}
# The overview's size, drawn only within OVERVIEW_TTL_S of the page's last view request, and the views it accepts.
OVERVIEW_SIZE = (640, 480)
OVERVIEW_TTL_S = 3.0
DEFAULT_VIEW = {'azimuth': 90.0, 'elevation': -20.0, 'distance': 1.8}  # The scene's own <global> view.
ELEVATION_LIMITS, DISTANCE_LIMITS = (-89.0, 89.0), (0.3, 6.0)
# The robot's camera and head-pose ports (camera_video_worker.ROLES, neck.head_pose.ENDPOINT): never the simulation's.
ROBOT_PORTS = frozenset({5563, 5564, 5565, 5596})
JPEG_QUALITY = 85
# The head's depth as the robot's D435 node publishes it: uint16 in units of a millimetre, the depth sensor at the
# colour camera (one simulated camera draws both).
DEPTH_SCALE_M = 0.001
SAME_CAMERA = {'rotation': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 'translation': [0.0, 0.0, 0.0]}
# helm.camera_video_worker.CAPTURE_LAG_S (that file is sent alone, so it is repeated here): the relay takes a robot
# camera's picture to be this much older than its timestamp and looks for the head's pose there. A simulated picture is
# drawn from one exact state, so its pose is stamped where the relay looks.
RELAY_CAPTURE_LAG_S = 0.02


def capture_profile(profile, live):
    """The robot's task capture profile (helm.task_capture.validate_config: rate, age and skew bounds, camera roles,
    recording size) with the simulation's endpoints (`live`: helm --sim's) in place of the camera nodes' and the head
    pose feed's: what a policy reads in simulation (teleop.policy_worker.CaptureCameras), the robot's way."""
    from copy import deepcopy

    result = deepcopy(profile)
    for role in result['camera_roles']:
        camera = result['cameras'][role]
        if camera.get('camera_id') != IDENTITIES.get(role):
            raise ValueError(
                f'{role}: the simulation publishes it as {IDENTITIES.get(role)!r}, not {camera.get("camera_id")!r}'
            )
        camera['endpoint'] = live[role]
    result['head'] = dict(result['head'], endpoint=live['head_pose'])
    result['notes'] = [
        *result.get('notes', []),
        "helm --sim: the simulated cameras' and head's loopback endpoints (simulation.live_cameras), this PC's clock",
    ]
    return result


def free_endpoints(names):
    """{name: 'tcp://127.0.0.1:<port>'}, one loopback port the system has free now for each name, none of them the
    robot's. Another process may take a port before its publisher binds it; that publisher then fails loudly (its
    error is the camera status) and the simulation runs on without live pictures."""
    held, endpoints = [], {}
    try:
        for name in names:
            while True:
                probe = sockets.socket(sockets.AF_INET, sockets.SOCK_STREAM)
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
                held.append(probe)  # Held until all are chosen, so no two names get one port.
                if port not in ROBOT_PORTS:
                    break
            endpoints[name] = f'tcp://127.0.0.1:{port}'
    finally:
        for probe in held:
            probe.close()
    return endpoints


def port(endpoint):
    """The port of a loopback endpoint `tcp://127.0.0.1:<port>`; anything else is refused."""
    prefix = 'tcp://127.0.0.1:'
    if not isinstance(endpoint, str) or not endpoint.startswith(prefix) or not endpoint[len(prefix) :].isdigit():
        raise ValueError(f'a simulated camera endpoint must be tcp://127.0.0.1:<port>, not {endpoint!r}')
    number = int(endpoint[len(prefix) :])
    if not 1 <= number <= 65535 or number in ROBOT_PORTS:
        raise ValueError(f'{endpoint} is not a port the simulation may use')
    return number


def relay_roles(live):
    """The relay's {role: (port, camera identity)} (camera_video_worker.run's `roles`) for the simulation's live
    endpoints."""
    return {role: (port(live[role]), IDENTITIES[role]) for role in IDENTITIES if role in live}


def jpeg(image, quality=JPEG_QUALITY):
    """An HxWx3 uint8 RGB picture as JPEG bytes."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='JPEG', quality=quality)
    return buffer.getvalue()


def view_request(payload):
    """The overview's view from a page's request ({azimuth, elevation, distance}: degrees, degrees, metres), held to
    what OverviewCamera draws: azimuth turned into [0, 360), elevation and distance clamped. Anything missing or not
    a finite number is refused."""
    if not isinstance(payload, dict):
        raise ValueError('a view is {azimuth, elevation, distance}')
    values = {}
    for key in DEFAULT_VIEW:
        value = payload.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'the view needs a finite {key}')
        values[key] = float(value)
    return {
        'azimuth': values['azimuth'] % 360.0,
        'elevation': min(max(values['elevation'], ELEVATION_LIMITS[0]), ELEVATION_LIMITS[1]),
        'distance': min(max(values['distance'], DISTANCE_LIMITS[0]), DISTANCE_LIMITS[1]),
    }


class ViewControl:
    """Helm's side of the overview: a page's view requests (view_request) sent to the renderer on a loopback endpoint
    `helm --sim` chose (`simulation['live']['view']`). Each request keeps the overview drawn for OVERVIEW_TTL_S."""

    def __init__(self, endpoint):
        import zmq

        port(endpoint)
        self._lock = threading.Lock()
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, 2)
        self._socket.bind(endpoint)

    def send(self, payload):
        """Send a page's view, as view_request holds it; returns it. Never blocks."""
        import zmq

        view = view_request(payload)
        with self._lock:
            try:
                self._socket.send(json.dumps(view).encode(), zmq.NOBLOCK)
            except zmq.Again:
                pass  # The renderer is not reading: it will take the next.
        return view

    def close(self):
        with self._lock:
            self._socket.close(0)
            self._context.term()


class OverviewCamera:
    """The renderer's side of the overview: a free camera over the whole scene, drawn at OVERVIEW_SIZE while a page
    asked for it in the last OVERVIEW_TTL_S, aimed where its latest request (ViewControl) points it. It looks at the
    middle of the robot and the cube's start, and draws what the scene's cameras draw (its visual groups and
    flags). A malformed request is ignored."""

    def __init__(self, scene, endpoint, *, clock=time.monotonic):
        import zmq

        port(endpoint)
        self.scene, self.clock = scene, clock
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.CONFLATE, 1)  # Only the newest view matters.
        self._socket.setsockopt(zmq.SUBSCRIBE, b'')
        self._socket.connect(endpoint)
        self.view, self.asked = dict(DEFAULT_VIEW), None
        mj = scene.mj
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        cube = scene.data.xpos[scene.cube_id]
        self.camera.lookat[:] = (cube[0] / 2, cube[1] / 2, cube[2] / 2)  # Between the robot's base and the cube.
        self._renderer = None

    def wanted(self):
        """Whether a page asked for the overview in the last OVERVIEW_TTL_S, taking its newest request."""
        import zmq

        while True:
            try:
                message = self._socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            try:
                self.view, self.asked = view_request(json.loads(message)), self.clock()
            except (ValueError, TypeError):
                pass
        return self.asked is not None and self.clock() - self.asked <= OVERVIEW_TTL_S

    def render(self):
        """The overview now (HxWx3 uint8), at the scene's current state."""
        from .task_scene import RENDER_FLAGS

        mj, scene = self.scene.mj, self.scene
        if self._renderer is None:
            self._renderer = mj.Renderer(scene.model, height=OVERVIEW_SIZE[1], width=OVERVIEW_SIZE[0])
        self.camera.azimuth, self.camera.elevation = self.view['azimuth'], self.view['elevation']
        self.camera.distance = self.view['distance']
        options = mj.MjvOption()
        options.geomgroup[:] = scene.visual_groups
        self._renderer.update_scene(scene.data, camera=self.camera, scene_option=options)
        for flag, value in RENDER_FLAGS.items():
            self._renderer.scene.flags[getattr(mj.mjtRndFlag, flag)] = value
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
        self._socket.close(0)
        self._context.term()


class LivePublisher:
    """The simulated cameras' live pictures on their endpoints ({role: endpoint}), newest only."""

    def __init__(
        self, endpoints, *, head_pose=None, head_intrinsics=None, rate_hz=LIVE_HZ, clock=time.monotonic, wall=time.time
    ):
        """`head_pose`: the endpoint for the head's pose feed; `head_intrinsics`: the head camera's pinhole for its
        pictures' size ({fx, fy, cx, cy, width, height}: workcell.head_pinhole), sent with its depth."""
        unknown = set(endpoints) - set(IDENTITIES)
        if unknown:
            raise ValueError(f'no simulated camera {sorted(unknown)}')
        for endpoint in (*endpoints.values(), *((head_pose,) if head_pose else ())):
            port(endpoint)
        self.endpoints, self.rate_hz, self.clock, self.wall = dict(endpoints), rate_hz, clock, wall
        self.head_pose, self.head_intrinsics = head_pose, None if head_intrinsics is None else dict(head_intrinsics)
        self.roles = tuple(role for role in IDENTITIES if role in endpoints)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._subscribed = dict.fromkeys(self.roles, False)
        self._offered = None  # The newest pictures not yet sent: ({role: image}, wall time, depth, head).
        self._last = None
        self.sent = dict.fromkeys(self.roles, 0)
        self.error = None
        self.ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name='sim-live-cameras')
        self._thread.start()
        self.ready.wait(5.0)

    def wanted(self):
        """The roles someone subscribes to now; none once the publisher has failed."""
        with self._lock:
            if self.error is not None:
                return ()
            return tuple(role for role in self.roles if self._subscribed[role])

    def due(self):
        """The roles to draw now: those subscribed, at most rate_hz times a second."""
        roles = self.wanted()
        if not roles:
            return ()
        now = self.clock()
        with self._lock:
            # One period after the last is due (a nanosecond's slack for the clock's floating point).
            if self._last is not None and now - self._last < 1.0 / self.rate_hz - 1e-9:
                return ()
            self._last = now
        return roles

    def offer(self, images, stamp=None, *, depth=None, head=None):
        """Newest pictures ({role: HxWx3 uint8}) drawn at wall time `stamp` (now by default); an older offer not yet
        sent is replaced. `depth`: {'head': HxW float metres, 0 for no reading} drawn with them; `head`: the head's
        pose they were drawn at (MinervaTaskScene.head_sample). Never blocks and never raises."""
        stamp = self.wall() if stamp is None else stamp
        with self._lock:
            if self.error is not None:
                return
            pictures = {role: image for role, image in images.items() if role in self.endpoints}
            self._offered = (pictures, stamp, depth or {}, head)
        self._wake.set()

    def close(self):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)

    def _fail(self, exc):
        with self._lock:
            self.error = f'{type(exc).__name__}: {exc}'[:300]
            self._offered = None

    def _run(self):
        import zmq

        from robot_platform.transport.wire import pack_camera

        context = zmq.Context()
        bound, poller, feed = {}, zmq.Poller(), None
        try:
            for role in self.roles:
                socket = context.socket(zmq.XPUB)
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.SNDHWM, 1)
                socket.bind(self.endpoints[role])
                bound[socket] = role
                poller.register(socket, zmq.POLLIN)
            if self.head_pose:
                feed = context.socket(zmq.PUB)
                feed.setsockopt(zmq.LINGER, 0)
                feed.bind(self.head_pose)
        except Exception as exc:  # noqa: BLE001 - a taken port: no live pictures, the simulation runs on.
            self._fail(exc)
            self.ready.set()
            for socket in (*bound, *((feed,) if feed is not None else ())):
                socket.close(0)
            context.term()
            return
        self.ready.set()
        stamps = dict.fromkeys(self.roles, -1.0)
        try:
            while not self._stop.is_set():
                for socket, _event in poller.poll(20):
                    while True:
                        try:
                            message = socket.recv(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if message[:1] in (b'\x00', b'\x01'):  # Unsubscribe, subscribe (the first and last only).
                            with self._lock:
                                self._subscribed[bound[socket]] = message[:1] == b'\x01'
                with self._lock:
                    offered, self._offered = self._offered, None
                if offered is None:
                    self._wake.wait(0.02)
                    self._wake.clear()
                    continue
                images, stamp, depths, head = offered
                for socket, role in bound.items():
                    image = images.get(role)
                    if image is None or stamp <= stamps[role]:
                        continue
                    height, width = image.shape[:2]
                    header = {
                        'camera_id': IDENTITIES[role],
                        'timestamp': stamp,
                        'color': {'format': 'jpeg', 'width': int(width), 'height': int(height)},
                        'simulated': True,
                    }
                    depth = self._depth(header, depths.get(role)) if role == 'head' else None
                    if role == 'head' and head is not None and feed is not None:
                        # Before its picture, so the relay has it when the picture comes.
                        feed.send_string(head_feed(head, stamp - RELAY_CAPTURE_LAG_S), zmq.NOBLOCK)
                    try:
                        socket.send_multipart(pack_camera(header, jpeg(image), depth), zmq.NOBLOCK)
                    except zmq.Again:
                        continue  # Nobody keeping up: this picture is dropped, the next is newer.
                    stamps[role] = stamp
                    self.sent[role] += 1
        except Exception as exc:  # noqa: BLE001 - live pictures are a view; their failure never stops the renderer.
            self._fail(exc)
        finally:
            for socket in (*bound, *((feed,) if feed is not None else ())):
                socket.close(0)
            context.term()

    def _depth(self, header, depth):
        """The head's depth part (uint16 millimetres) for its frame, its metadata added to `header` as the robot's
        camera node writes it; None without depth or the camera's intrinsics, or for a depth of another size."""
        import numpy as np

        k = self.head_intrinsics
        if depth is None or k is None or depth.shape != (header['color']['height'], header['color']['width']):
            return None
        height, width = depth.shape
        header['color']['intrinsics'] = k
        header['depth'] = {
            'format': 'uint16',
            'width': int(width),
            'height': int(height),
            'intrinsics': k,
            'intrinsics_frame': 'sensor_optical',
            'scale': DEPTH_SCALE_M,
            'to_color': SAME_CAMERA,
        }
        units = np.rint(np.clip(depth, 0.0, 65535 * DEPTH_SCALE_M) / DEPTH_SCALE_M)
        return units.astype('<u2').tobytes()


def head_feed(head, at):
    """One message of the head's pose feed (neck.head_pose.HeadPoseFeed's format: joints, the camera's pose at their
    zero and samples [time, *angles, *pose]) for the head `head` (MinervaTaskScene.head_sample) at wall time `at`."""
    return json.dumps(
        {
            'joints': list(head['joints']),
            'zero': [float(v) for v in head['zero']],
            'samples': [[float(at), *(float(a) for a in head['angles']), *(float(v) for v in head['pose'])]],
        }
    )

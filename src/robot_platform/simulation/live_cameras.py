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
"""

from __future__ import annotations

import io
import socket as sockets
import threading
import time

LIVE_HZ = 15.0  # The head D435's rate. The relay forwards at most 10 a second per role, as it does on the robot.
# The camera identities the robot's capture profile names (config/devices/minerva-task-capture.json), which the
# relay checks (camera_video_worker.ROLES).
IDENTITIES = {'left_wrist': 'left_wrist', 'right_wrist': 'right_wrist', 'head': 'scene_cam'}
CAMERA_ROLES = tuple(IDENTITIES)
# The robot's camera and head-pose ports (camera_video_worker.ROLES, neck.head_pose.ENDPOINT): never the simulation's.
ROBOT_PORTS = frozenset({5563, 5564, 5565, 5596})
JPEG_QUALITY = 85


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


class LivePublisher:
    """The simulated cameras' live pictures on their endpoints ({role: endpoint}), newest only."""

    def __init__(self, endpoints, *, rate_hz=LIVE_HZ, clock=time.monotonic, wall=time.time):
        unknown = set(endpoints) - set(IDENTITIES)
        if unknown:
            raise ValueError(f'no simulated camera {sorted(unknown)}')
        for endpoint in endpoints.values():
            port(endpoint)
        self.endpoints, self.rate_hz, self.clock, self.wall = dict(endpoints), rate_hz, clock, wall
        self.roles = tuple(role for role in IDENTITIES if role in endpoints)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._subscribed = dict.fromkeys(self.roles, False)
        self._offered = None  # The newest pictures not yet sent: ({role: image}, wall time).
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

    def offer(self, images, stamp=None):
        """Newest pictures ({role: HxWx3 uint8}) drawn at wall time `stamp` (now by default); an older offer not yet
        sent is replaced. Never blocks and never raises."""
        stamp = self.wall() if stamp is None else stamp
        with self._lock:
            if self.error is not None:
                return
            self._offered = ({role: image for role, image in images.items() if role in self.endpoints}, stamp)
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
        bound, poller = {}, zmq.Poller()
        try:
            for role in self.roles:
                socket = context.socket(zmq.XPUB)
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.SNDHWM, 1)
                socket.bind(self.endpoints[role])
                bound[socket] = role
                poller.register(socket, zmq.POLLIN)
        except Exception as exc:  # noqa: BLE001 - a taken port: no live pictures, the simulation runs on.
            self._fail(exc)
            self.ready.set()
            for socket in bound:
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
                images, stamp = offered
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
                    try:
                        socket.send_multipart(pack_camera(header, jpeg(image)), zmq.NOBLOCK)
                    except zmq.Again:
                        continue  # Nobody keeping up: this picture is dropped, the next is newer.
                    stamps[role] = stamp
                    self.sent[role] += 1
        except Exception as exc:  # noqa: BLE001 - live pictures are a view; their failure never stops the renderer.
            self._fail(exc)
        finally:
            for socket in bound:
                socket.close(0)
            context.term()

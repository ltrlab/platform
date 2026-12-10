"""Single in-flight camera snapshot rendered in a separate interpreter.

The simulation owner sends only MuJoCo state; RGB pixels use a fixed owned shared
memory block. Render completion is tied to that exact state and paired receiver
sample. Neither rendering nor image encoding runs under the physics/control GIL.
"""

from __future__ import annotations
import os
from pathlib import Path
import uuid
from multiprocessing import shared_memory
import queue
import subprocess
import sys
import threading
import time
import numpy as np
from robot_platform.data.capture_process import _read, _write


class _WindowsChildJob:
    """Kernel-owned descendant cleanup even when native GL holds the Python GIL."""

    def __init__(self, process):
        self.handle = None
        if os.name != 'nt':
            return
        import ctypes
        from ctypes import wintypes

        class Limits(ctypes.Structure):
            _fields_ = [
                ('process_time', ctypes.c_longlong),
                ('job_time', ctypes.c_longlong),
                ('flags', wintypes.DWORD),
                ('minimum', ctypes.c_size_t),
                ('maximum', ctypes.c_size_t),
                ('active', wintypes.DWORD),
                ('affinity', ctypes.c_size_t),
                ('priority', wintypes.DWORD),
                ('scheduling', wintypes.DWORD),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ('basic', Limits),
                ('io', ctypes.c_ulonglong * 6),
                ('process_memory', ctypes.c_size_t),
                ('job_memory', ctypes.c_size_t),
                ('peak_process', ctypes.c_size_t),
                ('peak_job', ctypes.c_size_t),
            ]

        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.api = api
        self.handle = api.CreateJobObjectW(None, None)
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (
            not self.handle
            or not api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not api.AssignProcessToJobObject(self.handle, int(process._handle))
        ):
            error = ctypes.get_last_error()
            self.close()
            raise OSError(error, 'could not establish renderer parent-death cleanup')

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


# A recorded frame's pictures come back within this of its state, or the recording fails.
CAPTURE_DEADLINE_S = 0.25
# A preview (the window's and the live pictures' state, never recorded) may come late: the window's desktop, the GPU
# or a busy machine can hold one up. A renderer that has answered nothing for this long is hung, and ends the scene.
RENDERER_HUNG_S = 5.0


class SceneRenderer:
    _capture = True  # Whether the request out now is a recorded frame's: its deadline is the capture's.

    def __init__(self, scene, camera_roles, *, directory, viewer=False, live=None):
        """`live`: {role: loopback endpoint} for the cameras' live pictures (simulation.live_cameras), or None."""
        self.scene, self.camera_roles = scene, tuple(camera_roles)
        self._requests = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self._submitted_at = None
        self.shape = (len(camera_roles), scene.height, scene.width, 3)
        self._memory = shared_memory.SharedMemory(create=True, size=int(np.prod(self.shape)))
        self._pixels = np.ndarray(self.shape, np.uint8, buffer=self._memory.buf)
        self._config = dict(
            scene=str(scene.source),
            joint_map=scene.capabilities['motor_to_model_joint_map'],
            names=list(scene.names),
            width=scene.width,
            height=scene.height,
            visual_mode=scene.visual_mode,
            workcell=scene.workcell.describe(),
            neck=getattr(scene, 'neck_spec', None),  # The same scene: its hash is checked below.
            grippers=getattr(scene, 'grippers_spec', None),
            camera_roles=list(camera_roles),
            memory=self._memory.name,
            scene_sha256=scene.capabilities['scene_sha256'],
            viewer=bool(viewer),
            live=dict(live) if live else None,
            parent_pid=os.getpid(),
        )
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.stderr_path = directory / f'camera-renderer-{uuid.uuid4().hex}.stderr.log'
        try:
            self._process = subprocess.Popen(
                [sys.executable, '-m', __name__, '--worker'],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=flags,
                bufsize=0,
            )
            self._child_job = _WindowsChildJob(self._process)
        except Exception:
            if hasattr(self, '_process'):
                self._process.kill()
                self._process.wait(timeout=1)
            self._pixels = None
            self._memory.close()
            self._memory.unlink()
            raise
        self._stderr_thread = threading.Thread(target=self._stderr, daemon=True, name='camera-render-stderr')
        self._stderr_thread.start()
        self._thread = threading.Thread(target=self._run, daemon=True, name='task-render-transport')
        self._thread.start()

    def _stderr(self):
        written = 0
        try:
            with self.stderr_path.open('wb') as log:
                while True:
                    data = self._process.stderr.read(4096)
                    if not data:
                        return
                    if written < 65536:
                        chunk = data[: 65536 - written]
                        log.write(chunk)
                        written += len(chunk)
                        log.flush()
        except (OSError, ValueError):
            pass

    def submit(self, packet):
        spec = self.scene.mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(self.scene.mj.mj_stateSize(self.scene.model, spec))
        self.scene.mj.mj_getState(self.scene.model, self.scene.data, state, spec)
        # The neck's angles with its state: the renderer's head pose feed sends them (MinervaTaskScene.head_sample).
        head = self.scene.head_angles() if getattr(self.scene, 'neck', None) is not None else None
        self._requests.put_nowait((state.tolist(), packet, head))
        self._capture = packet is not None
        self._submitted_at = time.monotonic()

    def result(self):
        if self.error:
            raise RuntimeError(self.error)
        try:
            packet, completed_at = self._results.get_nowait()
            if self._submitted_at is not None:
                self._check_deadline(completed_at - self._submitted_at)
            self._submitted_at = None
            return packet
        except queue.Empty:
            if self._submitted_at is not None:
                self._check_deadline(time.monotonic() - self._submitted_at)
            return None

    def _check_deadline(self, waited):
        if self._capture and waited > CAPTURE_DEADLINE_S:
            raise RuntimeError('camera renderer exceeded 250 ms capture deadline')
        if waited > RENDERER_HUNG_S:
            raise RuntimeError(f'camera renderer has not answered for {RENDERER_HUNG_S:.0f} s')

    def _run(self):
        try:
            _write(self._process.stdin, self._config)
            response = _read(self._process.stdout)
            if not response.get('ready'):
                raise RuntimeError(response.get('error', 'renderer did not initialize'))
            self.ready.set()
            while not self._stop.is_set():
                try:
                    state, packet, head = self._requests.get(timeout=0.1)
                except queue.Empty:
                    continue
                started = time.monotonic()
                _write(self._process.stdin, {'state': state, 'capture': packet is not None, 'head': head})
                response = _read(self._process.stdout)
                if 'error' in response:
                    raise RuntimeError(response['error'])
                if packet is None:
                    self._results.put_nowait(({'preview': True}, time.monotonic()))
                else:
                    packet.update(
                        images={name: self._pixels[i].copy() for i, name in enumerate(self.camera_roles)},
                        camera_times=response['camera_times'],
                    )
                    packet['task_state']['timing']['render_wall_s'] = time.monotonic() - started
                    self._results.put_nowait((packet, time.monotonic()))
        except Exception as exc:
            self.error = f'camera renderer failed: {type(exc).__name__}: {exc}'
            self.ready.set()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.5)
        # Only close stdin after its sole writer has returned; a hung render is terminated.
        if not self._thread.is_alive():
            self._process.stdin.close()
        try:
            self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=1)
        self._child_job.close()
        self._thread.join(timeout=0.5)
        self._stderr_thread.join(timeout=0.5)
        for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
            if not stream.closed:
                stream.close()
        self._pixels = None
        self._memory.close()
        try:
            self._memory.unlink()
        except FileNotFoundError:
            pass


class _Window:
    """The MuJoCo window onto the scene, in its own thread on its own copy of the state, newest only. While a window
    is dragged or resized, Windows holds its event loop inside the drag, with the viewer's lock held: whoever waits
    for that lock waits as long as the drag lasts. Only this thread does, so the cameras, the live pictures and a
    recording go on, and the window catches up when it is let go. Closing it closes nothing else."""

    def __init__(self, scene):
        from mujoco import viewer

        from .task_scene import RENDER_FLAGS

        self._mj, self._model, self._data = scene.mj, scene.model, scene.mj.MjData(scene.model)
        self._spec = scene.mj.mjtState.mjSTATE_INTEGRATION
        self._mj.mj_copyData(self._data, self._model, scene.data)
        self._handle = viewer.launch_passive(self._model, self._data, show_left_ui=False, show_right_ui=False)
        self._handle.opt.geomgroup[:] = scene.visual_groups
        for flag, value in RENDER_FLAGS.items():
            self._handle.user_scn.flags[getattr(self._mj.mjtRndFlag, flag)] = value
        self._handle.sync()
        self._lock, self._wake, self._stop = threading.Lock(), threading.Event(), threading.Event()
        self._latest = None
        self._thread = threading.Thread(target=self._run, daemon=True, name='task-window')
        self._thread.start()

    def show(self, state):
        """The newest integration state, drawn when the window can; an older one not yet drawn is dropped."""
        with self._lock:
            self._latest = state
        self._wake.set()

    def _run(self):
        try:
            while not self._stop.is_set() and self._handle.is_running():
                self._wake.wait(0.1)
                self._wake.clear()
                with self._lock:
                    state, self._latest = self._latest, None
                if state is None:
                    continue
                with self._handle.lock():
                    self._mj.mj_setState(self._model, self._data, state, self._spec)
                    self._mj.mj_forward(self._model, self._data)
                self._handle.sync()
        except Exception as exc:  # noqa: BLE001 - a window to look at: without it the scene runs on.
            print(f'task window: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        finally:
            self._handle.close()

    def close(self):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=0.5)  # Held in a drag, it ends with this process.


def _publish_live(scene, publisher, images, packets, overview=None):
    """After a request's response: the live pictures the publisher wants now, taken from the recorded frame where it
    drew them and drawn here only while no request waits, so a live picture never delays a recorded one. The overview
    (simulation.live_cameras.OverviewCamera) only while a page asks for it. The head's picture goes with its depth,
    drawn from the same state when no request waits, and with the head's pose it was drawn at."""
    from .live_cameras import CAMERA_ROLES, OVERVIEW

    roles = publisher.due()
    if not roles:
        return
    pictures = {role: images[role] for role in roles if images is not None and role in images}
    missing = tuple(role for role in roles if role in CAMERA_ROLES and role not in pictures)
    asked = overview is not None and OVERVIEW in roles and overview.wanted()
    depth = {}
    if (missing or asked) and packets.empty():
        if missing:
            drawn, _ = scene.render(missing)
            pictures.update(drawn)
        if asked:
            pictures[OVERVIEW] = overview.render()
    if 'head' in pictures and publisher.head_intrinsics is not None and packets.empty():
        depth['head'] = scene.render_depth('head')
    if pictures:
        publisher.offer(pictures, depth=depth, head=scene.head_sample() if 'head' in pictures else None)


def _worker():
    from .task_scene import MinervaTaskScene

    scene, memory, window, publisher, overview = None, None, None, None, None
    packets = queue.Queue(maxsize=1)
    finished = threading.Event()

    def read_parent():
        try:
            while True:
                packets.put(_read(sys.stdin.buffer))
        except (EOFError, OSError, ValueError):
            try:
                packets.put(None, timeout=0.1)
            except queue.Full:
                pass
            # Ancestor death must also terminate a worker stuck inside native GL.
            if not finished.wait(1.0):
                os._exit(1)

    try:
        config = _read(sys.stdin.buffer)
        parent_pid = config.pop('parent_pid')
        if sys.platform.startswith('linux'):
            import ctypes, signal

            if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
                raise OSError('could not establish renderer parent-death signal')
            if os.getppid() != parent_pid:
                return
        threading.Thread(target=read_parent, daemon=True, name='renderer-parent-watchdog').start()
        roles = tuple(config.pop('camera_roles'))
        memory = shared_memory.SharedMemory(name=config.pop('memory'))
        expected = config.pop('scene_sha256')
        visible = config.pop('viewer', False)
        live = config.pop('live', None)
        scene = MinervaTaskScene(**config)
        if scene.capabilities['scene_sha256'] != expected:
            raise ValueError('renderer and physics scene models differ')
        pixels = np.ndarray((len(roles), scene.height, scene.width, 3), np.uint8, buffer=memory.buf)
        scene.render(roles)  # Warm actual GL assets before readiness.
        if visible:
            window = _Window(scene)
        if live:
            from .live_cameras import IDENTITIES, OVERVIEW, LivePublisher, OverviewCamera

            # `live` is all of helm --sim's endpoints (its head pose's and view control's too); the pictures' are the
            # publisher's. A port it cannot bind leaves it failed, never the renderer.
            from .workcell import head_pinhole

            fx, fy, cx, cy = head_pinhole(scene.workcell.head_camera, scene.width, scene.height)
            publisher = LivePublisher(
                {role: live[role] for role in IDENTITIES if role in live},
                head_pose=live.get('head_pose'),
                head_intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy, width=scene.width, height=scene.height),
            )
            if OVERVIEW in live and live.get('view'):
                overview = OverviewCamera(scene, live['view'])
                # Its own GL context and every mesh, made now, before readiness, as the cameras' are above: never
                # between two recorded frames, where it took longer than the capture deadline.
                overview.render()
        _write(sys.stdout.buffer, {'ready': True})
        while True:
            packet = packets.get()
            if packet is None:
                break
            state = np.asarray(packet['state'], dtype=float)
            spec = scene.mj.mjtState.mjSTATE_INTEGRATION
            if state.shape != (scene.mj.mj_stateSize(scene.model, spec),) or not np.all(np.isfinite(state)):
                raise ValueError('malformed render state')
            scene.mj.mj_setState(scene.model, scene.data, state, spec)
            if packet.get('head'):
                scene.set_head(packet['head'])  # The neck's pose is the state's already; its angles go with it.
            scene.mj.mj_forward(scene.model, scene.data)
            images = stamps = None
            if packet['capture']:
                images, stamps = scene.render(roles)
                for i, name in enumerate(roles):
                    pixels[i] = images[name]
            if window is not None:
                window.show(state)  # Its own thread's; never waited for.
            _write(sys.stdout.buffer, {'camera_times': stamps})
            if publisher is not None:
                _publish_live(scene, publisher, images, packets, overview)
    except EOFError:
        pass
    except Exception as exc:
        try:
            _write(sys.stdout.buffer, {'error': f'{type(exc).__name__}: {exc}'})
        except OSError:
            pass
    finally:
        finished.set()
        if publisher is not None:
            publisher.close()
        if overview is not None:
            overview.close()
        if window is not None:
            window.close()
        if scene is not None:
            scene.close()
        if memory is not None:
            memory.close()


if __name__ == '__main__':
    _worker()

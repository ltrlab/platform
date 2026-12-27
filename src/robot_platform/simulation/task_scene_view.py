"""Threaded task-scene view and source timeline (extracted from simulation.task_scene)."""

import sys
from .task_scene_xml import (
    APPEARANCE,
    BUCKET_CENTER,
    BUCKET_HALF,
    BUCKET_HEIGHT,
    CAMERAS,
    CLEAR_GROWTH_M,
    CLEAR_RETRY_AUDITS,
    CUBE_HALF,
    CUBE_START,
    DRIVE_BODY_INERTIA,
    DRIVE_BODY_MASS,
    DRIVE_FIELDS,
    ET,
    FIDUCIAL_LAYER,
    FINGER_NECK,
    FINGER_SLICE,
    GRIP_SOLIMP,
    GRIP_SOLREF,
    JAW_BODIES,
    JAW_BODY_INERTIA,
    JAW_BODY_MASS,
    JAW_SPEED_M_S,
    LAPSE_CATCH_UP_S,
    LEG_HALF,
    MAX_SOURCE_GAP_S,
    ModelPose,
    NECK_GROUP,
    PENETRATION_M,
    PHYSICS_DT,
    Path,
    RENDER_FLAGS,
    ROBOT_FINISH,
    ROBOT_MATERIAL,
    ROBOT_RGBA,
    ROOM_BACKDROP,
    ROOM_FLOOR,
    SCENE,
    SIMULATED_HEAD,
    SIMULATED_NECK,
    SYNTHETIC,
    TABLE_TOP,
    TRANSMISSION_SOLIMP,
    TRANSMISSION_SOLREF,
    WRISTS,
    _FINGER_PIECES,
    _camera_pixels,
    _drive_body,
    _edges,
    _environment,
    _fiducials,
    _finger_pieces,
    _fk_model,
    _numbers,
    _paddle_top,
    _scene_xml,
    _surface_points,
    _world_aabbs,
    _yaw_quat,
    annotations,
    cell_center,
    copy,
    cube_pose,
    functools,
    grid,
    hashlib,
    json,
    math,
    np,
    queue,
    resolve_workcell,
    robot_finish,
    room,
    scene_look,
    threading,
    time,
    uuid,
    white_runs,
    with_fixed_head,
    with_neck_head,
)


def _ts_mod():
    return sys.modules['robot_platform.simulation.task_scene']


class SourceTimeline:
    """Quantize source intervals without accumulating clock drift; never compress a stall."""

    def __init__(self):
        self.previous = None
        self.remainder = 0.0

    def advance(self, stamp):
        if stamp is None or not math.isfinite(stamp):
            raise ValueError('paired source timestamp must be finite')
        if self.previous is None:
            self.previous = float(stamp)
            return 0.0, 0.0
        interval = float(stamp) - self.previous
        if interval <= 0 or interval > MAX_SOURCE_GAP_S + 1e-8:
            raise ValueError(f'source interval {interval:.6f}s outside (0, {MAX_SOURCE_GAP_S}]s; reset required')
        duration = round((interval + self.remainder) / PHYSICS_DT) * PHYSICS_DT
        self.remainder += interval - duration
        self.previous = float(stamp)
        return duration, interval

    def lapsed(self, stamp):
        """Whether the source has gone on past what `advance` takes."""
        return self.previous is not None and math.isfinite(stamp) and stamp - self.previous > MAX_SOURCE_GAP_S + 1e-8

    def resume(self, stamp):
        """Take up again after a lapse, for a scene nobody is recording: (scene time to spend, the source's)."""
        interval, self.previous, self.remainder = float(stamp) - self.previous, float(stamp), 0.0
        return LAPSE_CATCH_UP_S, interval


class _ThreadTaskSceneView:
    """Latest-sample mailbox; all scene, renderer and episode work runs off control thread."""

    # Its frames record who drove them (show's authority and lifecycle), as the robot's capture labels its own
    # (helm.teleop.TeleopCore.task_action): a policy rollout may be recorded.
    labels = True

    def __init__(
        self,
        scene,
        joint_map,
        names,
        *,
        directory,
        metadata=None,
        seed=1,
        viewer=True,
        rate_hz=30.0,
        record_hz=20.0,
        width=320,
        height=240,
        camera_roles=('right_wrist', 'head'),
        visual_mode='collision_proxy',
        workcell=None,
        live=None,
        neck=None,
        grippers=None,
    ):
        """`live`: {role: loopback endpoint} where the renderer publishes the cameras' live pictures while someone
        watches (simulation.live_cameras), or None for none. `neck` (simulation.neck.neck_spec): the scene draws the
        neck, posed from each sample's head reading, and the episodes record the head as the robot's do. `grippers`
        (MinervaTaskScene's): the grippers move under each sample's drive commands and stall on what they hold."""
        if rate_hz <= 0 or record_hz <= 0 or record_hz > rate_hz:
            raise ValueError('rates must satisfy 0 < record_hz <= rate_hz')
        if (
            isinstance(camera_roles, str)
            or not camera_roles
            or len(set(camera_roles)) != len(camera_roles)
            or not set(camera_roles).issubset(CAMERAS)
        ):
            raise ValueError('capture camera roles must be a distinct supported nonempty subset')
        self.camera_roles = tuple(camera_roles)
        self.live = dict(live) if live else None
        self._args = (joint_map, tuple(names))
        self._kwargs = dict(
            scene=scene,
            seed=seed,
            width=width,
            height=height,
            visual_mode=visual_mode,
            workcell=workcell,
            neck=neck,
            grippers=grippers,
        )
        self.directory = Path(directory)
        self.metadata = copy.deepcopy(metadata or {})
        self.metadata['camera_roles'] = list(self.camera_roles)
        self.viewer, self.rate_hz, self.record_hz = viewer, rate_hz, record_hz
        self._writer = None
        self._latest = None
        self._source_changed_wall = None
        self._lapses = 0  # Gaps in the source it took while only watched (LAPSE_CATCH_UP_S).
        self._lock = threading.Lock()
        self._commands = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._state = {
            'available': False,
            'capabilities': {},
            'task': {},
            'recording': {'active': False},
            'error': None,
            'last_command': None,
            'cameras': {'ready': False, 'timestamps': {}},
            'capture_ready': False,
        }
        self._thread = threading.Thread(target=self._run, daemon=True, name='minerva-task-scene')
        self._thread.start()

    def show(
        self,
        q,
        qcmd=None,
        source_time=None,
        authority='human',
        command_valid=True,
        head=None,
        lifecycle=None,
        drives=None,
    ):
        sample = (
            tuple(q),
            None if qcmd is None else tuple(qcmd),
            source_time,
            str(authority),
            command_valid is True,
            head,  # The virtual head's reading (helm.head_teleop.HeadTeleop.sample) with this sample, or None.
            lifecycle,  # The lifecycle state (helm.teleop._capture_label), recorded in its frames' task state.
            drives,  # Driven grippers: each drive's command (step_driven's), or None while they are limp.
        )
        with self._lock:
            if self._latest is None or source_time != self._latest[2]:
                self._source_changed_wall = time.monotonic()
            self._latest = sample

    def command(self, action, payload=None):
        if action not in {'reset', 'start_record', 'stop_record'}:
            raise ValueError('unknown task scene command')
        if self._stop.is_set():
            raise RuntimeError('task scene is closed')
        identity = uuid.uuid4().hex
        self._publish(last_command={'id': identity, 'action': action, 'state': 'pending'})
        try:
            self._commands.put_nowait((identity, action, dict(payload or {})))
        except queue.Full as exc:
            self._publish(
                last_command={'id': identity, 'action': action, 'state': 'failed', 'error': 'command queue full'}
            )
            raise RuntimeError('task scene command queue is full') from exc
        return {'accepted': True, 'id': identity}

    def snapshot(self):
        with self._lock:
            state = self._state.copy()
            changed = self._source_changed_wall
        # UI-sized copies never hold the mailbox lock used by the control callback.
        result = copy.deepcopy(state)
        age = None if changed is None else time.monotonic() - changed
        result['source_age_s'] = age
        result['capture_ready'] = bool(result['capture_ready'] and age is not None and age <= MAX_SOURCE_GAP_S)
        return result

    def health(self):
        """Small control-callback status; no geometry, event, image or disk work."""
        with self._lock:
            age = None if self._source_changed_wall is None else time.monotonic() - self._source_changed_wall
            recording = self._state['recording']
            return {
                'available': self._state['available'],
                'error': self._state['error'],
                'source_age_s': age,
                'capture_ready': bool(self._state['capture_ready'] and age is not None and age <= MAX_SOURCE_GAP_S),
                'recording': {key: recording.get(key) for key in ('active', 'error', 'state', 'complete')},
            }

    def _publish(self, **values):
        with self._lock:
            self._state.update(values)

    def _run(self):
        scene, writer, renderer = None, None, None
        render_pending, pending_stop = False, None
        next_record = 0.0
        last_source = None
        timeline = SourceTimeline()
        try:
            from robot_platform.data.task_capture import TaskEpisodeWriter

            scene = _ts_mod().MinervaTaskScene(*self._args, **self._kwargs)
            driven = getattr(scene, 'driven', False)
            # Compile/upload render assets before advertising readiness or admitting a recording.
            renderer = _ts_mod()._SceneRenderer(
                scene, self.camera_roles, directory=self.directory, viewer=self.viewer, live=self.live
            )
            if not renderer.ready.wait(30):
                raise RuntimeError('camera renderer initialization timed out')
            if renderer.error:
                raise RuntimeError(renderer.error)
            self._publish(
                available=True,
                capabilities=scene.capabilities,
                task=scene.snapshot(),
                renderer={'pid': getattr(getattr(renderer, '_process', None), 'pid', None)},
            )
            dt = max(PHYSICS_DT, round(1 / self.rate_hz / PHYSICS_DT) * PHYSICS_DT)
            while not self._stop.is_set():
                started = time.monotonic()
                rendered = renderer.result()
                if rendered is not None:
                    render_pending = False
                if rendered is not None and not rendered.get('preview'):
                    if writer is None:
                        raise RuntimeError('rendered frame lost its recording owner')
                    writer.append(**(with_neck_head(rendered) if rendered.get('head') else with_fixed_head(rendered)))
                    render_pending = False
                    self._publish(
                        recording=writer.status(),
                        cameras={
                            'ready': True,
                            'timestamps': rendered['camera_times'],
                            'source_time': rendered['source_time'],
                            'clock': 'simulation seconds',
                        },
                    )
                with self._lock:
                    sample = self._latest
                while True:
                    try:
                        identity, action, payload = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    result = {'id': identity, 'action': action, 'ok': False}
                    try:
                        if action == 'reset':
                            if writer is not None:
                                raise ValueError('finish recording before resetting the scene')
                            scene.reset(payload.get('seed'), cube=payload.get('cube'))
                            timeline = SourceTimeline()
                        elif action == 'start_record':
                            if writer is not None:
                                raise ValueError('a recording is already active')
                            if (
                                sample is None
                                or sample[1] is None
                                or sample[2] is None
                                or not self.snapshot()['capture_ready']
                            ):
                                raise ValueError('recording requires paired q, qcmd and source timestamp')
                            metadata = dict(
                                self.metadata,
                                data_source='simulation',
                                evidence='synthetic',
                                run_id=scene.run_id,
                                scene=scene.capabilities,
                                sample_policy='latest paired motor snapshot; FK interpolation over actual source-time interval',
                                max_source_gap_s=MAX_SOURCE_GAP_S,
                                language_instruction=payload.get(
                                    'language_instruction',
                                    getattr(getattr(scene, 'workcell', None), 'instruction', '')
                                    or 'Pick up the cube, pass it to the other gripper, then drop it into the bucket',
                                ),
                            )
                            from robot_platform.data.roster import HEAD_AXES

                            metadata['head'] = (
                                SIMULATED_NECK if getattr(scene, 'neck', None) is not None else SIMULATED_HEAD
                            )
                            writer = TaskEpisodeWriter(
                                self.directory, self._args[1] + HEAD_AXES, metadata, hz=self.record_hz
                            )
                            self._writer = writer
                            next_record, last_source = float(scene.data.time), None
                        elif action == 'stop_record':
                            if writer is None:
                                raise ValueError('no recording is active')
                            if pending_stop is not None:
                                raise ValueError('recording stop is already pending')
                            pending_stop = result
                            continue
                        result['ok'] = True
                    except Exception as exc:
                        result['error'] = str(exc)
                        if writer is not None:
                            self._publish(recording=writer.status())
                    result['state'] = 'complete' if result['ok'] else 'failed'
                    self._publish(last_command=result)
                if sample is not None:
                    if getattr(scene, 'neck', None) is not None and sample[5]:
                        scene.set_head(sample[5]['angles'])  # The neck as the head's latest reading has it.
                    age = time.monotonic() - self._source_changed_wall
                    ready = sample[1] is not None and sample[2] is not None and sample[4] and age <= MAX_SOURCE_GAP_S
                    self._publish(capture_ready=ready)
                    if writer is not None and not ready:
                        raise RuntimeError(
                            'paired motor source stalled, became incomplete, or lost valid armed commands during recording'
                        )
                    timing = {'max_source_gap_s': MAX_SOURCE_GAP_S, 'source_interval_s': 0.0, 'physics_interval_s': 0.0}
                    if sample[2] is not None and sample[2] != timeline.previous:
                        if writer is None and timeline.lapsed(sample[2]):
                            duration, interval = timeline.resume(sample[2])
                            self._lapses += 1  # While only watched, since the scene opened.
                        else:  # A recording never takes a gap: it fails.
                            duration, interval = timeline.advance(sample[2])
                        timing.update(source_interval_s=interval, physics_interval_s=duration)
                        target = np.asarray(sample[0], dtype=float)
                        if target.shape != (len(scene.names),) or not np.all(np.isfinite(target)):
                            raise ValueError('source pose must have one finite coordinate per joint')
                        if interval == 0.0:
                            scene._q = target.copy()
                            scene._pose(target)
                            if driven:
                                scene._place_drives(target)
                            scene.mj.mj_forward(scene.model, scene.data)
                        else:
                            initial = scene._q.copy()
                            steps = round(duration / PHYSICS_DT)
                            completed = 0
                            while completed < steps:
                                count = min(200, steps - completed)
                                completed += count
                                here = initial + (target - initial) * (completed / steps)
                                if driven:
                                    scene.step_driven(scene._q, here, sample[7] or {}, count * PHYSICS_DT, ahead=True)
                                else:
                                    scene.update(here, count * PHYSICS_DT)
                    if self._lapses:
                        timing['lapses'] = self._lapses
                    self._publish(timing=timing)
                    if writer is not None and sample[2] != last_source and scene.data.time >= next_record - 1e-8:
                        if sample[2] is None or sample[2] == last_source:
                            raise RuntimeError('motor source stalled while recording')
                        if not render_pending and pending_stop is None:
                            renderer.submit(
                                dict(
                                    q=sample[0],
                                    qcmd=sample[1],
                                    source_time=sample[2],
                                    scene_time=float(scene.data.time),
                                    task_state=dict(
                                        scene.snapshot(),
                                        timing=timing,
                                        command_valid=sample[4],
                                        **({'lifecycle': sample[6]} if sample[6] is not None else {}),
                                    ),
                                    authority=sample[3],
                                    **(
                                        {'head': sample[5], 'head_pose': scene.head_camera_pose()}
                                        if getattr(scene, 'neck', None) is not None and sample[5]
                                        else {}
                                    ),
                                )
                            )
                            render_pending = True
                            while next_record <= scene.data.time + 1e-8:
                                next_record += 1 / self.record_hz
                            last_source = sample[2]
                if writer is not None and (
                    scene.snapshot().get('forbidden_contacts') or scene.snapshot().get('dropped')
                ):
                    raise RuntimeError('task became invalid during recording: forbidden contact or dropped cube')
                if pending_stop is not None and not render_pending:
                    writer.finish()
                    self._publish(recording=writer.status(), last_command=dict(pending_stop, ok=True, state='complete'))
                    writer = self._writer = pending_stop = None
                self._publish(task=scene.snapshot())
                if (self.viewer or self.live) and writer is None and not render_pending:
                    # Bounded exact-state preview for the window and the live pictures; no episode row or pixels
                    # copied. While recording, the recorded frames serve both.
                    renderer.submit(None)
                    render_pending = True
                self._stop.wait(max(0.0, dt - (time.monotonic() - started)))
        except Exception as exc:
            self._publish(error=f'{type(exc).__name__}: {exc}', available=False, capture_ready=False)
            if writer is not None:
                writer.abort(str(exc))
                self._publish(recording=writer.status())
                writer = None
        finally:
            if writer is not None:
                writer.abort('scene or session closed before explicit stop_record')
                self._publish(recording=writer.status())
            if renderer is not None:
                renderer.close()
            if scene is not None:
                scene.close()
            self._stop.set()
            self._publish(available=False, capture_ready=False)

    def abort(self, reason):
        writer = self._writer
        if writer is not None:
            writer.abort(reason)
            self._publish(recording=writer.status())

    def close(self, *, timeout=5.0):
        deadline = time.monotonic() + timeout
        self.abort('scene or session closed before explicit stop_record')
        self._stop.set()
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            self._publish(error='task scene shutdown still draining; partial episode is not published')
            raise TimeoutError('Task scene worker did not close; partial episode integrity is unconfirmed')
        # Error paths retain self._writer even when the scene-local variable was
        # cleared. Admission closed is not proof that HDF5 has finished closing.
        writer = self._writer
        if writer is not None:
            writer.wait_closed(timeout=max(0.0, deadline - time.monotonic()))
            self._publish(recording=writer.status())
            self._writer = None


# A subprocess isolates CAD rendering and Python physics/audit work from the control GIL.
from .task_scene_process import TaskSceneView

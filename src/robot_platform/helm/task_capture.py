"""Live episode task capture writer (caches and pairing helpers in helm.task_capture_cache)."""

from .task_capture_cache import (
    ARM_AXES,
    AdmissionExpired,
    BytesIO,
    CAMERAS,
    CAMERA_WAIT_PERIODS,
    CameraCache,
    CameraLate,
    EPISODE_CLOSE_S,
    HEAD_AXES,
    HEAD_JOINTS,
    HeadCache,
    HeadStale,
    Path,
    RECORDING_HEALTH,
    START_WAIT_S,
    STATUS_TIMEOUT_S,
    clean,
    deepcopy,
    deque,
    math,
    paired_receiver_sample,
    queue,
    recording_images,
    skew_error,
    start_task,
    threading,
    time,
    unpack_camera,
    urlparse,
    validate_config,
    validate_head,
)


class LiveTaskCapture:
    _episode = 0  # Episodes started (set per capture in __init__; the default serves views built without it).

    def __init__(
        self,
        directory,
        names,
        config,
        *,
        metadata=None,
        clock=time.perf_counter,
        wall_clock=time.time,
        writer_factory=None,
        context_factory=None,
    ):
        self.config = validate_config(config)
        self.names = tuple(names)
        self.camera_roles = tuple(self.config['camera_roles'])
        if len(self.names) != len(ARM_AXES) or set(self.names) != set(ARM_AXES):
            raise ValueError('Live task capture needs the complete 14-axis receiver roster of both arms')
        # Episodes record the whole robot: the arms' receiver joints, then the head's servos from its pose feed.
        self.roster = self.names + tuple(self.config['head']['motors'])
        self.directory, self.metadata = (
            Path(directory),
            dict(metadata or {}, data_source='real', camera_roles=list(self.camera_roles)),
        )
        self.clock, self.wall_clock = clock, wall_clock
        self.writer_factory, self.context_factory = writer_factory, context_factory
        self._sample = None
        self._writer, self._abort_reason = None, None
        self._last_progress, self._finalizing = self.clock(), False
        self._commands = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._request = 0
        self._episode = 0  # Each recording's status names its own episode (recording['episode']).
        self._episode_task = ''  # And the task it records (its language instruction): the operator's words.
        self._state = dict(
            available=False,
            capabilities={'source': 'real', 'contacts': 'unobserved', 'task_success': 'operator_review_required'},
            task={'phase': 'camera preflight'},
            recording={'state': 'idle', 'active': False},
            cameras={},
            head={},
            camera_roles=list(self.camera_roles),
            capture_ready=False,
            camera_valid_until=None,
            error=None,
            failed=False,
            last_command=None,
        )
        self._thread = threading.Thread(target=self._run, daemon=True, name='helm-task-capture')
        self._thread.start()

    def receive(self, result, rows, *, dropped=0, started_at, received_at, label=None):
        """Snapshot paired receiver values; never decode images, perform I/O or send commands. `label`: who drives
        and the lifecycle state, for the frames this sample becomes (helm.teleop._capture_label)."""
        sample = paired_receiver_sample(
            result, rows, self.names, self.config, dropped=dropped, started_at=started_at, received_at=received_at
        )
        if sample is not None:
            if label:
                sample.update(authority=label.get('authority', 'human'), lifecycle=label.get('lifecycle'))
            self.receive_sample(sample)

    def receive_sample(self, sample):
        self._sample = sample
        writer = getattr(self, '_writer', None)
        if writer is not None and (sample.get('error') or not sample.get('command_valid')):
            self.end_episode(sample.get('error') or 'Receiver no longer has active emitted command authority')

    def end_episode(self, reason):
        """End the episode now recording, never publishing it: its partial file keeps the first reason given. The
        capture goes on and records the next episode once the receiver, cameras and head are ready again."""
        with self._lock:
            writer = self._writer
        if writer is not None:
            writer.abort(str(reason))  # Nonblocking; the capture thread then waits for its close (_end_episode).

    def abort(self, reason):
        """End the capture: fence publication immediately, including while finish waits on disk, without joining."""
        with self._lock:
            self._abort_reason = self._abort_reason or str(reason)
            writer = self._writer
            self._state.update(error=self._abort_reason, failed=True, capture_ready=False)
        self._stop.set()
        if writer is not None:
            writer.abort(self._abort_reason)

    def command(self, action, payload=None):
        if action not in ('start_record', 'stop_record'):
            raise ValueError(
                'Live capture supports start_record and stop_record; physical scenes are reset by the operator'
            )
        task = start_task(action, payload)
        with self._lock:
            if self._stop.is_set() or self._state['failed']:
                raise ValueError(self._state['error'] or 'Task capture is closed')
            self._request += 1
            request = self._request
            try:
                self._commands.put_nowait((request, action, task))
            except queue.Full as exc:
                raise ValueError('Task command queue is full') from exc
            self._state['last_command'] = dict(id=request, action=action, state='pending')
        return {'accepted': True, 'id': request}

    def health(self):
        """Small control-loop status; never copy camera/UI diagnostics or touch worker I/O."""
        sample = self._sample
        age = self.clock() - sample['source_time'] if sample and not sample.get('error') else None
        with self._lock:
            recording = self._state['recording']
            progress = getattr(self, '_last_progress', None)
            finalizing = getattr(self, '_finalizing', False)
            stalled = bool(progress is not None and not finalizing and self.clock() - progress > STATUS_TIMEOUT_S)
            # A failed capture is neither available nor ready, as ProcessCapture.health reports a failed child:
            # the worker publishes its failure first and clears its own flags only once its teardown ends.
            failed = self._state['failed'] or stalled
            camera_deadline = self._state.get('camera_valid_until')
            camera_expired = 'camera_valid_until' in self._state and (
                camera_deadline is None or self.clock() > camera_deadline
            )
            return dict(
                available=self._state['available'] and not failed,
                error='Capture camera worker stalled' if stalled else self._state['error'],
                failed=failed,
                source_age_s=age,
                camera_valid_until=camera_deadline,
                capture_ready=bool(
                    self._state['capture_ready']
                    and not camera_expired
                    and not failed
                    and not finalizing
                    and age is not None
                    and 0 <= age <= self.config['max_receiver_age_s']
                ),
                recording={key: recording.get(key) for key in RECORDING_HEALTH},
            )

    def snapshot(self):
        with self._lock:
            state = dict(self._state)
        result = deepcopy(state)
        result.update({key: value for key, value in self.health().items() if key != 'recording'})
        return result

    def _run(self):
        import zmq

        context = None
        sockets, writer = {}, None
        waiting = None  # A start asked for before its samples lined up: (request, when it was asked, its task).
        last_sources = None
        next_frame = 0.0
        opened_at = None  # When the episode now recording finished opening, until its first frame.
        try:
            factory = self.writer_factory
            if factory is None:
                from robot_platform.data.task_capture import TaskEpisodeWriter

                factory = TaskEpisodeWriter
            context = (self.context_factory or zmq.Context)()
            poller, cache, head = zmq.Poller(), CameraCache(self.config), HeadCache(self.config['head'])
            head_socket = context.socket(zmq.SUB)
            head_socket.setsockopt(zmq.LINGER, 0)
            head_socket.setsockopt(zmq.RCVHWM, 16)
            head_socket.setsockopt(zmq.MAXMSGSIZE, 1024 * 1024)
            head_socket.setsockopt(zmq.SUBSCRIBE, b'')
            head_socket.connect(self.config['head']['endpoint'])
            poller.register(head_socket, zmq.POLLIN)
            sockets['head_pose'] = head_socket
            for name, camera in self.config['cameras'].items():
                socket = context.socket(zmq.SUB)
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.RCVHWM, 2)
                socket.setsockopt(zmq.MAXMSGSIZE, 16 * 1024 * 1024)
                socket.setsockopt(zmq.SUBSCRIBE, b'')
                socket.connect(camera['endpoint'])
                poller.register(socket, zmq.POLLIN)
                sockets[name] = socket
            while not self._stop.is_set():
                events = dict(poller.poll(10))
                for name, socket in sockets.items():
                    if socket not in events:
                        continue
                    for _ in range(8):
                        try:
                            parts = socket.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        received = self.clock()
                        wall = self.wall_clock()
                        if socket is head_socket:
                            head.ingest(parts[-1], received_at=received, wall_time=wall)
                        else:
                            cache.ingest(name, parts, received_at=received, wall_time=wall, mapped_at=self.clock())
                if writer is not None and writer.status().get('error'):
                    # Ended from outside (end_episode: the receiver lost authority) or by its own writer thread.
                    writer = self._end_episode(writer)
                now, sample = self.clock(), self._sample
                if waiting is not None:
                    request, asked, task = waiting
                    action, waiting = 'start_record', None
                else:
                    asked = now
                    try:
                        request, action, task = self._commands.get_nowait()
                    except queue.Empty:
                        request = action = None
                if action == 'start_record' and writer is None and now - asked < START_WAIT_S:
                    # The arms', cameras' and head's samples line up many times a second, not at every instant: a start
                    # waits a moment for samples that pass every check below, and is refused, saying why, after it.
                    try:
                        self._ready(sample, now, require_commands=True)
                        cache.select(sample['source_time'])
                        head.select(sample['source_time'])
                    except ValueError:
                        waiting, action = (request, asked, task), None
                if action is not None:
                    error = None
                    try:
                        if action == 'start_record':
                            if writer is not None:
                                raise ValueError('An episode is already recording')
                            self._ready(sample, now, require_commands=True)
                            cache.select(sample['source_time'])
                            head.select(sample['source_time'])
                            writer = factory(
                                self.directory,
                                self.roster,
                                dict(
                                    self.metadata,
                                    # The task the operator named in Helm for this episode: its language instruction.
                                    **({'language_instruction': task} if task else {}),
                                    capture_profile=self.config,
                                    clock='host_monotonic_seconds',
                                    camera_clock='mapped_same_host_unix',
                                    camera_selection='newest coherent received history within configured age and skew bounds',
                                    clock_domains={
                                        'source_time': 'conservative host mapping of paired receiver row',
                                        'scene_time': 'absent',
                                        'camera_times': 'mapped host read-complete stamps; sensor exposure time unknown',
                                        'head_time': 'head service row time mapped from the Jetson wall clock',
                                    },
                                    head_selection='newest head pose feed row received by the observation cutoff, within head.max_age_s',
                                    action_semantics='receiver_emitted_position_at_sample',
                                    task_success='operator_review_required',
                                ),
                                hz=self.config['hz'],
                            )
                            with self._lock:
                                self._writer = writer
                                self._episode += 1
                                self._episode_task = task
                                cancelled = self._abort_reason
                            if cancelled:
                                writer.abort(cancelled)
                                raise RuntimeError(cancelled)
                            next_frame, last_sources, retry_until, retries = 0.0, None, None, 0
                            camera_until = None
                            # Opening the episode (an HDF5 file on the Jetson's SD card) can outlast the receiver
                            # sample read before it: the first frame then failed as expired, and so did every
                            # first recording (2026-10-19). The first frame waits for a sample from after the open.
                            opened_at = self.clock()
                        else:
                            if writer is None:
                                raise ValueError('No episode is recording')
                            with self._lock:
                                self._finalizing = True
                            try:
                                writer.finish()
                            finally:
                                with self._lock:
                                    self._finalizing = False
                            with self._lock:
                                self._state['recording'] = self._recording(writer)
                                self._writer = None
                            writer = None
                    except Exception as exc:
                        error = str(exc)
                    with self._lock:
                        self._state.update(
                            error=error,
                            last_command=dict(
                                id=request, action=action, state='failed' if error else 'complete', error=error
                            ),
                        )
                if (
                    writer is not None
                    and now >= next_frame
                    and not (
                        opened_at is not None
                        and sample is not None
                        and not sample.get('error')
                        and sample['source_time'] < opened_at
                        and now - opened_at <= self.config['max_receiver_age_s']
                    )
                ):
                    # Waiting for that sample never extends a sample's freshness: none arriving within the
                    # receiver age bound of the open fails here like any stalled receiver.
                    opened_at = None
                    period = 1 / self.config['hz']
                    try:
                        frames = None  # No set of camera frames for this poll yet.
                        try:
                            self._ready(sample, now, require_commands=True)
                        except AdmissionExpired:
                            # The newest receiver sample is past its age bound where a frame is due: just after a
                            # frame expired in its preparation (below), or with this process paused across the tick
                            # (live 2026-12-22, live-20261222T221024Z: 4 min into a session, six episodes kept, the
                            # arms' loop on time with no deadline missed), the newer sample can be a poll away. It
                            # is waited for until a period after the frame was due; no sample is ever admitted past
                            # the bound. A stalled receiver still ends the episode, then at the latest.
                            if retry_until is None:
                                retry_until = (next_frame or now) + period
                            if now >= retry_until:
                                raise
                        else:
                            try:
                                frames = cache.select(sample['source_time'])
                            except CameraLate:
                                # One camera's newest frame is behind the others' (CAMERA_WAIT_PERIODS): nothing is
                                # written and no frame is taken past the skew bound; later polls look again, as a
                                # frame waiting for a new acquisition does. A camera that stays behind (stalled, or
                                # off USB) still ends the episode, then at the latest.
                                if camera_until is None:
                                    camera_until = (next_frame or now) + CAMERA_WAIT_PERIODS * period
                                if now >= camera_until:
                                    raise
                                retries += 1
                                frames = None
                        if frames is not None:
                            try:
                                head_sample = head.select(sample['source_time'])
                            except HeadStale:
                                # The head's newest row is older than its age bound at this sample: its feed paused,
                                # or this process did and has not read the rows that came meanwhile (live
                                # 2026-12-22, 38 s into an episode, the head's receiver running and unfaulted: the
                                # episode failed on that one frame). Nothing is written and no row is taken past its
                                # bound; later polls pair a newer sample with a fresh row, as a frame waiting for a
                                # camera does, until a period after the frame was due. A head that stays silent
                                # still ends the episode, then at the latest.
                                if retry_until is None:
                                    retry_until = (next_frame or now) + period
                                if now >= retry_until:
                                    raise
                                retries += 1
                                head_sample = None
                            sources = (
                                sample['source_time'],
                                *(frames[n]['publisher_time'] for n in self.camera_roles),
                            )
                            # Wait for a new acquisition from every camera; never relabel a repeated frame as new.
                            # Until one comes, look again on the next poll (10 ms at most, sooner when a camera
                            # publishes), not a whole period later: the slowest camera (the head, ~15 fps) then paces
                            # a steady rate instead of gaps of one and two periods (demo 1, 2026-10-21).
                            if head_sample is not None and (
                                last_sources is None or all(a > b for a, b in zip(sources, last_sources))
                            ):
                                try:
                                    self._append_frame(writer, sample, frames, head_sample, retries=retries)
                                except AdmissionExpired:
                                    # The frame's sample aged past the bound while its images were prepared: a pause
                                    # in this process (1 of 4,899 frames on 2026-12-20, 66 frames into an episode,
                                    # the arms' loop on time). Nothing was written. Later polls pair a newer sample
                                    # with the newest frames, as a frame waiting for a camera does, until a period
                                    # after the frame was due: two periods between frames at most (the export refuses
                                    # 2.5), and a longer pause still ends the episode.
                                    if retry_until is None:
                                        retry_until = (next_frame or now) + period
                                    if self.clock() >= retry_until:
                                        raise
                                    retries += 1
                                else:
                                    retry_until, camera_until, retries = None, None, 0
                                    last_sources = sources
                                    # The next tick on a grid from the first frame, not a period after this
                                    # admission: the few milliseconds spent noticing each head frame never add up
                                    # into a skipped one. A grid left more than a period behind restarts from now.
                                    next_frame = next_frame + period if now - next_frame < period else now + period
                    except Exception as exc:
                        # A stale or missing camera, head or receiver sample ends this episode (never filled in or
                        # restamped), not the capture: a camera dropping off USB 6 s into an episode (2026-11-08)
                        # kept every later episode from recording until the session was stopped.
                        writer = self._end_episode(writer, exc)
                with self._lock:
                    self._last_progress = self.clock()
                    self._state['available'] = True
                    self._state['cameras'] = cache.status(now)
                    for camera in self._state['cameras'].values():
                        camera['valid_until'] = (
                            now + self.config['max_camera_age_s'] - camera['age_s']
                            if camera['age_s'] is not None
                            else None
                        )
                    self._state['head'] = head.status(now)
                    fresh = all(row['fresh'] for row in self._state['cameras'].values())
                    try:
                        self._ready(sample, now, require_commands=True)
                        selected = cache.select(sample['source_time'])
                        head_selected = head.select(sample['source_time'])
                        self._state['camera_valid_until'] = min(
                            [frame['sampled_at'] + self.config['max_camera_age_s'] for frame in selected.values()]
                            + [head_selected['sampled_at'] + self.config['head']['max_age_s']]
                        )
                        self._state['capture_ready'] = True
                    except ValueError:
                        self._state['capture_ready'] = False
                        self._state['camera_valid_until'] = None
                    self._state['task'] = {
                        'phase': 'recording'
                        if writer
                        else 'ready for recording'
                        if self._state['capture_ready']
                        else 'waiting for the head pose (a live head)'
                        if fresh and not self._state['head']['fresh']
                        else 'waiting for fresh paired receiver and camera timing'
                        if fresh
                        else 'waiting for cameras'
                    }
                    if writer is not None:
                        # A writer error ends the episode at the next pass (_end_episode), not the capture.
                        self._state['recording'] = self._recording(writer)
        except Exception as exc:
            if writer is not None:
                writer.abort(str(exc))
            with self._lock:
                self._state.update(error=str(exc), failed=True)
                if writer is not None:
                    self._state['recording'] = self._recording(writer)
        finally:
            if writer is not None and writer.status().get('active'):
                writer.abort('Session ended before explicit recording completion')
            for socket in sockets.values():
                socket.close(linger=0)
            if context is not None:
                context.term()
            with self._lock:
                self._state['available'] = False
                self._state['capture_ready'] = False
                if waiting is not None:
                    self._state['last_command'] = dict(
                        id=waiting[0],
                        action='start_record',
                        state='failed',
                        error='The session ended before the recording started',
                    )
                if writer is not None:
                    self._state['recording'] = self._recording(writer)

    def _recording(self, writer):
        """The status of the episode `writer` records: its number in this session and its task."""
        return dict(writer.status(), episode=self._episode, task=getattr(self, '_episode_task', ''))

    def _end_episode(self, writer, error=None):
        """The capture thread's end of an episode that failed: abort its writer (its first reason stays), wait for its
        partial file's close as close() would (bounded; the stall check waits with it, as during finish), then record
        the next episode when asked. A writer that does not close in time fails the capture, close() waiting again."""
        writer.abort(str(error) if error is not None else 'Episode ended')
        with self._lock:
            self._finalizing = True
        try:
            writer.wait_closed(timeout=EPISODE_CLOSE_S)
        finally:
            with self._lock:
                self._finalizing = False
                self._last_progress = self.clock()
                self._state['recording'] = self._recording(writer)
        with self._lock:
            self._writer = None
        return None

    def _append_frame(self, writer, sample, frames, head, *, retries=0):
        """Admit one frame, or raise and write nothing. `retries`: admissions of this frame that expired before it
        (AdmissionExpired), recorded in its task_state."""
        images, provenance = recording_images(frames, self.config['recording_image_size'])
        # Resizing may take time or overlap an authority-loss notification. Keep
        # the original paired sample and acquisitions; never restamp or replace q.
        now = self.clock()
        self._ready(sample, now, require_commands=True)
        if self._abort_reason:
            raise ValueError(self._abort_reason)
        ended = writer.status().get('error')  # The episode ended meanwhile (end_episode: authority lost).
        if ended:
            raise ValueError(ended)
        for name, frame in frames.items():
            if not 0 <= now - frame['sampled_at'] <= self.config['max_camera_age_s']:
                raise ValueError(f'{name}: camera frame expired during recording preprocessing')
        if sample['source_time'] - head['sampled_at'] > self.config['head']['max_age_s']:
            raise ValueError('head: the head pose sample is older than its bound at the observation cutoff')
        # Who drove the frame: a policy session's frames are the policy's, or a correction while the operator's
        # leaders drive. The lifecycle state lets the export leave out holds and alignments (data.lerobot_export).
        labels = ('q', 'qcmd', 'qvel', 'effort', 'authority', 'lifecycle')
        writer.append(
            q=tuple(sample['q']) + tuple(head['q']),
            qcmd=tuple(sample['qcmd']) + tuple(head['qcmd']),
            torques=tuple(sample['effort']) + tuple(head['effort']),
            velocities=tuple(sample['qvel']) + tuple(head['qvel']),
            head=dict(time=head['sampled_at'], angles=head['angles'], camera_pose=head['camera_pose']),
            source_time=sample['source_time'],
            scene_time=None,
            images=images,
            camera_times={n: f['sampled_at'] for n, f in frames.items()},
            task_state={
                'capture_admission_at': now,
                'admission_retries': retries,
                'lifecycle': sample.get('lifecycle'),
                'capture': {k: v for k, v in sample.items() if k not in labels},
                'head': {
                    'publisher_time': head['publisher_time'],
                    'received_at': head['received_at'],
                    'age_at_cutoff_s': sample['source_time'] - head['sampled_at'],
                },
                'cameras': provenance,
                'success': 'operator_review_required',
            },
            authority=sample.get('authority', 'human'),
        )

    def _ready(self, sample, now, *, require_commands=False):
        if sample is None or sample.get('error'):
            raise ValueError((sample or {}).get('error') or 'Waiting for complete receiver feedback')
        if not 0 <= now - sample['source_time'] <= self.config['max_receiver_age_s']:
            raise AdmissionExpired('Receiver sample expired before capture')
        if require_commands and not sample.get('command_valid'):
            raise ValueError('Receiver has no active emitted command authority')

    def close(self, *, timeout=5.0):
        # A requested stop_record is the sole successful completion path. Closing
        # the owning session must win an in-progress finish before its rename.
        deadline = time.monotonic() + timeout
        with self._lock:
            unfinished = self._writer is not None or not self._commands.empty()
        if unfinished:
            self.abort('Capture session ended before explicit recording completion')
        self._stop.set()
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            raise TimeoutError('Task capture worker did not close; partial episode integrity is unconfirmed')
        # The camera thread may have ended on error while its daemon writer is
        # still closing HDF5. Keep the reference and spend only the remaining
        # teardown budget; this path runs in the capture child, never a tick.
        with self._lock:
            writer = self._writer
        if writer is not None:
            writer.wait_closed(timeout=max(0.0, deadline - time.monotonic()))
            with self._lock:
                self._state['recording'] = self._recording(writer)
                self._writer = None

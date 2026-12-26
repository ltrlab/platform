"""Replay source preloading/stepping and task/session recording mixin for TeleopCore."""

import json
from pathlib import Path
import sys
import threading

from .limits import utc_now
from .pedals import Steady
from .recording import RecordingError

ENGAGED = ('ENGAGING', 'TELEOP')
REPLAY_STEP_S = 0.4
REPLAY_READ_S = 30.0
PRELOAD_MAX = 64
RECORDING_FLUSH_S = 1.0


def _teleop_mod():
    return sys.modules['robot_platform.helm.teleop']


class _TeleopRecordingReplayMixin:
    def _episode_path(self, name=None):
        """The file of the episode to replay (or of `name`)."""
        from robot_platform.helm.episode_worker import resolve_episode

        roots = self.source_spec.get('root') or Path.home() / 'minerva' / 'evidence'  # One folder or several.
        return resolve_episode(roots, name or self.source_spec['episode'])

    # -- live replay, driven from Replay (helm.static.replay) --------------------------------------------------------

    def replay_control(self, payload):
        """Change a running replay (teleop.episode_source.validate_control): play or pause it, seek, set its speed,
        play another episode, or loop. Every move this asks of the arms goes the way Engage does: a seek or another
        episode while the arms follow holds them, then engages again, so they reach the new frame at the alignment
        speed; Hold, Return, Disable, the pedals and the foot switch are unchanged."""
        from robot_platform.teleop.episode_source import validate_control

        if self._source_kind != 'episode':
            raise ValueError('No replay is running')
        change, r, source = validate_control(payload), self._replay, getattr(self, 'source', None)
        if source is None:
            raise ValueError('The replay is still opening its episode')
        state = self.session.lifecycle.state if self.session else None
        action = change['action']
        if action in ('play', 'seek', 'episode') and self._replay_blocked():
            raise ValueError(self._replay_blocked())
        if action == 'pause':
            source.paused, r['autoplay'], r['engage'] = True, False, False
        elif action == 'play':
            if source.finished:
                source.rewind()
            source.paused = False
            if state in ('DISABLED', 'IDLE'):
                r['autoplay'] = True  # Powered, held and engaged, each in turn.
            elif state == 'HOLD':
                r['engage'] = True
        elif action == 'seek':
            source.seek(change['time_s'])
            if state in ENGAGED or state == 'HOLD':
                r['engage'] = True  # Held, then engaged again: the arms align to the frame at the alignment speed.
        elif action == 'speed':
            source.set_speed(change['speed'])
            self.source_spec['speed'] = source.speed
        elif action == 'episode':
            self._replay_read(change['episode'], play=True)
        else:
            r['loop'], r['playlist'] = change['loop'], change['playlist']
            if r['loop'] == 'list':
                self._replay_preload(r['playlist'], list(source.names))
        self._event('replay_change', **change)
        return self._replay_view()

    def _replay_blocked(self):
        """Why the replay cannot move the arms now ('' when it can)."""
        if self.fault:
            return f'The session faulted: {self.fault}'
        if getattr(self, '_held_fault', None):
            return f'Held after a fault ({self._held_fault}): Return (X) lowers the arms; play needs a new session'
        if self.live_arm and self._powered and self.session and self.session.lifecycle.state == 'DISABLED':
            return 'The arms were disabled: stop the session and start a new one to play again'
        return ''

    def _replay_step(self, previous):
        """The action Replay asks this cycle, or None: one press's Idle, Enable and Engage, each once the state before
        it has held REPLAY_STEP_S; or, after a seek, the next episode or a loop's end, a hold and an engage again."""
        r, now = self._replay, self.clock()
        if r['state'] != previous:
            r['state'], r['since'] = previous, now
        if self._replay_blocked():
            r['autoplay'] = r['engage'] = False
            return None
        if r['loading'] is not None:
            return None  # The next episode is still being read: the arms hold or follow the last as they are.
        if previous in ENGAGED and r['engage']:
            if previous == 'ENGAGING':
                r['engage'] = False  # Already aligning: it follows the new frame at the alignment speed.
                return None
            return 'disengage'
        settled = now - r['since'] >= REPLAY_STEP_S
        if r['autoplay']:
            if not settled:
                return None
            if previous == 'DISABLED' and not (self.live_arm and self._powered):
                return 'idle'  # Live, the receiver's enable permit is single-use (_replay_blocked).
            if previous == 'IDLE':
                return 'enable'
            r['autoplay'] = False
            if previous == 'HOLD':
                self.source.paused = False
                return 'engage'
            return None
        if r['engage'] and previous == 'HOLD':
            r['engage'] = False
            return 'engage'
        return None

    def _replay_next(self, source):
        """At the end of an episode: loop on (True), or stop there (False)."""
        r = self._replay
        if r['loop'] == 'episode':
            source.rewind()
            source.paused, r['engage'] = False, True
            r['loops'] += 1
            self._event('replay_loop', episode=self.source_spec['episode'], loops=r['loops'])
            return True
        if r['loop'] == 'list' and r['playlist']:
            names, current = r['playlist'], self.source_spec['episode']
            following = (names.index(current) + 1) if current in names else 0
            if following >= len(names):
                following, r['loops'] = 0, r['loops'] + 1
            name = names[following]
            if name in r['cache']:
                r['read'] = (name, self._cached_source(name), None, True)  # From memory: nothing is read now.
            elif r['preloading']:
                r['awaiting'] = r['loading'] = name  # The preload brings it; the arms hold at this end meanwhile.
            else:
                self._replay_read(name, play=True)
            return True
        return False

    def _cached_source(self, name):
        from robot_platform.teleop.episode_source import EpisodeSource

        times, positions = self._replay['cache'][name]
        return EpisodeSource(self.source.names, times, positions, episode=name)

    def _replay_preload(self, playlist, joints, *, first=None, hold=False):
        """Read a playlist's episodes (up to PRELOAD_MAX) for this receiver's joints in one process of their own, off
        the loop's CPUs, into the replay's cache: at each episode's end the next then comes from memory, with nothing
        started or read while the arms move. In the replay soaks of 2026-12-21 every stall of the arms' receiver came
        within 0.25 s of an episode's end, while the next one's reading process ran. With `hold` (the session's start)
        autoplay waits for it, so it runs before the arms are powered. `first`: (name, source) already read."""
        import subprocess
        import sys
        import threading

        r = self._replay
        if first is not None:
            r['cache'][first[0]] = (first[1].times, first[1].positions)
        wanted = [n for n in dict.fromkeys(playlist) if n not in r['cache']][: max(0, PRELOAD_MAX - len(r['cache']))]
        if not wanted or r['preloading']:
            return
        r['preloading'], r['preloaded'] = True, None
        if hold:
            r['loading'] = 'the playlist'
        code = (
            'import os, sys; sys.path[:0] = [p for p in sys.argv[1].split("\\n") if p]\n'
            'try:\n    os.nice(10)\nexcept (OSError, AttributeError):\n    pass\n'
            'from robot_platform.teleop.episode_source import main; raise SystemExit(main(sys.argv[2:]))'
        )

        def read():
            from robot_platform.control.scheduling import prefer_background_thread
            from robot_platform.teleop.episode_source import decode_many

            prefer_background_thread()
            found = {}
            try:
                paths = [str(self._episode_path(name)) for name in wanted]
                done = subprocess.run(
                    [sys.executable, '-c', code, '\n'.join(sys.path), '--many', ','.join(joints), *paths],
                    capture_output=True,
                    timeout=REPLAY_READ_S + len(wanted),
                )
                if done.returncode:
                    raise ValueError((done.stderr.decode(errors='replace').strip().splitlines() or ['unreadable'])[-1])
                for name, result in zip(wanted, decode_many(done.stdout)):
                    if not isinstance(result, str):
                        found[name] = result
            except Exception as exc:  # The episodes are read one by one as they come up instead.
                r['preload_error'] = str(exc)
            r['preloaded'] = found

        threading.Thread(target=read, name='replay-preload', daemon=True).start()

    def _replay_read(self, name, *, play):
        """Read episode `name` for this receiver's joints in its own process, off the loop's CPUs: reading a file never
        holds up a control cycle. It comes back as raw float64 (episode_source.encode) and this thread builds the
        source, so nothing here holds the interpreter for long: a JSON parse of it once held the loop's cycles about
        10 ms (2026-12-21). The loop takes it once read (_replay_take_read)."""
        import subprocess
        import sys
        import threading

        from robot_platform.teleop.episode_source import EpisodeSource, check_episode, decode

        r, names = self._replay, list(self.source.names)
        check_episode(name)
        if r['loading'] is not None:
            raise ValueError(f'Still reading {r["loading"]}')
        r['loading'], r['error'], r['read'] = name, None, None
        code = (
            'import os, sys; sys.path[:0] = [p for p in sys.argv[1].split("\\n") if p]\n'
            'try:\n    os.nice(10)\nexcept (OSError, AttributeError):\n    pass\n'
            'from robot_platform.teleop.episode_source import main; raise SystemExit(main(sys.argv[2:]))'
        )

        def read():
            from robot_platform.control.scheduling import prefer_background_thread

            prefer_background_thread()  # Its process starts there too, at normal priority (SCHED_RESET_ON_FORK).
            try:
                path = self._episode_path(name)
                done = subprocess.run(
                    [sys.executable, '-c', code, '\n'.join(sys.path), str(path), ','.join(names)],
                    capture_output=True,
                    timeout=REPLAY_READ_S,
                )
                if done.returncode:
                    error = done.stderr.decode(errors='replace').strip()
                    raise ValueError(error.splitlines()[-1] if error else 'unreadable')
                times, positions = decode(done.stdout)
            except Exception as exc:
                r['read'] = (name, None, f'{name} could not be read: {exc}', play)
                return
            try:  # Built here, off the loop: the loop only swaps it in, at its own speed then.
                source = EpisodeSource(names, times, positions, episode=name)
            except ValueError as exc:
                r['read'] = (name, None, f'{name} cannot be replayed: {exc}', play)
                return
            r['read'] = (name, source, None, play)

        threading.Thread(target=read, name='replay-read', daemon=True).start()

    def _replay_take_read(self, previous):
        """The source this cycle: a next episode read meanwhile takes over, paused at its first frame, and the arms
        hold, then engage to it; one that could not be read leaves the last in place, saying why."""
        r = self._replay
        preloaded = r.get('preloaded')
        if preloaded is not None:  # The preload's episodes, merged on the loop's own thread.
            r['cache'].update(preloaded)
            r['preloading'], r['preloaded'] = False, None
            if r['loading'] == 'the playlist':
                r['loading'] = None
            waiting, r['awaiting'] = r['awaiting'], None
            if waiting is not None:
                r['loading'] = None
                if waiting in r['cache']:
                    r['read'] = (waiting, self._cached_source(waiting), None, True)
                else:
                    self._replay_read(waiting, play=True)
        read = r.get('read')
        if read is None:
            return self.source
        r['read'], r['loading'] = None, None
        name, source, error, play = read
        if source is None:
            r['error'], r['autoplay'], r['engage'] = error, False, False
            self.message = f'{self._receiver_name} · {previous} · Replay: {error}'
            self._event('replay_read_failed', episode=name, error=error)
            return self.source
        source.set_speed(self.source.speed)  # The speed now: it may have changed while the episode was read.
        source.paused = not play
        self.source, self.source_spec['episode'] = source, name
        self._event('replay', episode=name, speed=source.speed, duration_s=source.duration, frames=len(source.times))
        if previous in ('HOLD', *ENGAGED):
            r['engage'] = True  # Held, then engaged to its first frame at the alignment speed.
        elif play:
            r['autoplay'] = True
        return source

    def _start_recording(self, receiver, config):
        """A live session's evidence beside the receiver's own: every receiver tick (samples.f32, float32 rows
        as columns.json names them) and every key, lifecycle state, fault and message (events.jsonl). The
        receiver's -last.json keeps its final two ticks only: what tripped Engage on 2026-10-09 could not be told."""
        import numpy as np
        from robot_platform.control.servo_sweep import recorder_columns, result_rows

        transport, directory = getattr(receiver, 'transport', None), getattr(receiver, 'directory', None)
        if transport is None or directory is None:
            return
        directory = Path(directory)
        names = [joint['name'] for joint in config['joints']]
        if self.live_arm and self.bundle.get('task_capture') is not None:
            if self.live_arm != 'both':
                raise ValueError('Task capture requires both arms and both grippers')
            from .task_capture_process import LiveTaskCaptureProcess

            self.task_capture = LiveTaskCaptureProcess(
                directory / 'episodes',
                names,
                self.bundle['task_capture'],
                metadata={
                    'source': 'real',
                    'asset_id': self.bundle['asset_id'],
                    'bindings': self.bundle['bindings'],
                    'receiver_identity': config['identity'],
                    'action_semantics': 'receiver_emitted_position_at_sample',
                },
            )
            self._closers.append(self.task_capture.close)
        (directory / 'columns.json').write_text(
            json.dumps({'dtype': 'float32', 'columns': recorder_columns(names)}, indent=1) + '\n', encoding='utf-8'
        )
        self._recorder = _teleop_mod().RecordingWriter(directory)
        self._samples = self._recorder.stream('samples.f32', binary=True)
        self._events = self._recorder.stream('events.jsonl')
        if self.collision_mode == 'disabled':
            self._latency = self._recorder.stream('direct-latency.jsonl')

        def on_result(result):
            if self._samples is None:
                return
            rows, dropped = result_rows(result, names)
            if self.live_arm and self.task_capture is not None:
                self.task_capture.receive(
                    result,
                    rows,
                    dropped=dropped,
                    started_at=self._capture_exchange_started,
                    received_at=self.clock(),
                    label=self._capture_label(),
                )
            if dropped:
                self._event('rows_dropped', count=dropped)
            if rows and self._recorded < _teleop_mod().RECORDING_BYTES:
                data = np.asarray(rows, dtype=np.float32).tobytes()
                try:
                    self._samples.write(data)
                except RecordingError as exc:
                    # A recorder callback may also run during disable. Latch its
                    # error for the loop, never interrupt the receiver stop RPC.
                    self._recording_error = str(exc)
                    return
                self._count_recorded(len(data))

        transport.on_result = on_result
        self._event('session', receiver=self.live_arm, collision=self.collision_mode, joints=names)

    def _event(self, kind, **fields):
        if self._events is not None:
            try:
                self._events.write(
                    json.dumps({'t': self.clock(), 'at': utc_now(), 'kind': kind, **fields}, default=str) + '\n'
                )
                self._events.flush()
            except RecordingError as exc:
                self._recording_error = str(exc)

    def _note(self):
        """Log what changed this cycle (lifecycle state, fault, message, a hold) and flush the ticks now and then."""
        if self._events is None:
            return
        status = ((self.harness.last or {}).get('status') or {}) if self.harness is not None else {}
        now = (
            self.session.lifecycle.state if self.session else None,
            self.fault,
            self.message,
            self.session.blocked if self.session else None,
            status.get('state'),
            status.get('reason'),
        )
        if now != self._logged:
            self._logged = now
            self._event(
                'state', lifecycle=now[0], fault=now[1], message=now[2], blocked=now[3], receiver=now[4], reason=now[5]
            )
        clock = self.clock()
        if self._samples is not None and (self._flushed is None or clock - self._flushed >= RECORDING_FLUSH_S):
            try:
                self._samples.flush()
                if self._latency is not None:
                    self._latency.flush()
            except RecordingError as exc:
                self._recording_error = str(exc)
            self._flushed = clock

    def task_action(self, action):
        if action == 'start_record' and self._source_kind == 'episode':
            raise ValueError('A replay is not recorded: a replayed episode is not a human demonstration')
        if action == 'start_record' and self._source_kind == 'headset':
            # As on the robot, which opens no capture for one (TeleopSession.start); the simulation's scene would.
            raise ValueError('A headset session is not recorded yet')
        if (
            action == 'start_record'
            and self._source_kind == 'policy'
            and self.task_capture is not None
            and not getattr(self.task_capture, 'labels', False)
        ):
            # The robot's capture labels each frame policy or correction (_capture_label); another would say human.
            raise ValueError(
                'A policy rollout is recorded on the robot only: this capture would label its frames human'
            )
        if (
            action == 'start_record'
            and self._source_kind == 'agent'
            and self.task_capture is not None
            and not getattr(self.task_capture, 'labels', False)
        ):
            raise ValueError("This capture would label the agent's frames human: it cannot record an agent session")
        if self.recording_fault:
            raise ValueError('Recording failed; stop this session before starting another episode')
        if self.task_capture is None:
            raise ValueError(self._no_capture_reason())
        if action == 'start_record' and getattr(self, '_capture_lost', None):
            raise ValueError(
                f'Recording stopped in this session ({self._capture_lost}): stop the session and start it again to '
                'record'
            )
        state = self.session.lifecycle.state if self.session else None
        if action == 'reset' and (self.live_arm or state not in ('DISABLED', 'IDLE')):
            raise ValueError('Reset is only available with the simulated receiver disabled or idle')
        if action == 'start_record' and (self.fault or state not in ('HOLD', 'TELEOP')):
            raise ValueError('Hold or engage both arms before recording')
        task = (
            (getattr(self, 'recording_task', '') or getattr(self, '_policy_task', ''))
            if action == 'start_record'
            else ''
        )
        # Each start names the task its episode records; a capture is asked with no task when none is named.
        result = (
            self.task_capture.command(action, {'language_instruction': task})
            if task
            else self.task_capture.command(action)
        )
        if isinstance(result, dict) and 'id' in result:
            self.pedals.capture_command(action, result)
        return result

    def set_policy_task(self, task):
        """Switch a running policy session's language task instruction while the policy is not driving the arms."""
        from robot_platform.teleop.policy_source import normalize_task

        if self._source_kind != 'policy' or self.source is None or self.policy_worker is None:
            raise ValueError('Start a policy session before setting a policy task')
        recording = (self.task_capture.snapshot() if self.task_capture else {}).get('recording') or {}
        if recording.get('active') or recording.get('state') in ('starting', 'recording', 'stopping', 'finishing'):
            raise ValueError('Stop the recording before changing the policy task')
        state = self.session.lifecycle.state if self.session else None
        policy_driving = getattr(self, 'driver', None) != 'leaders'
        if policy_driving and state in ('ENGAGING', 'TELEOP'):
            raise ValueError('Hold (T) before switching the policy task')
        cleaned = normalize_task(task)
        if not cleaned:
            raise ValueError('Enter a non-empty policy task instruction')
        self.policy_worker.set_task(cleaned)
        self.source.set_task(cleaned)
        self._policy_task = cleaned
        self._event('policy_task', task=cleaned, lifecycle=state)
        return {'task': cleaned}

    def _no_capture_reason(self):
        """Why this session records nothing, as Helm decided when it started (TeleopSession._session_capture)."""
        bundle = getattr(self, 'bundle', None) or {}
        return bundle.get('task_capture_unavailable') or 'This session records nothing'

    def _capture_label(self):
        """Who drives the frames the capture records now (data.task_capture's authority) and the lifecycle state: in a
        policy session the policy's frames, or a correction while the operator's leaders drive; in an agent session the
        agent's; otherwise human. The
        state lets the export leave out the holds and the alignments between drivers."""
        state = self.session.lifecycle.state if getattr(self, 'session', None) is not None else None
        authority = (
            'human'
            if self._source_kind is None
            else 'agent'
            if self._source_kind == 'agent'
            else 'correction'
            if getattr(self, 'driver', None) == 'leaders'
            else 'policy'
        )
        return {'authority': authority, 'lifecycle': state}

    def _record_ready(self, task):
        """Whether Record is offered now, steadily over the capture's readiness (helm.pedals.Steady)."""
        steady = getattr(self, '_steady', None)
        if steady is None:
            steady = self._steady = Steady()
        return steady.see(task, self.clock())

    def _task_status(self):
        capture = getattr(self, 'task_capture', None)
        if capture is None:
            return None
        task = capture.snapshot()
        return dict(task, record_ready=self._record_ready(task))

    def _pedal_context(self, task=None):
        state = self.session.lifecycle.state if self.session else None
        return dict(
            phase=self.phase,
            state=state,
            fault=self.fault,
            recording_fault=self.recording_fault,
            spent=bool(self.live_arm and self._powered),
            closing=self._pedal_closing,
            task=self._pedal_task if task is None else task,
            driver=getattr(self, 'driver', None),
        )

    def prepare_pedal(self, payload):
        self._poll_recording()
        task = self._pedal_task
        if self.task_capture is not None and hasattr(self.task_capture, 'health'):
            # Scalar health only; never copy images or wait on a writer in a control cycle.
            health = self.task_capture.health()
            task = dict(task or {}, **health, record_ready=self._record_ready(health))
        return self.pedals.prepare(payload, self._pedal_context(task), self.clock())

    def finish_pedal(self, intent, *, error=None, command_id=None):
        if error is None and intent['pedal'] != 'a':
            record = self.session.last_cycle if self.session else None
            if not record or record.get('accepted') is not True or record.get('skipped'):
                error = 'Pedal command dispatch was not confirmed'
        return self.pedals.finish(intent, self._pedal_context(), error=error, command_id=command_id)

    def _check_recording(self):
        if self.task_capture is not None:
            self._check_capture()
        if self._recording_error is not None:
            raise RecordingError(self._recording_error)
        if self._recorder is not None:
            self._recorder.check()

    def _check_capture(self):
        """A failed episode, or a capture that stopped, ends that recording, never the session: the left wrist camera
        dropped off USB 6 s into an episode (live-20261109T004323Z) and RECORDING FAILED then locked following, Engage
        and recording, and stopped the session's event log, until the session was stopped. Now the arms hold once
        (as when a camera drops off USB), the failure goes into the event log, and Engage follows again; Record starts
        the next episode, the failed one's partial file kept with its reason. The session's own evidence (samples,
        events) failing still latches RECORDING FAILED (_poll_recording)."""
        health = getattr(self.task_capture, 'health', None)
        task = health() if health is not None else self.task_capture.snapshot()
        self._record_ready(task)  # Each tick's word, so that Record is offered steadily between them.
        recording = task.get('recording') or {}
        if task.get('failed'):
            if getattr(self, '_capture_lost', None) is None:
                self._capture_lost = task.get('error') or recording.get('error') or 'Task capture stopped'
                self._event('capture_failed', error=self._capture_lost, file=recording.get('path'))
                # Only an episode it was recording holds the arms; between episodes nothing they do changes.
                recorded = recording.get('active') or recording.get('state') in ('recording', 'failed', 'aborted')
                self._episode_hold = bool(recorded)
                self._episode_notice = (
                    f'Recording stopped: {self._capture_lost}.'
                    + (' The arms hold: Engage (T) follows again.' if recorded else '')
                    + ' Stop the session and start it again to record.'
                )
                if not recorded:
                    self.message = self._episode_notice
            return
        error = recording.get('error')
        if recording.get('state') not in ('failed', 'aborted') or not error:
            return
        episode = recording.get('episode') or (recording.get('path'), error)  # Each failed episode once.
        if episode == getattr(self, '_episode_seen', None):
            return
        self._episode_seen = episode
        self._event('episode_failed', error=error, file=recording.get('path'), frames=recording.get('frames'))
        self._episode_hold = True
        self._episode_notice = (
            f'Episode failed: {error}. Its partial file is kept. The arms hold: Engage (T) follows again, and Record '
            'starts the next episode.'
        )

    def _recording_notice(self):
        state = self.session.lifecycle.state if self.session else None
        if state == 'SHUTDOWN':
            response = 'Controlled return to the reference is in progress.'
        elif state == 'DISABLED':
            response = 'Disabled. Stop this session before restarting.'
        elif state == 'IDLE':
            response = 'Idle; enabling is locked. Stop this session before restarting.'
        else:
            response = 'Guarded hold active.' if self._recording_hold_confirmed else 'Guarded hold requested.'
            response += ' Following is locked. H disables; X or Stop session requests return to the reference.'
        return f'RECORDING FAILED · {self.recording_fault} · {response}'

    def _poll_recording(self):
        """Latch evidence failure without draining I/O or abandoning a powered receiver.

        Pre-cycle detection holds in this cycle; asynchronous post-cycle detection
        holds on the next scheduled cycle. Receiver faults retain their own path.
        """
        if self.recording_fault:
            return
        try:
            self._check_recording()
        except RecordingError as exc:
            self.recording_fault = str(exc) or 'Recording failed'
            self._recording_hold_confirmed = False
            self._hold = False  # A queued zero must never replace H/X/Stop after a capture fault.
            if self.task_capture is not None:
                try:
                    self.task_capture.abort(self.recording_fault)
                except Exception as abort_error:
                    self.recording_fault += f'; capture abort could not be confirmed: {abort_error}'
            # No more diagnostic enqueues. Retain the worker for cleanup only
            # after disable; an OS write must never block a powered control tick.
            self._samples = self._events = self._latency = None
            self._pending_latency = None
            if self._tuning_pending is not None or self._tuning_confirm is not None:
                self._tuning_result = ('Recording failed; tuning was cancelled. Restart the session.', None)
            self._tuning_pending = self._tuning_confirm = None
            if not self.fault:
                self.message = self._recording_notice()

    def _stop_recording(self, *, timeout=5.0):
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        try:
            self._flush_latency()
            self._event('closed', recorded_bytes=self._recorded)
        finally:
            self._samples = self._events = self._latency = None
            # Called by close only after receiver cleanup, never by tick.
            recorder.close(timeout=timeout)
        self._check_recording()

    # -- cycle (continued) -------------------------------------------------

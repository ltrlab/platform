"""Status/guide/full view builders and driver exchange mixin for TeleopCore."""

from copy import deepcopy
import time

from robot_platform.control.guarded_config import to_cad
from robot_platform.control.plain_data import plain_copy
from .teleop_profiles import velocity_feedforward

ENGAGED = ('ENGAGING', 'TELEOP')


class _TeleopViewsMixin:
    def _positions(self):
        feedback = self.session.last_feedback if self.session else None
        if not feedback:
            return None
        return {row['name']: row['position'] for row in feedback}

    def pose_view(self):
        """The 3D views' pose alone (run_loop sends it between full views): the arms' guide and the neck's measured
        CAD angles, or None for either."""
        head = getattr(self, 'head', None)
        joints = head.status()['joints'] if head is not None and head.session is not None else None
        return self.guide(), joints or None

    def guide(self):
        measured = self._positions()
        if measured is None or self.phase != 'running':
            return None
        positions = dict(self.pose)
        positions.update(to_cad(self.derived['joint_map'], measured, self.derived['cad_limits']))
        state = self.session.lifecycle.state
        # `measured`: the real arms' readings, not the virtual follower's (the digital twin corrects readings only).
        return {
            'model': self.model.profile.id,
            'urdf_sha256': self.model.sha256,
            'positions': positions,
            'live': True,
            'measured': bool(self.live_arm),
            'rows': [],
            'stream_id': 'helm-teleop',
            'sequence': self.sequence,
            'updated_at': time.time(),
            'source_age_seconds': 0.0,
            'scan_seconds': self.period_s,
            'feed_state': 'reading',
            'reconnections': 0,
            'view': 'fit',
            'badge': (
                f'{self._receiver_name} · {state} · foot switch in reach'
                if self.live_arm
                else f'VIRTUAL FOLLOWER · {state} · no motors move'
            ),
            'message': self.message,
        }

    def status_view(self):
        """Cheap status and tuning ACKs, independent of pose rows and quantiles."""
        receiver = (self.harness.last or {}).get('status', {}).get('state') if self.harness else None
        verdict = getattr(self.compiler, 'last_verdict', None) or {}
        last = (self.harness.last or {}) if self.harness else {}
        result = {
            'phase': self.phase,
            'message': self.message,
            'fault': self.fault,
            'held_fault': getattr(self, '_held_fault', None),
            'hold_reason': getattr(self, '_hold_reason', None),
            'recording_fault': self.recording_fault,
            'trial': deepcopy(self.profile.get('trial')),
            'position_only': self.profile['receiver'].get('direct', {}).get('position_only', False),
            'velocity_feedforward': velocity_feedforward(self.profile),
            'state': self.session.lifecycle.state if self.session else None,
            'receiver': receiver,
            'manual_tuning_ack': self._manual_state,
            'manual_tuning_pending': self._tuning_pending is not None or self._tuning_confirm is not None,
            'live': {
                'arm': self.live_arm,
                'motors_enabled': last.get('hardware_enabled'),
                'watchdog': last.get('watchdog'),
                'reference': last.get('reference'),
            }
            if self.live_arm
            else None,
            'input_error': self.input_error,
            'late_targets': self.late_targets,
            'collision': {
                'mode': self.collision_mode,
                'clear': verdict.get('clear'),
                'reason': verdict.get('reason'),
                'distance_m': verdict.get('distance_m'),
                'shapes': verdict.get('shapes'),
                'links': verdict.get('links'),
                'clearance_m': verdict.get('clearance_lower_bound_m'),
                'blocked': getattr(self.compiler, 'blocked', 0),
                'holding': self.session.blocked if self.session else None,
            },
            'task': self._task_status(),
            'recording_task': getattr(self, 'recording_task', ''),
            # Why Record is unavailable all session, else why it stopped (the Task card says so).
            'task_unavailable': self._no_capture_reason()
            if getattr(self, 'task_capture', None) is None
            else getattr(self, '_capture_lost', None),
            'grip_feedback': self._grip_status(),
            'steady': self.steady.snapshot() if getattr(self, 'steady', None) is not None else None,
            'replay': self._replay_view(),
            'policy': self._policy_view(),
            'headset': self._headset_view(),
            'agent': self._agent_view(),
            'head': self._head_status(),
            'scheduling': self.scheduling,
            'cycle_ms': None,
            'joints': [],
        }
        self._pedal_task = result['task']
        result['pedals'] = self.pedals.view(self._pedal_context(), self.clock())
        if self.profile.get('trial'):
            trial = self.profile['trial']
            result['message'] = (
                f'TRIAL: {trial["motor"]} only, {trial["max_velocity"]:g} rad/s, '
                f'±{trial["max_excursion_rad"]:g} rad from Enable; other joints hold. ' + self.message
            )
        return result

    def _replay_view(self):
        """A replay session's episode and playback position; before its episode is read, just which one."""
        if self._source_kind != 'episode':
            return None
        cube = getattr(self, '_cube_start', None)  # Simulated with a task scene: 'recorded' or the scene's 'own'.
        r = getattr(self, '_replay', None) or {}
        control = dict(
            loop=r.get('loop', 'off'),
            playlist=list(r.get('playlist') or []),
            loops=r.get('loops', 0),
            loading=r.get('loading'),
            error=r.get('error'),
            starting=bool(r.get('autoplay')),
            realigning=bool(r.get('engage')),
            blocked=self._replay_blocked() or None,
        )
        if getattr(self, 'source', None) is not None:
            return dict(self.source.snapshot(), cube=cube, **control)
        spec = self.source_spec
        return dict(
            cube=cube,
            episode=spec['episode'],
            speed=spec['speed'],
            time_s=None,
            duration_s=None,
            frame=None,
            frames=None,
            paused=False,
            finished=False,
            **control,
        )

    def _policy_view(self):
        """A policy session's policy and chunks; before it has loaded, just which one. With takeover, who drives."""
        if self._source_kind != 'policy':
            return None
        takeover = {'takeover': True, 'driver': self.driver} if self._takeover else {}
        if getattr(self, 'source', None) is not None:
            return dict(self.source.snapshot(self.clock()), spec=self.source_spec['policy'], **takeover)
        return dict(spec=self.source_spec['policy'], policy=None, loading=True, **takeover)

    def _switch_driver(self, previous):
        """O (pedal B while the arms follow): take over from the policy, or hand back to it (policy corrections).
        Who drives changes only through a hold: engaged, the arms hold where they are this cycle, and Resume (T or
        pedal B) then aligns them at the alignment speed to the new driver: to the leaders as Engage does, or to the
        policy's first action from a new preview. Returns (action, notice, switched)."""
        if not self._takeover:
            return None, '[O] Take over in a policy session (Teleop mode Policy), which connects the leaders', False
        if self.recording_fault or self._land or previous not in ('DISABLED', 'IDLE', 'HOLD', *ENGAGED):
            return None, f'[O] Taking over is not available from {previous}', False
        self.driver = 'leaders' if self.driver == 'policy' else 'policy'
        self.source.pause()  # A take over ends the rollout; a hand back previews anew from where the arms hold.
        self._event('driver', driver=self.driver, lifecycle=previous)
        you = self.driver == 'leaders'
        if previous in ('HOLD', *ENGAGED):
            notice = (
                'You drive next: line up the leaders with the arms, then Resume (T or pedal B) aligns the arms to them.'
                if you
                else 'The policy drives next: Resume (T or pedal B) aligns the arms to its first action.'
            )
        else:
            notice = (
                'You drive: Engage (T) will align the arms to your leaders.'
                if you
                else 'The policy drives: Engage (T) will align the arms to its first action.'
            )
        return ('disengage' if previous in ENGAGED else None), notice, True

    def headset_hands(self, payload):
        """The controllers' newest samples from Helm ({'hands': {arm: sample}, 'epoch': n, 'forward': yaw}), for the
        headset's worker; nothing without a headset session. Latest only: the worker's sender drops older ones."""
        worker = getattr(self, 'vr_worker', None)
        if worker is None or not isinstance(payload, dict) or not isinstance(payload.get('hands'), dict):
            return
        worker.hands(payload['hands'], payload.get('epoch'), payload.get('forward'))

    def _headset_exchange(self, state, now):
        """The worker's newest answer to the source, this cycle's target from the measured positions, and the seed an
        Engage takes to the worker."""
        source = self.source
        source.receive(self.vr_worker.latest())
        last = self.harness.last or {}
        names = (last.get('status') or {}).get('joint_names') or [j['name'] for j in self.derived['config']['joints']]
        measured = {name: row['position'] for name, row in zip(names, last.get('feedback') or [])}
        target = source.target(state, now, measured)
        seed = source.take_seed()
        if seed is not None:
            self.vr_worker.seed(*seed)
        return target

    def _measured(self):
        """The receiver's last measured motor positions ({motor: rad})."""
        last = self.harness.last or {}
        names = (last.get('status') or {}).get('joint_names') or [j['name'] for j in self.derived['config']['joints']]
        return {name: row['position'] for name, row in zip(names, last.get('feedback') or [])}

    def _agent_exchange(self, state, now):
        """This cycle's target from the agent's moves, and its look handed to the head."""
        source = self.source
        target = source.target(state, now, self._measured())
        look = source.look_due(now)
        if look is not None:
            self.head_pose(*look)
        return target

    def _agent_view(self):
        """An agent session's moves, targets and readings (helm.agent reads them)."""
        if self._source_kind != 'agent':
            return None
        if getattr(self, 'source', None) is None:
            return dict(loading=True)
        return self.source.snapshot(self.clock(), self._measured())

    def agent_command(self, request):
        """An agent's request from Helm (helm.agent): 'setup' answers what Helm checks moves with; the rest go to the
        agent's source (teleop.agent_source.AgentSource.command)."""
        if self._source_kind != 'agent':
            raise ValueError('This session is not an agent session: start one with the Agent input')
        if self.phase != 'running' or getattr(self, 'source', None) is None or self.session is None:
            raise ValueError('The agent session is still starting')
        if self.fault:
            raise ValueError(f'The session faulted: {self.fault}')
        if isinstance(request, dict) and request.get('op') == 'setup':
            return self._agent_setup()
        return self.source.command(request, self.session.lifecycle.state, self.clock())

    def _agent_setup(self):
        """What Helm checks an agent's moves with: the model, the receiver's motors and their map to the model's
        joints, the usable ranges and the agent's speeds, and the pose of the model joints outside this receiver."""
        from robot_platform.teleop.agent_source import joint_speeds

        names = list(self.source.names)
        keys = ('motor', 'cad_joint', 'scale', 'offset', 'usable', 'opens', 'receiver_cap')
        return {
            'model': str(self._model_path),
            'names': names,
            'report': [{key: row.get(key) for key in keys} for row in self.derived['report']],
            'joint_map': plain_copy(self.derived['joint_map']),
            'cad_limits': {joint: list(bounds) for joint, bounds in self.derived['cad_limits'].items()},
            'fixed': dict(getattr(self, '_fixed_pose', None) or {}),
            'reference': {joint['name']: joint['zero_position'] for joint in self.derived['lifecycle']},
            'speeds': joint_speeds(self.derived['report'], names),
            'period_s': self.period_s,
            'collision_mode': self.collision_mode,
        }

    def _headset_view(self):
        """A headset session's arms: each one's grip, tracking, clamp and conditioning, from the worker."""
        if self._source_kind != 'headset':
            return None
        if getattr(self, 'source', None) is None:
            return dict(loading=True)
        return self.source.snapshot(self.clock())

    def _felt(self, names, positions):
        """The simulated arms' positions as a recording has them: a driven gripper's is the scene's, stalled on what it
        holds. The receiver reads its own joint instead, closed as far as it was told."""
        capture = getattr(self, 'task_capture', None)
        grippers = ((capture.snapshot().get('task') or {}).get('grippers') if capture is not None else None) or {}
        return [float(grippers[n]['q']) if n in grippers else q for n, q in zip(names, positions)]

    def _policy_exchange(self, state, now):
        """Collect the worker's answers, then hand it this cycle's observation if the source wants a chunk."""
        source = self.source
        for reply in self.policy_worker.poll():
            if 'error' in reply:
                source.failed(reply['request'], reply['error'])
            else:
                source.receive(reply['request'], reply['chunk'], now, inference_ms=reply.get('inference_ms'))
        purpose = source.wants(state, now)
        if purpose is None:
            return
        last = self.harness.last or {}
        status = last.get('status') or {}
        names = status.get('joint_names') or [joint['name'] for joint in self.derived['config']['joints']]
        feedback = dict(zip(names, last.get('feedback') or []))
        commands = dict(zip(names, status.get('joints') or []))
        if any(name not in feedback or name not in commands for name in source.names):
            return  # No complete reading yet: ask next cycle.
        observation = {
            'q': [feedback[n]['position'] for n in source.names],
            'dq': [feedback[n].get('velocity') for n in source.names],
            'effort': [feedback[n].get('effort') for n in source.names],
            'qcmd': [commands[n]['position'] for n in source.names],
        }
        if self.simulation is not None:
            observation['q'] = self._felt(source.names, observation['q'])
        self._policy_requests += 1
        self.policy_worker.ask(self._policy_requests, now, observation)
        source.asked(self._policy_requests, now, purpose)

    def view(self):
        result = self.status_view()
        routes = self.routes()
        durations = sorted(
            (c['completed_at'] - c['started_at']) * 1000 for c in self.cycles if c.get('completed_at') is not None
        )
        if durations:
            result['cycle_ms'] = {
                'p50': durations[(len(durations) - 1) // 2],
                'p99': durations[min(len(durations), -(-99 * len(durations) // 100)) - 1],
                'max': self.slowest_ms,
                'overruns': self.overruns,
                'largest_gap': self.largest_gap_ms,
            }
        if self._loop_timings:
            from robot_platform.teleop.latency import distribution

            result['full_loop_ms'] = dict(
                distribution(self._loop_timings),
                max=self._loop_max_ms,
                scheduled_deadline_misses=self._loop_misses,
                skipped_slots=self._loop_skipped,
            )
        if self.derived is None:
            return result
        # The model's joint telemetry: the receiver's last feedback as it reported it (Helm ages it on arrival).
        from .telemetry import native_packet

        result['telemetry'] = native_packet(
            self.harness.last if self.harness is not None else None,
            self.derived,
            model=self.model.profile.id,
            urdf_sha256=self.model.sha256,
            joint_types=self.model.by_name,
            labels=self.labels,
            source='measured' if self.live_arm else 'simulated',
            stream='teleop',
        )
        names = [joint['name'] for joint in self.derived['config']['joints']]
        measured = self._positions() or {}
        command = dict(zip(names, self.session.lifecycle.target or ()))
        leader = {} if self.input_error else {row['name']: row['position'] for row in (self.last_target or [])}
        for row in self.derived['report']:
            motor = row['motor']
            route = routes.get(motor, {})
            result['joints'].append(
                {
                    'motor': motor,
                    'label': self.labels.get(motor, motor),
                    'usable': row['usable'],
                    'operational': row['operational'],
                    'leader': leader.get(motor),
                    'command': command.get(motor),
                    'measured': measured.get(motor),
                    'route': {
                        'sign': route.get('sign'),
                        'trigger': motor.endswith('gripper'),
                        'verified': route.get('verified', False),
                        **self.scales.get(motor, {}),
                        'leader': route.get('leader'),
                        'channel': route.get('channel'),
                    },
                }
            )
        return result

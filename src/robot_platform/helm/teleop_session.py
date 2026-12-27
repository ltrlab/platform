"""Web-side teleop session supervisor: manages local or Jetson loop process, relays keys, caches views."""

from copy import deepcopy
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import sys
import threading
import time

from robot_platform.data.task_text import clean as clean_task, remember as remember_task
from robot_platform.ops.ssh import TETHER
from .session import WIRED
from .teleop_profiles import (
    calibration_reference,
    control_law,
    edge_reference,
    load_profile,
    load_route_edits,
    profile_law,
    routes_path,
    save_route_edits,
    switched_profile,
)

KEYS = frozenset('IETHXO')
STILL_PENDING = 'Taking a still: resume once it is saved'
OPENING = {
    'episode': 'reading the episode',
    'policy': 'loading the policy',
    'headset': "starting the headset's grab and drag",
    'agent': "opening the agent's input",
}
HEAD_POSE_ANSWER_S = 0.75


def _teleop_mod():
    return sys.modules['robot_platform.helm.teleop']


def policy_context(derived, period_s, *, task=None):
    """What a policy's reset(context) learns of the receiver (evaluation.runner's TrialContext, minus the scene):
    its motor-to-model map, and each joint's usable range and reference pose, in its joint order."""
    report = {row['motor']: row for row in derived['report']}
    names = [joint['name'] for joint in derived['config']['joints']]
    return {
        'joint_map': deepcopy(derived['joint_map']),
        'period_s': period_s,
        'lower': [report[n]['usable'][0] for n in names],
        'upper': [report[n]['usable'][1] for n in names],
        'home': [report[n]['home'] for n in names],
        **({'task': task} if task else {}),
    }


from .teleop_session_config import _TeleopSessionConfigMixin


class TeleopSession(_TeleopSessionConfigMixin):
    """Web-side handle: starts the loop, relays keys, caches its views.

    The loop runs in a local process (target 'pc') or on the robot computer
    (target 'jetson', see helm.edge) with the same messages either way.
    """

    TARGETS = ('jetson', 'pc')

    def __init__(
        self,
        helm,
        profile_path,
        *,
        runs,
        leaders=None,
        core_factory=None,
        leader_factory=None,
        target='pc',
        edge_factory=None,
        simulation=None,
        capture_profile=None,
        episodes=None,
        bridge=None,
    ):
        self.helm, self.leaders = helm, leaders  # leaders: the Leaders workspace holding saved ranges.
        # Helm on Minerva (helm.bridge.BridgeHub): the operator PC's GELLO bridge serves each session's leader link.
        self.bridge = bridge
        # Helm's --episodes (and with --sim the simulation's own recordings): local folders of recordings, where a
        # replay on this PC reads its episode (helm.episode_worker.sessions). A loop on the robot reads the robot's.
        episodes = [episodes] if isinstance(episodes, (str, Path)) else list(episodes or [])
        self.episodes_roots = [Path(root).resolve() for root in episodes] or None
        self.profile_path = Path(profile_path).resolve()
        self.profile = load_profile(self.profile_path)
        self.routes_path = routes_path(runs, helm.asset_id)
        # The PC end of each Jetson session's leader link reports its request timing here (helm.edge).
        self.link_evidence = Path(runs) / (helm.asset_id + '-teleop') / 'leader-link'
        # Gripper force feedback's strength and feel: the profile's defaults, and the ones the operator changed,
        # saved here (only those, so a release's new defaults reach the rest) and given to every session. The
        # switch itself is off at each session start.
        self.grip_settings_path = Path(runs) / (helm.asset_id + '-teleop') / 'grip-feedback.json'
        from robot_platform.teleop.grip_feedback import GripFeedback

        self.grip_defaults = GripFeedback(self.profile.get('grip_feedback')).settings()
        self.grip_saved = self._load_grip_settings()
        self.grip_settings = dict(self.grip_defaults, **self.grip_saved)
        # Steady arms' level (teleop.steady), kept for every later session.
        self.steady_path = Path(runs) / (helm.asset_id + '-teleop') / 'steady-arms.json'
        self.steady_level = self._load_steady()
        # The task each episode records (data.task_text), in the operator's own words, and the ones named before:
        # kept for every later session.
        self.recording_task_path = Path(runs) / (helm.asset_id + '-teleop') / 'recording-task.json'
        self.recording_task, self.recording_tasks = self._load_recording_task()
        # Where the operator last aimed the head (head_look), for every later session; a simulation's own starts at
        # its table each time.
        self.head_aim_path = Path(runs) / (helm.asset_id + '-teleop') / 'head-aim.json'
        self.core_factory = core_factory  # Tests: run a core in a thread instead of a process.
        self.leader_factory = leader_factory  # Previews/tests: 'module:function' instead of USB leaders.
        if target not in self.TARGETS:
            raise ValueError(f'The loop runs on one of {", ".join(self.TARGETS)}')
        # {'viewer': bool, 'seed': int, 'actuators': the simulator's actuator file} or None: the virtual receiver
        # drives a simulated Minerva on this PC.
        self.simulation = dict(simulation) if simulation is not None else None
        if self.simulation is not None and target != 'pc':
            raise ValueError('The simulated Minerva runs on this PC')
        self.sim_directory = Path(runs) / (helm.asset_id + '-sim')
        self.capture_profile = Path(capture_profile).resolve() if capture_profile is not None else None
        self.task_configured = False  # The simulator's task scene is chosen (Set up task, simulation only).
        self.target, self.edge_factory = target, edge_factory  # edge_factory: tests build the EdgeWorker.
        # Or live on one arm, or both ({'mode': 'live', 'arm': 'left' | 'right' | 'both'}); virtual may enforce the
        # two-arm bound ({'mode': 'virtual', 'collision': 'motion'}).
        self.receiver = {'mode': 'virtual'}
        # True while a camera still is taken (Helm on Minerva: helm.calibration, helm.head_alignment): the arms hold
        # until it is saved. Calibrate's still came 3.6 s after its pause, and the operator had resumed (2026-11-02).
        self.still_busy = lambda: False
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._conn = self._views = self._worker = self._reader = None
        self._replies, self._ids = {}, itertools.count(1)
        self._reply_ready = threading.Condition(self._lock)
        stopped = {
            'phase': 'stopped',
            'message': 'Teleop is not running. Choose the receiver, then start a session.',
            'fault': None,
            'state': None,
            'receiver': None,
            'input_error': None,
            'late_targets': 0,
            'collision': {'mode': self.profile['receiver'].get('collision_mode', 'enforced')},
            'cycle_ms': None,
            'joints': [],
        }
        self._view, self._guide = stopped, None
        self._view_received_at = time.perf_counter()
        self._tuning_lock = threading.Lock()
        self._runs = runs
        self.manual = self.manual_error = self.settings = self.settings_error = None
        self.reload_tuning()

    def start(self, *, confirm=False, replay=None, policy=None, headset=False, agent=False):
        """Start a session. `replay` ({'episode': '<session>/<name>', 'speed': 0.25 | 0.5 | 1}): a recorded episode
        drives the arms in place of the leaders (live replay, teleop.episode_source); it is never recorded.
        `policy` ({'policy': spec}): a policy drives them (policy mode, teleop.policy_source); on the arms only a
        trained checkpoint or hold_still. `headset`: the operator's controllers drive them by grab and drag (Helm's
        Headset input, teleop.headset_source); not recorded yet. `agent`: an AI agent drives them through Helm's MCP
        endpoint (helm.agent, teleop.agent_source) once the operator has enabled the motors; recorded, its frames
        labelled agent."""
        source = None
        if sum((replay is not None, policy is not None, headset is True, agent is True)) > 1:
            raise ValueError(
                'A session replays an episode, runs a policy, or follows the headset or an agent: one of them'
            )
        if headset is True:
            source = {'kind': 'headset'}
        if agent is True:
            source = {'kind': 'agent'}
        if replay is not None:
            from robot_platform.teleop.episode_source import validate_request

            source = validate_request(replay)
        if policy is not None:
            from robot_platform.teleop.policy_source import validate_request

            source = validate_request(policy, live=self.receiver['mode'] == 'live')
        # Without a source the leaders drive; a policy session with takeover connects them too, to take over.
        leaders = source is None or bool(source.get('takeover'))
        from .head_only import head_only

        head = head_only(self.receiver)  # The head alone: no arms, so no leaders, bridge, task or arm limits.
        with self._lock:
            if self.active:
                raise ValueError('Teleop is already running')
            if head and source is not None:
                raise ValueError(
                    'A replay, a policy, the headset or an agent drives the arms: choose Left, Right or Both for it'
                )
            if self.simulation is not None and (self.target != 'pc' or self.receiver['mode'] != 'virtual'):
                raise ValueError('Simulation mode needs the virtual receiver on this PC')
            if self._tuning_lock.locked():
                raise ValueError('Wait for the tuning operation before starting')
            if self.receiver['mode'] == 'live' and getattr(self.helm, 'connection', 'tether') not in WIRED:
                raise ValueError('Live teleop runs over the wired tether: choose Tether at the top first')
            if head and confirm is not True:
                raise ValueError(
                    "Confirm the live session: the head's servos will be powered, nothing is in the "
                    "head's way and the arms are left as they are"
                )
            if self.receiver['mode'] == 'live' and not head and confirm is not True:
                arms = "both arms'" if self.receiver['arm'] == 'both' else f"the {self.receiver['arm']} arm's"
                raise ValueError(
                    f'Confirm the live session: {arms} motors will be powered, the foot switch is in '
                    'reach and the arms hang in their reference pose'
                )
            if self.helm.saved_limits is None and not head:
                raise ValueError('Save joint limits for every motor in the Limits workspace first')
            if self.profile.get('manual_tuning') is True and self.manual is None and not head:
                self.reload_tuning()
                if self.manual is None:
                    raise ValueError(self.manual_error or 'Manual tuning is unavailable')
            if self.bridge is not None and leaders and not head and not self.bridge.connected:
                raise ValueError(
                    'The GELLO bridge is not connected: Helm runs on Minerva, so start the bridge on the '
                    'PC the leader arms are plugged into'
                )
            if self.leaders is not None and leaders and not head:
                missing = self.leaders.missing(self.profile['routes'])
                if missing:
                    raise ValueError(
                        'Sweep and save the leader ranges in the Leaders tab first; missing: ' + ', '.join(missing)
                    )
            local = self.target == 'pc' or self.core_factory is not None
            if (
                source is not None
                and source['kind'] == 'episode'
                and self.target == 'pc'
                and self.episodes_roots is None
            ):
                raise ValueError(
                    'A replay on this PC reads its episode from a local copy (start Helm with '
                    "--episodes); or run the loop on Minerva's Jetson"
                )
            if self.manual:
                self.manual.new_session()
            if self.settings:
                self.settings.new_session()  # A draft made before Start cannot be applied to this session.
            bundle = self._bundle() if local else self._edge_bundle()
            if head:
                if bundle.get('head') is None:
                    raise ValueError(
                        'The head is not set up: save its reference, limits and shoulder clearance in '
                        'Limits → Head first'
                    )
                bundle.pop('task_capture', None)  # Nothing is recorded: the arms are not in the session.
                bundle['task_capture_unavailable'] = 'A session of the head alone records nothing'
            if source is not None and source['kind'] == 'episode':
                # The episode on this PC from Helm's --episodes; on the robot from its own recordings.
                bundle['source'] = dict(
                    source, root=[str(root) for root in self.episodes_roots] if local and self.episodes_roots else None
                )
                bundle.pop('task_capture', None)  # A replay is never recorded: no capture process.
                bundle['task_capture_unavailable'] = (
                    'A replay is not recorded: a replayed episode is not a demonstration'
                )
            elif source is not None:
                bundle['source'] = dict(source)
                if source['kind'] == 'headset' or self.receiver != {'mode': 'live', 'arm': 'both'}:
                    # On the robot a rollout is recorded on both live arms only, its frames labelled policy or
                    # correction; the cameras feed the policy beside the capture. In simulation the scene records it,
                    # labelled the same way. A headset session is not recorded yet.
                    if bundle.pop('task_capture', None) is not None:
                        bundle['task_capture_unavailable'] = (
                            'A headset session is not recorded yet'
                            if source['kind'] == 'headset'
                            else 'Recording needs both arms live: choose Live and Both, then start a session'
                        )
                cameras = self._policy_cameras(local) if source['kind'] == 'policy' else None
                if cameras is not None:
                    bundle['policy_cameras'] = cameras
            if local:
                context = multiprocessing.get_context('spawn')
                # One-way pipes: commands to the loop, state back from it.
                command_reader, command_writer = context.Pipe(duplex=False)
                view_reader, view_writer = context.Pipe(duplex=False)
                if self.core_factory is None:
                    worker = context.Process(
                        target=_teleop_mod()._process_main,
                        args=(command_reader, view_writer, bundle),
                        daemon=True,
                        name='helm-teleop',
                    )
                else:
                    worker = threading.Thread(
                        target=_teleop_mod().run_loop,
                        daemon=True,
                        name='helm-teleop',
                        args=(command_reader, view_writer, self.core_factory(bundle)),
                    )
                opening = (
                    OPENING[source['kind']] + (' and opening the leaders' if leaders else '')
                    if source is not None
                    else 'opening the leaders'
                )
                message = (
                    'Starting the head: its receiver…'
                    if head
                    else f'Starting: loading the simulated Minerva and its window; {opening}…'
                    if 'simulation' in bundle
                    else f'Starting: loading the collision model and virtual receiver; {opening}…'
                )
            else:
                from .edge import EdgeWorker

                leader_profile = json.loads(
                    (self.profile_path.parent / self.profile['leader_profile']).read_text(encoding='utf-8')
                )
                worker = (self.edge_factory or EdgeWorker)(
                    bundle,
                    leader_profile,
                    base_view=dict(self._view),
                    real_leaders=self.leader_factory is None,
                    address=getattr(self.helm, 'address', None),
                    evidence=self.link_evidence,
                    **(
                        {
                            'name': {
                                'episode': 'The replay',
                                'policy': 'The policy',
                                'headset': 'The headset',
                                'agent': 'The agent',
                            }[source['kind']]
                        }
                        if source
                        else {}
                    ),
                    # The leader link where the bridge reached Minerva: the
                    # tether or access point's 10.42.0.1, or a network address.
                    **(
                        {
                            'serve_link': self.bridge.serve_link,
                            'link_bind': getattr(self.bridge, 'robot_address', None) or TETHER,
                        }
                        if self.bridge is not None
                        else {}
                    ),
                )
                command_writer, view_reader = worker.commands, worker.views
                opening = (
                    OPENING[source['kind']] + (' and linking the leaders' if leaders else '')
                    if source
                    else 'linking the leaders'
                )
                message = (
                    (
                        "Starting on Minerva's Jetson: connecting, loading the collision model and virtual "
                        f'receiver, {opening}…'
                    )
                    if self.receiver['mode'] == 'virtual'
                    else (
                        'Starting LIVE on the head: its receiver, the servos limp until Idle; the arms are left as '
                        'they are…'
                    )
                    if head
                    else (
                        (
                            'Starting LIVE on both arms: checking they are still and in their reference pose, then '
                            'starting the receiver (the motors stay disabled until Idle)…'
                        )
                        if self.receiver['arm'] == 'both'
                        else f'Starting LIVE on the {self.receiver["arm"]} arm: checking it is still and in its reference '
                        'pose, then starting the receiver (its motors stay disabled until Idle)…'
                    )
                )
                if leaders and not head and self.bridge is not None and getattr(self.bridge, 'path', None) == 'wifi':
                    # Allowed (the user's choice, 2026-10-25), and said: samples late over the air make the arms hold.
                    message += ' The leader link runs over Wi-Fi: expect holds when samples arrive late.'
            # A replay or policy session says which from the start; the loop's views then carry its progress.
            pending = (
                None
                if source is None or source['kind'] != 'episode'
                else dict(
                    episode=source['episode'],
                    speed=source['speed'],
                    time_s=None,
                    duration_s=None,
                    frame=None,
                    frames=None,
                    finished=False,
                )
            )
            policy_view = (
                dict(
                    spec=source['policy'],
                    policy=None,
                    loading=True,
                    **({'task': source['task']} if 'task' in source else {}),
                )
                if source is not None and source['kind'] == 'policy'
                else None
            )
            self._view = dict(
                self._view,
                phase='starting',
                fault=None,
                joints=[],
                message=message,
                replay=pending,
                policy=policy_view,
                headset=dict(loading=True) if source == {'kind': 'headset'} else None,
                agent=dict(loading=True) if source == {'kind': 'agent'} else None,
            )
            self._guide = None
            self._conn, self._views, self._worker = command_writer, view_reader, worker
            worker.start()
            if local and self.core_factory is None:
                command_reader.close()  # The child owns its ends; EOF then means it exited.
                view_writer.close()
            self._reader = threading.Thread(
                target=self._read, args=(view_reader,), daemon=True, name='helm-teleop-reader'
            )
            self._reader.start()

    def _read(self, conn):
        try:
            while True:
                message = conn.recv()
                with self._lock:
                    if message[0] == 'view':
                        self._view = message[1]
                        # A status-only view (the loop's publish_status) has no pose: the last one stands, ageing in
                        # the 3D view, rather than the view falling back to another pose (the live view's) between.
                        if message[2] is not None:
                            self._guide = message[2]
                        self._view_received_at = time.perf_counter()
                    elif message[0] == 'guide':  # The 3D views' pose between full views: the arms, the neck.
                        if message[1] is not None:
                            self._guide = message[1]
                        if message[2] is not None and self._view.get('head') is not None:
                            self._view = dict(self._view, head=dict(self._view['head'], joints=message[2]))
                    elif message[0] == 'reply':
                        self._replies[message[1]] = message[2:]
                        self._reply_ready.notify_all()
        except (EOFError, OSError):
            with self._lock:
                if self._view.get('phase') in ('starting', 'running'):
                    self._view = dict(
                        self._view,
                        phase='fault',
                        fault='Teleop process ended unexpectedly',
                        message='Teleop stopped: the loop process ended unexpectedly.',
                    )
                self._guide = None

    def _send(self, message):
        with self._lock:
            conn = self._conn
        if conn is None or not self.active:
            raise ValueError('Start a teleop session first')
        try:
            with self._send_lock:  # Handlers and executor threads may both send.
                conn.send(message)
        except (OSError, ValueError) as exc:
            raise ValueError(f'Teleop session is not reachable: {exc}') from exc

    def head_pose(self, yaw, pitch):
        """The headset's latest yaw and pitch (helm.xr) to the running loop. Dropped (False) while no session runs,
        while the loop has not answered within HEAD_POSE_ANSWER_S (a stalled loop's command pipe never fills with
        poses, which would block Helm's sends, Disable's among them) or while another send is under way (the next
        pose follows within 20 ms)."""
        with self._lock:
            conn, quiet = self._conn, time.perf_counter() - self._view_received_at
        if conn is None or not self.active or self._view.get('phase') != 'running' or quiet > HEAD_POSE_ANSWER_S:
            return False
        if not self._send_lock.acquire(blocking=False):
            return False
        try:
            conn.send(('head_pose', float(yaw), float(pitch)))
        except (OSError, ValueError):
            return False
        finally:
            self._send_lock.release()
        return True

    def hands(self, hands, epoch, forward):
        """The controllers' newest samples (helm.xr.hand_sample's), the headset's epoch and
        forward yaw (its zero's) to a running headset session's worker. Dropped (False) as head_pose drops a pose:
        no headset session, a loop that has not answered lately, or another send under way."""
        with self._lock:
            conn, quiet = self._conn, time.perf_counter() - self._view_received_at
            following = self._view.get('headset') is not None
        if (
            conn is None
            or not self.active
            or not following
            or self._view.get('phase') != 'running'
            or quiet > HEAD_POSE_ANSWER_S
        ):
            return False
        if not self._send_lock.acquire(blocking=False):
            return False
        try:
            conn.send(('hands', {'hands': hands, 'epoch': epoch, 'forward': float(forward)}))
        except (OSError, ValueError):
            return False
        finally:
            self._send_lock.release()
        return True

    def head_joints(self):
        """The neck's CAD angles ({joint: rad}) from the head's measured positions while a session runs; None
        otherwise (nothing reads the neck then: the 3D view draws it at its zero)."""
        with self._lock:
            if not self.active or self._view.get('phase') != 'running':
                return None
            return dict((self._view.get('head') or {}).get('joints') or {}) or None

    def key(self, key):
        if key not in KEYS:
            raise ValueError('Use I, E, T, H, X or O')
        if self._view.get('phase') != 'running':
            raise ValueError('Start a teleop session first')
        if self._view.get('fault') and key != 'H':
            raise ValueError('Teleop faulted: stop the session and start it again')
        if key == 'T':
            self._wait_for_still()
        self._send(('key', key))

    def pedal(self, payload):
        if self._view.get('phase') != 'running':
            raise ValueError('Start a teleop session first')
        offers = (self._view.get('pedals') or {}).get('actions') or {}
        if (offers.get((payload or {}).get('pedal')) or {}).get('action') in ('engage', 'resume'):
            self._wait_for_still()
        return self._request('pedal', payload)

    def _wait_for_still(self):
        """Refused while the arms hold for a camera still: what would set them moving waits until it is saved. T while
        they follow still pauses them, and H, X and the other pedal actions are never held back."""
        if self._view.get('state') == 'HOLD' and self.still_busy():
            raise ValueError(STILL_PENDING)

    def _request(self, kind, *arguments, timeout=5.0):
        request = next(self._ids)
        self._send((kind, request, *arguments))
        with self._lock:
            if not self._reply_ready.wait_for(lambda: request in self._replies, timeout):
                raise ValueError('Teleop did not answer the change in time')
            error, result = self._replies.pop(request)
        if error:
            raise ValueError(error)
        return result

    def route(self, action, motor, timeout=5.0):
        edits = self._request('route', action, motor, timeout=timeout)
        if self.target == 'jetson' and self.core_factory is None:
            # The loop on the robot keeps no files; Helm saves the operator's edits here.
            save_route_edits(self.routes_path, self.profile, self.helm.asset_id, edits)

    def replay(self, payload, timeout=5.0):
        """A change to the running replay from Replay's controls (teleop.episode_source.validate_control): play,
        pause, seek, speed, another episode or the loop. Its loop does it (TeleopCore.replay_control)."""
        from robot_platform.teleop.episode_source import validate_control

        change = validate_control(payload)
        if self._view.get('phase') not in ('running', 'starting') or self._view.get('replay') is None:
            raise ValueError('No replay is running: Play on Minerva starts one')
        return self._request('replay', change, timeout=timeout)

    def agent(self, payload, timeout=5.0):
        """An agent's request to the running agent session (helm.agent; TeleopCore.agent_command)."""
        if self._view.get('phase') != 'running':
            raise ValueError('No session is running: the operator starts an agent session in Helm (input Agent)')
        return self._request('agent', payload, timeout=timeout)

    def head_look(self, payload, timeout=5.0):
        """Aim the running session's head for when no headset steers it ({'pan', 'tilt'}, CAD rad, or {'table': True};
        helm.head_teleop.HeadTeleop.aim), and keep the aim for every later session."""
        if self._view.get('phase') != 'running':
            raise ValueError('Start a teleop session first')
        self._wait_for_still()
        aim = self._request('head_look', payload, timeout=timeout)
        if self.simulation is None:
            self.head_aim_path.parent.mkdir(parents=True, exist_ok=True)
            self.head_aim_path.write_text(json.dumps(aim) + '\n', encoding='utf-8')
        return aim

    def set_zero(self, timeout=5.0):
        """The leaders' pose now becomes the zero; saved through the Leaders workspace."""
        zero = self._request('zero', timeout=timeout)
        if self.leaders is not None:
            self.leaders.store_reference(zero)
        return zero

    def restart_head(self, timeout=5.0):
        """Re-arm a faulted head where its receiver holds it, while the arms hold (TeleopCore.restart_head)."""
        return self._request('head_restart', timeout=timeout)

    def stop(self, timeout=45.0):
        # The loop lowers an enabled arm before it closes the receiver: seconds at the shutdown speed.
        with self._lock:
            conn, views, worker, reader = self._conn, self._views, self._worker, self._reader
        if worker is None:
            return
        try:
            with self._send_lock:
                conn.send(('stop',))
        except (OSError, ValueError):
            pass
        worker.join(timeout)
        if worker.is_alive() and hasattr(worker, 'terminate'):
            worker.terminate()
            worker.join(5)
        if reader is not None:
            reader.join(5)
        with self._lock:
            for end in (conn, views):
                if end is not None:
                    end.close()
            self._conn = self._views = self._worker = self._reader = None
            if self._view.get('phase') in ('starting', 'running'):
                self._view = dict(self._view, phase='stopped', message='Teleop stopped.')
            self._guide = None

    def snapshot(self):
        with self._lock:
            self._sync_tuning()
            allowed, reason = self._tuning_gate()
            choices = ['virtual'] + (
                [self.profile['trial']['motor'].split('_')[0]]
                if self.profile.get('trial')
                else ['left', 'right', 'both', 'head']
            )
            observed = self._view.get('observed_at')
            age = (
                (
                    max(observed, self._view.get('status_at', observed))
                    - observed
                    + time.perf_counter()
                    - self._view_received_at
                )
                * 1000
                if observed is not None
                else None
            )
            # How old the loop's latest word is, status or observation: it sends status at least every
            # STATUS_HEARTBEAT_S, so this stays small while the loop runs even when no cycle has time to observe.
            heard = observed is not None or self._view.get('status_at') is not None
            status_age = (time.perf_counter() - self._view_received_at) * 1000 if heard else None
            view = deepcopy(self._view)
            if view.get('telemetry') is not None:
                # Aged since it was observed; a cached packet never looks fresher than its source.
                from .telemetry import age_packet

                view['telemetry'] = age_packet(view['telemetry'], age / 1000 if age is not None else None)
            law, upcoming = self._control_law(view)
            return dict(
                view,
                target=self.target,
                receiver_choice=dict(self.receiver),
                live_available=self.simulation is None and 'live' in self.profile,
                receiver_choices=choices if self.simulation is None else ['virtual'],
                simulation=self.simulation is not None,
                task_configured=self.task_configured,
                recording_unavailable=self.recording_unavailable(),
                observation_age_ms=age,
                status_age_ms=status_age,
                control_law=law,
                control_law_next=upcoming,
                grip_settings=dict(self.grip_settings),
                steady_level=self.steady_level,
                recording_task_saved=self.recording_task,
                recording_tasks=list(self.recording_tasks),
                tuning=self.manual.snapshot(can_apply=allowed, reason=reason) if self.manual else {'enabled': False},
            )

    def _control_law(self, view):
        """The receiver's law for the status row, and whether it is the next session's: a running session's as
        its core reports it (a release that ignores the switch shows), else the law a session starts with."""
        if self.active and view.get('phase') == 'running' and 'position_only' in view:
            direct = self.profile['receiver'].get('collision_mode') == 'disabled'
            return control_law(direct, view['position_only'], view.get('velocity_feedforward', False)), False
        manual = {'velocity_feedforward': self.manual.feedforward} if self.manual else None
        return profile_law(switched_profile(self.profile, manual)), not self.active

    def _sync_tuning(self):
        """Recover an applied acknowledgement even if the HTTP caller timed out."""
        ack = self._view.get('manual_tuning_ack')
        if (
            self.manual
            and ack
            and ack['session_id'] == self.manual.session_id
            and ack['revision'] > self.manual.revision
        ):
            from .manual_tuning import validate

            self.manual.active = validate(ack['joints'], self.manual.rows)
            self.manual.revision = ack['revision']

    def _tuning_gate(self):
        if not self.manual:
            return False, self.manual_error or 'Start Helm with the manual tuning profile to edit settings'
        if self._tuning_lock.locked():
            return False, 'Waiting for the tuning operation to finish'
        if not self.active:
            return True, 'Apply prepares the next session; it does not enable motors'
        if self._view.get('recording_fault'):
            return False, 'Recording failed; stop this session before changing tuning'
        if self._view.get('manual_tuning_pending'):
            return False, 'Waiting for the receiver to confirm the pending tuning change'
        if self._view.get('phase') == 'running' and self._view.get('state') == 'HOLD' and not self._view.get('fault'):
            return True, 'Apply updates held gains; Engage resumes following'
        return False, 'Hold to edit. Before enabling, stop the session to prepare settings.'

    def manual_tuning(self, action, payload):
        """Serialize edits without blocking emergency keys or the receive thread."""
        expected = {'session_id', 'revision'} | ({'joints'} if action == 'apply' else set())
        if (
            action not in ('apply', 'save', 'restore')
            or not isinstance(payload, dict)
            or set(payload) - ({'velocity_feedforward'} if action == 'apply' else set()) != expected
            or type(payload.get('velocity_feedforward', False)) is not bool
        ):
            raise ValueError('Invalid manual tuning request')
        with self._lock:
            self._sync_tuning()
            allowed, reason = self._tuning_gate()
            if not allowed:
                raise ValueError(reason)
            self.manual.check_revision(payload['session_id'], payload['revision'])
            if not self._tuning_lock.acquire(blocking=False):
                raise ValueError('A tuning change is already in progress')
        try:
            from .manual_tuning import validate

            if action == 'save':
                self.manual.save()
                return
            if action == 'restore' and self.manual.saved is None:
                raise ValueError('No manual preset has been saved')
            rows = validate(payload['joints'] if action == 'apply' else self.manual.saved['joints'], self.manual.rows)
            feedforward = (
                payload.get('velocity_feedforward')
                if action == 'apply'
                else self.manual.saved.get('velocity_feedforward') is True
            )
            if self.settings:
                self.settings.validate_manual(rows)  # Within the operator's following-speed ceilings.
            if self.active:
                if feedforward is not None and feedforward != self.manual.feedforward:
                    raise ValueError(
                        'Velocity feed-forward switches at the next session start; stop the session to change it'
                    )
                ack = self._request('manual_tuning', dict(self.manual.bundle(), joints=rows))
                with self._lock:
                    self.manual.active = validate(ack['joints'], self.manual.rows)
                    self.manual.revision = ack['revision']
            else:
                with self._lock:
                    self.manual.accept(rows, feedforward=feedforward)
        finally:
            self._tuning_lock.release()

    def settings_snapshot(self):
        """The Settings workspace: every setting with its value, default, bounds and when it takes effect."""
        with self._lock:
            if self.settings is None:
                return {
                    'enabled': False,
                    'session_id': None,
                    'revision': 0,
                    'can_apply': False,
                    'reason': self.settings_error or 'Settings are unavailable',
                    'sections': [],
                }
            active = self.active
            reason = (
                'Stop the teleop session to change settings; they apply from the next Start'
                if active
                else 'Applied values are saved for the next session; no motor commands are sent'
            )
            return self.settings.snapshot(can_apply=not active, reason=reason, manual=self.manual)

    def settings_update(self, action, payload):
        """Apply edits to, or reset, the session settings for the next Start (never a running session)."""
        with self._lock:
            if self.settings is None:
                raise ValueError(self.settings_error or 'Settings are unavailable')
            if self._tuning_lock.locked():
                raise ValueError('Wait for the tuning operation to finish')
            self.settings.update(action, payload, running=self.active, manual=self.manual)
        return self.settings_snapshot()

    def guide(self):
        with self._lock:
            return deepcopy(self._guide)

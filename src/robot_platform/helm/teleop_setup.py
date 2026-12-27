"""Backend, simulation, receiver, leader, and policy/source build mixin for TeleopCore."""

"""Helm teleoperation: the existing GUI lifecycle through the guarded receiver.

Idle (I) -> Enable (E) -> Engage/Align (T) -> Teleop; T again holds; Shutdown
(X) returns slowly to the reference; Disable (H) removes torque. The receiver is
the virtual (native harness) receiver, or, on the robot computer, the live
guarded service (control.live_receiver), with an explicit collision policy or
the dedicated collision-disabled direct profile.

The profile-timed loop runs in its own process and owns the leader USB, receiver
and any selected collision model. The web server relays keys and route edits and reads
back the latest state, so browser traffic cannot stall a control cycle.
Receiver limits come from the saved joint limits. Each leader channel's saved
(hand-swept) range spans its robot joint's usable range; route signs come from
the teleop profile plus local operator edits.
"""

from collections import deque
from copy import deepcopy
import gc
import hashlib
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

from robot_platform.control.guarded_config import CONTROL_LAW, arm_subset, derive_receiver, fit_motor_ranges, to_cad
from robot_platform.control.joint_calibration import save_json
from robot_platform.control.live_receiver import fault_detail
from robot_platform.control.scheduling import RECEIVER_PRIORITY, prefer_realtime, prefer_responsive
from robot_platform.control.plain_data import plain_copy
from robot_platform.data.task_text import clean as clean_task, remember as remember_task
from .camera_watch import CameraWatch
from .limits import utc_now
from .recording import RecordingError, RecordingWriter
from .pedals import Pedals, Steady
from .session import WIRED
from robot_platform.ops.ssh import TETHER

# Recent cycle timings kept in memory: the most any reader uses (the view's last 100). The full trace goes to the
# latency file. A bounded deque drops one small entry per cycle; trimming 100 full trace entries at once stalled
# the Jetson loop about 3.5 ms every 100 cycles and, with one slow receiver reply, cost a 10 ms slot (2026-10-11).
CYCLE_HISTORY = 100

KEYS = frozenset('IETHXO')  # O: take over from the policy, or hand back to it (policy corrections).
STILL_PENDING = 'Taking a still: resume once it is saved'  # The page says the same (static/teleop_mode.js).
ENGAGED = ('ENGAGING', 'TELEOP')
SOURCE_KINDS = ('episode', 'policy', 'headset', 'agent')
OPENING = {
    'episode': 'reading the episode',
    'policy': 'loading the policy',
    'headset': "starting the headset's grab and drag",
    'agent': "opening the agent's input",
}
REPLAY_SETTLE_S = 0.5  # After a replay's last frame, the arms follow it this long before the loop holds.
# Replay's one press (Play on Minerva) steps Idle, Enable and Engage itself, each once the state before it has held this
# long, as an operator's own presses would; an operator key, a fault or a held fault ends it.
REPLAY_STEP_S = 0.4
REPLAY_READ_S = 30.0
# A playlist's episodes read before the arms move (TeleopCore._replay_preload), each about 0.3 MB for 14 joints at the
# receiver's rate: at each episode's end the next comes from memory. Further ones are read as they come up.
PRELOAD_MAX = 64  # Reading the next episode in its own process: given up after this.
HELD = ('stopping', 'stopped')  # Receiver states in which it brakes or holds the arm itself.
LOWERING_ATTEMPTS = 3  # Re-arms after the receiver stops the arm, before it is left held where it stopped.
# A stop asked for in a fault lowers the arm first. When the arm cannot be re-armed for that (a joint over its
# temperature limit, a drive silent) for this long, the session closes anyway and the arm goes limp where it was held,
# as the fault message says a stop does. Without it the loop waited forever: Helm gave up after 45 s and the receiver
# was left running, holding the arm, with no session to stop it (2026-12-22 right J2 71 C; 2026-12-23 left J6 silent).
CLOSING_REARM_WAIT_S = 20.0
# A re-arm the receiver refuses for these waits (it holds the arm meanwhile): a drive not answering, a joint over
# a limit, or one still moving.
WAIT_TO_REARM = ('feedback_stale', 'limit_violation', 'invalid_state')
# A camera that drops off USB pauses the arms (helm.camera_watch): following stops, and a receiver trip for a late
# cycle this soon after (the reconnect's hotplug burst stalls the loop) holds the arm where the receiver braked it
# rather than lowering it (2026-11-01, the user: "pause and not shutdown when a camera drops out").
# A late cycle's trip with no camera behind it is held the same way: the Jetson stalled for a moment (the kernel's
# disk write-back on the control CPUs while an episode was written, ops.cpu_partition), and lowering a raised arm
# drove it into the table (2026-12-18, the user: "shutting down the arms (instead of holding, so I have to quickly
# move the table out of the way)").
# Any other fault the receiver brakes the arm for is held there too, never lowered on its own: lowered to the
# reference, the arms come down onto the table and fault in a worse way (2026-12-18, the user: "They should hold").
# After such a fault Engage needs a new session; Return (X) lowers the arms once their path is clear, H disables
# them, and stopping the session lowers them first, as from any hold. More re-arms than PAUSE_ATTEMPTS in
# PAUSE_WINDOW_S, or a gripper the receiver set aside (the lifecycle holds no arm without it), leave the arm held by
# the receiver itself, and Return (X) lowers it from there.
HOST_STALL = ('command_expired', 'collision_expired')
CAMERA_PAUSE_S = 10.0
PAUSE_ATTEMPTS, PAUSE_WINDOW_S = 3, 60.0
# A joint over the speed allowed where it is, reading after reading (the receiver's sustained_speed check), is braked
# to a hold, and the arms are held there as after a camera drop rather than lowered: left J4 lurched into its lower
# end in VR (2026-11-03; the user: "if this fault happens, it doesn't trigger full shutdown, just a hold"). Engage
# (T) follows again. Re-arms of every kind count together: past PAUSE_ATTEMPTS in PAUSE_WINDOW_S the receiver holds.
HOLD_TRIPS = ('sustained_speed',)

CYCLE_BUDGET_S = 0.035  # A cycle not dispatched this long after it started faults the session; a slower one
# than its period only starts the next late (the receiver's lease and collision verdict still bound it).
# A live session records every receiver tick and every cycle's record up to this much, about 8.7 hours at 550 kB/s, so
# a full day's run (8 hours, as at a show) keeps its record to the end; its events go on being logged after. Both arms
# measured 518 and 544 kB/s on 2026-12-20 (samples.f32 181 kB/s at 400 Hz, direct-latency.jsonl the rest), so the
# 512 MiB first set here (for the samples alone, 91 kB/s then) filled in 17 minutes: that session's right-arm trip, 6
# minutes later, had no cycle records. The write rate is unchanged; it only goes on longer (the evidence disk is 1 TB).
RECORDING_BYTES = 16 * 1024 * 1024 * 1024
RECORDING_FLUSH_S = 1.0
# A status-only view at least this often, even when nothing changed and no cycle has time for a full view: Idle's
# three receiver exchanges leave none, and Helm must still tell a quiet loop from a lost one (the pedals lock at
# 750 ms). Status is computed every cycle anyway; sending it costs no control time.
STATUS_HEARTBEAT_S = 0.25
# A full view's cost goes out of the loop's budget once a cycle has room for the dearest one this long (run_loop's
# publish_in_budget). Kept for good, one slow view (a page fault, a busy moment) left no cycle room enough again: in a
# replay soak on 2026-12-21 no full view went for 5 minutes and Helm's joints and 3D view stood still. Forgotten after
# this long, a view that is dear every time costs one late cycle start in that time, about its overrun.
VIEW_COST_MEMORY_S = 30.0
VIEW_COST_S = 0.003  # What a full view is assumed to cost before one has been timed.
# The 3D views' pose (Helm's guide: the arms and the neck) alone, this often, in any cycle with POSE_COST_S left: a
# full view, the only one that carried it, took ~3 ms of the arms' 10 ms cycle and, beside a live head's thread,
# found room 30 times in 12 minutes of TELEOP (2026-10-31): Helm's 3D view and the headset's model stood still.
POSE_INTERVAL_S = 0.1
POSE_COST_S = 0.0005
HEAD_POSE_ANSWER_S = 0.75  # Headset poses go to a loop that answered this recently, like the pedals.
# A live head's thread shares the interpreter with the arms' loop. When an arms' reply arrives while the head's code
# runs, CPython hands the interpreter over after its switch interval, 5 ms: beside the head, the arms' exchanges took
# up to 10.6 ms (2-3 ms alone) and a command came within 2 ms of expiring (2026-10-31). 1 ms, as the demo collector's
# loop has it.
HEAD_SWITCH_INTERVAL_S = 0.001

from .teleop_profiles import (
    AdvisoryCompiler,
    calibration_reference,
    control_law,
    edge_reference,
    load_profile,
    load_route_edits,
    loop_period_s,
    merge_routes,
    profile_law,
    routes_path,
    routes_sha256,
    save_route_edits,
    source_misses,
    switched_profile,
    validate_profile,
    velocity_feedforward,
)


def _teleop_mod():
    return sys.modules['robot_platform.helm.teleop']


class _TeleopCoreSetupMixin:
    def _open_backend(self, model):
        from robot_platform.simulation.native_collision import NativeCollisionBackend
        from robot_platform.simulation.runtime_model import RuntimeCollisionModel

        return NativeCollisionBackend(RuntimeCollisionModel(model.profile), geometry_mode='keepout')

    def _open_harness(self, config, initial):
        from robot_platform.simulation.control_harness import NativeControlHarness

        harness = NativeControlHarness(config, initial)
        self.scheduling['receiver'] = prefer_responsive(harness.process.pid)
        self.scheduling['receiver_realtime'] = prefer_realtime(RECEIVER_PRIORITY, harness.process.pid)
        harness.step(0)
        harness.timeout_s = 0.035
        return harness

    def _simulated_neck(self):
        """The task scene's neck (simulation.neck.neck_spec) from the head's profile, when the session has a head and
        the simulation does not turn it off (`neck`: False); None draws the head camera fixed, as before."""
        head = self.bundle.get('head') or {}
        if (
            not self.simulation.get('task_scene')
            or not head.get('teleop_profile')
            or not self.simulation.get('neck', True)
        ):
            return None
        from robot_platform.simulation.neck import neck_spec

        try:
            return neck_spec(head['teleop_profile'])
        except (OSError, ValueError, KeyError) as exc:
            self._event('simulation_neck', drawn=False, reason=str(exc))
            return None

    def _simulated_look(self):
        """Where a simulated head looks until a headset steers it, as the neck's CAD angles: the place on the table the
        workcell's own head camera looks at, so the neck's camera sees the task as that one does; straight ahead, its
        zero, without a task scene or where the neck cannot look there."""
        from robot_platform.simulation.neck import JOINTS, Neck
        from robot_platform.simulation.workcell import head_camera_target, resolve

        spec = self._simulated_neck()
        try:
            target = None if spec is None else head_camera_target(resolve(self.simulation.get('workcell')))
            if target is not None:
                return Neck(spec).look_at(target)
        except (OSError, ValueError, KeyError) as exc:
            self._event('simulation_look', aimed=False, reason=str(exc))
        return dict.fromkeys(JOINTS, 0.0)

    def _take_recorded_scene(self):
        """A simulated replay happens where its episode was recorded: the scene's table and bucket are the recording's,
        the cube starts where it was at the first frame, and the grippers stall on it if they did then. An episode
        that does not say (a robot's recording, say) is replayed in the scene as it is."""
        from robot_platform.simulation.recorded_scene import recorded_scene

        self._cube_start, recorded = 'own', None
        try:
            recorded = recorded_scene(self._episode_path())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # An episode that cannot be read at all stops the session where it is opened to be replayed.
            print(f'Replay: the recorded scene could not be read: {exc}', flush=True)
        if recorded is not None:
            self.simulation = dict(self.simulation, workcell=recorded['workcell'], grippers=recorded['grippers'])
            self._recorded_cube, self._cube_start = recorded['cube'], 'recorded'

    def _place_recorded_cube(self):
        """Start the simulated scene over with the cube where the replayed episode's first frame had it."""
        cube, capture = getattr(self, '_recorded_cube', None), self.task_capture
        if cube is None or capture is None:
            return
        try:
            capture.command('reset', {'cube': cube})
        except RuntimeError as exc:  # A scene that has stopped says so itself.
            self._event('replay_cube', placed=False, reason=str(exc))

    def _open_simulation(self, derived, model, reference):
        from robot_platform.simulation.minerva_sim import open_simulation

        directory = Path(self.simulation['directory']) / time.strftime('sim-%Y%m%dT%H%M%SZ', time.gmtime())
        receiver = open_simulation(
            derived,
            model=model,
            directions=self.bundle['directions'],
            motors=reference['motors'],
            servo=self.bundle.get('servo'),
            directory=directory,
            clock=self.clock,
            viewer=self.simulation.get('viewer', True),
            seed=self.simulation.get('seed', 1),
            actuators=self.simulation.get('actuators'),
            task_scene=self.simulation.get('task_scene', False),
            visual_mode=self.simulation.get('visual_mode', 'collision_proxy'),
            workcell=self.simulation.get('workcell'),
            live=self.simulation.get('live'),  # Where Helm's camera relay finds the cameras (helm.cli, --sim).
            neck=self._simulated_neck(),
            capture=self.simulation.get('capture'),
            # A replay's, as recorded (_take_recorded_scene); a policy's own; else posed where they are told.
            grippers=self.simulation.get('grippers'),
        )
        self.scheduling['receiver'] = prefer_responsive(receiver.harness.process.pid)
        self.scheduling['receiver_realtime'] = prefer_realtime(RECEIVER_PRIORITY, receiver.harness.process.pid)
        return receiver

    def _open_receiver(self, config, device, reference):
        from robot_platform.control.live_receiver import LiveReceiver, service_config
        from robot_platform.ops.release import ROOT

        live = self.profile['live']
        used = {motor['bus'] for motor in reference['motors']}
        buses = [b['interface'] for b in device['buses'] if b['interface'] in used]
        service = service_config(
            config,
            device,
            reference,
            self.bundle['receiver']['motor_models'],
            buses=buses,
            tolerance_rad=live['reference_tolerance_rad'],
            period_us=live['period_us'],
            maximum_lateness_us=live['maximum_lateness_us'],
        )
        evidence = Path.home() / 'minerva' / 'evidence' / time.strftime('live-%Y%m%dT%H%M%SZ', time.gmtime())
        receiver = LiveReceiver(
            service,
            device=device,
            reference=reference,
            binary=ROOT / 'bin' / 'guarded_controller',
            directory=evidence,
            labels=self.labels,
        ).start()
        if isinstance(getattr(self, 'scheduling', None), dict):
            self.scheduling['receiver_realtime'] = receiver.realtime
            self.scheduling['receiver_memory_locked_kb'] = receiver.memory_locked_kb
        return receiver

    def _open_leaders(self, profile):
        from robot_platform.teleop.leader_bridge import SAMPLER_HZ, LatestLeaderInputs
        from robot_platform.teleop.openrb import OpenRBInputs

        leaders = LatestLeaderInputs(OpenRBInputs(profile), rate_hz=SAMPLER_HZ)
        try:
            leaders.connect()
        except Exception as exc:
            raise RuntimeError(
                f'Could not open the leader arms ({exc}). Close the leader viewer or any other '
                'program using their USB ports, then start again.'
            ) from exc
        return leaders

    # -- route edits -----------------------------------------------------

    def _load_route_edits(self):
        if self.bundle.get('route_edits') is not None:
            return deepcopy(self.bundle['route_edits'])
        return load_route_edits(self.routes_path, self.profile, self.bundle['asset_id'])

    def _save_edits(self):
        if self.routes_path is not None:
            save_route_edits(self.routes_path, self.profile, self.bundle['asset_id'], self.route_edits)

    def routes(self):
        return merge_routes(self.profile['routes'], self.route_edits)

    def route(self, action, motor):
        if getattr(self, 'source_spec', None) is not None:
            raise ValueError('A replay follows its episode: it has no leader routes')
        if self.recording_fault:
            raise ValueError('Recording failed; restart the session before changing routes')
        if self.session is not None and self.session.lifecycle.state in ENGAGED:
            raise ValueError('Hold (T) before changing a leader route')
        current = self.routes().get(motor)
        if current is None or action not in ('flip', 'accept'):
            raise ValueError('Use flip or accept with a routed motor')
        edit = self.route_edits.setdefault(motor, {})
        edit['sign'] = -current['sign'] if action == 'flip' else current['sign']
        edit['verified'] = action == 'accept'
        edit.setdefault('history', []).append({'action': action, 'at': utc_now()})
        self._save_edits()
        if self.derived is not None:
            self.mapper = self._mapper()
        return deepcopy(self.route_edits)

    def set_zero(self):
        """The leaders' pose now becomes the zero, mapping onto the robot's reference pose.

        Allowed at any time. An engaged arm holds on the next cycle rather than
        jumping to the new mapping; Engage (T) aligns to it slowly. Returns the
        zero as {leader: {channel name: reading_rad}} for saving.
        """
        if getattr(self, 'source_spec', None) is not None:
            raise ValueError('A replay follows its episode: it has no leaders to zero')
        if self.derived is None or self.phase != 'running' or self.fault or self.recording_fault:
            raise ValueError('Set the zero in a running session')
        samples = self.leaders.poll()
        self.references = {name: list(sample.positions_rad) for name, sample in samples.items()}
        self.mapper = self._mapper()
        self._hold = self.session.lifecycle.state in ENGAGED
        self.message = 'Leader zero set. Engage (T) to follow from it.'
        return {
            name: {
                joint['name']: q
                for joint, q in zip(self.leader_profile['leaders'][name]['joints'], sample.positions_rad)
            }
            for name, sample in samples.items()
        }

    # -- build -------------------------------------------------------------

    def _mapper(self):
        from robot_platform.teleop.absolute_mapping import AbsoluteLeaderMapper
        from robot_platform.teleop.leader_routes import build_routes

        report = self.derived['report']
        usable = {row['motor']: tuple(row['usable']) for row in report}
        opens = {row['motor']: row['opens'] for row in report if row['opens']}
        # The leader zero lines up with the robot's reference pose.
        home = {row['motor']: row['home'] for row in report}
        routes = {motor: route for motor, route in self.routes().items() if motor in home}
        anchors = {
            motor: (self.references[route['leader']][route['channel'] - 1], home[motor])
            for motor, route in routes.items()
        }
        routes = build_routes(routes, self.ranges, self.derived['joint_map'], usable, opens, anchors)
        if self.steady is None:
            from robot_platform.teleop.steady import SteadyArms

            self.steady = SteadyArms(self.period_s, {}, self.bundle.get('steady') or 'off')
        self.steady.limits = {r['actuator']: (r['follower_min'], r['follower_max']) for r in routes}
        # One live arm routes from one leader; the mapper takes exactly the leaders it routes.
        self.route_leaders = {route['leader'] for route in routes}
        self.scales = {
            route['actuator']: {key: route[key] for key in ('scale', 'reach', 'overtravel')} for route in routes
        }
        # 20 rad/s: a quick trigger squeeze is not an encoder glitch (those jump much further).
        return AbsoluteLeaderMapper(
            self.derived['config']['joints'],
            routes,
            max_age_s=self.leaders.inputs.max_age_s,
            max_skew_s=self.leaders.inputs.max_skew_s,
            max_leader_speed_rad_s=20.0,
        )

    def build(self):
        from robot_platform.control.collision_envelope import CollisionEnvelopeCompiler, MotionEnvelopeCompiler
        from robot_platform.control.guarded import GuardedControllerClient
        from robot_platform.control.joint_calibration import load_plan, validate_preview_transmissions
        from robot_platform.teleop.guarded_lifecycle import GuardedLifecycleSession
        from robot_platform.teleop.leader_ranges import range_table, reference_table, validate_ranges
        from robot_platform.teleop.lifecycle import TeleopLifecycle

        plan, paths, device, reference, model, pose, bindings = load_plan(
            self.bundle['calibration_profile'], reference=self.bundle.get('calibration_reference')
        )
        self._model_path = paths['model']
        if bindings != self.bundle['bindings']:
            raise ValueError('Calibration files changed since Helm started; restart Helm')
        transmissions = validate_preview_transmissions(
            plan.get('preview_transmissions', []), plan['steps'], reference, model
        )
        self.model, self.pose = model, pose
        self.labels = {s['motor']: s['label'] for s in plan['steps']}
        self.labels.update({t['motor']: t['motor'].replace('_', ' ').capitalize() for t in transmissions})
        steps = plan['steps']
        if self.live_arm and 'live' not in self.profile:
            raise ValueError("Live teleop needs the profile's live block")
        if self.live_arm in ('left', 'right'):
            # One arm on physical motors: the other arm is not in this receiver and is never enabled. Its checks
            # against the other arm (parked at its reference) are advisory.
            if self.collision_mode not in ('advisory', 'disabled'):
                raise ValueError('Live teleop of one arm needs advisory collision checks in the profile')
            reference, steps, transmissions = arm_subset(reference, steps, transmissions, self.live_arm)
        backend = None
        if self.collision_mode != 'disabled':
            backend = self.open_backend(model)
            self._closers.append(backend.close)
        derived = derive_receiver(
            reference=reference,
            steps=steps,
            directions=self.bundle['directions'],
            transmissions=transmissions,
            model=model,
            limits=self.bundle['limits'],
            profile=self.profile,
            backend=backend,
            servo=self.bundle.get('servo'),
            collision_bound='motion' if self.collision_mode == 'motion' else None,
        )
        if self.profile.get('manual_tuning') is True:
            from .manual_tuning import receiver_rows, validate, install_initial
            from robot_platform.control.commissioning import motor_models
            from robot_platform.ops.release import ROOT
            from robot_platform.teleop.lifecycle import direct_law

            if self.profile.get('trial') or not derived['config'].get('direct') or not direct_law(derived['lifecycle']):
                raise ValueError(
                    'Manual tuning requires direct position-only or velocity feed-forward control without a fixed trial'
                )
            models = (self.bundle.get('receiver') or {}).get('motor_models') or motor_models(device, ROOT)
            self._manual_rows = receiver_rows(derived, models, self.labels)
            selected = deepcopy(self.bundle.get('manual_tuning'))
            if (
                not isinstance(selected, dict)
                or set(selected) - {'velocity_feedforward'} != {'session_id', 'revision', 'joints'}
                or type(selected.get('velocity_feedforward', False)) is not bool
                or not isinstance(selected['session_id'], str)
                or not selected['session_id']
                or type(selected['revision']) is not int
                or selected['revision'] < 0
            ):
                raise ValueError('Manual tuning needs a versioned complete operator preset')
            names = {r['motor'] for r in self._manual_rows}
            rows = validate([r for r in selected['joints'] if r['motor'] in names], self._manual_rows)
            install_initial(derived, rows)
            self._manual_state = selected
        fit_motor_ranges(derived['config']['joints'], (self.bundle.get('receiver') or {}).get('motor_models') or {})
        if self._source_kind == 'policy':
            # Loading a checkpoint onto the GPU takes seconds: it loads while the receiver opens. On the robot it
            # reads the cameras as the task capture does (the capture profile Helm sends as policy_cameras).
            cameras = None
            if self.bundle.get('policy_cameras') is not None:
                from robot_platform.teleop.policy_worker import CaptureCameras

                cameras = CaptureCameras(self.bundle['policy_cameras'])
            self.policy_worker = self.open_policy(
                self.source_spec['policy'],
                [joint['name'] for joint in derived['config']['joints']],
                _teleop_mod().policy_context(derived, self.period_s, task=self.source_spec.get('task')),
                cameras=cameras,
            )
            self._closers.append(self.policy_worker.close)
        if self._source_kind == 'headset':
            # The controllers' grab and drag runs in its own process off the control CPUs (teleop.vr_worker),
            # building the arms' chains while the receiver opens.
            from robot_platform.models.urdf import verified_assets
            from robot_platform.teleop.headset_source import worker_limits

            self.vr_worker = self.open_vr(
                {
                    'model': str(self._model_path),
                    'verified': verified_assets(),
                    'limits': worker_limits(derived['report'], [j['name'] for j in derived['config']['joints']]),
                    'period_s': self.period_s,
                }
            )
            self._closers.append(self.vr_worker.close)
        if self._leaders_wanted:
            base = Path(self.bundle['teleop_profile']).resolve().parent
            leader_profile = json.loads((base / self.profile['leader_profile']).read_text(encoding='utf-8'))
            if self.bundle.get('leader_ranges') is None:
                raise ValueError('Sweep and save the leader ranges in the Leaders tab first')
            document = validate_ranges(self.bundle['leader_ranges'], leader_profile)
            self.ranges = range_table(document, leader_profile)
            self.references = reference_table(document, leader_profile)
            if self.references is None:
                raise ValueError('Set the leader zero in the Leaders tab first')
            self.leader_profile = leader_profile
            # The leaders whose profile names a trigger servo: the only ones the PC drives (teleop.grip_feedback).
            # None in a policy session: force feedback stays off there, as before takeover existed.
            from robot_platform.teleop.grip_feedback import trigger_config

            self.grip_triggers = {} if self._takeover else trigger_config(leader_profile)
            self.centers = {
                leader: [None if row is None else row[0] for row in rows] for leader, rows in self.ranges.items()
            }
        else:  # A replay, or a policy without takeover, takes no leaders.
            self.leader_profile = self.ranges = self.references = None
            self.grip_triggers, self.centers = {}, {}
        # The receiver: the native harness (virtual) or the live service; both keep `.last`.
        if self.live_arm:
            harness = self.open_receiver(derived['config'], device, reference)
            self._closers.append(harness.close)
            self._start_recording(harness, derived['config'])
            self.camera_watch = CameraWatch.open()  # Linux only: elsewhere no camera pauses.
            if self.camera_watch is not None:
                self._closers.append(self.camera_watch.close)

            def exchange(request):
                self._capture_exchange_started = self.clock()
                return harness.exchange(request)
        elif self.simulation is not None:
            # The simulated arms tick with the receiver, as the live service does; their ticks are recorded as a
            # live session's are.
            harness = self.open_simulation(derived, model, reference)
            self._closers.append(harness.close)
            self.task_capture = getattr(harness, 'task_view', None)
            self._place_recorded_cube()
            if hasattr(harness, 'capture_label'):
                # The scene records who drives each frame and the lifecycle state, as the robot's capture does.
                harness.capture_label = self._capture_label
            self._start_recording(harness, derived['config'])
            actuators = getattr(harness, 'actuators', None)
            self._event('simulation', nominal=harness.nominal, **({'actuators': actuators} if actuators else {}))
            exchange = harness.exchange
        else:
            harness = self.open_harness(derived['config'], derived['initial'])
            self._closers.append(harness.close)
            epoch = self.clock()

            def exchange(request):
                now_ms = max(harness.now_ms, int((self.clock() - epoch) * 1000))
                if now_ms > harness.now_ms:
                    # The live receiver ticks every 2.5 ms between requests, so the joints have taken the latest
                    # command before a request reads them; the harness ticks only when stepped.
                    harness.step(now_ms)
                return harness.step(now_ms, request)['reply']

        names = tuple(joint['name'] for joint in derived['config']['joints'])
        controller = GuardedControllerClient(
            exchange, group=derived['config']['group'], identity=derived['config']['identity'], joint_names=names
        )
        budget = self.profile['receiver'].get('compute_budget_s')
        # Model joints outside this receiver (the other arm, if one is live) stay at the reference pose.
        fixed = {name: pose[name] for name in pose if name not in derived['joint_map']}
        self._fixed_pose = fixed
        if self.collision_mode == 'disabled':
            compiler = None
        elif self.collision_mode == 'advisory':
            compiler = AdvisoryCompiler(
                backend,
                derived['config'],
                derived['joint_map'],
                fixed=fixed,
                cad_limits=derived['cad_limits'],
                compute_budget_s=budget,
            )
        elif self.collision_mode == 'motion':
            # Enforced: a move whose box could bring the arms together is held (GuardedLifecycleSession).
            compiler = MotionEnvelopeCompiler(
                backend,
                derived['config'],
                derived['joint_map'],
                fixed=fixed,
                cad_limits=derived['cad_limits'],
                compute_budget_s=budget,
                clock=self.clock,
            )
        else:
            compiler = CollisionEnvelopeCompiler(
                backend,
                derived['config'],
                derived['joint_map'],
                compute_budget_s=budget,
                cad_limits=derived['cad_limits'],
            )
        rows, source = derived['lifecycle'], {'max_source_misses': source_misses(self.period_s)}
        if self.bundle.get('operator_settings') is not None:
            from .settings import validate_bundle

            rows, source = validate_bundle(
                self.base_profile, derived, self.bundle['operator_settings'], self._manual_state
            )
        lifecycle = TeleopLifecycle(
            rows,
            clock=self.clock,
            **source,
            trial=self.profile.get('trial'),
            allow_repeated_source=self.collision_mode == 'disabled',
        )
        if self._manual_state is not None:
            names = set(lifecycle.names)
            lifecycle.configure_manual([r for r in self._manual_state['joints'] if r['motor'] in names])
        if self.collision_mode == 'disabled':
            from robot_platform.teleop.direct_lifecycle import DirectLifecycleSession

            session = DirectLifecycleSession(
                controller,
                derived['config'],
                lifecycle,
                lambda: harness.last,
                period_s=self.period_s,
                cycle_budget_s=CYCLE_BUDGET_S,
                clock=self.clock,
            )
        else:
            session = GuardedLifecycleSession(
                controller,
                compiler,
                lifecycle,
                lambda: harness.last,
                period_s=self.period_s,
                cycle_budget_s=CYCLE_BUDGET_S,
                clock=self.clock,
            )
        self.derived, self.harness, self.session, self.compiler = derived, harness, session, compiler
        if self._leaders_wanted:
            self.leaders = self.open_leaders(leader_profile)
            if self.collision_mode == 'disabled' and hasattr(self.leaders, 'allow_repeated'):
                self.leaders.allow_repeated = True
            self._closers.append(self.leaders.close)
            self.mapper = self._mapper()
        if self.source_spec is not None:
            # In the lifecycle's order, which it checks every target against (`names` is a set with Motor tuning).
            self.source = self._open_source(lifecycle.names)
            if not self._takeover:
                self.route_leaders = set()
        if self.head is not None and self.head_process:
            from .head_teleop import HeadProcess

            self.head = HeadProcess.instead_of(self.head)
        if self.head is not None:
            self._closers.append(self.head.close)  # Closed with the arms' resources, even if its build fails.
            try:
                self.head.build()
            except Exception as exc:
                # The arms run on without the head; its card shows why it did not start.
                self.head.fault = f'The head did not start: {exc}'
                self._event('head_fault', reason=self.head.fault)
            else:
                # A simulation's neck follows the virtual head (simulation.task_scene): its readings go with the arms'.
                if hasattr(getattr(self, 'harness', None), 'head_sample') and hasattr(self.head, 'sample'):
                    self.harness.head_sample = self.head.sample
        # Full garbage-collector passes over the CAD/collision object graphs took
        # 30+ ms, longer than a cycle's budget. Freeze everything long-lived so
        # later passes only walk new objects; reference counting still frees.
        gc.collect()
        gc.freeze()
        self._frozen = True
        if self.collision_mode == 'disabled':
            # Even new-object generation scans exceeded the 10 ms direct-loop
            # budget on Jetson. This dedicated process keeps reference counting
            # active; restore cyclic collection only after its resources close.
            self._gc_enabled_before_direct = gc.isenabled()
            gc.disable()
        if self.simulation and hasattr(self.harness, 'catch_up'):
            # The simulated arms tick in real time from when their receiver opened, one plant step and harness
            # call per 2.5 ms tick. Catch them up now: building took longer than a cycle's budget, and the first
            # cycle's exchange would otherwise simulate all of it (a 108 ms first cycle faulted a replay). Until they
            # are level: a trained policy takes 6 s to load, those 6 s took 2 s to simulate, and the first cycle had
            # the 2 s still to do (0.4 s, which faulted every such session).
            self.harness.catch_up()
        if self.head is not None and not self.head.fault and self.head_process:
            # The head's process placed itself and its service off the arms' CPUs; it takes the arms' actions as its
            # loop (post, pending), and closes with the head. This process still runs threads beside the arms' loop
            # (the views' sender, the recorder, the head's proxy): none holds the interpreter past a millisecond.
            self.scheduling['head'] = self.head.scheduling
            switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(HEAD_SWITCH_INTERVAL_S)
            self._closers.append(lambda: sys.setswitchinterval(switch_interval))
            self._head_loop = self.head
        self.phase = 'running'
        self.message = (
            f'{self._receiver_name} · motors are enabled from Idle (I). Keep the foot '
            'switch in reach; then Enable (E) and Engage (T).'
            if self.live_arm
            else 'VIRTUAL RECEIVER · no motors move. Idle (I) first, then Enable (E) and Engage (T).'
        )
        if self._source_kind == 'policy':
            self.message += (
                f' POLICY {self.source.policy.name}: Enable (E) shows its first action, Engage (T) aligns '
                'the arms to it at the alignment speed, then the policy drives them; Hold (T) pauses.'
            )
            if self._takeover:
                self.message += (
                    ' Take over (O or pedal B): the arms hold, then Resume aligns them to your leaders; '
                    'O or B again hands back to the policy the same way.'
                )
        elif self._source_kind == 'agent':
            self.message += (
                ' AGENT: an AI agent drives the arms through Helm (its MCP endpoint) once you Enable (E). It may '
                'Engage, move, Hold and Return; Hold (T), Return (X), Disable (H) and the foot switch stay yours.'
            )
        elif self._source_kind == 'headset':
            self.message += (
                ' HEADSET: Engage (T) raises a hanging arm to its ready pose at the alignment speed and '
                "the grippers to their triggers; then hold a controller's grip to drag its arm, and B or "
                'Y holds both.'
            )
        elif self.source is not None:
            self.message += (
                f" REPLAY at {self.source.speed:g}×: Engage (T) first aligns the arms to the episode's "
                'first frame, then replays it; Hold pauses it.'
            ) + {
                'recorded': ' The cube starts where the recording had it.',
                'own': " The recording does not say where its cube was: it starts at the scene's own place.",
            }.get(self._cube_start, '')

    @property
    def _source_kind(self):
        spec = getattr(self, 'source_spec', None)
        return spec['kind'] if spec is not None else None

    @property
    def _takeover(self):
        """A policy session the operator can take over from with the leaders (policy corrections)."""
        spec = getattr(self, 'source_spec', None)
        return bool(spec is not None and spec['kind'] == 'policy' and spec.get('takeover'))

    @property
    def _leaders_wanted(self):
        return getattr(self, 'source_spec', None) is None or self._takeover

    def _open_policy(self, policy, names, context, cameras=None):
        from robot_platform.teleop.policy_worker import PolicyWorker

        return PolicyWorker(policy, names, context=context, cameras=cameras)

    def _open_vr(self, setup):
        from robot_platform.teleop.vr_worker import VRWorker

        return VRWorker(setup, clock=self.clock)

    def _open_source(self, names):
        """The episode to replay, for this receiver's joints: on the robot from ~/minerva/evidence, on this PC from
        Helm's --episodes directory (the bundle's root). Replay's own name check finds the file. Or the policy,
        once its worker has loaded it. Or the agent's input."""
        if self._source_kind == 'agent':
            from robot_platform.teleop.agent_source import AgentSource

            self._event('agent')
            return AgentSource(names, self.derived['report'])
        if self._source_kind == 'headset':
            from robot_platform.teleop.headset_source import HeadsetSource

            info = self.vr_worker.ready()
            self._event('headset', arms=info['arms'])
            # A hanging arm rises to its ready pose on Engage: where it hangs is the lifecycle's zero position.
            reference = {joint['name']: joint['zero_position'] for joint in self.derived['lifecycle']}
            return HeadsetSource(names, self.derived['report'], reference=reference)
        if self._source_kind == 'policy':
            from robot_platform.teleop.policy_source import PolicySource

            info = self.policy_worker.ready()
            active_task = info.get('task') or self.source_spec.get('task') or None
            self._policy_task = active_task or ''
            self._event(
                'policy',
                policy=self.source_spec['policy'],
                name=info['name'],
                action_dt=info['action_dt'],
                cameras=info['camera_roles'],
                task=active_task,
                describe=info.get('describe'),
            )
            usable = {row['motor']: tuple(row['usable']) for row in self.derived['report']}
            return PolicySource(
                names,
                action_dt=info['action_dt'],
                policy=SimpleNamespace(name=info['name']),
                # The simulated arms only: on the robot Engage aligns to the policy's own first action, as ever.
                start=info.get('start_pose') if self.simulation is not None else None,
                replan_s=info.get('replan_s'),
                task=active_task,
                # The leaders' own ranges (_mapper): a policy's small overshoot is held at the end of one.
                ranges=[usable[name] for name in names],
            )
        from robot_platform.teleop.episode_source import EpisodeSource

        spec = self.source_spec
        source = EpisodeSource.load(self._episode_path(), names, speed=spec['speed'], episode=spec['episode'])
        r = getattr(self, '_replay', None)
        if r is not None and r['loop'] == 'list' and len(r['playlist']) > 1:
            # The rest of the playlist before the arms are powered: autoplay waits for it (`loading`).
            self._replay_preload(r['playlist'], names, first=(spec['episode'], source), hold=True)
        self._event(
            'replay',
            episode=spec['episode'],
            speed=spec['speed'],
            duration_s=source.duration,
            frames=len(source.times),
            **({'cube_start': self._cube_start, 'cube': self._recorded_cube} if self._cube_start else {}),
        )
        return source

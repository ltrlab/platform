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
from .teleop_recording import _TeleopRecordingReplayMixin
from .teleop_session import TeleopSession, policy_context
from .teleop_views import _TeleopViewsMixin


class TeleopCore(_TeleopRecordingReplayMixin, _TeleopViewsMixin):
    """The loop body, built from plain data. Openers are injectable for tests."""

    def __init__(
        self,
        bundle,
        *,
        open_leaders=None,
        open_backend=None,
        open_harness=None,
        open_receiver=None,
        open_simulation=None,
        open_policy=None,
        open_vr=None,
        clock=time.perf_counter,
    ):
        self.bundle, self.clock = deepcopy(bundle), clock
        self.base_profile = self.profile = load_profile(bundle['teleop_profile'])
        if bundle.get('operator_settings') is not None:
            # Operator settings only tighten the profile's timing (helm.settings); the receiver is derived from
            # the result, and build() takes the lifecycle's speeds and freshness from them.
            from .settings import resolve_profile

            self.profile = resolve_profile(self.base_profile, bundle['operator_settings'])
        self.profile = switched_profile(self.profile, bundle.get('manual_tuning'))
        # Gripper force feedback (teleop.grip_feedback): off until the operator switches it on in Helm.
        from robot_platform.teleop.grip_feedback import GripFeedback

        self.grip_feedback = GripFeedback(self.profile.get('grip_feedback'))
        self.grip_feedback.set(**(bundle.get('grip_feedback') or {}))  # Helm's saved strength and feel.
        self.steady = None  # The leaders' targets without the shake that sets the arms wobbling (teleop.steady).
        # The task each episode records (its language instruction), in the operator's words; changed in Helm at any
        # time, and taken by the next episode to start (data.task_text).
        self.recording_task = clean_task(bundle.get('recording_task') or '')
        self.period_s = loop_period_s(self.profile)
        self.collision_mode = self.profile['receiver'].get('collision_mode', 'enforced')
        receiver = bundle.get('receiver') or {'mode': 'virtual'}
        self.live_arm = receiver.get('arm') if receiver.get('mode') == 'live' else None
        if receiver.get('mode') not in ('virtual', 'live') or (
            receiver['mode'] == 'live' and self.live_arm not in ('left', 'right', 'both')
        ):
            raise ValueError('The receiver is virtual, or live on the left, right or both arms')
        if (
            self.profile.get('trial')
            and self.live_arm
            and (self.live_arm == 'both' or not self.profile['trial']['motor'].startswith(self.live_arm + '_'))
        ):
            raise ValueError('The trial permits only its selected single arm')
        # Both arms in one receiver need enforced checks of one arm against the other: boxes the receiver checks
        # against the motion commanded (MotionEnvelopeCompiler). The virtual receiver can rehearse them.
        if self.collision_mode != 'disabled' and (self.live_arm == 'both' or receiver.get('collision') == 'motion'):
            self.collision_mode = 'motion'
        if self.collision_mode == 'disabled' and receiver.get('collision') is not None:
            raise ValueError('Direct teleop cannot request a collision bound')
        self.open_receiver = open_receiver or self._open_receiver
        # Helm started with --sim: the virtual receiver drives a simulated Minerva (simulation.minerva_sim) whose
        # joints move under the receiver's commands, instead of joints that follow them exactly.
        self.simulation = bundle.get('simulation') if receiver.get('mode') == 'virtual' else None
        self.open_simulation = open_simulation or self._open_simulation
        self._powered = False  # Live: the receiver's enable permit is single-use.
        # No routes_path: a loop on the robot computer, where Helm keeps the file (route_edits).
        self.routes_path = Path(bundle['routes_path']) if bundle.get('routes_path') else None
        self.route_edits = self._load_route_edits()
        self._hold = False  # Set with the zero: the next cycle holds an engaged arm.
        if open_leaders is None and bundle.get('leader_factory'):
            # Previews/tests only: 'module:function' building a scripted leader source.
            import importlib

            module, _, function = bundle['leader_factory'].partition(':')
            open_leaders = getattr(importlib.import_module(module), function)
        self.open_leaders = open_leaders or self._open_leaders
        # Live replay (teleop.episode_source), policy mode (teleop.policy_source) or the headset (teleop.headset_source):
        # a recorded episode, a policy or the operator's controllers drive the arms in place of the leaders. Every
        # target still goes through the lifecycle (alignment, speed limits) and the receiver's own limits.
        self.source_spec, self.source, self.policy_worker = bundle.get('source'), None, None
        self.open_policy = open_policy or self._open_policy
        self.vr_worker, self.open_vr = None, open_vr or self._open_vr
        self._policy_requests = 0
        if self.source_spec is not None:
            spec = self.source_spec
            if not isinstance(spec, dict) or spec.get('kind') not in SOURCE_KINDS:
                raise ValueError(
                    'The loop follows the leaders, replays an episode, runs a policy, or follows the headset or an agent'
                )
            if spec['kind'] == 'headset':
                from robot_platform.teleop.headset_source import validate_request

                self.source_spec = validate_request(spec)
            elif spec['kind'] == 'agent':
                from robot_platform.teleop.agent_source import validate_request

                self.source_spec = validate_request(spec)
            elif spec['kind'] == 'episode':
                from robot_platform.teleop.episode_source import validate_request

                fields = ('episode', 'speed', 'play', 'loop', 'playlist')
                if set(spec) - {'kind', 'root', *fields}:
                    raise ValueError('The loop follows the leaders, replays an episode or runs a policy')
                self.source_spec = dict(
                    validate_request({key: spec[key] for key in fields if key in spec}),
                    root=spec.get('root'),
                )
                # What the operator asked of the replay since: one press to play (`autoplay`), the loop, an engage
                # once the arms hold (`engage`: after a seek, the next episode or the end of a loop), the next
                # episode being read in its own process (`loading`), and what came of it.
                self._replay = dict(
                    autoplay=self.source_spec['play'],
                    engage=False,
                    loop=self.source_spec['loop'],
                    playlist=list(self.source_spec['playlist']),
                    loops=0,
                    loading=None,
                    error=None,
                    since=None,
                    state=None,
                    cache={},  # {episode: (times, positions)} read ahead (_replay_preload).
                    preloading=False,
                    preloaded=None,  # The preload's result, handed to the loop (_replay_take_read).
                    awaiting=None,  # The next episode, wanted at an episode's end while the preload still ran.
                )
            else:
                from robot_platform.teleop.policy_source import validate_request

                self.source_spec = validate_request(spec, live=bool(self.live_arm))
        # Policy corrections (the user, 2026-11-01): a policy session asked with takeover also opens the leaders, and
        # the operator takes over from the policy and hands back to it (O, pedal B), each time through a hold. Who
        # drives now: 'policy' or 'leaders'; None in any other session.
        self.driver = 'policy' if self._takeover else None
        self.open_backend = open_backend or self._open_backend
        self.open_harness = open_harness or self._open_harness
        self.phase = 'starting'
        opening = OPENING.get((self.source_spec or {}).get('kind'), 'opening the leaders')
        if self._takeover:
            opening += ' and opening the leaders'
        self.message = (
            f'Checking {self._the_arm}, then starting the live receiver…'
            if self.live_arm
            else f'Loading the simulated Minerva and its window; {opening}…'
            if self.simulation
            else f'Loading the collision model and virtual receiver; {opening}…'
        )
        self.derived = self.session = self.mapper = self.leaders = self.harness = self.compiler = None
        self.scales = {}
        self.fault = self.input_error = self.last_target = None
        # After a fault the receiver holds the arm: it is taken back and lowered (the lifecycle's shutdown).
        self._lowering, self._lowerings = False, 0
        self._closing_wait_since = None  # lowering_stalled: when a stop began waiting on a re-arm.
        # A camera that dropped off USB (camera_watch, live sessions only) pauses the arms; a late cycle's trip just
        # after, or a joint over its speed (HOLD_TRIPS), is held where the receiver braked the arm (_pause), not
        # lowered.
        self.camera_watch = None
        self._camera_dropped = self._camera_dropped_at = None
        self._camera_hold = self._pausing = False
        self._paused_by = None  # 'camera', 'stall', 'trip' or 'fault': what the pause in progress holds the arms after.
        self._held_fault = None  # The fault the arms were held after (_pause): Engage needs a new session.
        # Why Helm itself held following arms ({'cause', 'detail'}), until they follow again: the card says so
        # (pedals.js). On 2026-12-19 a camera dropped off USB and the card read only "Hold · enabled".
        self._hold_reason = None
        self._pauses = deque(maxlen=PAUSE_ATTEMPTS)
        self._land = False  # Closing: shut down (lower, then disable) before the receiver closes.
        self.late_targets, self.sequence, self.overruns = 0, 0, 0
        self._shown_block = None  # The hold on screen: why a move was not certified.
        self.slowest_ms = self.largest_gap_ms = 0.0
        self._last_start = None
        self.cycles = deque(maxlen=CYCLE_HISTORY)
        self._closers = []
        self._frozen = False
        self._gc_enabled_before_direct = None
        self.scheduling = {}
        # Live evidence beside the receiver's own (_start_recording).
        self._samples = self._events = self._logged = None
        self._latency = None
        self._recorder = None
        self._recording_error = None
        self.recording_fault = None  # Evidence failure locks following, without becoming a receiver fault.
        self._recording_hold_confirmed = False
        self.task_capture = None
        # A failed episode, or a capture that stopped, ends that recording only (_check_capture): the arms hold once
        # (_episode_hold, with _episode_notice), and Engage and Record work again. The session's own evidence above
        # still latches RECORDING FAILED.
        self._episode_hold, self._episode_notice, self._episode_seen = False, None, None
        self._capture_lost = None  # Why the capture stopped: nothing more records this session.
        self._capture_exchange_started = None
        self._pending_latency = None
        self._loop_timings = deque(maxlen=CYCLE_HISTORY)
        self._loop_max_ms = self._loop_misses = self._loop_skipped = 0
        self._input_timing = {}
        self._recorded, self._flushed = 0, None
        self._manual_state = None
        self._manual_rows = None
        self._tuning_pending = self._tuning_result = None
        self._tuning_confirm = None
        self.pedals = Pedals()
        self._pedal_task = None
        self._pedal_closing = False
        # The head (helm.head_teleop): its own receiver beside the arms', on the same keys, steered by the
        # operator's headset (helm.xr) or still at its zero. A fault in either holds both.
        self.head, self._head_hold = None, False
        # Live, each exchange with the head's service waits for its next 10 ms tick: the head cycles in a process of
        # its own (helm.head_teleop.HeadProcess), never in the arms' loop nor their interpreter. Virtual, its harness
        # answers at once, and it cycles on the arms' ticks.
        self.head_process, self._head_loop, self._head_noticed = bool(self.live_arm), None, False
        self._head_restarting = False  # A restart (restart_head) its process has not answered yet.
        # A simulated replay's scene is its recording's (_take_recorded_scene): the cube's pose at its first frame, or
        # None; and whether it is 'recorded', or the scene's 'own' start because the recording does not say.
        self._recorded_cube = self._cube_start = None
        if self.simulation is not None and self.simulation.get('task_scene') and self._source_kind == 'episode':
            self._take_recorded_scene()
        elif self.simulation is not None and self.simulation.get('task_scene') and self._source_kind == 'policy':
            # A policy learned from grippers that stall on the cube, recorded or generated. Posed ones would close
            # through it, as far as they are told, and throw it.
            self.simulation = dict(self.simulation, grippers='driven')
        if bundle.get('head') is not None:
            from .head_teleop import HeadTeleop

            files = bundle['head']
            if self.simulation is not None:
                files = dict(files, look=self._simulated_look())
            self.head = HeadTeleop(files, live=bool(self.live_arm), clock=self.clock)

    # -- resources -------------------------------------------------------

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
                policy_context(derived, self.period_s, task=self.source_spec.get('task')),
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

    def close(self):
        failures = []
        try:
            if self.session is not None:
                try:
                    self.session.disable()
                except Exception:
                    try:
                        self.session.fault('helm_teleop_closed')
                    except Exception as exc:
                        failures.append(str(exc) or type(exc).__name__)
            for close in reversed(self._closers):
                try:
                    close()
                except Exception as exc:
                    failures.append(str(exc) or type(exc).__name__)
            self._closers = []
            self.camera_watch = None
            # Wait for evidence only after successful resource cleanup. If any
            # teardown is unconfirmed, initiate recorder close without waiting.
            try:
                self._stop_recording(timeout=0.0 if failures else 5.0)
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                failures.append(reason)
                # The first step that failed says why: on 2026-12-20 the head's landing failed, and the recording,
                # not waited for because of it, headed the message.
                self.fail(self.fault or failures[0])
        finally:
            try:
                if self._frozen:
                    gc.unfreeze()
                    self._frozen = False
            finally:
                previous, self._gc_enabled_before_direct = self._gc_enabled_before_direct, None
                if previous is not None:
                    (gc.enable if previous else gc.disable)()
        if failures and self.phase != 'fault':
            self.fail(self.fault or 'Teleop cleanup could not be confirmed')
        if self.phase != 'fault':
            self.phase = 'stopped'
            self.message = (
                f'Teleop stopped. The live receiver disabled {self._the_arm} and its CAN link is down.'
                if self.live_arm
                else 'Teleop stopped. The virtual receiver is closed.'
            )
        others = [failure for failure in failures if failure != self.fault]  # The headline is not repeated.
        if others:
            self.message += ' Closing reported: ' + '; '.join(others)

    def fail(self, reason):
        self.phase, self.fault = 'fault', reason
        self.message = f'Teleop stopped: {reason}'

    # -- cycle -------------------------------------------------------------

    def _recent_cycle_s(self):
        durations = sorted(
            c['completed_at'] - c['started_at']
            for c in itertools.islice(reversed(self.cycles), 25)
            if c.get('completed_at') is not None
        )
        return durations[int(0.9 * (len(durations) - 1))] if durations else 0.0

    def _send_grip_feedback(self, state):
        """This cycle's trigger walls ride the next leader request: only while following (TELEOP) and while a
        gripper holds something, from the receiver's latest gripper feedback; None while switched off, which turns
        the PC's triggers off."""
        leaders, feedback = getattr(self, 'leaders', None), getattr(self, 'grip_feedback', None)
        if feedback is None or not hasattr(leaders, 'grip'):
            return  # A scripted or synthetic leader source has no triggers.
        # The receiver's own feedback, which carries each drive's effort (the lifecycle's rows keep only position
        # and velocity), paired with its joint names as the telemetry pairs them.
        harness, derived = getattr(self, 'harness', None), getattr(self, 'derived', None)
        last = (harness.last or {}) if harness is not None else {}
        names = (last.get('status') or {}).get('joint_names') or [
            joint['name'] for joint in ((derived or {}).get('config') or {}).get('joints', [])
        ]
        rows = [
            dict(item, name=name)
            for name, item in zip(names, last.get('feedback') or [])
            if isinstance(item, dict) and item.get('fault') is not True
        ]
        # The law's hold time and smoothing run on the time since its last cycle.
        clock = getattr(self, 'clock', None)
        now = clock() if clock is not None else None
        last, self._grip_at = getattr(self, '_grip_at', None), now
        dt = now - last if now is not None and last is not None else getattr(self, 'period_s', 0.01)
        strengths = feedback.update(
            rows, engaged=state == 'TELEOP' and not getattr(self, 'fault', None), dt=dt, walls=self._grip_walls(rows)
        )
        triggers = getattr(self, 'grip_triggers', None) or {}
        # Only the leaders with a trigger: the PC drops any other strength, and Helm must not show one as sent.
        leaders.grip = (
            None
            if strengths is None or not triggers
            else {name: value for name, value in strengths.items() if name in triggers}
        )

    def _grip_walls(self, rows):
        """Where each trigger meets the object now: {leader: (wall, reading, opens)}.
        - The wall is the leader reading its route maps to the gripper's measured position (absolute_mapping).
        - The reading is the trigger's in the last leader sample.
        - opens is the reading direction that opens the trigger.
        A leader is left out when its route, sample or gripper position is missing, or when its route and its
        trigger disagree on which way opens: a wall on the wrong side would push the trigger open at once."""
        from robot_platform.teleop.absolute_mapping import reading_for

        triggers = getattr(self, 'grip_triggers', None) or {}
        samples = getattr(self, '_grip_samples', None) or {}
        routes = getattr(getattr(self, 'mapper', None), 'routes', None) or []
        positions = {row.get('name'): row.get('position') for row in rows}
        # The motor direction that opens a gripper: against the closing effort's sign.
        opening = -self.grip_feedback.config['closing_effort_sign']
        walls = {}
        for leader, (channel, opens) in triggers.items():
            route = next(
                (
                    r
                    for r in routes
                    if r.get('leader') == leader
                    and r.get('channel') == channel - 1
                    and r.get('actuator') in self.grip_feedback.GRIPPERS
                ),
                None,
            )
            sample = samples.get(leader)
            position = positions.get(route['actuator']) if route is not None else None
            if (
                route is None
                or sample is None
                or type(position) not in (int, float)
                or not math.isfinite(position)
                or (1 if route['direction'] > 0 else -1) * opening != opens
            ):
                continue
            walls[leader] = (reading_for(route, position), sample.positions_rad[channel - 1], opens)
        return walls

    def _grip_status(self):
        feedback = getattr(self, 'grip_feedback', None)
        if feedback is None:
            return None
        # Usable only with a leader source that carries strengths and a leader profile that names the triggers.
        return dict(
            feedback.snapshot(),
            available=hasattr(getattr(self, 'leaders', None), 'grip') and bool(getattr(self, 'grip_triggers', None)),
        )

    def set_grip_feedback(self, payload):
        """Switch force feedback on or off, and set its strength and feel (teleop.grip_feedback.SETTINGS), live."""
        from robot_platform.teleop.grip_feedback import SETTINGS

        if not isinstance(payload, dict) or not payload or set(payload) - {'enabled', *SETTINGS}:
            raise ValueError('Force feedback takes enabled and ' + ', '.join(SETTINGS))
        self.grip_feedback.set(**payload)
        return self.grip_feedback.snapshot()

    def set_recording_task(self, text):
        """The task the next episode records (data.task_text): one recording now keeps the task it started with."""
        self.recording_task = clean_task(text)
        self._event('recording_task', task=self.recording_task)
        return self.recording_task

    def set_steady(self, value):
        """Steady arms' level (teleop.steady.LEVELS), taken once the arms follow nothing."""
        if self.steady is None:
            raise ValueError('This session has no leaders to steady')
        self.steady.set(value)
        self._event('steady', level=value)
        return self.steady.snapshot()

    def _leader_target(self, engaged):
        from robot_platform.teleop.leader_routes import unwrap_samples

        if self.mapper.fault and not engaged:
            self.mapper.reset()  # Leaders only preview outside engagement.
        try:
            polled = self.clock()
            samples = unwrap_samples(self.leaders.poll(), self.centers)
            self._grip_samples = samples  # The next cycle's trigger readings for force feedback's walls.
            mapped = self.clock()
            samples = {name: sample for name, sample in samples.items() if name in self.route_leaders}
            repeated = False
            if self.collision_mode == 'disabled':
                target = self.mapper.map(samples, now=self.clock(), allow_repeated=True)
                if target is None:
                    # The mapper has validated the cached payload and original
                    # age. Reuse only that observed goal, never a failed poll.
                    target = deepcopy(self.last_target)
                    repeated = True
            else:
                target = self.mapper.map(samples, now=self.clock())
        except Exception as exc:
            return None, str(exc) or type(exc).__name__
        self.last_target = target
        self._input_timing = {
            'poll_ms': (mapped - polled) * 1000,
            'map_ms': (self.clock() - mapped) * 1000,
            'source_age_at_map_ms': (self.clock() - min(row['sampled_at'] for row in target)) * 1000,
        }
        if repeated:
            self._input_timing['repeated_source'] = True
        margin = max(self._recent_cycle_s(), 0.01)
        age = self.clock() - min(row['sampled_at'] for row in target)
        if age + margin >= self.session.lifecycle.target_max_age_s:
            self.late_targets += 1
            return None, None
        # `last_target` stays the leaders' own: a repeated sample goes through the filter again as itself.
        return self.steady.apply(target, self.clock(), following=engaged), None

    def queue_tuning(self, payload):
        from .manual_tuning import validate

        if (
            self._manual_state is None
            or self.phase != 'running'
            or self.fault
            or self.recording_fault
            or self.session.lifecycle.state != 'HOLD'
            or self._tuning_pending is not None
            or self._tuning_confirm is not None
        ):
            raise ValueError('Hold the running arm before applying manual tuning')
        if (
            not isinstance(payload, dict)
            or set(payload) - {'velocity_feedforward'} != {'session_id', 'revision', 'joints'}
            or payload['session_id'] != self._manual_state['session_id']
            or payload['revision'] != self._manual_state['revision']
        ):
            raise ValueError('Tuning revision changed; review the current settings')
        if payload.get('velocity_feedforward', False) is not self._manual_state.get('velocity_feedforward', False):
            raise ValueError('Velocity feed-forward switches at the next session start; stop the session to change it')
        known = [r['motor'] for r in self._manual_state['joints']]
        if [r.get('motor') for r in payload['joints']] != known:
            raise ValueError('The tuning motor roster changed')
        names = set(self.session.lifecycle.names)
        selected = validate([r for r in payload['joints'] if r['motor'] in names], self._manual_rows)
        feedback = (self.harness.last or {}).get('feedback') or []
        settled = self.derived['config']['settled_velocity']
        if len(feedback) != len(names) or any(
            type(row.get('velocity')) not in (int, float) or not abs(row['velocity']) <= settled for row in feedback
        ):
            raise ValueError(
                'The motor feedback is not settled. Wait in Hold before applying; existing settings are unchanged.'
            )
        lifecycle = self.session.lifecycle
        before = plain_copy(lifecycle._joints), plain_copy(lifecycle._manual), lifecycle._manual_hold
        try:
            lifecycle.configure_manual(selected)  # Validate changed windows before entering the control transaction.
        finally:
            lifecycle._joints, lifecycle._manual, lifecycle._manual_hold = before
        self._tuning_pending = plain_copy(payload)
        self._tuning_result = None

    # -- evidence ----------------------------------------------------------

    def tick(self, key, started):
        # Persist the previous, finalized loop record inside this cycle's measured
        # workload. Its full-loop timestamp is only known after UI construction.
        self._poll_recording()
        self._flush_latency()
        self._poll_recording()
        if key:
            self.pedals.invalidate(ended=key in ('H', 'X'))
            self._event('key', key=key, lifecycle=self.session.lifecycle.state if self.session else None)
        try:
            self._tick(key, started)
        finally:
            self._note()
        self._poll_recording()

    def _tick(self, key, started):
        from robot_platform.teleop.guarded_lifecycle import minerva_action

        self._input_timing = {}
        if getattr(self, '_head_restarting', False) and not self.head.restart_pending:
            self._head_restarting = False
            self._head_restarted(self.head.restart_refused)
        if getattr(self, '_head_loop', None) is not None and self.head.fault and not self._head_noticed:
            # The head faulted in its own process: the arms hold this cycle, as after a failed inline head cycle.
            self._head_noticed = self._head_hold = True
            self._event('head_fault', reason=self.head.fault)
        watch = getattr(self, 'camera_watch', None)
        dropped = watch.poll() if watch is not None else None
        if dropped:
            # A camera dropped off USB: the arms stop following (below), and a late cycle's trip soon after is held
            # where the receiver braked the arm, not lowered (_pause).
            self._camera_dropped, self._camera_dropped_at = dropped, self.clock()
            self._camera_hold = not self.fault
            self._event('camera_dropped', camera=dropped)
        pausing = getattr(self, '_pausing', False)
        if self.fault:
            if pausing and key not in ('H', 'X'):
                self._head_cycle(None, started)  # The head follows on while the arms are taken back to a hold.
            else:
                self._head_after_fault(key, started)
            # The receiver stopped itself and revoked the lease. It holds the arm: take it back there and hold it
            # (_pause), keeping the original reason on screen. After a late cycle (a camera that dropped out, or the
            # host stalling) or a joint over its speed Engage (T) follows again; after any other fault a new session
            # is needed to follow again. A fault during Return (X) goes on lowering the arm (_lower), and Return
            # (X) lowers an arm the receiver holds once the operator has cleared its path.
            if key == 'H':
                self._lowering = self._pausing = False
                try:
                    self.session.disable_now()
                except Exception as exc:
                    self.session.stop_error = str(exc) or type(exc).__name__
                    self.message = (
                        f'{self._receiver_name} FAULT · {self.fault} · Disable could not be confirmed: '
                        f'{self.session.stop_error}. Use the foot switch; the session remains faulted.'
                    )
                else:
                    self.message = (
                        f'{self._receiver_name} FAULT · {self.fault} · Disabled at your request: the arm '
                        'is limp where it was. Stop the session and start it again.'
                    )
            elif key == 'X' and not self._lowering and self._held():
                self._pausing, self._lowering, self._lowerings = False, True, 0
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · {self._set_aside()}Lowering {self._the_arm} to '
                    'the reference at your request…'
                )
                self._lower(started)
            elif pausing:
                self._pause(started)
            elif self._lowering:
                self._lower(started)
            elif key == 'X':  # The page offers X in a fault: say why it moves nothing.
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · [X] Nothing to lower: the receiver no longer holds '
                    f'{self._the_arm}. Stop the session and start it again.'
                )
            return
        lifecycle = self.session.lifecycle
        previous = lifecycle.state
        engaged = previous in ENGAGED
        action = minerva_action(key, previous) if key else None
        notice, switched, cause = None, False, None  # cause: why Helm holds following arms itself (_hold_reason).
        if key == 'O':
            action, notice, switched = self._switch_driver(previous)
        if self._land:
            # Closing: lower the arm and disable it (as X) before the receiver closes; H still disables at once.
            self._land = False
            if previous in ('HOLD', 'ENGAGING', 'TELEOP') and action != 'disable':
                action = 'shutdown'
        if self._hold:
            self._hold = False
            if engaged and action not in ('disable', 'shutdown'):
                action = 'disengage'  # A new zero never overrides H/X or a session stop.
                notice, cause = 'Leader zero set. Holding: engage (T) to follow from it.', 'new zero'
        if getattr(self, '_head_hold', False):
            self._head_hold = False
            if engaged and action not in ('disable', 'shutdown'):
                action, cause = 'disengage', 'head fault'
                notice = (
                    f'{self.head.fault} · The arms hold: Engage (T) follows again without the head. Restart head '
                    '(the Head card) re-arms it where its receiver holds it, while the arms hold.'
                )
        if getattr(self, '_camera_hold', False):
            self._camera_hold = False
            if engaged and action not in ('disable', 'shutdown'):
                action, cause = 'disengage', 'camera dropped'
                notice = (
                    f'Paused: {self._camera_dropped} dropped off USB. The arms hold: Engage (T) follows again '
                    'once it is back.'
                )
        if getattr(self, '_episode_hold', False):
            self._episode_hold = False  # Once per failed episode (_check_capture).
            if engaged and action not in ('disable', 'shutdown'):
                action = 'disengage'
            elif action in ('enable', 'engage'):
                action = None  # A key queued with the failure never beats its hold: press it again.
            notice, cause = self._episode_notice, 'episode failed'
        capture_hold = False
        if self.recording_fault and action not in ('disable', 'shutdown'):
            # Never poll/reuse leader targets or allow a queued enable/engage
            # after evidence failed. Only the first transition captures measured
            # hold; later HOLD cycles keep that target rather than following drift.
            action = 'disengage' if previous in ENGAGED else None
            capture_hold = previous in ('HOLD', *ENGAGED)
            notice = self._recording_notice()
        target = None
        source = getattr(self, 'source', None)
        # A policy session's policy drives unless the operator has taken over with the leaders (_switch_driver).
        policy_drives = self._source_kind == 'policy' and getattr(self, 'driver', None) != 'leaders'
        if switched:
            self.input_error = None  # Who drives changed: the arms hold where they are (Hold needs no target).
        elif key != 'H' and not self.recording_fault and source is not None and policy_drives:
            now = self.clock()
            self._policy_exchange(previous, now)
            target = source.target(previous, now)
            self.input_error = (
                None
                if target is not None or previous not in ENGAGED
                else source.last_error or 'The policy has no fresh chunk: holding'
            )
            self.last_target = target  # The joint rows show the policy's target where a leader's would be.
        elif key != 'H' and not self.recording_fault and source is not None and self._source_kind == 'headset':
            target = self._headset_exchange(previous, self.clock())
            self.input_error = (
                None
                if target is not None or previous not in ENGAGED
                else source.last_error or 'No fresh answer from the headset: holding'
            )
            self.last_target = target  # The joint rows show the headset's target where a leader's would be.
            if source.hold_wanted(previous) and action is None:
                action, cause = 'disengage', 'from the headset'
                notice = 'Held from the headset (B/Y). Engage (T) follows again from where the arms are.'
        elif key != 'H' and not self.recording_fault and source is not None and self._source_kind == 'agent':
            target = self._agent_exchange(previous, self.clock())
            self.input_error = None if target is not None or previous not in ENGAGED else 'No reading yet: holding'
            self.last_target = target  # The joint rows show the agent's target where a leader's would be.
            wanted = source.action_wanted(previous)
            if wanted is not None and action is None:
                action, cause = wanted, 'by the agent'
                notice = (
                    'Engaged by the agent: it drives the arms. Hold (T), Return (X) and Disable (H) stay yours.'
                    if wanted == 'engage'
                    else 'Held by the agent. Engage (T) follows it again from where the arms are.'
                )
        elif key != 'H' and not self.recording_fault and source is not None and self._source_kind == 'episode':
            source = self._replay_take_read(previous)  # A next episode read meanwhile takes over before an engage.
            if action == 'engage' and key:
                source.paused = False  # The operator's Engage (T) plays on, as it always did.
            if action == 'engage' and source.finished:
                source.rewind()  # Engage after the end replays from the start, aligning back to it first.
            target, self.input_error = source.target(previous, self.clock()), None
            self.last_target = target  # The joint rows show the episode's target where a leader's would be.
            if (
                previous == 'TELEOP'
                and action is None
                and source.finished
                and self.clock() - source.finished_at >= REPLAY_SETTLE_S
            ):
                action, cause = 'disengage', 'replay finished'
                if self._replay_next(source):
                    notice = 'Replay finished: holding its last pose, then the loop goes on (Hold or Pause stops it).'
                else:
                    notice = (
                        'Replay finished: holding its last pose. Engage (T) or Play replays it again from the start; '
                        'Return (X) lowers the arms.'
                    )
            if key:
                self._replay['autoplay'] = False  # The operator's own keys take over from the one press.
            elif action is None:
                action = self._replay_step(previous)
        elif key != 'H' and not self.recording_fault:
            self._send_grip_feedback(previous)
            target, self.input_error = self._leader_target(engaged)
        allowed = {
            'enable': ('IDLE',),
            'engage': ('IDLE', 'HOLD'),
            'disengage': ENGAGED,
            'shutdown': ('IDLE', 'HOLD', 'ENGAGING', 'TELEOP'),
        }
        if action in allowed and previous not in allowed[action]:
            notice = f'[{key}] Not available from {previous}. Start with Idle (I), then Enable (E).'
            action = None
        if self.live_arm and self._powered and previous == 'DISABLED' and action not in (None, 'disable'):
            # The live receiver spent its single-use enable permit; enabling again needs a
            # new session, which checks the reference pose and the watchdogs again.
            notice = f'[{key}] The arm was disabled. Stop the session and start a new one to enable it again.'
            action = None
        if action == 'engage' and getattr(self, '_held_fault', None):
            notice = (
                f'[{key}] Engage needs a new session after the fault: {self._held_fault}. The arms hold where they '
                'stopped: Return (X) lowers them once their path is clear, H disables them.'
            )
            action = None
        if action == 'engage' and target is None and policy_drives:
            notice = (
                f"[{key}] Engage waits for the policy's first action"
                f'{": " + source.last_error if source.last_error else " (computing it)"}; press T again.'
            )
            action = None
        elif action == 'engage' and target is None:
            notice = f'[{key}] Engage needs live leaders: {self.input_error or "sample arrived late; press T again"}'
            action = None
        if self._last_start is not None:
            self.largest_gap_ms = max(self.largest_gap_ms, (started - self._last_start) * 1000)
        self._last_start = started
        try:
            tuning = self._tuning_pending
            if tuning is not None and (action is not None or previous != 'HOLD'):
                self._tuning_result = ('Control state changed; tuning was not applied', None)
                self._tuning_pending = tuning = None
            if tuning is None:
                record = self.session.cycle(action=action, target=target, started_at=started)
            else:
                names = set(lifecycle.names)
                record = self.session.cycle(
                    action=action,
                    target=target,
                    started_at=started,
                    tuning=[r for r in tuning['joints'] if r['motor'] in names],
                )
                if record.get('tuning_rejected'):
                    self._tuning_result = (record['tuning_rejected'], None)
                else:
                    self._tuning_confirm = (dict(tuning, revision=tuning['revision'] + 1), record['request_sequence'])
                self._tuning_pending = None
            if capture_hold:
                if (
                    record.get('accepted') is not True
                    or record.get('skipped')
                    or (record.get('status') or {}).get('state') not in ('holding', 'executing')
                    or lifecycle.state != 'HOLD'
                ):
                    reason = 'Recording failed and guarded hold could not be confirmed'
                    self.session.fault(reason)  # Existing receiver brake/recovery path.
                    raise RuntimeError(reason)
                self._recording_hold_confirmed = True
            if self._tuning_confirm is not None:
                candidate, sequence = self._tuning_confirm
                applied = (self.harness.last or {}).get('status', {}).get('last_applied_target') or {}
                if applied.get('sequence', -1) >= sequence:
                    self._manual_state = candidate
                    self._tuning_result = (None, deepcopy(candidate))
                    self._tuning_confirm = None
                    self._event('manual_tuning_applied', settings=candidate, applied_target=applied)
        except Exception as exc:
            if self._tuning_pending is not None or self._tuning_confirm is not None:
                self._tuning_pending = self._tuning_confirm = None
                self._tuning_result = (f'Tuning application could not be confirmed: {exc}. Restart the session.', None)
            self._record(self.session.last_cycle or {}, failure=str(exc))
            # Lead with the receiver's own reason when it stopped first (a late
            # cycle shows up client-side only as lost ownership).
            status = getattr(exc, 'status', None) or self.session.controller.status or {}
            reason = status.get('reason')
            detail = fault_detail(self.harness.last, self.derived['config'], self.labels) if self.harness else ''
            self.fault = (
                (f'Receiver {status.get("state")}: {reason}' + (f' ({detail})' if detail else '') + f' · {exc}')
                if reason not in (None, 'ok')
                else str(exc)
            )
            camera = reason in HOST_STALL and self._camera_pause_due(started)
            stall = reason in HOST_STALL and self._pauses_left(started)
            trip = self._trip_hold_due(status, started)
            if previous in ('HOLD', *ENGAGED) and self._held():
                self._pausing = True
                self._paused_by = 'camera' if camera else 'stall' if stall else 'trip' if trip else 'fault'
                self._head_cycle(None, started)
                self.message = (
                    f'{self._receiver_name} {"PAUSED" if camera or stall or trip else "FAULT"} · {self.fault} · '
                    + (f'{self._camera_dropped} dropped off USB and the receiver' if camera else 'The receiver')
                    + f' braked {self._the_arm} to a hold; taking it back there…'
                )
                return
            self._head_after_fault(key, started)  # The head goes back to its rest while the arms are lowered.
            if self._held():
                self._lowering, self._lowerings = True, 0
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · The receiver braked {self._the_arm} '
                    'to a hold; lowering to the reference, then disabling…'
                )
            else:
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · The receiver stopped itself'
                    + (f' and disabled {self._the_arm}' if self.live_arm else '')
                    + '. Stop the session and start it again.'
                )
            return
        self._record(record)
        self._head_cycle(action if record.get('accepted') else None, started)
        self.sequence += 1
        current = lifecycle.state
        playing = current == 'TELEOP' and previous != 'TELEOP' and self._source_kind == 'episode'
        if playing and source.t == 0.0:
            # Playback starts now, the arms at the first frame: aligning may have knocked the cube, and a replay from
            # the start again finds it wherever the last one left it.
            self._place_recorded_cube()
        self._powered = self._powered or current != 'DISABLED'
        blocked = record.get('blocked')
        if blocked and self._shown_block != blocked.split(' (')[0]:
            # Held, not faulted: the arms follow again once the leaders part.
            self._shown_block = blocked.split(' (')[0]
            self.message = (
                f'{self._receiver_name} · {current} · HOLDING: {blocked}. Move the leaders apart; the '
                'arms follow again once their path is clear.'
            )
        elif not blocked and self._shown_block:
            self._shown_block = None
            self.message = f'{self._receiver_name} · {current} · following again.'
        if notice:
            self.message = notice
        elif current != previous:
            self.message = f'{self._receiver_name} · {current}'
            if current == 'HOLD' and engaged and lifecycle.reason:
                self.message += f' · {lifecycle.reason} · last input problem: {self.input_error}'
            if current == 'DISABLED' and self.live_arm:
                self.message += (
                    f' · {self._the_arm} {"are" if self.live_arm == "both" else "is"} limp. Stop the '
                    'session; a new one checks the reference pose again.'
                )
        if self.recording_fault and not self.fault:
            self.message = self._recording_notice()
        if current == 'HOLD' and previous in ENGAGED and key not in ('T', 'O'):
            # Helm held following arms itself (T is the operator's, from a key or pedal B; O hands over a policy).
            # The lifecycle holds on its own when the leaders go quiet (its reason says so).
            if cause is None and lifecycle.reason and lifecycle.reason.startswith('Leader input lost'):
                cause = 'leader input lost'
            self._hold_reason = {'cause': cause or 'held by Helm', 'detail': self.message}
        elif current != 'HOLD':
            self._hold_reason = None

    def _head_cycle(self, action, started):
        """The head's cycle with the arms' action (helm.head_teleop); a fault in it holds the arms next cycle. In
        its own process (live), the action waits for its next cycle there."""
        head = getattr(self, 'head', None)  # Tests build cores without __init__: no head.
        if head is None or head.fault or head.session is None:
            return
        if getattr(self, '_head_loop', None) is not None:
            self._head_loop.post(action)
            return
        try:
            self.head.cycle(action, started)
        except Exception:
            self._head_hold = True
            self._event('head_fault', reason=self.head.fault)

    def _head_after_fault(self, key, started):
        """After the arms' fault, a powered head goes back as Return (X) takes it, to its reference, then down to
        where it rested, and is disabled there: stopping the session would otherwise cut its torque wherever it was
        held, and a raised head falls (2026-10-31; the user: shutdown takes the head to a stable pose). H disables
        it at once; a limp head (Idle) stays as it is."""
        head = getattr(self, 'head', None)
        if key == 'H':
            action = 'disable'
        elif (
            head is not None
            and head.session is not None
            and head.returning is None
            and head.state in ('HOLD', 'ENGAGING', 'TELEOP')
        ):
            action = 'shutdown'
        else:
            action = None
        self._head_cycle(action, started)

    def head_pose(self, yaw, pitch):
        """The headset's latest yaw and pitch (helm.xr), as the loop received it."""
        if getattr(self, 'head', None) is not None:
            self.head.pose(yaw, pitch)

    def _head_restart_refusal(self):
        """Why the head cannot restart now (restart_head), or None: it faulted in a running session, its receiver
        can be asked (it started, and its process runs on), and the arms hold, with no fault of their own: a head
        re-armed beside following arms would hold where it stopped while they moved."""
        head = getattr(self, 'head', None)
        if head is None:
            return 'This session has no head'
        if self.phase != 'running' or self.session is None:
            return 'Restart the head in a running session'
        if getattr(self, '_head_restarting', False):
            return 'The head is restarting'
        if not head.fault:
            return 'The head has no fault to restart from'
        if not getattr(head, 'restartable', False):
            return 'The head never started or its process ended: stop the session to start it again'
        if self.fault or self.landing:
            return "The arms' own fault ends the session: stop it to start the head again"
        if self.session.lifecycle.state in ('ENGAGING', 'TELEOP', 'SHUTDOWN'):
            return 'Hold the arms first (T): the head restarts while they hold'
        return None

    def restart_head(self):
        """The operator's Restart head: re-arm the faulted head where its receiver holds it (HeadTeleop.restart),
        holding; Engage (T) then follows with it. In its own process (live) the outcome comes back in its status
        (`_head_restarted`, at a later tick); virtual, at once. Raises ValueError when it cannot."""
        refusal = self._head_restart_refusal()
        if refusal:
            raise ValueError(refusal)
        self._event('head_restart', reason=self.head.fault)
        if getattr(self, '_head_loop', None) is not None:
            self.head.restart()
            self._head_restarting = True
            self.message = f'{self._receiver_name} · Restarting the head where its receiver holds it…'
            return {'restarting': True}
        try:
            self.head.restart()
        except ValueError as exc:
            self._head_restarted(str(exc))
            raise
        self._head_restarted(None)
        return {'restarting': False}

    def _head_restarted(self, refused):
        """A restart's outcome. Re-armed, the head's next fault is noticed (and holds the arms) as its first was."""
        if refused is None and not self.head.fault:
            self._head_noticed = False
            self._event('head_restarted')
            self.message = (
                f'{self._receiver_name} · HOLD · The head is re-armed where its receiver held it and holds there. '
                'Engage (T) follows with it.'
            )
        else:
            self._event('head_restart_refused', reason=refused or self.head.fault)
            self.message = (
                f'{self._receiver_name} · The head did not restart: {refused or self.head.fault}. The arms hold: '
                'Engage (T) follows without the head, or stop the session to start it again.'
            )

    def head_look(self, request):
        """Aim the head for when no headset steers it (helm.head_teleop.HeadTeleop.aim): it goes there while the arms
        hold or follow. Never during an episode: its camera's view is part of what the episode shows."""
        head = getattr(self, 'head', None)
        if head is None or head.session is None:
            raise ValueError('This session has no head')
        if head.fault:
            raise ValueError(f'The head faulted: {head.fault}')
        capture = getattr(self, 'task_capture', None)
        health = getattr(capture, 'health', None) or getattr(capture, 'snapshot', None)
        if health is not None and (health().get('recording') or {}).get('active'):
            raise ValueError('An episode is recording: stop it before moving the head')
        return head.aim(request)

    def _head_status(self):
        head = getattr(self, 'head', None)
        if head is None:
            return None
        status = head.status() if head.session is not None else {'state': None, 'fault': head.fault}
        # Whether the Head card's Restart head can act now, and while one is under way.
        status['restartable'] = status.get('fault') is not None and self._head_restart_refusal() is None
        status['restarting'] = bool(getattr(self, '_head_restarting', False))
        return status

    def _held(self):
        """Whether the receiver brakes or holds the arm itself (after a trip, or the stop a failed cycle asked
        for), rather than having cut its torque."""
        try:
            return self.session.controller.poll()['state'] in HELD
        except Exception:
            return False

    def _lower(self, started):
        """After a fault: take the arm back where the receiver holds it, then step the lifecycle's shutdown down
        to the reference, which ends disabled with the arm hanging."""
        session = self.session
        try:
            if session.lifecycle.state == 'FAULT':
                if self._lowerings >= LOWERING_ATTEMPTS:
                    self._lowering = False
                    self.message = (
                        f'{self._receiver_name} FAULT · {self.fault} · The receiver stopped the arm '
                        f'{LOWERING_ATTEMPTS} times while it was lowered and holds it where it stopped. '
                        'Support the arm, then stop the session (it goes limp).'
                    )
                    return
                if session.recover():
                    self._lowerings += 1
                    self.message = (
                        f'{self._receiver_name} FAULT · {self.fault} · {self._set_aside()}Re-armed '
                        'where the receiver held it; lowering the arm to the reference…'
                    )
                return
            record = session.cycle(action=None, target=None, started_at=started)
            self._record(record)
            if session.lifecycle.state == 'DISABLED':
                self._lowering = False
                aside = self._set_aside()
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · {aside}The arm was lowered to the '
                    'reference and disabled. '
                    + (
                        "Check that drive's power and wiring, then stop the session and start it again."
                        if aside
                        else 'Stop the session and start it again.'
                    )
                )
        except Exception as exc:
            self._record(session.last_cycle or {}, failure=str(exc))
            if getattr(exc, 'reason', None) in WAIT_TO_REARM and self._held():
                self.message = self._rearm_refused('FAULT', exc.reason)
            if not self._held():  # The receiver cut the arm's torque: nothing left to lower.
                self._lowering = False
                self.message = (
                    f'{self._receiver_name} FAULT · {self.fault} · Lowering stopped: {exc}. '
                    'Stop the session and start it again.'
                )

    def _pauses_left(self, now):
        """Whether fewer than PAUSE_ATTEMPTS pauses took the arm back in the last PAUSE_WINDOW_S."""
        return sum(now - at <= PAUSE_WINDOW_S for at in getattr(self, '_pauses', ())) < PAUSE_ATTEMPTS

    def _camera_pause_due(self, now):
        """Whether a late cycle's trip now pauses the arms rather than lowering them: a camera dropped off USB
        within CAMERA_PAUSE_S, and fewer than PAUSE_ATTEMPTS pauses took the arm back in the last PAUSE_WINDOW_S."""
        dropped_at = getattr(self, '_camera_dropped_at', None)
        return dropped_at is not None and now - dropped_at <= CAMERA_PAUSE_S and self._pauses_left(now)

    def _trip_hold_due(self, status, now):
        """Whether the receiver's stop in `status` holds the arms rather than lowering them: its last trip, the one
        that stopped them, was a joint over its speed (HOLD_TRIPS), and fewer than PAUSE_ATTEMPTS pauses took the
        arm back in the last PAUSE_WINDOW_S."""
        trip = (status or {}).get('last_trip') or {}
        return (
            trip.get('check') in HOLD_TRIPS
            and trip.get('reason') == (status or {}).get('reason')
            and self._pauses_left(now)
        )

    def _pause(self, started):
        """After the receiver braked the arm for a fault while it held or followed: take the arm back where the
        receiver holds it, as _lower does, and hold it there (the lifecycle's shutdown disengaged at once, to HOLD)
        instead of lowering it. After a late cycle (HOST_STALL: a camera that dropped out, or the host stalling) or a
        joint over its speed (HOLD_TRIPS) the fault clears and Engage (T) follows again; after any other fault the
        arms hold and Engage needs a new session (_held_fault). Another trip while it is taken back tries again, up
        to PAUSE_ATTEMPTS re-arms in PAUSE_WINDOW_S; past them the receiver holds the arm itself."""
        session = self.session
        paused_by = getattr(self, '_paused_by', None)
        camera = paused_by == 'camera'
        try:
            if session.lifecycle.state == 'FAULT':
                if not self._pauses_left(started):
                    self._pausing = False
                    self.message = (
                        f'{self._receiver_name} FAULT · {self.fault} · The receiver stopped the arms '
                        f'{PAUSE_ATTEMPTS} times in a minute'
                        + (' after cameras dropped out' if camera else '')
                        + ' and holds them where they stopped. Return (X) lowers them once their path is clear (move '
                        'the table first); H disables them (they go limp); stopping the session lowers them first.'
                    )
                    return
                if self._set_aside():
                    self._hold_without_gripper()
                    return
                if session.recover():
                    self._pauses.append(started)
                    self.message = (
                        f'{self._receiver_name} {"FAULT" if paused_by == "fault" else "PAUSED"} · {self.fault} · '
                        'Re-armed where the receiver held it; holding it there…'
                    )
                return
            if self._set_aside():  # A gripper went quiet as it was re-armed: the receiver brakes the arm again.
                session.fault('A gripper is set aside: the arm is held where the receiver stops it')
                self._hold_without_gripper()
                return
            record = session.cycle(action='disengage', target=None, started_at=started)
            self._record(record)
            if session.lifecycle.state == 'HOLD' and paused_by == 'fault':
                self._pausing, self._held_fault, self.fault = False, self.fault, None
                self.message = (
                    f'{self._receiver_name} · HOLD · HELD AFTER A FAULT: {self._held_fault}. The arms hold where the '
                    'receiver stopped them. Return (X) lowers them once their path is clear (move the table first); '
                    'H disables them (they go limp). Engage needs a new session.'
                )
            elif session.lifecycle.state == 'HOLD':
                self._pausing = False
                self.message = (
                    f'{self._receiver_name} · HOLD · PAUSED: {self._camera_dropped} dropped off USB and '
                    f'a late cycle stopped the arms ({self.fault}). They hold where the receiver stopped '
                    'them: Engage (T) follows again once the camera is back.'
                    if camera
                    else f'{self._receiver_name} · HOLD · PAUSED: a late command stopped the arms '
                    f'({self.fault}). They hold where the receiver stopped them: Engage (T) follows again.'
                    if paused_by == 'stall'
                    else f'{self._receiver_name} · HOLD · PAUSED: the receiver stopped the arms '
                    f'({self.fault}). They hold where it stopped them: Engage (T) follows again.'
                )
                cause = 'camera dropped' if camera else 'late command' if paused_by == 'stall' else 'speed trip'
                self._hold_reason = {'cause': cause, 'detail': self.message}
                self.fault = None
        except Exception as exc:
            self._record(session.last_cycle or {}, failure=str(exc))
            if self._held():  # The next cycle tries again; past PAUSE_ATTEMPTS the receiver holds it itself.
                if getattr(exc, 'reason', None) in WAIT_TO_REARM:
                    self.message = self._rearm_refused('PAUSED', exc.reason)
                return
            self._pausing = False
            self.message = (
                f'{self._receiver_name} FAULT · {self.fault} · The receiver stopped itself ({exc}). '
                'Stop the session and start it again.'
            )

    def _hold_without_gripper(self):
        """A gripper the receiver set aside (it stopped answering): the lifecycle holds no arm without it, only lowers
        it (teleop.lifecycle), so the receiver holds the arm on its other drives and the operator lowers it."""
        self._pausing = False
        self.message = (
            f'{self._receiver_name} FAULT · {self.fault} · {self._set_aside()}The receiver holds {self._the_arm} on '
            'the other drives; Helm cannot hold it without the gripper. Move the table out of its path, then press X '
            'to lower it to the reference without the gripper; H disables it (it goes limp).'
        )

    def _rearm_refused(self, state, reason):
        """What the operator reads while the receiver holds the arm and refuses to re-arm it (WAIT_TO_REARM): a drive
        that dropped out is named, as it cannot come back this session."""
        dropped = (self.harness.last or {}).get('hardware_dropped') if self.harness else None
        return f'{self._receiver_name} {state} · {self.fault} · ' + (
            f'{dropped}. The receiver holds the arm on the other drives and cannot re-arm it this session. '
            'Support the arm, then press H to disable it (it goes limp).'
            if dropped
            else f'The receiver holds the arm; waiting to re-arm it ({reason}). If it stays held, support '
            'the arm, then press H to disable it (it goes limp).'
        )

    def _set_aside(self):
        """The grippers the receiver set aside (they stopped answering; the arm is lowered without them), as the
        start of a sentence, or ''."""
        names = (((self.harness.last or {}).get('status') or {}).get('set_aside') or []) if self.harness else []
        if not names:
            return ''
        labels = ' and '.join(self.labels.get(name, name) for name in names)
        return f'{labels} stopped answering and {"is" if len(names) == 1 else "are"} set aside. '

    def helm_gone(self, reason):
        """Helm closed the channel or went silent (run_loop) without asking to stop; the loop lands and closes."""
        self._event('helm_gone', reason=reason)

    def land(self):
        """Before the session closes (closing the receiver cuts torque): lower an enabled arm to the reference
        (the lifecycle's shutdown, as X does), then disable it. True while there is an arm to lower."""
        self._pedal_closing = True
        self.pedals.invalidate(ended=True)
        if self.session is None:
            return False
        if not self.fault and self.session.lifecycle.state in ('HOLD', 'ENGAGING', 'TELEOP'):
            self._land = True
        lowering, lowerings = getattr(self, '_lowering', False), getattr(self, '_lowerings', 0)
        if self.fault and not lowering and lowerings < LOWERING_ATTEMPTS and self._held():
            # Stopped while the receiver holds the arm after a fault (or a pause takes it back there): lower it, as a
            # stop does from a hold, rather than closing the receiver with the arm held up (it would go limp there).
            self._pausing, self._lowering, self._lowerings = False, True, 0
        return self.landing

    def lowering_stalled(self, now):
        """While a stop waits to lower a faulted arm: True once the arm has not been lowering (its lifecycle is not
        in SHUTDOWN) for CLOSING_REARM_WAIT_S, so the loop closes the receiver rather than wait forever. An arm that
        is on its way down is never cut short."""
        session = self.session
        waiting = (
            bool(self.fault)
            and getattr(self, '_lowering', False)
            and session is not None
            and session.lifecycle.state != 'SHUTDOWN'
        )
        if not waiting:
            self._closing_wait_since = None
            return False
        since = getattr(self, '_closing_wait_since', None)
        if since is None:
            self._closing_wait_since = now
            return False
        if now - since < CLOSING_REARM_WAIT_S:
            return False
        self._lowering = False
        self.message = (
            f'{self._receiver_name} FAULT · {self.fault} · Stop: {self._the_arm} could not be re-armed for '
            f'lowering in {CLOSING_REARM_WAIT_S:g} s, so the receiver was closed and its torque cut where it was held.'
        )
        return True

    @property
    def landing(self):
        """Whether the loop is still lowering the arm, or returning the head to its rest, before it may close the
        receivers."""
        if self.session is None:
            return False
        head, loop = getattr(self, 'head', None), getattr(self, '_head_loop', None)
        head = (
            head is not None
            and not head.fault
            and (
                (loop is not None and loop.pending)  # Return (X), posted to its process, not yet taken.
                or head.state == 'SHUTDOWN'
                or getattr(head, 'returning', None) is not None
            )
        )
        if self.fault:
            return self._lowering or head
        return self._land or self.session.lifecycle.state == 'SHUTDOWN' or head

    @property
    def _receiver_name(self):
        if self.live_arm == 'both':
            return 'LIVE BOTH ARMS'
        return (
            f'LIVE {self.live_arm.upper()} ARM'
            if self.live_arm
            else 'SIMULATED MINERVA'
            if self.simulation
            else 'VIRTUAL RECEIVER'
        )

    @property
    def _the_arm(self):
        return 'the arms' if self.live_arm == 'both' else 'the arm'

    def _record(self, record, failure=None):
        entry = {k: record.get(k) for k in ('started_at', 'completed_at', 'accepted', 'action')}
        if self.collision_mode == 'disabled':
            from robot_platform.teleop.latency import trace_record

            entry.update(trace_record(record), **self._input_timing)
            self._pending_latency = entry
        if failure:
            entry['failure'] = failure
        if entry['started_at'] is not None and entry['completed_at'] is not None:
            duration = (entry['completed_at'] - entry['started_at']) * 1000
            self.slowest_ms = max(self.slowest_ms, duration)
            if duration > self.period_s * 1000:
                self.overruns += 1
        self.cycles.append({'started_at': entry['started_at'], 'completed_at': entry['completed_at']})

    def _flush_latency(self):
        entry, self._pending_latency = self._pending_latency, None
        if entry is not None and self._latency is not None and self._recorded < RECORDING_BYTES:
            encoded = json.dumps(entry, allow_nan=False) + '\n'
            try:
                self._latency.write(encoded)
            except RecordingError as exc:
                self._recording_error = str(exc)
                return
            self._count_recorded(len(encoded.encode('utf-8')))

    def _count_recorded(self, size):
        """Count bytes written to the session's record; the write that fills it says so, whichever file it went to (the
        cycle records filled it on 2026-12-20, and no event said the record had stopped)."""
        before, self._recorded = self._recorded, self._recorded + size
        if before < RECORDING_BYTES <= self._recorded:
            self._event('recording_full', bytes=self._recorded)

    def finish_cycle(self, started, scheduled, completed, skipped_slots=0):
        """Measure commands, prior trace write, tick/flush and UI construction on one clock.

        This runs after publish; it performs no I/O. The next tick persists it.
        The sender thread's pipe delivery and physical motor response are separate.
        """
        if self.collision_mode != 'disabled':
            return
        fields = dict(
            scheduled_at=scheduled,
            loop_completed_at=completed,
            full_loop_ms=(completed - started) * 1000,
            start_lateness_ms=max(0.0, (started - scheduled) * 1000),
            scheduled_deadline_miss=completed > scheduled + self.period_s,
            skipped_slots=skipped_slots,
        )
        if self._pending_latency is None:
            self._pending_latency = dict(started_at=started, operation=None, accepted=False)
        self._pending_latency.update(fields)
        self._loop_timings.append(fields['full_loop_ms'])
        self._loop_max_ms = max(self._loop_max_ms, fields['full_loop_ms'])
        self._loop_misses += fields['scheduled_deadline_miss']
        self._loop_skipped += skipped_slots

    # -- views ---------------------------------------------------------------


def _helm_gone(core, exc):
    gone = getattr(core, 'helm_gone', None)
    if gone is not None:
        gone(str(exc) or type(exc).__name__)


def run_loop(commands, views, core, *, silence_s=None):
    """Serve one session: keys and route edits arrive on `commands`, state leaves on `views`.

    The control loop only drops its latest state into a slot; a sender thread does
    the (possibly blocking) pipe writes, so a slow reader drops stale views
    instead of stalling a cycle.

    With `silence_s` (on the robot, helm.edge) Helm beats, and a session that hears nothing for that long
    ends as if Helm had closed it: a dropped tether leaves the channel open, so no end of stream comes.
    """
    clock = core.clock
    keys = []
    ready = threading.Condition()
    outbox = {'view': None, 'pose': None, 'replies': [], 'closing': False}
    cached_view = None
    published_status = None
    view_costs = deque()  # (when, cost) of the full views timed in the last VIEW_COST_MEMORY_S.
    next_view_at = None
    sent_at = None  # When the last view of either kind was queued.
    pose_at = None  # When the 3D views' pose last went, with a full view or alone.
    pose_view = getattr(core, 'pose_view', None)

    def sender():
        while True:
            with ready:
                ready.wait_for(
                    lambda: (
                        outbox['view'] is not None
                        or outbox['pose'] is not None
                        or outbox['replies']
                        or outbox['closing']
                    )
                )
                view, pose, replies = outbox['view'], outbox['pose'], outbox['replies']
                outbox['view'], outbox['pose'], outbox['replies'] = None, None, []
                finished = outbox['closing'] and view is None and pose is None and not replies
            if finished:
                return
            try:
                for reply in replies:
                    views.send(('reply', *reply))
                if view is not None:
                    views.send(('view', *view))
                if pose is not None:
                    views.send(('guide', *pose))
            except (OSError, EOFError, ValueError):
                return

    def queue_view(view, guide):
        with ready:
            outbox['view'] = (view, guide)
            ready.notify()

    def status_key(view):
        tuning = view.get('manual_tuning_ack') or {}
        # Compare immutable revision values, not a reference to a mutable payload.
        return (
            tuple(
                view.get(k)
                for k in ('phase', 'state', 'fault', 'recording_fault', 'message', 'receiver', 'input_error')
            )
            + (tuning.get('session_id'), tuning.get('revision'), view.get('manual_tuning_pending'))
            + tuple((view.get('pedals') or {}).get('actions', {}).get(p, {}).get('revision') for p in 'abc')
        )

    def publish(guide=True):
        nonlocal cached_view, published_status, sent_at, pose_at
        cached_view = core.view()
        cached_view['observed_at'] = sent_at = clock()
        published_status = status_key(cached_view)
        queue_view(cached_view, core.guide() if guide else None)
        if guide:
            pose_at = sent_at

    def publish_pose():
        nonlocal pose_at
        guide, head = pose_view()
        pose_at = clock()
        if guide is not None or head is not None:
            with ready:
                outbox['pose'] = (guide, head)
                ready.notify()

    def publish_status(status):
        nonlocal published_status, sent_at
        # Keep the last observed joint rows and timestamp; status and tuning ACKs
        # are current even when there is no time to rebuild observations.
        view = dict(cached_view or {}, **{k: v for k, v in status.items() if k not in ('joints', 'cycle_ms')})
        view['status_at'] = sent_at = clock()
        published_status = status_key(status)
        queue_view(view, None)

    def view_cost(now):
        while view_costs and view_costs[0][0] < now - VIEW_COST_MEMORY_S:
            view_costs.popleft()
        return max((cost for _, cost in view_costs), default=VIEW_COST_S)

    def publish_in_budget(deadline, changed):
        nonlocal next_view_at
        now = clock()
        if (changed or now >= next_view_at) and deadline - now >= view_cost(now) + 0.0005:
            publish()
            completed = clock()
            # An unforeseen spike remains in full-loop deadline accounting and raises the admission cost for
            # VIEW_COST_MEMORY_S, never for good. No command/recorder work is skipped.
            view_costs.append((completed, max(VIEW_COST_S, completed - now)))
            next_view_at = completed + 0.1

    def reply(request, error, result=None):
        with ready:
            outbox['replies'].append((request, error, result))
            ready.notify()

    thread = threading.Thread(target=sender, daemon=True, name='helm-teleop-sender')
    thread.start()
    closing = False  # Asked to stop, or Helm went away: lowering the arm before the receiver closes.
    tuning_request = None
    pedal_request = None  # At most one edge per control cycle; never queue rapid presses.
    listening = True
    try:
        publish(False)
        core.build()
        publish()
        direct = getattr(core, 'collision_mode', None) == 'disabled'
        if direct:
            from robot_platform.teleop.latency import next_scheduled_slot
        scheduled = clock()
        budget_views = direct and hasattr(core, 'status_view')
        next_view_at = scheduled + 0.1
        heard = clock()
        while True:
            started = clock()
            view_changed = False
            safety_key = False
            while listening:
                try:
                    if not commands.poll():
                        if silence_s is None or started - heard <= silence_s:
                            break
                        raise EOFError(f'Helm went silent for {silence_s:g} s')
                    message = commands.recv()
                    heard = clock()
                except (EOFError, OSError) as exc:
                    listening, message = False, ('stop',)  # Helm went away: stop and clean up.
                    if not closing:
                        _helm_gone(core, exc)
                if message[0] == 'beat':
                    continue  # Helm is still there.
                if message[0] == 'stop':
                    # Closing must never turn an already received immediate H
                    # into a return motion. Discard enabling keys, retain H.
                    keys[:] = ['H'] if 'H' in keys else []
                    if pedal_request is not None:
                        reply(pedal_request[0], 'Session stopping; pedal cancelled')
                        pedal_request = None
                    # Closing the receiver cuts torque: an enabled arm is lowered first (H still disables at once).
                    if not closing:
                        if not core.land():
                            return
                        closing = True
                    continue
                if message[0] == 'key':
                    key = message[1]
                    if key in ('H', 'X'):
                        # Immediate controls invalidate older queued enables/resumes.
                        keys[:] = ['H' if key == 'H' or 'H' in keys else 'X']
                        safety_key = True
                        if pedal_request is not None:
                            reply(pedal_request[0], 'H/X superseded the pedal edge')
                            pedal_request = None
                    elif not safety_key and not closing:
                        keys.append(key)
                elif message[0] == 'pedal':
                    view_changed = True
                    _, request, payload = message
                    if (
                        pedal_request is not None
                        and isinstance(payload, dict)
                        and payload.get('pedal') in ('b', 'c')
                        and isinstance(pedal_request[1], dict)
                        and pedal_request[1].get('pedal') == 'a'
                    ):
                        # Never put a pause/return behind an undispatched record edge.
                        # The record edge is rejected, not deferred until after motion.
                        reply(pedal_request[0], 'Motion pedal superseded the recording edge')
                        pedal_request = None
                    if closing or safety_key or keys or pedal_request is not None:
                        reply(request, 'Control transition already pending; pedal was not queued')
                    else:
                        pedal_request = (request, payload)
                elif message[0] == 'task':
                    view_changed = True
                    _, request, action = message
                    try:
                        if closing:
                            raise ValueError('The session is shutting down')
                        reply(request, None, core.task_action(action))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'policy_task':
                    view_changed = True
                    _, request, new_task = message
                    try:
                        if closing:
                            raise ValueError('The session is shutting down')
                        reply(request, None, core.set_policy_task(new_task))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'head_pose':
                    core.head_pose(message[1], message[2])  # Latest only; no reply, no view change.
                elif message[0] == 'hands':
                    core.headset_hands(message[1])  # Latest only; no reply, no view change.
                elif message[0] == 'agent':
                    view_changed = True
                    _, request, payload = message
                    try:
                        if closing:
                            raise ValueError('The session is shutting down')
                        reply(request, None, core.agent_command(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'head_look':
                    view_changed = True
                    _, request, payload = message
                    try:
                        reply(request, None, core.head_look(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'recording_task':
                    view_changed = True
                    _, request, payload = message
                    try:
                        reply(request, None, core.set_recording_task(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'steady':
                    view_changed = True
                    _, request, payload = message
                    try:
                        reply(request, None, core.set_steady(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'replay':
                    view_changed = True
                    _, request, payload = message
                    try:
                        reply(request, None, core.replay_control(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'grip_feedback':
                    view_changed = True
                    _, request, payload = message
                    try:
                        reply(request, None, core.set_grip_feedback(payload))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] in ('route', 'zero'):
                    view_changed = True
                    _, request, *arguments = message
                    try:
                        reply(request, None, (core.route if message[0] == 'route' else core.set_zero)(*arguments))
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'head_restart':
                    view_changed = True
                    _, request = message
                    try:
                        if closing:
                            raise ValueError('The session is shutting down')
                        reply(request, None, core.restart_head())
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
                elif message[0] == 'manual_tuning':
                    view_changed = True
                    _, request, payload = message
                    try:
                        if closing or tuning_request is not None:
                            raise ValueError('A tuning change or shutdown is already in progress')
                        core.queue_tuning(payload)
                        tuning_request = request
                    except Exception as exc:
                        reply(request, str(exc) or type(exc).__name__)
            key = keys.pop(0) if keys else None
            pedal_intent = None
            pedal_command = None
            if pedal_request is not None:
                try:
                    if key is not None:
                        raise ValueError('Keyboard action superseded the pedal edge')
                    pedal_intent = core.prepare_pedal(pedal_request[1])
                    action = pedal_intent['action']
                    if pedal_intent['pedal'] == 'a':
                        pedal_command = core.task_action(action)['id']
                    else:
                        key = {
                            'idle': 'I',
                            'enable': 'E',
                            'engage': 'T',
                            'pause': 'T',
                            'resume': 'T',
                            'take_over': 'O',
                            'hand_back': 'O',
                            'shutdown': 'X',
                        }[action]
                except Exception as exc:
                    if pedal_intent is not None:
                        core.finish_pedal(pedal_intent, error=str(exc))
                    reply(pedal_request[0], str(exc))
                    pedal_request = pedal_intent = None
            core.tick(key, started)
            if pedal_request is not None:
                result = core.finish_pedal(pedal_intent, command_id=pedal_command)
                reply(pedal_request[0], result.get('error'), result)
                pedal_request = None
            if tuning_request is not None and core._tuning_result is not None:
                error, result = core._tuning_result
                reply(tuning_request, error, result)
                tuning_request = None
            if budget_views:
                status = core.status_view()
                if (
                    key is not None
                    or view_changed
                    or status_key(status) != published_status
                    or sent_at is None
                    or clock() - sent_at >= STATUS_HEARTBEAT_S
                ):
                    publish_status(status)
                publish_in_budget(scheduled + core.period_s, view_changed)
                if (
                    pose_view is not None
                    and (pose_at is None or clock() - pose_at >= POSE_INTERVAL_S)
                    and scheduled + core.period_s - clock() >= POSE_COST_S
                ):
                    publish_pose()
            else:
                publish()
            completed = clock()
            if direct:
                next_start, skipped = next_scheduled_slot(scheduled, completed, core.period_s)
                core.finish_cycle(started, scheduled, completed, skipped)
            stalled = getattr(core, 'lowering_stalled', None)  # Cores without a faulted arm to lower have none.
            if closing and (not core.landing or (stalled is not None and stalled(completed))):
                return
            scheduled = next_start if direct else started + core.period_s
            remaining = scheduled - clock()
            if remaining > 0:
                time.sleep(remaining)
    except Exception as exc:
        core.fail(str(exc) or type(exc).__name__)
    finally:
        core.close()
        publish(False)
        with ready:
            outbox['closing'] = True
            ready.notify()
        thread.join(5)
        views.close()
        commands.close()


def _process_main(commands, views, bundle):
    from .head_only import HeadOnlyCore, head_only

    core = (HeadOnlyCore if head_only(bundle.get('receiver')) else TeleopCore)(bundle)
    core.scheduling['loop'] = prefer_responsive()
    run_loop(commands, views, core)

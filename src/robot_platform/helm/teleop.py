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
from .teleop_faults import _TeleopCoreFaultsMixin
from .teleop_setup import _TeleopCoreSetupMixin


from .teleop_tick import _TeleopCoreTickMixin


class TeleopCore(
    _TeleopCoreSetupMixin, _TeleopCoreTickMixin, _TeleopCoreFaultsMixin, _TeleopRecordingReplayMixin, _TeleopViewsMixin
):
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

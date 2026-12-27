"""Close, grip feedback, tuning queue, head loop, fault holding, and landing mixin for TeleopCore."""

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


class _TeleopCoreFaultsMixin:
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
        if entry is not None and self._latency is not None and self._recorded < _teleop_mod().RECORDING_BYTES:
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
        if before < _teleop_mod().RECORDING_BYTES <= self._recorded:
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

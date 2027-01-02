"""Per-cycle TeleopCore.tick / _tick execution mixin (extracted from helm.teleop)."""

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


class _TeleopCoreTickMixin:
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
        self._last_refusal = None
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
        if key and action is None and notice:
            self._last_refusal = notice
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

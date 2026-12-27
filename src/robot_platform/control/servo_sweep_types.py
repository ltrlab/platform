"""An attended live sweep that steps through servo settings joint by joint and measures the result.

For each joint in turn, with every other joint of the arm held at its reference
(hanging) pose at the profile's gains:
  1. Characterise: slow ramps out and back at the profile's gains, widening step by
     step toward the joint's usable range, holding at each end. Gives gravity and
     friction by angle (servo_analysis.torque_map).
  2. Stiffness x damping ratio: position steps and a short ramp at the reference
     for each rung of a stiffness ladder and each damping ratio (damping scales as
     sqrt(stiffness), times a multiplier). Low stiffness is tried only at the
     reference; a stiffness is held at the worst-gravity point only where the
     torque map says its sag stays within half the tracking bound.
  3. Speeds and braking at the chosen gains: trapezoidal moves at increasing
     speeds, then braking at increasing decelerations.
  4. Verify: the whole verified range at the chosen settings.

Every move is planned first and checked against the collision model along its
path (a pair that comes within the clearance and was not already that close at
the reference pose stops it). Each cycle the lead of a command over the measured
position is capped, and a guard abandons the task when any joint lags by more
than a share of its tracking bound (before the receiver's own fault), pushes too
hard or runs hot, or the collision check is not clear. The task's joint then
holds where it is at the profile's gains and returns to the reference, and the
sweep carries on with what the evidence allows.

The engine is pure: each cycle it takes the receiver rows recorded since the
last and returns the next command (a target and gains per joint). The loop that
owns the receiver (helm.tune) sends it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import math
import time

import numpy as np

from . import servo_analysis as analysis
from robot_platform.control.approach import (
    ARRIVAL_ZONE_RAD,
    COMMAND_HEADROOM,
    OVERSPEED_HEADROOM,
    command_step,
    end_margin,
    friction_feedforward,
    lead_toward,
    ramp_effort,
)
from robot_platform.control.gravity import gravity_effort
from robot_platform.control.guarded_config import CONTROL_LAW

DEFAULTS = {
    'characterize_speed': 0.15,
    'amplitudes': [0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.1, 1.5, 2.0],
    'hold_s': 0.6,
    'rest_s': 0.3,
    'kp_ladder': [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12],
    'damping': [1.0, 0.7, 1.4, 0.5, 0.35, 0.25],
    'step_fraction': 0.6,
    'grid_ramp_rad': 0.1,
    'grid_ramp_speed': 0.3,
    'speeds': [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0],
    'decelerations': [2.0, 4.0, 8.0, 16.0, 32.0],  # Speeds step up to each joint's cap (or speed_ceiling, opt-in).
    'acceleration': 8.0,  # Speed tests and the pass across the range speed up and slow down at this (rad/s2).
    'cruise_s': 0.3,
    'lead_fraction': 0.6,
    'guard_fraction': 0.75,
    'effort_fraction': 0.5,
    'temperature_c': 55.0,
    'clearance_m': 0.02,
    'path_step_rad': 0.02,
    'check_span_rad': 0.3,  # Verify mode: the out-and-back for friction, each way.
    # Headroom under the receiver's overspeed limit (its speed cap, 3 readings in a row): a joint overshoots the
    # speed it follows, and a stiff, lightly damped step peaks at about its size times its natural frequency.
    'speed_headroom': 0.8,  # Speeds (tested, verified, checked) at most this share of the cap.
    'max_step_rad': 0.03,  # Step tests no larger than this (J6 stepped 0.029 rad cleanly up to kp 24).
    # A setting whose torque ripples more than this at rest (std, Nm) buzzes: damping turns the drive's noisy speed
    # reading into torque (the J2s at kd 21-29 rippled 0.14-0.21 Nm and buzzed, J3 at kd 3.5 0.04; 2026-10-09).
    'ripple_nm': 0.1,
}
JOINT_KEYS = ('kp_ceiling', 'speed_ceiling', 'bound_ceiling')
PERIOD_S = 0.04
STALL_S = 3.0  # A joint that cannot follow its plan (or come to rest) for this long ends the task.
REST_BAND_RAD = 0.003  # At rest: the joint moved less than this over REST_S.
REST_S = 0.2
GAIN_RAMP_S = 0.3  # Stiffness and damping change over this long, never in one step.
CHECK_BUDGET_S = 0.01  # Collision queries per cycle; a path is checked over several cycles.
RETURNED_RAD = 0.01  # A return leaves a joint this close to its reference where it is.
CHUNK_ROWS = 256  # The recording keeps rows in chunks of about this many (a result brings one or two).
# Minerva Check's pass across a joint's range passes with lag up to this share of its tracking bound. The sweep
# sized the bound at twice its own lag, so half would leave a re-measurement no room (left J1 lagged 0.019 rad
# against 0.0195, 2026-10-09). It stays under the lead cap (lead_fraction, 0.6): lag pinned there is a joint the
# command had to wait for, which in teleop (held back the same way, lifecycle max_lead) trails the operator.
CHECK_LAG_SHARE = 0.55
# A gripper is not swept: it squeezes what it holds, at the stiffness its profile sets, and trails its command
# (the receiver lets it). Minerva Check only opens it from its swept min to its swept max and closes it again, its
# command moving at GRIPPER_TRAVEL_SPEED (rad/s) as teleop's does. It must cover GRIPPER_REACHED_SHARE of its
# swept travel each way, no later than GRIPPER_TRAVEL_S after its command got there: at its profile's stiffness a
# gripper rests short of a target by its friction over its stiffness (0.1 rad for 0.2 Nm at kp 2).
GRIPPER_TRAVEL_SPEED = 2.0
GRIPPER_TRAVEL_S = 8.0
GRIPPER_REACHED_SHARE = 0.95
# Back at its reference a gripper is closed at its stiffest gain for this long: at its profile's stiffness it rests
# friction over stiffness short (0.2 rad for the left one's 0.4 Nm at kp 2, 2026-10-09), past a live start's
# 0.1 rad gate; at kp 5 about 0.08 rad.
GRIPPER_CLOSE_S = 1.0


def sweep_settings(profile, motor):
    """The sweep block's defaults, then every joint entry matching `motor` in order."""
    block = profile.get('sweep') or {}
    merged = dict(DEFAULTS)
    merged.update(block.get('defaults') or {})
    for entry in block.get('joints') or []:
        if fnmatchcase(motor, entry['match']):
            merged.update({k: v for k, v in entry.items() if k != 'match'})
    return merged


def damping_for(kp, *, reference, multiplier):
    """Damping at stiffness `kp` with the reference pair's damping ratio times `multiplier`
    (a second-order joint's damping ratio goes as kd / sqrt(kp))."""
    kp_ref, kd_ref = reference
    return kd_ref * math.sqrt(kp / kp_ref) * multiplier


def sweep_profile(profile, motors, gains, *, sweep=None):
    """The teleop profile for a sweep session: each joint holds at `gains` ({motor: (hold_kp,
    hold_kd)}, the profile's or a saved calibration's) with its stiffness and damping ceilings
    raised to what the sweep may try. The swept joints (`sweep`, default all) also get their
    tracking bound and speed cap raised to bound_ceiling and speed_ceiling (loosened)."""
    from copy import deepcopy
    from robot_platform.control.guarded_config import motion_settings

    result = deepcopy(profile)
    overrides = []
    for motor in motors:
        settings = sweep_settings(profile, motor)
        kp_ref, kd_ref = gains[motor]
        ceiling = settings.get('kp_ceiling') or kp_ref
        kd_ceiling = damping_for(ceiling, reference=(kp_ref, kd_ref), multiplier=max(settings['damping']))
        entry = {
            'match': motor,
            'hold_kp': kp_ref,
            'hold_kd': kd_ref,
            'max_kp': max(ceiling, kp_ref),
            'max_kd': max(kd_ceiling, kd_ref),
        }
        if sweep is None or motor in sweep:
            try:
                motion = motion_settings(profile['motion'], motor)
            except ValueError:  # A partial profile: only the ceilings apply, as they are.
                if settings.get('speed_ceiling'):
                    entry['max_velocity'] = settings['speed_ceiling']
                if settings.get('bound_ceiling'):
                    entry['max_tracking_error'] = settings['bound_ceiling']
            else:
                bound, cap = loosened(motion, settings)
                if bound != motion['max_tracking_error']:
                    entry['max_tracking_error'] = bound
                if cap != motion['max_velocity']:
                    entry['max_velocity'] = cap
        overrides.append(entry)
    result['motion']['joints'] = list(result['motion']['joints']) + overrides
    return result


def loosened(motion, settings):
    """(tracking bound, speed cap) for a sweep session: the joint's bound_ceiling (its push, as the
    command's lead is capped at a share of it) and speed_ceiling, never lowered. Neither costs travel:
    near an end a joint slows on the receiver's braking curve, and the receiver checks its limits on
    feedback, so the stopping margin at each end is the approach floor's, whatever the bound or cap."""
    bound0, cap0 = motion['max_tracking_error'], motion['max_velocity']
    return max(bound0, settings.get('bound_ceiling') or bound0), max(cap0, settings.get('speed_ceiling') or cap0)


class Abort(Exception):
    """A guard abandoned the current task."""


class SweepStopped(Exception):
    """The operator asked the sweep to finish."""


@dataclass
class Segment:
    joint: str
    kind: str
    params: dict
    t0: float
    t1: float | None = None
    rows: np.ndarray | None = None


@dataclass
class JointReport:
    motor: str
    verified: dict = field(default_factory=lambda: {1: 0.0, -1: 0.0})
    events: list = field(default_factory=list)
    torque: dict | None = None
    grid: list = field(default_factory=list)
    holds: dict = field(default_factory=dict)
    speeds: list = field(default_factory=list)
    decelerations: list = field(default_factory=list)
    noise: dict | None = None
    verification: dict | None = None
    recommendation: dict | None = None
    check: dict | None = None
    jog: dict | None = None  # The head's jog: how far each end of the joint was reached, and the worst lag.
    status: str = 'pending'


# A receiver recorder row (rust/control_core/src/recorder.rs): t_ms; per joint the measured position, velocity and
# effort and the commanded position; then per joint the rest of the drive's command. Older receivers recorded the
# first block only.
MEASURED_FIELDS = ('position', 'velocity', 'effort', 'command')
COMMAND_FIELDS = ('command_velocity', 'command_effort', 'kp', 'kd')


def row_width(count):
    return 1 + (len(MEASURED_FIELDS) + len(COMMAND_FIELDS)) * count


def recorder_columns(names):
    """columns.json names for recorder rows of these joints, in receiver order."""
    return (
        ['t_ms']
        + [f'{name}.{field}' for name in names for field in MEASURED_FIELDS]
        + [f'{name}.{field}' for name in names for field in COMMAND_FIELDS]
    )


def full_rows(rows, count):
    """Recorder rows as a (n, row_width) array. A row from an older receiver, without the command block, gets NaN
    there: unknown, never zero."""
    rows = np.asarray(rows, dtype=float)
    width, short = row_width(count), 1 + len(MEASURED_FIELDS) * count
    if rows.size == 0:
        return np.empty((0, width))
    if rows.ndim != 2 or rows.shape[1] not in (width, short):
        raise ValueError(f'Recorder rows for {count} joints are {short} or {width} wide, not {rows.shape}')
    if rows.shape[1] == short:
        rows = np.hstack([rows, np.full((len(rows), width - short), np.nan)])
    return rows


class Recording:
    """The receiver's rows, a rolling window for segments and guards, optionally appended to a file."""

    def __init__(self, names, *, window_s=90.0, sink=None):
        self.names = list(names)
        self.width = row_width(len(self.names))
        self.window_ms = window_s * 1000
        self.chunks = deque()
        self.sink = sink  # A binary file: float32 rows.
        self.rows_total = self.dropped = 0
        self.last_t = None

    def add(self, rows, dropped=0):
        rows = full_rows(rows, len(self.names))
        self.dropped += int(dropped)
        if not len(rows):
            return rows
        if self.last_t is not None:
            rows = rows[rows[:, 0] > self.last_t]  # Never the same tick twice.
            if not len(rows):
                return rows
        # Each receiver result brings a row or two: kept one chunk each, a 90 s window held 11,000 chunks and
        # every lookup walked them all (right J1's sweep then missed the receiver's 80 ms verdict, 2026-09-29).
        if self.chunks and len(self.chunks[-1]) < CHUNK_ROWS:
            self.chunks[-1] = np.concatenate([self.chunks[-1], rows])
        else:
            self.chunks.append(rows)
        self.rows_total += len(rows)
        self.last_t = float(rows[-1, 0])
        while self.chunks and self.chunks[0][-1, 0] < self.last_t - self.window_ms:
            self.chunks.popleft()
        if self.sink is not None:
            self.sink.write(rows.astype(np.float32).tobytes())
        return rows

    def between(self, t0, t1):
        chunks = [chunk for chunk in self.chunks if chunk[-1, 0] >= t0 and chunk[0, 0] <= t1]
        if not chunks:
            return np.empty((0, self.width))
        rows = np.concatenate(chunks)
        return rows[(rows[:, 0] >= t0) & (rows[:, 0] <= t1)]


def result_rows(result, names):
    """A receiver result's recorder rows (full_rows), or one row from its status and feedback (the virtual
    harness, which steps once per request and keeps no record)."""
    recent = result.get('recent')
    if recent:
        if all(len(row) == row_width(len(names)) for row in recent):
            # The current receiver's rows, as they came: converting them every cycle cost the Jetson's 100 Hz
            # loop ~0.1 ms (qualification of 3bdae8f, 2026-10-15).
            return recent, result.get('recent_dropped', 0)
        return full_rows(recent, len(names)).tolist(), result.get('recent_dropped', 0)
    status, feedback = result.get('status') or {}, result.get('feedback') or []
    if not feedback or 'now_ms' not in status:
        return [], 0
    row = [float(status['now_ms'])]
    commands = status.get('joints') or [{}] * len(feedback)
    for sample, command in zip(feedback, commands):
        row += [sample['position'], sample['velocity'], sample['effort'], command.get('position', sample['position'])]
    for command in commands:
        row += [command.get(key, math.nan) for key in ('velocity', 'effort', 'kp', 'kd')]
    return [row], 0


class PathChecker:
    """Checks a planned move of one joint against the collision model, relative to the reference pose.

    Keep-out shells of neighbouring parts already touch at the reference; a pair
    counts only when it comes within the clearance and was not that close there.
    """

    def __init__(self, backend, joint_map, *, home, fixed, cad_limits, clearance_m, step_rad, scope='all'):
        from .guarded_config import to_cad

        self.backend, self.joint_map, self.home = backend, joint_map, dict(home)
        self.fixed, self.cad_limits, self.to_cad = dict(fixed), cad_limits, to_cad
        self.clearance, self.step, self.scope = clearance_m, step_rad, scope
        self.baseline = set(self._near(self.home))

    def _near(self, motors):
        positions = dict(self.fixed)
        positions.update(self.to_cad(self.joint_map, motors, self.cad_limits))
        result = self.backend.proximity(positions, threshold=self.clearance, scope=self.scope)
        return {tuple(sorted(pair['shapes'])): pair['distance_m'] for pair in result['near_pairs']}

    def samples(self, start, end):
        count = max(1, math.ceil(abs(end - start) / self.step))
        return [start + (end - start) * k / count for k in range(1, count + 1)]

    def near(self, motors):
        """The shape pairs within the clearance at a pose ({motor: rad})."""
        return set(self._near(motors))

    def check(self, motor, position):
        """None if the pose with `motor` at `position` (the rest at the reference) is clear, else why."""
        why = self.check_pose(dict(self.home, **{motor: position}))
        return None if why is None else f'{why} at {position:+.2f} rad'

    def check_pose(self, pose, *, baseline=frozenset()):
        """None if a whole pose ({motor: rad}) is clear, else why: no pair within the clearance that was not
        that close at the reference, nor in `baseline` (pairs already that close where a return starts)."""
        new = {pair: d for pair, d in self._near(pose).items() if pair not in self.baseline and pair not in baseline}
        if not new:
            return None
        pair, distance = min(new.items(), key=lambda item: item[1])
        return f'{pair[0]} within {distance * 1000:.0f} mm of {pair[1]}'

    def clear(self, motor, start, end):
        """(True, None) if the move stays clear, else (False, why), in one go (tests and tools)."""
        for position in self.samples(start, end):
            why = self.check(motor, position)
            if why:
                return False, why
        return True, None

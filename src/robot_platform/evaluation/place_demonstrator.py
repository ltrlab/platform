"""A scripted, closed-loop demonstration of the place task: the arm on the block's side of the bucket picks it up and
puts it in the bucket; the other arm stays where it started. No handoff.

It is the red-bird recordings' task as the operator does it (the user, 2026-12-21: whichever side of the table the
bird is on, that hand puts it in the bin). Both arms start at the raised pose those recordings start from, so a
simulated demonstration begins where a real one does. Everything else is the handoff demonstrator's
(evaluation.demonstrator): the reach-seeded solves, the straight-line moves, the clearance check of every move, the
pacing and the closed-loop holds. It plans from privileged simulation state and is never a learned policy.

The plan, for the picking arm: over the block, down to a pre-grasp behind it, onto it, close, lift, up to the carry
height, to a lead point beside the bucket, over the bucket, open, back out and home. A pick is one of the block's side
face pairs, the wrist housing's narrow or wide side down, at one of the handoff demonstrator's finger directions; a
drop is one of DROPS or a slide in from the picking arm's own side. The first pick whose moves clear, with the first
drop whose moves clear, is the plan.
"""

from __future__ import annotations

import json
import math

import numpy as np

from .operator_style import operator_fingers
from .demonstrator import (
    ABOVE_FINGER,
    ABOVE_PREGRASP,
    APPROACH,
    APPROACH_RISE,
    CLEARANCE,
    DROPS,
    GRIP_WAIT,
    LIFT,
    LIFT_FINGER,
    MIN_OPEN_MARGIN,
    OPEN_MARGIN,
    PACE_LEAD,
    PICK_FINGER,
    PICK_OPTIONS,
    SLOW,
    SPEED,
    SQUEEZE_RAD,
    JOINT_STEP,
    HandoffDemonstrator,
    PlanningError,
    Segment,
    _pose,
    across,
    direction,
    faces,
)

# Where both arms start: the arms' reported joint angles (CAD, rad, J1..J6) at the start of the red-bird recordings,
# as Helm read them on 2026-12-21 at the end of the operator's recorded path to that pose (calibration
# session-2026-12-21-pass3, st_up.json). The hands are then about 0.8 m up, either side of the table.
RECORDED_START = {
    'left': (0.4968, 0.6149, -1.5001, -0.6353, -0.7074, 1.0598),
    'right': (0.3365, -0.74, -1.6124, -1.0053, 0.5923, -0.8623),
}
# How the operator does it, from the real recordings (41 red-bird episodes of 2026-12-20..22, the gripper's pose by the
# model's FK of the recorded joints where it closes on the plush and where it lets go; calibration notes,
# first/realgrasp.json): the arm on the plush's side took it in 40 of 41; the fingers point 36-38 degrees down (25-54)
# and inward, toward the robot's midline (azimuth 224 for the left, 321 for the right: 270 is straight ahead); the
# wrist housing's wide side is down in 40 of 41 and J5 stays within 1 rad of where it starts (no roll over); the pads
# close 7-9 cm above the table, on the plush's upper part; and it is let go over the bin's near end, fingers still
# 27-34 degrees down. The plan tries that first and falls back to the handoff demonstrator's level grasp.
OPERATOR_AZIMUTH = {'left': 225.0, 'right': 320.0}  # Where it lets go, over the bin.
# The operator's grasp: the fingers as operator_style.operator_fingers gives them for where the block lies, turned and
# tilted by each of these (degrees) in turn. It is tried only on a face pair whose normal lies within OPERATOR_TURN of
# that direction: the jaws close across a pair of the stand-in's faces, as the level grasp's do.
OPERATOR_PICKS = (
    (0.0, 0.0),
    (0.0, -8.0),
    (0.0, 8.0),
    (-10.0, 0.0),
    (10.0, 0.0),
    (0.0, 16.0),
    (-10.0, 8.0),
    (10.0, 8.0),
)
OPERATOR_TURN = 25.0
# Close to the robot the operator's grasps lie at the edge of what the arm reaches: of the twelve nearest in the
# recordings (y -0.44 to -0.60) the model reaches every one with the jaws as they were, 8 with the jaws held level,
# the pre-grasp back along the fingers for 3, and a point straight above with the gripper turned the same for hardly
# any. The operator gets there by swinging the arm in from the start pose, the gripper turning as it comes. So does
# the plan's 'reach': the grasp is solved with the jaws free to roll about the fingers (kept within ABOVE_ROLL degrees
# of level; the operator's are within 16, but for two), the arm's joints run straight from the start pose to it, and
# the last of it comes down from a pose just above the grasp, kept only if the open jaws stay astride the block (the pads within
# REACH_ASTRIDE of the line through it along the fingers and never past it). It lifts back out the way it came.
# Tried after the grasp along the fingers, steeper tilts too.
ABOVE_ROLL = 25.0
REACH_FIRST_Y = (
    -0.56
)  # Nearer the robot than this (base-frame y), the reach is tried before the grasp along the fingers.
REACH_ASTRIDE, REACH_PAST = 0.015, 0.008
# The pose it comes down from: the pads this far above the grasp (the first within reach), the fingers this much
# steeper than at the grasp (degrees).
REACH_RISES, REACH_STEEPER = (0.07, 0.05, 0.035), (0.0, 10.0, 20.0, 30.0, -10.0)
# Carrying, the jaws may roll this far off level and no farther (degrees): rolled right over, the block slides out.
CARRY_ROLL = 45.0
ABOVE_PICKS = ((0.0, 0.0), (0.0, -8.0), (0.0, 8.0), (-10.0, 0.0), (10.0, 0.0), (0.0, -16.0), (-20.0, 0.0), (20.0, 0.0))
# The pads close this far below the block's top (never below its middle): the operator takes the plush by its upper
# part, and the tilted wrist then clears the table.
GRASP_BELOW_TOP = 0.02
# Let go with the pads this far inside the bin's near wall, the block's lowest point this far above its rim, the pads
# having come this far along their own level direction.
OPERATOR_DROP_INSIDE, OPERATOR_DROP_RIM, OPERATOR_DROP_LEAD = 0.055, 0.03, 0.10
OPERATOR_DROP_TILTS = (-30.0, -20.0, -40.0)
HOUSINGS = ('wide', 'narrow')  # The wrist housing's side toward the table at the pick, tried in this order.
# A slide in from the picking arm's own side of the bucket, fingers turned SIDE_TURN degrees from straight ahead toward
# the bucket: the pads come SIDE_LEAD back along the fingers' level direction, then straight in. After DROPS.
SIDE_TURN, SIDE_LEAD = 30.0, 0.10
SIDE_DROPS = (
    {'name': 'from its own side, fingers up', 'tilt': 20.0, 'clearance': 0.10},
    {'name': 'from its own side, fingers level', 'tilt': 0.0, 'clearance': 0.09},
    {'name': 'from its own side, fingers down', 'tilt': -30.0, 'clearance': 0.09},
)
PICKS_TRIED = 16  # Picks whose own moves clear, carried on to the drops, before the trial is given up.
DONE_WAIT = 2.0  # s held at the end, the block settling in the bucket.
# A block this near the bucket's line is within the other arm's reach too: where the arm on its side has no plan (close
# in, near the middle, the right could not get over it from its start pose), the other arm takes it.
EITHER_ARM = 0.15


class PlaceDemonstrator(HandoffDemonstrator):
    """`start`: {side: six CAD joint angles} both arms start from (default RECORDED_START). `wander` as the handoff
    demonstrator's. `operator_only` (the default): only the operator's grasp is planned, so every demonstration takes
    the block as the real recordings do and a start it cannot be taken from that way has no plan; without it, the
    handoff demonstrator's level grasp is the fallback (the wrist then rolls half a turn on its way down)."""

    name = 'place_demonstrator'

    def __init__(self, *, seed=0, restarts=8, wander=0.0, start=None, operator_only=True):
        super().__init__(seed=seed, restarts=restarts, one_start=True, wander=wander)
        self.operator_only = bool(operator_only)
        self.start = {side: tuple(float(v) for v in joints) for side, joints in (start or RECORDED_START).items()}
        self.side = None

    # -- planning --------------------------------------------------------------

    def _start_pose(self, context, grip, opened):
        """Both arms at `start` in motor coordinates, grippers open; a PlanningError where the receiver's range does
        not hold it."""
        q = np.array(context.home, dtype=float)
        for side, joints in self.start.items():
            for k, value in enumerate(joints, start=1):
                row = context.joint_map[f'{side}_arm_j{k}']
                i = self.names.index(row['actuator'])
                q[i] = (value - row['offset']) / row['scale']
                if not context.lower[i] - 1e-6 <= q[i] <= context.upper[i] + 1e-6:
                    raise PlanningError(f'the start pose puts {side} J{k} outside its range')
        for side in grip:
            q[grip[side]] = opened[side]
        return np.clip(q, context.lower, context.upper)

    def _drops(self, side, workcell=None, hang=0.0):
        """The ways to bring the block over the bucket, in order: the operator's (over the bin's near end, fingers
        down and inward, the block `hang` below the pads clearing the rim), then DROPS, then the slides in from
        `side`'s own side."""
        turn = -SIDE_TURN if side == 'left' else SIDE_TURN  # The left stands at +x: toward the bucket is toward -x.
        azimuth = PICK_FINGER[0] + turn
        back = -SIDE_LEAD * direction(azimuth, 0.0)
        operator = []
        if workcell is not None:
            # The bin's long axis toward the robot (+y of the base frame is toward it), from its yaw.
            c, s = math.cos(workcell.bucket_yaw), math.sin(workcell.bucket_yaw)
            axis = np.array([-s, c]) if c >= 0 else np.array([s, -c])
            inside = max(0.0, workcell.bucket_inner[1] / 2 - OPERATOR_DROP_INSIDE)
            for tilt in OPERATOR_DROP_TILTS:
                level = direction(OPERATOR_AZIMUTH[side], 0.0)
                operator.append(
                    {
                        'name': f'as the operator: over the near end, fingers {abs(tilt):.0f} degrees down',
                        'finger': (OPERATOR_AZIMUTH[side], tilt),
                        'offset': (float(axis[0] * inside), float(axis[1] * inside)),
                        'lead': (float(-OPERATOR_DROP_LEAD * level[0]), float(-OPERATOR_DROP_LEAD * level[1]), 0.0),
                        'clearance': float(hang + OPERATOR_DROP_RIM),
                    }
                )
        return (
            operator
            + list(DROPS)
            + [
                {
                    'name': drop['name'],
                    'finger': (azimuth, drop['tilt']),
                    'lead': (float(back[0]), float(back[1]), 0.0),
                    'clearance': drop['clearance'],
                }
                for drop in SIDE_DROPS
            ]
        )

    def reset(self, context):
        scene, ik = self._tools(context)
        workcell = context.workcell or scene.workcell
        names = list(context.joint_names)
        self.names, self.period = names, context.period_s
        self._joint_map = context.joint_map
        lead = getattr(context, 'lead', None)
        self.lead = np.full(len(names), PACE_LEAD) if lead is None else np.asarray(lead, dtype=float)
        index = {name: i for i, name in enumerate(names)}
        self.arms = {side: [index[f'{side}_arm_j{k}'] for k in range(1, 7)] for side in ('left', 'right')}
        grip = {side: index[f'{side}_gripper'] for side in ('left', 'right')}
        size, top = workcell.block, workcell.table_top
        widest = {side: self._widest(context, side) for side in grip}
        span = max(size[0], size[1])
        opened = {side: self._gripper(context, side, min(span + 2 * OPEN_MARGIN, widest[side])) for side in grip}

        def jaws(side, width):
            touching = self._gripper(context, side, width)
            return touching, touching + math.copysign(SQUEEZE_RAD, touching - opened[side])

        self._jaws = jaws
        self._open = {side: (opened[side], widest[side]) for side in grip}
        yaw = math.degrees(context.cube_start.get('yaw', 0.0))
        cube = np.array([context.cube_start['x'], context.cube_start['y'], top + workcell.cube_half])
        # The arm on the block's side of the bucket takes it (the base frame's +x is the robot's left).
        near = 'left' if cube[0] >= workcell.bucket_center[0] else 'right'
        sides = [near]
        if abs(cube[0] - workcell.bucket_center[0]) < EITHER_ARM:
            sides.append('right' if near == 'left' else 'left')
        key = (
            self._key,
            float(cube[0]),
            float(cube[1]),
            float(yaw),
            np.asarray(context.home, dtype=float).tobytes(),
            self.lead.tobytes(),
            ik.lower.tobytes(),
            ik.upper.tobytes(),
            float(context.period_s),
            json.dumps(self.start, sort_keys=True),
        )
        if key == self._planned:
            self._timeline(self.frames)
            self.bias = np.zeros(len(names))
            return None
        self._planned = None
        start = self._start_pose(context, grip, opened)
        self.notes = notes = []
        for side in sides:
            self.side = side
            if self._plan(context, key, start, side, cube, yaw, size, top, workcell, grip, opened, notes):
                return None
        self.side = near
        reasons = '; '.join(list(dict.fromkeys(notes))[:12])
        raise PlanningError(
            f'no plan has the {near} arm put the block at {np.round(cube, 3).tolist()} in the bucket ({reasons})'
        )

    def _plan(self, context, key, start, side, cube, yaw, size, top, workcell, grip, opened, notes):
        """Plan the task for `side`: the first pick whose moves clear, with the first drop whose moves clear. True
        once the plan is set; False where there is none (`notes` says why)."""
        names = self.names
        idle = [(grip[other], opened[other], opened[other]) for other in grip if other != side]
        cleared = 0
        for pick in self._picks(start, side, cube, yaw, size, grip, opened, notes):
            head, after, grasp = pick
            self._stops = [*grasp['stops'], *idle]
            self._timeline(head)
            label, distance, robot, other = min(self.plan_clearance(), key=lambda move: move[1])
            if distance <= CLEARANCE:
                notes.append(f'pick: {label}: {robot} comes {distance * 1000:.1f} mm from {other}')
                continue
            cleared += 1
            for drop in self._drops(side, workcell, grasp['hang_m']):
                try:
                    tail = self._place(after, start, side, cube, top, workcell, grip, opened, drop)
                except PlanningError as exc:
                    notes.append(f'drop {drop["name"]}: {exc}')
                    continue
                self._timeline(tail)
                label, distance, robot, other = min(self.plan_clearance(), key=lambda move: move[1])
                if distance <= CLEARANCE:
                    notes.append(f'drop {drop["name"]}: {label}: {robot} comes {distance * 1000:.1f} mm from {other}')
                    continue
                self._timeline(head + tail)
                self.ready, self.drop = start, drop
                self.grasp = {key_: value for key_, value in grasp.items() if key_ != 'stops'}
                self.bias = np.zeros(len(names))
                self._planned = key
                self._wander(context)
                return True
            if cleared >= PICKS_TRIED:
                break
        return False

    def _picks(self, start, side, cube, yaw, size, grip, opened, notes):
        """Each way `side` can take the block, as (the segments from the start pose until it has lifted it, the joints
        there, the grasp): the block's face pairs its jaws open across, each housing side, each finger direction."""
        gap = self._gripper_gap(side, opened[side])
        takeable = [face for face in faces(yaw) if gap >= across(size, yaw, face)[1] + 2 * MIN_OPEN_MARGIN]
        if not takeable:
            notes.append(f"pick: the {side} gripper's jaws do not open across the block")
        # Which of the block's face normals the fingers follow: the one nearest the operator's inward direction first.
        wanted_azimuth, wanted_tilt = operator_fingers(side, float(cube[1]))
        inward = wanted_azimuth - PICK_FINGER[0]
        takeable.sort(key=lambda face: abs(face - inward))
        rise = max(0.0, size[2] / 2 - GRASP_BELOW_TOP)  # The pads' height above the block's middle.
        hold = cube + [0.0, 0.0, rise]
        for housing in HOUSINGS:
            for face in takeable:
                # The operator's grasp where this face pair lets the fingers point as the operator's do, then the
                # level grasp along the face's normal.
                styles = [] if self.operator_only else [('level', option) for option in PICK_OPTIONS]
                if abs(face - inward) <= OPERATOR_TURN:
                    above_styles = (
                        [('above', (inward - face + turn, wanted_tilt + tilt)) for turn, tilt in ABOVE_PICKS]
                        if housing == HOUSINGS[0]  # Its jaws roll free: the housing's side is the solve's own.
                        else []
                    )
                    along = [('operator', (inward - face + turn, wanted_tilt + tilt)) for turn, tilt in OPERATOR_PICKS]
                    # Close in, the reach is what works (and what the operator does): it goes first there.
                    close = float(cube[1]) > REACH_FIRST_Y
                    styles = (above_styles + along if close else along + above_styles) + styles
                for style, (turn, tilt) in styles:
                    azimuth = PICK_FINGER[0] + face + turn
                    pick = direction(azimuth, tilt)
                    above = pick if style == 'operator' else direction(azimuth, ABOVE_FINGER[1])
                    grip_point = cube if style == 'level' else hold
                    pregrasp = grip_point - APPROACH * pick + [0.0, 0.0, APPROACH_RISE]
                    q, frames = start.copy(), []
                    lift_back = None
                    if style == 'above':
                        picked = self._from_above(start, side, grip_point, pick, notes)
                        if picked is None:
                            continue
                        (*frames, lift_back), jaws_axis = picked
                        q = frames[-1].target.copy()
                    try:
                        # The operator comes down from the raised start straight to the pre-grasp; the level grasp
                        # comes over it first, fingers less tilted (the steeper tilt only reaches near the table).
                        over = (
                            []
                            if style == 'operator'
                            else [(pregrasp + [0.0, 0.0, ABOVE_PREGRASP], above, 'above the block', False)]
                        )
                        for position, finger, label, slow in (
                            ()
                            if style == 'above'
                            else (
                                *over,
                                (pregrasp, pick, 'pre-grasp', style != 'operator'),
                                (grip_point, pick, 'grasp', True),
                            )
                        ):
                            frames.append(
                                self._move(q, {side: _pose(position, finger, housing)}, f'{side} {label}', slow=slow)
                            )
                            q = frames[-1].target.copy()
                        pair, width = across(size, yaw, face)
                        touching, closed = self._jaws(side, width)
                        frames.append(Segment('hold', q.copy(), arm=side, label=f'{side} on the block'))
                        q[grip[side]] = closed
                        frames.append(Segment('grip', q.copy(), arm=side, label=f'{side} closes', duration=GRIP_WAIT))
                        # The operator lifts with the fingers as they took it; the level grasp levels out.
                        lift = (
                            direction(azimuth - PICK_FINGER[0] + LIFT_FINGER[0], LIFT_FINGER[1])
                            if style == 'level'
                            else pick
                        )
                        if lift_back is not None:
                            # Back out the way it reached in, the jaws closed: the path's joints, the gripper's now.
                            closing_at = q[grip[side]]
                            path = [point.copy() for point in lift_back.path]
                            for point in path:
                                point[grip[side]] = closing_at
                            frames.append(
                                Segment('move', path[-1].copy(), arm=side, label=lift_back.label, path=path, slow=True)
                            )
                        else:
                            frames.append(
                                self._move(
                                    q,
                                    {side: _pose(grip_point + [0.0, 0.0, LIFT], lift, housing)},
                                    f'{side} lifts',
                                    slow=True,
                                )
                            )
                    except PlanningError as exc:
                        notes.append(f'pick ({housing} side down): {exc}')
                        continue
                    grasp = {
                        'arm': side,
                        'faces': pair,
                        'width_m': float(width),
                        'height_m': float(size[2]),
                        'finger_azimuth_deg': float(azimuth),
                        'finger_tilt_deg': float(tilt),
                        'housing': housing if style != 'above' else self._ik_housing(side, q),
                        'style': style,
                        # How far the block's lowest point hangs below the pads.
                        'hang_m': float(size[2] / 2 + (grip_point[2] - cube[2])),
                        'stops': [(grip[side], touching, opened[side])],
                    }
                    yield frames, frames[-1].target.copy(), grasp

    def _from_above(self, start, side, grip_point, pick, notes):
        """The reach that swings `side` in from the start pose onto `grip_point` with its fingers along `pick`, the
        jaws free to roll about them: ([reach, grasp, the lift back out], the jaws' axis at the grasp), or None where
        the arm cannot or the open jaws would not stay astride the block (`notes` says why)."""
        label = f'{side} reaches'
        try:
            reached = self._solve(side, grip_point, pick, None, start, label)
        except PlanningError as exc:
            notes.append(f'pick (reach): {exc}')
            return None
        point, finger, jaws_axis = self._ik.frame(side, reached)
        roll = math.degrees(math.asin(max(-1.0, min(1.0, float(jaws_axis[2])))))
        if abs(roll) > ABOVE_ROLL:
            notes.append(f'pick (reach): the jaws would close {roll:.0f} degrees off level')
            return None
        # Straight from the start pose the open jaws sweep sideways into the block (66 to 80 mm off its line over the
        # last 10 cm, planning the near starts). So the arm first swings to a pose just above the grasp, solved from the
        # grasp itself with the fingers pointing the same way or more steeply down, and comes down from there.
        azimuth = math.degrees(math.atan2(float(pick[1]), float(pick[0])))
        tilt = math.degrees(math.asin(max(-1.0, min(1.0, float(pick[2])))))
        why = 'no pose above the grasp is within reach'
        for rise in REACH_RISES:
            for steeper in REACH_STEEPER:
                over = self._ik.solve_pose(
                    side,
                    point + [0.0, 0.0, rise],
                    direction(azimuth, max(-85.0, tilt - steeper)),
                    None,
                    seed=reached,
                    iterations=200,
                    signed=False,
                )
                if not over['ok']:
                    continue
                via = reached.copy()
                via[self.arms[side]] = over['q'][self.arms[side]]
                steps = max(2, math.ceil(float(np.abs(reached - via).max()) / JOINT_STEP))
                down = [via + (reached - via) * k / steps for k in range(steps + 1)]
                offset = np.array([self._ik.frame(side, q)[0] for q in down]) - point
                astride = float(np.abs(offset @ jaws_axis).max())
                past = float((offset @ finger).max())
                if astride > REACH_ASTRIDE or past > REACH_PAST:
                    why = (
                        f"coming down, the jaws come {astride * 1000:.0f} mm off the block's line, "
                        f'{max(past, 0.0) * 1000:.0f} mm past it'
                    )
                    continue
                swing = self._move(start, {side: via}, f'{side} pre-grasp')
                grasp = Segment('move', reached.copy(), arm=side, label=f'{side} grasp', path=down, slow=True)
                lift = Segment('move', via.copy(), arm=side, label=f'{side} lifts', path=down[::-1], slow=True)
                return [swing, grasp, lift], jaws_axis
        notes.append(f'pick (reach): {why}')
        return None

    def _place(self, q, start, side, cube, top, workcell, grip, opened, drop):
        """The segments that carry the lifted block over the bucket one of the drops' ways, let it go, and take the arm
        back to where it started."""
        q = q.copy()
        frames = []
        housing = self._ik_housing(side, q)

        def add(segment):
            nonlocal q
            frames.append(segment)
            q = segment.target.copy()

        finger = direction(*drop['finger'])
        offset = drop.get('offset', (0.0, 0.0))
        above = np.array(
            [
                workcell.bucket_center[0] + offset[0],
                workcell.bucket_center[1] + offset[1],
                top + workcell.bucket_height + drop['clearance'],
            ]
        )
        lead = above + list(drop['lead'])
        # Straight up to the carry's height first, turning to the drop's fingers: lower, the wrist sweeps the bucket.
        for position, label, slow in (
            ([cube[0], cube[1], lead[2]], 'raises', False),
            (lead, 'carries', False),
            (above, 'over the bucket', True),
        ):
            try:
                move = self._move(q, {side: _pose(position, finger, housing)}, f'{side} {label}', slow=slow)
            except PlanningError:
                if label != 'raises':
                    raise
                continue  # From the edge of its reach it cannot rise in place: straight to the lead point.
            if not move.cartesian:
                # Interpolating its joints, the wrist may roll the jaws far off level on the way (82 degrees, carrying
                # from the table's right edge): rolled over, the block slides out of them.
                roll = max(
                    abs(math.degrees(math.asin(max(-1.0, min(1.0, float(self._ik.frame(side, point)[2][2]))))))
                    for point in move.path
                )
                if roll > CARRY_ROLL:
                    raise PlanningError(f'the {side} arm would roll the block {roll:.0f} degrees while it {label}')
            add(move)
        frames.append(Segment('hold', q.copy(), arm=side, label=f'{side} holds over the bucket'))
        q[grip[side]] = opened[side]
        frames.append(Segment('grip', q.copy(), arm=side, label=f'{side} lets go', duration=GRIP_WAIT))
        add(self._move(q, {side: _pose(lead, finger, housing)}, f'{side} backs out', slow=True))
        home = q.copy()
        home[self.arms[side]] = start[self.arms[side]]
        add(self._move(q, {side: home}, f'{side} returns'))
        frames.append(Segment('grip', q.copy(), label='done', duration=DONE_WAIT))
        return frames

    def _ik_housing(self, side, q):
        """Which side of the wrist housing is toward the table at `q`: the one the pick was planned with, read back
        from the jaw axis (level_closing's sign), so the carry keeps it and the wrist does not roll over on the way."""
        _, finger, closing = self._ik.frame(side, q)
        level = np.cross(finger, [0.0, 0.0, 1.0])
        return 'narrow' if float(np.dot(closing, level)) >= 0 else 'wide'

    def describe(self):
        return {
            'kind': 'scripted closed-loop place demonstration, no handoff (privileged block start and workcell)',
            'picking_arm': self.side,
            'rule': "the arm on the block's side of the bucket picks and places (the other arm, for a block within "
            f"{EITHER_ARM} m of the bucket's line that the near arm cannot plan); the idle arm holds its start pose",
            'start_cad_rad': {side: list(joints) for side, joints in self.start.items()},
            'pick_finger_deg': list(PICK_FINGER),
            'speed_rad_s': SPEED,
            'approach_rad_s': SLOW,
            'squeeze_rad': SQUEEZE_RAD,
            'drops': [drop['name'] for drop in self._drops(self.side or 'left')],
            'operator_style': {'azimuth_deg': dict(OPERATOR_AZIMUTH), 'picks_deg': [list(o) for o in OPERATOR_PICKS]},
            'wander_rad': self.wander,
            'operator_only': self.operator_only,
            'planned_drop': None if self.drop is None else json.loads(json.dumps(self.drop)),
            'planned_grasp': None if self.grasp is None else json.loads(json.dumps(self.grasp)),
        }


def place_demonstrator():
    return PlaceDemonstrator()

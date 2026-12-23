"""An AI agent's moves as the teleop loop's target, in place of the leaders (Helm's Agent input).

An agent drives Minerva through Helm's MCP endpoint (helm.agent). Helm checks each move before it reaches the loop
(helm.agent.AgentPlanner: every goal inside the joint's usable range, under the agent's speed, and the path clear of the
collision model's keep-out shapes) and hands it over as a goal for some of the receiver's motors and a duration. This
side follows it:

- IDLE, HOLD: the target is where the arms are. A move is refused.
- ENGAGING: the pose taken as Engage began, held: Engage aligns to where the arms already are, so it moves nothing.
- TELEOP: the move in progress, from where the arms were commanded when it arrived to its goal on a minimum-jerk
  profile over its duration, then its goal, held. With no move, the pose Engage aligned to. A new move starts from
  where the one before it has got to, so a change of mind is never a step; `stop` ends a move where it has got to.
  A path is one move through several waypoints without stopping at them: straight joint lines between the waypoints,
  the whole path on one profile that speeds up smoothly, cruises and slows down smoothly, so the arms start and stop
  once.
- Anything else: no target. A move in progress is dropped, and the next Engage aligns anew from where the arms are.

The agent asks for Engage (only from HOLD: the operator has enabled the motors) and Hold (only while engaged) as the
headset's B/Y asks for Hold: never Idle, Enable or Disable. The loop sees an ordinary target: every move still goes
through the lifecycle (alignment, speed limits) and the receiver's limits, and the operator's Hold, Return, Disable and
the foot switch stay in charge.
"""

import bisect
import math

HELD = ('IDLE', 'HOLD')
ENGAGED = ('ENGAGING', 'TELEOP')
# The agent's moves stay well under the receiver's speeds: a joint's peak speed is at most this share of its receiver
# cap (the derived report's receiver_cap), and an arm joint's never over AGENT_MAX_RAD_S (a gripper's motor turns
# several times from open to closed, at the share of its own cap).
SPEED_SHARE = 0.5
AGENT_MAX_RAD_S = 0.4
MIN_DURATION_S, MAX_DURATION_S = 0.3, 30.0
MAX_PATH_POINTS = 600  # The most waypoints one path has.
MAX_PATH_DURATION_S = 90.0
# The most a joint turns between two waypoints of a path: a path is given finely, so the straight joint lines between
# its waypoints stay close to the curve it was planned on and its corners are small.
MAX_PATH_SEGMENT_RAD = 0.3
PATH_RAMP_S = 0.8  # How long a path takes to reach its cruising speed, and to stop from it.
PEAK = 1.875  # A minimum-jerk move's peak speed over its mean speed.
SPEED_SLACK = 1.02  # Rounding room when the loop checks a move Helm already timed.
LOOK_PERIOD_S = 0.02  # How often a held look is handed to the head (helm.head_teleop forgets one after a while).


def min_jerk(s):
    """The share of a minimum-jerk move done at `s` (0..1) of its duration."""
    s = min(1.0, max(0.0, s))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def joint_speeds(report, names):
    """{motor: the agent's speed limit (rad/s)} for `names`, from the derived report."""
    rows = {row['motor']: row for row in report}
    speeds = {}
    for name in names:
        row = rows.get(name, {})
        cap = row.get('receiver_cap')
        if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
            raise ValueError(f'{name} has no receiver speed cap')
        gripper = row.get('opens') in (-1, 1)
        speeds[name] = SPEED_SHARE * float(cap) if gripper else min(AGENT_MAX_RAD_S, SPEED_SHARE * float(cap))
    return speeds


def shortest_duration(start, goal, speeds):
    """The shortest minimum-jerk duration from `start` to `goal` ({motor: rad}) under `speeds`."""
    return max(
        [MIN_DURATION_S] + [PEAK * abs(goal[name] - start[name]) / speeds[name] for name in goal if name in start]
    )


def path_lengths(start, points, speeds):
    """The cumulative length of a path from `start` through `points` ([{motor: rad}]), one value per waypoint, in
    seconds at the agent's speeds: a segment is as long as its slowest joint takes at its speed limit, so a path
    traversed at one unit of length a second keeps every joint at or under its limit."""
    lengths, last, total = [], start, 0.0
    for point in points:
        total += max(abs(point[name] - last[name]) / speeds[name] for name in point)
        lengths.append(total)
        last = point
    return lengths


def path_share(elapsed, duration):
    """The share of a path done `elapsed` s into its `duration`: its speed rises smoothly over PATH_RAMP_S (half the
    duration, if that is less), stays at its cruise, and falls the same way; the cruise is 1 / (duration - ramp)."""
    if elapsed <= 0.0:
        return 0.0
    if elapsed >= duration:
        return 1.0
    ramp = min(PATH_RAMP_S, duration / 2.0)
    cruise = 1.0 / (duration - ramp)

    def risen(t):  # The share done t s into a ramp: the integral of cruise * (3x^2 - 2x^3), x = t / ramp.
        x = t / ramp
        return cruise * ramp * (x**3 - x**4 / 2.0)

    if elapsed < ramp:
        return risen(elapsed)
    if elapsed > duration - ramp:
        return 1.0 - risen(duration - elapsed)
    return cruise * (elapsed - ramp / 2.0)


def shortest_path_time(length):
    """The shortest duration of a path of `length` (path_lengths' total): its cruise then runs at the speed limit."""
    return max(MIN_DURATION_S, length + min(length, PATH_RAMP_S))


def shortest_path_duration(start, points, speeds):
    """The shortest duration of a path from `start` through `points` under `speeds`."""
    return shortest_path_time(path_lengths(start, points, speeds)[-1])


def validate_request(payload):
    """Helm's agent request: {'kind': 'agent'}."""
    if not isinstance(payload, dict) or set(payload) - {'kind'} or payload.get('kind', 'agent') != 'agent':
        raise ValueError('An agent session takes no options')
    return {'kind': 'agent'}


class AgentSource:
    """`names`: the receiver's motors in order; `report`: the derived receiver's per-joint report (usable ranges and
    speed caps)."""

    def __init__(self, names, report):
        self.names = tuple(names)
        rows = {row['motor']: row for row in report}
        missing = [name for name in self.names if name not in rows]
        if missing:
            raise ValueError(f'The report has no {", ".join(missing)}')
        self.usable = {name: tuple(float(v) for v in rows[name]['usable']) for name in self.names}
        self.speeds = joint_speeds(report, self.names)
        self.aligned = None  # ENGAGING/TELEOP: the pose Engage aligned to, {motor: position}.
        self.current = None  # The last target given while following, {motor: position}.
        self.move = None  # {'id', 'start', 'goal', 'at', 'duration_s'}: the move being followed.
        self.finished = None  # The last move that reached its goal or was stopped: {'id', 'reached', 'at'}.
        self.wanted = None  # 'engage' or 'disengage', asked for by the agent, taken by the next cycle.
        self.look = None  # (yaw, pitch): where the agent last aimed the head (neck CAD angles, rad).
        self._looked = None
        self.moves = self.refused = self.sequence = 0
        self.last_error = None
        self._state = None
        self._ids = 0

    # -- Helm's side (the loop's message handler) ------------------------------------------

    def command(self, request, state, now):
        """One agent request, as Helm sent it: {'op': 'move', 'goal': {motor: rad}, 'duration_s': s}, {'op': 'path',
        'points': [{motor: rad}, ...], 'duration_s': s} (every point names the same motors), {'op': 'stop'},
        {'op': 'engage'}, {'op': 'hold'} or {'op': 'look', 'yaw': rad, 'pitch': rad}. Returns what it did; a request
        that cannot be followed raises ValueError and changes nothing."""
        if not isinstance(request, dict):
            raise ValueError('An agent request is an object')
        op = request.get('op')
        if op == 'move':
            return self._move(request, state, now)
        if op == 'path':
            return self._path(request, state, now)
        if op == 'stop':
            return self._stop(now)
        if op == 'engage':
            if set(request) != {'op'}:
                raise ValueError('Engage takes no options')
            if state != 'HOLD':
                raise ValueError(
                    f'Engage from Hold only (now {state}): the operator enables the motors (Idle I, then Enable E)'
                )
            self.wanted = 'engage'
            return {'asked': 'engage'}
        if op == 'hold':
            if set(request) != {'op'}:
                raise ValueError('Hold takes no options')
            if state not in ENGAGED:
                raise ValueError(f'The arms are not engaged (now {state})')
            self.wanted = 'disengage'
            return {'asked': 'hold'}
        if op == 'look':
            if set(request) != {'op', 'yaw', 'pitch'}:
                raise ValueError('A look is yaw and pitch')
            yaw, pitch = request['yaw'], request['pitch']
            if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > math.pi for v in (yaw, pitch)):
                raise ValueError('A look is finite yaw and pitch within a half turn')
            self.look = (float(yaw), float(pitch))
            self._looked = None
            return {'look': list(self.look)}
        raise ValueError('An agent request is move, path, stop, engage, hold or look')

    def _move(self, request, state, now):
        if set(request) != {'op', 'goal', 'duration_s'}:
            raise ValueError('A move is a goal and a duration')
        if state != 'TELEOP' or (self.current is None and self.aligned is None):
            self.refused += 1
            raise ValueError(f'The arms move only while engaged and following (now {state}): Engage first')
        goal, duration = request['goal'], request['duration_s']
        if not isinstance(goal, dict) or not goal:
            raise ValueError('A move names at least one motor')
        unknown = sorted(set(goal) - set(self.names))
        if unknown:
            raise ValueError(f'This receiver has no {", ".join(map(str, unknown))}')
        for name, value in goal.items():
            low, high = self.usable[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} goal {value!r} is outside its usable range [{low:.3f}, {high:.3f}]')
        if type(duration) not in (int, float) or not math.isfinite(duration):
            raise ValueError('A move takes a finite duration')
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            raise ValueError(f'A move takes {MIN_DURATION_S:g} to {MAX_DURATION_S:g} s')
        start = self.position(now)
        # Helm timed it; the loop checks it again from where the arms are commanded now.
        fastest = shortest_duration(start, goal, self.speeds)
        if duration * SPEED_SLACK < fastest:
            raise ValueError(f'Too fast: this move takes at least {fastest:.2f} s at the agent speed')
        self._ids += 1
        if self.move is not None:
            self.finished = {'id': self.move['id'], 'reached': False, 'at': now}
        self.move = {
            'id': self._ids,
            'start': dict(start),
            'goal': {name: float(goal[name]) for name in goal},
            'at': float(now),
            'duration_s': float(duration),
        }
        self.moves += 1
        return {'move': self._ids, 'duration_s': float(duration)}

    def _path(self, request, state, now):
        if set(request) != {'op', 'points', 'duration_s'}:
            raise ValueError('A path is its points and a duration')
        if state != 'TELEOP' or (self.current is None and self.aligned is None):
            self.refused += 1
            raise ValueError(f'The arms move only while engaged and following (now {state}): Engage first')
        points, duration = request['points'], request['duration_s']
        if not isinstance(points, list) or not points or len(points) > MAX_PATH_POINTS:
            raise ValueError(f'A path is 1 to {MAX_PATH_POINTS} points')
        if not all(isinstance(point, dict) and point for point in points):
            raise ValueError('A path point names at least one motor')
        motors = set(points[0])
        unknown = sorted(motors - set(self.names))
        if unknown:
            raise ValueError(f'This receiver has no {", ".join(map(str, unknown))}')
        start = self.position(now)
        last = start
        for index, point in enumerate(points):
            if set(point) != motors:
                raise ValueError('Every point of a path names the same motors')
            for name, value in point.items():
                low, high = self.usable[name]
                if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(
                        f'{name} at point {index} ({value!r}) is outside its usable range [{low:.3f}, {high:.3f}]'
                    )
                if abs(value - last[name]) > MAX_PATH_SEGMENT_RAD:
                    raise ValueError(
                        f'{name} turns {abs(value - last[name]):.2f} rad to point {index}: a path turns a joint at '
                        f'most {MAX_PATH_SEGMENT_RAD:g} rad between waypoints'
                    )
            last = point
        if type(duration) not in (int, float) or not math.isfinite(duration):
            raise ValueError('A path takes a finite duration')
        if not MIN_DURATION_S <= duration <= MAX_PATH_DURATION_S:
            raise ValueError(f'A path takes {MIN_DURATION_S:g} to {MAX_PATH_DURATION_S:g} s')
        lengths = path_lengths(start, points, self.speeds)
        fastest = shortest_path_time(lengths[-1])
        if duration * SPEED_SLACK < fastest:
            raise ValueError(f'Too fast: this path takes at least {fastest:.2f} s at the agent speed')
        self._ids += 1
        if self.move is not None:
            self.finished = {'id': self.move['id'], 'reached': False, 'at': now}
        self.move = {
            'id': self._ids,
            'start': {name: start[name] for name in motors},
            'goal': {name: float(points[-1][name]) for name in motors},
            'at': float(now),
            'duration_s': float(duration),
            'points': [{name: float(point[name]) for name in motors} for point in points],
            'lengths': lengths,
        }
        self.moves += 1
        return {'move': self._ids, 'duration_s': float(duration), 'points': len(points)}

    def _stop(self, now):
        if self.move is None:
            return {'stopped': None}
        stopped = self.move['id']
        self.current = self.position(now)
        self.move = None
        self.finished = {'id': stopped, 'reached': False, 'at': now}
        self.aligned = dict(self.current)
        return {'stopped': stopped}

    def action_wanted(self, state):
        """The lifecycle action the agent asked for, once, if it still applies; else None."""
        wanted, self.wanted = self.wanted, None
        if wanted == 'engage' and state == 'HOLD':
            return 'engage'
        if wanted == 'disengage' and state in ENGAGED:
            return 'disengage'
        return None

    def look_due(self, now):
        """The look to hand the head now, about every LOOK_PERIOD_S, or None."""
        if self.look is None or (self._looked is not None and now - self._looked < LOOK_PERIOD_S):
            return None
        self._looked = now
        return self.look

    # -- the loop's side ---------------------------------------------------------------------

    def position(self, now):
        """Where the arms are commanded now while following: the move in progress, else the pose held."""
        base = dict(self.current if self.current is not None else self.aligned or {})
        move = self.move
        if move is None:
            return base
        if 'points' in move:
            # A path: its share of its length along it, on the straight joint line between the two waypoints there.
            lengths, points = move['lengths'], move['points']
            along = path_share(now - move['at'], move['duration_s']) * lengths[-1]
            index = min(bisect.bisect_left(lengths, along), len(points) - 1)
            before = move['start'] if index == 0 else points[index - 1]
            reached = 0.0 if index == 0 else lengths[index - 1]
            span = lengths[index] - reached
            part = 1.0 if span <= 0.0 else min(1.0, max(0.0, (along - reached) / span))
            for name, goal in points[index].items():
                base[name] = before[name] + (goal - before[name]) * part
            return base
        share = min_jerk((now - move['at']) / move['duration_s'])
        for name, goal in move['goal'].items():
            start = move['start'][name]
            base[name] = start + (goal - start) * share
        return base

    def pause(self, now=None):
        """Hold, a fault or a pause ended following: a move in progress is dropped, and the next Engage aligns anew."""
        if self.move is not None:
            self.finished = {'id': self.move['id'], 'reached': False, 'at': now}
        self.move = self.aligned = self.current = None

    def target(self, state, now, measured):
        """This cycle's target rows from the receiver's measured motor positions ({motor: rad}), or None."""
        if any(name not in measured for name in self.names):
            return None  # No complete reading yet.
        if self._state in ENGAGED and state not in ENGAGED:
            self.pause(now)
        self._state = state
        if state in HELD:
            self.pause(now)
            pose = {name: measured[name] for name in self.names}
        elif state == 'ENGAGING':
            if self.aligned is None:
                self.aligned = {name: measured[name] for name in self.names}
            pose = dict(self.aligned)
        elif state == 'TELEOP':
            if self.aligned is None:
                self.aligned = {name: measured[name] for name in self.names}
            pose = self.position(now)
            if self.move is not None and now - self.move['at'] >= self.move['duration_s']:
                self.finished = {'id': self.move['id'], 'reached': True, 'at': now}
                pose = {**pose, **self.move['goal']}
                self.move = None
                self.aligned = dict(pose)
            self.current = pose
        else:
            self.pause(now)
            return None
        self.sequence += 1
        return [
            dict(name=name, position=float(pose[name]), sampled_at=now, sequence=self.sequence) for name in self.names
        ]

    def snapshot(self, now=None, measured=None):
        move = self.move
        following = self._state in ENGAGED
        return dict(
            following=following,
            move=None
            if move is None
            else dict(
                id=move['id'],
                duration_s=round(move['duration_s'], 3),
                points=len(move['points']) if 'points' in move else None,
                remaining_s=None if now is None else round(max(0.0, move['at'] + move['duration_s'] - now), 3),
            ),
            finished=None if self.finished is None else {k: self.finished[k] for k in ('id', 'reached')},
            moves=self.moves,
            refused=self.refused,
            look=None if self.look is None else list(self.look),
            target=None
            if not following or (self.current or self.aligned) is None
            else {name: round(float(v), 5) for name, v in (self.current or self.aligned).items()},
            measured=None
            if measured is None
            else {name: round(float(measured[name]), 5) for name in self.names if name in measured},
            error=self.last_error,
        )

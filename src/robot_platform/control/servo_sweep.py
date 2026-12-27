"""Guarded servo sweep engine (types in servo_sweep_types, joint analysis in servo_sweep_analysis)."""

from .servo_sweep_analysis import _SweepAnalysisMixin
from .servo_sweep_types import (
    ARRIVAL_ZONE_RAD,
    Abort,
    CHECK_BUDGET_S,
    CHECK_LAG_SHARE,
    CHUNK_ROWS,
    COMMAND_FIELDS,
    COMMAND_HEADROOM,
    CONTROL_LAW,
    DEFAULTS,
    GAIN_RAMP_S,
    GRIPPER_CLOSE_S,
    GRIPPER_REACHED_SHARE,
    GRIPPER_TRAVEL_S,
    GRIPPER_TRAVEL_SPEED,
    JOINT_KEYS,
    JointReport,
    MEASURED_FIELDS,
    OVERSPEED_HEADROOM,
    PERIOD_S,
    PathChecker,
    REST_BAND_RAD,
    REST_S,
    RETURNED_RAD,
    Recording,
    STALL_S,
    Segment,
    SweepStopped,
    analysis,
    annotations,
    command_step,
    damping_for,
    dataclass,
    deque,
    end_margin,
    field,
    fnmatchcase,
    friction_feedforward,
    full_rows,
    gravity_effort,
    lead_toward,
    loosened,
    math,
    np,
    ramp_effort,
    recorder_columns,
    result_rows,
    row_width,
    sweep_profile,
    sweep_settings,
    time,
)


class SweepEngine(_SweepAnalysisMixin):
    """The sweep's plan and guards, one command per cycle. See the module docstring."""

    def __init__(
        self,
        joints,
        *,
        home,
        gains,
        settings,
        sweep,
        checker=None,
        window_s=0.12,
        verdict_s=0.08,
        labels=None,
        period_s=PERIOD_S,
        mode='tune',
        calibration=None,
        travel=None,
        receiver=None,
        interpolation_s=0.0,
        gravity=None,
        inertia=None,
    ):
        """mode 'tune' steps the settings; 'verify' (Minerva Check) checks each joint at the settings it has
        (`gains`, and each joint's speed cap), against its saved sweep (`calibration`: {motor: entry}) if any;
        'return' only brings the arm from where it rests to its reference (`sweep` empty); 'jog' (the head's test)
        takes each joint alone, slowly, from its reference to each end and back."""
        if mode not in ('tune', 'verify', 'return', 'jog'):
            raise ValueError('The sweep tunes, verifies, jogs or returns the arm')
        if mode == 'tune' and any(joint.get('gripper') for joint in joints if joint['name'] in sweep):
            raise ValueError('Grippers are not swept: Minerva Check opens and closes each one')
        self.mode, self.calibration = mode, dict(calibration or {})
        # For the results: each joint's derived report row today, and the receiver's reserve settings.
        self.travel, self.receiver = dict(travel or {}), receiver
        self.limits = {joint['name']: joint for joint in joints}  # The receiver's joint limits.
        self.names = [joint['name'] for joint in joints]
        self.home, self.gains = dict(home), dict(gains)  # gains: {motor: (hold_kp, hold_kd)}.
        self.settings = settings  # {motor: sweep_settings(...)}.
        self.sweep = list(sweep)  # The motors to sweep, in order.
        self.checker, self.window_s, self.verdict_s = checker, window_s, verdict_s
        self.limit_reaction = window_s - verdict_s  # The receiver's reaction at a joint limit.
        # The receiver ramps each command over this period from the last one, with its velocity fed forward.
        self.interpolation_s = interpolation_s
        self._sent = {}  # The last command's position per joint.
        self.friction = {}  # {motor: Nm} fed forward in the direction of motion, as teleop does.
        self.gravity = dict(gravity or {})  # {motor: gravity terms} fed forward at the commanded pose, as teleop.
        # {motor: kg m2}: its acceleration fed forward, as teleop (a saved sweep's, refitted as this one speeds up).
        self.inertia = dict(inertia or {})
        self._velocity_sent = {}  # The last command's velocity per joint, for the acceleration fed forward.
        self.labels = dict(labels or {})
        self.period = period_s
        self.recording = Recording(self.names)
        self.reports = {motor: JointReport(motor) for motor in self.sweep}
        self.segments = []
        self.targets = dict(self.home)  # Commanded position per joint (before the lead cap).
        self.velocity = {name: 0.0 for name in self.names}  # Commanded speed per joint.
        self.test_gains = {}  # {motor: (kp, kd)} overriding the profile's while a test runs.
        self.current = None  # The motor under test.
        self.task = 'starting'
        self.recovering = False
        self.stopping = False
        self.done = False
        self.aside = set()  # Grippers the receiver set aside (lower): they keep their last command.
        # The head's jog: where it rested when it began ({motor: rad}). It cannot stay straight ahead (it droops), so
        # the jog raises it from there to its reference first and lowers it back there at the end, never dropping.
        self.rest = {}
        self.events = []
        self.latest = None
        self._fresh = []  # The rows observed since the last command, for the guard.
        self.temperatures = {}
        self.collision_clear = True
        self._plan = self._run()
        self._now = None

    # -- observations and guards ------------------------------------------------------

    def observe(self, rows, *, dropped=0, temperatures=None, collision_clear=None):
        new = self.recording.add(rows, dropped)
        if len(new):
            self.latest = new[-1]
            self._fresh.append(new)
        if temperatures:
            self.temperatures = dict(temperatures)
        if collision_clear is not None:
            self.collision_clear = collision_clear
        return new

    def measured(self, motor):
        if self.latest is None:
            return None
        return float(self.latest[1 + 4 * self.names.index(motor)])

    def _ahead(self, motor, direction):
        """Where the joint will be, moving in `direction`, when the receiver has ramped to a command sent now:
        its latest measured position (the loop reads the receiver just before composing) carried on at its speed
        over the last command period, for the receiver's interpolation period. A joint at rest or moving the
        other way stays where it was measured."""
        q = self.measured(motor)
        if q is None or self.latest is None:
            return q
        index = 1 + 4 * self.names.index(motor)
        rows = self.recording.between(self.latest[0] - 1000 * self.period, self.latest[0])
        if len(rows) < 2 or rows[-1, 0] - rows[0, 0] < 500 * self.period:
            return q
        speed = (rows[-1, index] - rows[0, index]) / ((rows[-1, 0] - rows[0, 0]) / 1000)
        return q + max(0.0, speed * direction) * direction * self.interpolation_s

    def _guard(self):
        """The reason to abandon the running task, or None."""
        rows = np.concatenate(self._fresh) if self._fresh else None
        if rows is None or self.recovering or self.current is None:
            return None
        for i, name in enumerate(self.names):
            limit, settings = self.limits[name], self.settings.get(name) or self.settings[self.current]
            lag = np.max(np.abs(rows[:, 4 + 4 * i] - rows[:, 1 + 4 * i]))
            bound = settings['guard_fraction'] * limit['max_tracking_error']
            if lag > bound and not limit.get('gripper'):  # A gripper trails its command, as the receiver lets it.
                return f'{self._label(name)} lagged {lag:.3f} rad (guard {bound:.3f})'
            effort = np.max(np.abs(rows[:, 3 + 4 * i]))
            if effort > settings['effort_fraction'] * limit['max_effort']:
                return f'{self._label(name)} pushed {effort:.1f} Nm (guard {settings["effort_fraction"] * limit["max_effort"]:.1f})'
            temperature = self.temperatures.get(name)
            if temperature is not None and temperature > settings['temperature_c']:
                return f'{self._label(name)} at {temperature:.0f} C (guard {settings["temperature_c"]:.0f})'
        if not self.collision_clear:
            return 'the collision check of the commanded pose was not clear'
        return None

    def _label(self, motor):
        return self.labels.get(motor, motor)

    # -- command ----------------------------------------------------------------------

    def begin(self, positions):
        """Start from the measured pose ({motor: rad}); the sweep brings every joint to the reference slowly. A jog
        keeps it as the head's rest, to end there."""
        self.targets.update({name: float(q) for name, q in positions.items() if name in self.targets})
        if self.mode == 'jog':
            self.rest = {name: float(q) for name, q in positions.items() if name in self.targets}

    def command(self, now):
        """The next command: {'targets': [...], 'gains': [(kp, kd), ...], 'task': str}, or None when done."""
        self._now = now
        if self.done:
            return None
        reason = self._guard()
        self._fresh = []
        try:
            if reason is not None:
                self._event(reason)
                self._plan.throw(Abort(reason))
            elif self.stopping and not getattr(self, '_stop_sent', False):
                self._stop_sent = True
                self._plan.throw(SweepStopped())
            else:
                next(self._plan)
        except StopIteration:
            self.done = True
            self.task = 'stopped' if self.stopping else 'finished'
            return None
        return self._compose()

    def stop(self):
        """Finish: the current joint returns to the reference, then the sweep ends."""
        self.stopping = True

    def halt(self, reason):
        """The session ended under the sweep (a receiver fault): the joint under test stopped there."""
        report = self.reports.get(self.current)
        if report is not None and report.status == 'running':
            report.status = 'stopped'
            self._event(f'the session ended: {reason}')
        self.task, self.current, self.done = 'stopped', None, True

    def lower(self, held, why, aside=()):
        """End the sweep by taking every joint from where the receiver holds it (`held`: {motor: rad}; None: the
        last command, which it ramps to) to its reference at its characterisation speed: after the receiver
        braked the arm to a hold (a trip) and was re-armed there, or before the session closes. The loop then
        disables the arm, which hangs. A gripper the receiver set aside (`aside`: it stopped answering) keeps
        its last command."""
        self.aside = set(aside)
        report = self.reports.get(self.current)
        if report is not None and report.status == 'running':
            report.status = 'stopped'
        self._event(f'{why}; lowering the arm to the reference')
        stopped = held is not None
        held = dict(self.targets, **self._sent) if held is None else held
        held = {name: float(q) for name, q in held.items() if name in self.targets}
        self.targets.update(held)
        self._sent.update(held)  # The receiver holds these: the first command steps from them.
        if stopped:
            # The receiver braked the arm to rest: the first command speeds up from there. Fed forward from the
            # speed the last move had, right J2 (moving up at 0.4 rad/s when a drive went quiet) was pushed
            # down at 0.55 rad/s, lowering at 0.15 (rehearsal at 50 Hz, 2026-10-04).
            self._velocity_sent = {name: 0.0 for name in self.names}
        self.velocity = {name: 0.0 for name in self.names}
        self.test_gains.clear()
        self.current, self.recovering, self.stopping, self._stop_sent = None, True, True, True
        self.done = False
        self._plan = self._lower_all()

    def _compose(self):
        targets, gains, velocities, efforts = [], [], [], []
        for name in self.names:
            target = self.targets[name]
            limit = self.limits[name]
            q = self.measured(name)
            settings = self.settings.get(name) or self.settings[self.current or self.sweep[0]]
            if q is not None and name == self.current and not limit.get('gripper'):
                # Never lead the joint by more than the cap, and toward an end by no more than its curve allows:
                # the lead is taken from where the joint will be once the receiver has ramped to this command.
                # (A gripper's command leads it by its whole range, as teleop's.)
                target = min(
                    self._ahead(name, 1) + self._lead(name, 1, q),
                    max(self._ahead(name, -1) - self._lead(name, -1, q), target),
                )
            low, high = self._allowed(name)
            target = min(high, max(low, target))
            # What the receiver ramps to moves no faster than the braking curve allows where it is (with
            # headroom): a plan held back by the lead catches up no faster than it may move there. In rehearsal,
            # right J1's pass across its range at 1.5 rad/s caught up into its curve and faulted on overspeed.
            previous = self._sent.get(name)
            if previous is not None and target != previous and not limit.get('gripper'):
                direction = 1 if target > previous else -1
                most = command_step(
                    limit,
                    self.limit_reaction,
                    previous,
                    direction,
                    limit['max_velocity'] / OVERSPEED_HEADROOM,
                    self.interpolation_s or self.period,
                )
                target = previous + direction * min(abs(target - previous), most)
            # A moving plan's command carries the velocity it is ramped at (from the last command, over the
            # receiver's interpolation period) and friction feed-forward; a jump (a step test) is sent as a step.
            velocity = 0.0
            if (
                self.interpolation_s > 0
                and previous is not None
                and self.velocity[name] != 0.0
                and not limit.get('gripper')
            ):  # As teleop: a gripper's commands carry no velocity.
                cap = limit['max_velocity'] / OVERSPEED_HEADROOM
                velocity = max(-cap, min(cap, (target - previous) / self.interpolation_s))
            self._sent[name] = target
            targets.append(target)
            velocities.append(velocity)
            efforts.append(friction_feedforward(self.friction.get(name, 0.0), velocity))
            gains.append(self.test_gains.get(name, self.gains[name]))
        pose = dict(zip(self.names, targets))
        for i, name in enumerate(self.names):
            if self.gravity.get(name):
                limit = 0.9 * self.limits[name]['max_effort']
                efforts[i] = max(-limit, min(limit, efforts[i] + gravity_effort(self.gravity[name], pose)))
        # And the effort that accelerates each joint to its command's velocity, added only while the receiver
        # ramps to it (it is never held).
        ramps = []
        for name, velocity, effort in zip(self.names, velocities, efforts):
            ramps.append(
                ramp_effort(
                    self.inertia.get(name),
                    velocity,
                    self._velocity_sent.get(name, 0.0),
                    self.interpolation_s,
                    effort,
                    self.limits[name]['max_effort'],
                )
            )
            self._velocity_sent[name] = velocity
        return {
            'targets': targets,
            'gains': gains,
            'velocities': velocities,
            'efforts': efforts,
            'ramp_efforts': ramps,
            'task': self.task,
        }

    def _event(self, text):
        entry = {'motor': self.current, 'task': self.task, 'text': text}
        self.events.append(entry)
        if self.current in self.reports:
            self.reports[self.current].events.append(entry)

    # -- motion primitives (generators: one yield per cycle) ---------------------------------

    def _cycles(self, seconds):
        return max(1, round(seconds / self.period))

    def _hold(self, motor, seconds):
        for _ in range(self._cycles(seconds)):
            self.velocity[motor] = 0.0
            yield

    def _go(self, motor, target, speed, *, acceleration=None, deceleration=None, stop=True):
        """Move the commanded position to `target` at `speed`, accelerating and braking at the given
        rates (instant when None). Ends at rest unless stop=False (then at cruise speed)."""
        start = self.targets[motor]
        direction = math.copysign(1, target - start) if target != start else 1.0
        v = self.velocity[motor] * direction if self.velocity[motor] * direction > 0 else 0.0
        waited = 0.0
        while True:
            remaining = (target - self.targets[motor]) * direction
            if remaining <= 1e-9:
                break
            dt = self.period
            behind = self._behind(motor, direction)
            if behind is not None and behind >= self._lead(motor, direction, self.measured(motor)):
                # The command is pinned at its lead cap: the plan waits for the joint rather than run
                # ahead of it (a plan far ahead turns into a lunge the moment the joint gets more push). It speeds
                # up again from rest, at its acceleration: resumed at full speed at once, the whole speed was fed
                # forward to a joint that had just stalled, and left J2 lunged to 2.2 rad/s in a 1.2 rad/s speed
                # test, tripping the receiver (2026-10-09).
                v = 0.0
                waited += dt
                if waited >= STALL_S:
                    why = f'{self._label(motor)} could not follow its plan: {behind:.3f} rad behind for {STALL_S:g} s'
                    if self.recovering:
                        self._event(why + '; holding where it is')
                        return
                    self._event(why)
                    raise Abort(why)
                yield
                continue
            waited = 0.0
            v = min(speed, v + acceleration * dt) if acceleration else speed
            if stop and deceleration:
                # No faster than it can still stop at the target from after this step: v dt + v^2 / 2a = what
                # is left, so the steps shrink to nothing. Braking only once the stopping distance at the
                # current speed reached what was left, the plan braked a step, then sped up again, and ended
                # with one abrupt last step: at 1.5 rad/s, right J3's command jumped 0.053 rad.
                v = min(v, deceleration * (math.sqrt(dt * dt + 2 * remaining / deceleration) - dt))
            v = min(v, self._toward_end(motor, direction, v))  # Slower toward an end: the braking curve.
            step = min(remaining, v * dt)
            if not stop and step < v * dt:
                # A move handing over at speed ends a step early: the next carries on from here at this speed. Its
                # short last step halved the command's speed for a cycle, and the joint, chasing it back, reached
                # 2.0 rad/s against a 1.5 plan: left J2's braking test tripped the receiver (2026-09-30).
                return
            self.targets[motor] += step * direction
            # The last step too is a ramp at its speed (sent without a velocity, the receiver jumps to it).
            self.velocity[motor] = step / dt * direction
            yield
        self.targets[motor] = target
        if stop:
            self.velocity[motor] = 0.0

    def _lead(self, motor, direction=None, position=None):
        """How far a command may lead the measured position of the joint under test: its lead cap, and in
        `direction` from `position`, less toward an end (control.approach.lead_toward)."""
        limit = self.limits[motor]
        lead = (self.settings.get(motor) or self.settings[self.sweep[0]])['lead_fraction'] * limit['max_tracking_error']
        if direction is None or position is None:
            return lead
        kp, kd = self.test_gains.get(motor, self.gains[motor])
        return lead_toward(
            limit, self.limit_reaction, position, direction, lead, limit['max_velocity'] / OVERSPEED_HEADROOM, kp, kd
        )

    def _behind(self, motor, direction):
        """How far the plan is ahead of the joint in the direction of travel (the joint under test only,
        whose command is capped), or None."""
        q = self._ahead(motor, direction) if motor == self.current else None
        return None if q is None else (self.targets[motor] - q) * direction

    def _arrive(self, motor):
        """Hold until the joint has come to rest within its lead of its commanded position."""
        waited, history = 0.0, []
        window = self._cycles(REST_S) + 1
        while True:
            q = self.measured(motor)
            if q is not None:
                history = (history + [q])[-window:]
                if (
                    len(history) == window
                    and max(history) - min(history) < REST_BAND_RAD
                    and abs(self.targets[motor] - q) <= self._lead(motor)
                ):
                    return
            waited += self.period
            if waited >= STALL_S:
                why = f'{self._label(motor)} did not come to rest at its commanded position within {STALL_S:g} s'
                self._event(why)
                raise Abort(why)
            self.velocity[motor] = 0.0
            yield

    def _stiffen(self, motor, gains, seconds=GAIN_RAMP_S):
        """Change the joint's stiffness and damping once it is at rest, over `seconds`: a joint that is
        still moving or behind its command lunges when its stiffness jumps."""
        yield from self._arrive(motor)
        old = self.test_gains.get(motor, self.gains[motor])
        steps = self._cycles(seconds)
        for k in range(1, steps + 1):
            f = k / steps
            self.test_gains[motor] = (old[0] + (gains[0] - old[0]) * f, old[1] + (gains[1] - old[1]) * f)
            self.velocity[motor] = 0.0
            yield
        self.test_gains[motor] = tuple(gains)

    def _measure(self, motor, kind, generator, **params):
        segment = Segment(motor, kind, params, t0=self.recording.last_t or 0.0)
        yield from generator
        segment.t1 = self.recording.last_t or segment.t0
        segment.rows = self.recording.between(segment.t0, segment.t1)
        self.segments.append(segment)
        return segment

    def _recover(self, motor):
        """After a guard: hold the joint where it is at the profile's gains, then return it."""
        self.recovering = True
        try:
            self.test_gains.pop(motor, None)
            q = self.measured(motor)
            if q is not None:
                self.targets[motor] = q
            self.velocity[motor] = 0.0
            yield from self._hold(motor, 0.5)
            yield from self._go(motor, self.home[motor], self.settings[motor]['characterize_speed'])
            yield from self._hold(motor, self.settings[motor]['rest_s'])
        finally:
            self.recovering = False

    # -- the plan ---------------------------------------------------------------------------

    def _lower_all(self):
        """To the reference, and for the head's jog on down to where it rested."""
        yield from self._home_all()
        yield from self._rest_all()

    def _rest_all(self):
        """The head's jog ends where the head rested: from its reference, every joint together at its
        characterisation speed. Each moves away from straight ahead toward where the head rested, so none crosses
        the shoulder corner on the way (neck.clearance's floor never eases off outward)."""
        if self.rest:
            yield from self._home_all(self.rest, 'down to where it rested')

    def _home_all(self, goal=None, label='to the reference pose'):
        """Every joint to its reference (or `goal`) together, each at its characterisation speed."""
        goal = goal or self.home
        self._task(label)
        moves = [
            self._go(
                name,
                goal[name],
                (self.settings.get(name) or self.settings[(self.sweep or self.names)[0]])['characterize_speed'],
            )
            for name in self.names
            if name not in self.aside and name in goal
        ]
        while moves:
            for move in list(moves):
                try:
                    next(move)
                except StopIteration:
                    moves.remove(move)
            if moves:
                yield
        yield from self._hold((self.sweep or self.names)[0], 0.5)

    def _return_all(self):
        """The arm from where it rests to its reference along one straight line in joint space: every joint off it
        moves together and arrives with the others, the one farthest out (in time) at its characterisation speed.
        The line is checked against the collision model first, from the arm's actual pose. The plan waits while any
        joint is pinned at its lead cap and stops after STALL_S of it. Together, not joint by joint: the right arm's
        wrist, dragged 0.58 rad by a harness its shoulder swivel had twisted, could not return before the swivel,
        and held while the swivel returned it would have been pulled off its command (2026-09-30)."""
        start = dict(self.targets)
        moving = [name for name in self.names if abs(start[name] - self.home[name]) > RETURNED_RAD]
        if not moving:
            return
        pace = {name: abs(start[name] - self.home[name]) / self.settings[name]['characterize_speed'] for name in moving}
        span = max(pace.values())  # Seconds, the slowest joint at its own speed.
        self.current = max(pace, key=pace.get)  # The guards watch the arm while a joint is current.
        self._task('back to the reference')
        clear, why = yield from self._clear_line(start, dict(self.home))
        if not clear:
            self._event(f'the arm was not moved: {why}')
            raise Abort(why)
        s, waited = 0.0, 0.0
        while s < 1.0:
            pinned = next((name for name in moving if self._pinned(name, start)), None)
            if pinned is not None:
                waited += self.period
                if waited >= STALL_S:
                    why = f'{self._label(pinned)} could not follow the return for {STALL_S:g} s'
                    self._event(why)
                    raise Abort(why)
                for name in moving:
                    self.velocity[name] = 0.0
                yield
                continue
            waited = 0.0
            s = min(1.0, s + self.period / span)
            for name in moving:
                target = start[name] + (self.home[name] - start[name]) * s
                self.velocity[name] = (target - self.targets[name]) / self.period
                self.targets[name] = target
            yield
        for name in moving:
            self.velocity[name], self.targets[name] = 0.0, self.home[name]
        yield from self._hold(self.current, self.settings[self.current]['rest_s'])
        for name in moving:
            if self.limits[name].get('gripper'):
                yield from self._close_firmly(name)
        self.current = None

    def _pinned(self, motor, start):
        """Whether a returning joint's command leads where it is by its lead cap: the plan waits for it. Never a
        gripper: it trails its command (by its friction over its stiffness at rest), as in teleop."""
        q = self.measured(motor)
        if q is None or self.limits[motor].get('gripper'):
            return False
        direction = 1 if self.home[motor] > start[motor] else -1
        return (self.targets[motor] - q) * direction >= self._lead(motor, direction, q)

    def _run(self):
        if self.mode == 'return':
            try:
                yield from self._return_all()
                self.task = 'finished'
            except (Abort, SweepStopped):
                # It stops where it is: the loop disables the arm, which rests there as it did before the return.
                self.stopping, self.current = True, None
            return
        try:
            yield from self._home_all()
            for motor in self.sweep:
                self.current = motor
                report = self.reports[motor]
                report.status = 'running'
                try:
                    if self.mode == 'tune':
                        yield from self._joint(motor, report)
                    elif self.mode == 'jog':
                        yield from self._jog_joint(motor, report)
                    elif self.limits[motor].get('gripper'):
                        yield from self._verify_gripper(motor, report)
                    else:
                        yield from self._verify_joint(motor, report)
                    report.status = 'done'
                except Abort:
                    report.status = 'stopped'  # Its reason is in the events; the next joint goes on.
                    yield from self._recover(motor)
                except SweepStopped:
                    report.status = 'stopped'
                    self.recovering = True
                    yield from self._recover(motor)
                    raise
                finally:
                    self.test_gains.pop(motor, None)
            self.task = 'finished'
            self.current = None
        except SweepStopped:
            self.task = 'stopped'
            self.current = None
        yield from self._rest_all()  # The head's jog: back down to where it rested before its torque goes.

    def _task(self, label):
        self.task = label

    def _guarded(self, motor, generator):
        """Run a task; on a guard, recover and report False."""
        try:
            yield from generator
            return True
        except Abort:
            yield from self._recover(motor)
            return False

    def _allowed(self, motor, speed=None):
        """Where a joint's target and measured position may be: its limits less the stopping margin of its
        approach floor (control.approach; the receiver refuses an envelope that cannot hold the joint's
        reserve at the speed it may approach a limit). This is teleop's usable range."""
        limit = self.limits[motor]
        if limit.get('gripper'):
            return limit['lower'], limit['upper']
        margin = end_margin(limit, self.limit_reaction)
        return limit['lower'] + margin, limit['upper'] - margin

    def _open_travel(self, motor, speed):
        """Where commands may move `motor` at `speed` without its braking curve slowing them (with headroom):
        its limits less the distance at which the curve first allows that speed, and one command step, as a
        step's speed is taken where it ends (approach.command_step)."""
        limit = self.limits[motor]
        if limit.get('gripper'):
            return limit['lower'], limit['upper']
        v = speed / COMMAND_HEADROOM
        room = v * self.limit_reaction + v * v / (2 * limit['stop_acceleration']) + speed * self.period
        # Nor where commands slow to rest at the end of the usable range (approach.arrival_factor).
        room = max(room, end_margin(limit, self.limit_reaction) + ARRIVAL_ZONE_RAD + speed * self.period)
        return limit['lower'] + room, limit['upper'] - room

    def _toward_end(self, motor, direction, speed=None):
        """How fast the plan may move `motor` in `direction` from its commanded position, at up to `speed` (default
        its cap): within the receiver's braking curve toward that end, with headroom, all along the next step."""
        limit = self.limits[motor]
        cap = limit['max_velocity'] if speed is None else min(speed, limit['max_velocity'])
        return command_step(limit, self.limit_reaction, self.targets[motor], direction, cap, self.period) / self.period

    def _clear_line(self, start, end):
        """(clear, why) for the straight line in joint space from pose `start` to `end`, sampled so no joint moves
        more than the path step between samples, spread over cycles like _clear. Pairs already that close at
        `start` do not count."""
        if self.checker is None:
            return True, None
        baseline = self.checker.near(start)
        count = max(1, math.ceil(max(abs(end[name] - start[name]) for name in start) / self.checker.step))
        deadline = time.perf_counter() + CHECK_BUDGET_S
        for k in range(1, count + 1):
            why = self.checker.check_pose(
                {name: start[name] + (end[name] - start[name]) * k / count for name in start}, baseline=baseline
            )
            if why:
                return False, why
            if time.perf_counter() >= deadline:
                yield
                deadline = time.perf_counter() + CHECK_BUDGET_S
        return True, None

    def _clear(self, motor, start, end):
        """(clear, why) for a planned move, checking about CHECK_BUDGET_S of poses per cycle and holding
        in between, so the loop keeps the receiver's lease and collision verdict fresh."""
        if self.checker is None:
            return True, None
        deadline = time.perf_counter() + CHECK_BUDGET_S
        for position in self.checker.samples(start, end):
            why = self.checker.check(motor, position)
            if why:
                return False, why
            if time.perf_counter() >= deadline:
                self.velocity[motor] = 0.0
                yield
                deadline = time.perf_counter() + CHECK_BUDGET_S
        return True, None

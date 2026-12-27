"""Per-joint sweep execution, verification, grid fitting, and summary mixin for SweepEngine."""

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


class _SweepAnalysisMixin:
    def _joint(self, motor, report):
        settings, home = self.settings[motor], self.home[motor]
        slow = settings['characterize_speed']
        # Start from the reference.
        self._task(f'{self._label(motor)}: to the reference')
        yield from self._go(motor, home, slow)
        yield from self._hold(motor, settings['rest_s'])
        # 1. Characterise, widening both ways.
        char = []
        for direction in (1, -1):
            low, high = self._allowed(motor, slow)
            edge = high if direction > 0 else low
            # The widening steps, then the end of the range however far past the widest step it lies (a wrist
            # swept ±3.4 rad would otherwise be characterised, tested and verified over only ±2).
            for amplitude in (*settings['amplitudes'], math.inf):
                target = home + direction * amplitude
                last = (target - edge) * direction >= 0
                if last:
                    target = edge
                if (target - home) * direction <= report.verified[direction] + 1e-6:
                    break
                clear, why = yield from self._clear(motor, home, target)
                if not clear:
                    self._event(f'stopped widening: {why}')
                    break
                self._task(f'{self._label(motor)}: characterise {target - home:+.2f} rad')
                segments = []

                def out_and_back(target=target, direction=direction, segments=segments):
                    segments.append(
                        (
                            yield from self._measure(
                                motor, 'ramp', self._go(motor, target, slow), direction=direction, speed=slow
                            )
                        )
                    )
                    segments.append(
                        (
                            yield from self._measure(
                                motor, 'hold', self._hold(motor, settings['hold_s']), position=target
                            )
                        )
                    )
                    segments.append(
                        (
                            yield from self._measure(
                                motor, 'ramp', self._go(motor, home, slow), direction=-direction, speed=slow
                            )
                        )
                    )
                    yield from self._hold(motor, settings['rest_s'])

                ok = yield from self._guarded(motor, out_and_back())
                char += [s for s in segments if s.kind == 'ramp']
                if not ok:
                    break
                report.verified[direction] = (target - home) * direction
                if last:
                    break
        index = self.names.index(motor)
        report.torque = analysis.torque_map(
            [
                {'rows': s.rows, 'direction': s.params['direction'], 'speed': s.params['speed']}
                for s in char
                if s.rows is not None
            ],
            index,
        )
        if not self.limits[motor].get('gripper'):
            self.friction[motor] = report.torque.get('friction') or 0.0  # Fed forward from here on, as in teleop.
        # 2. Stiffness x damping at the reference, stiff first; stop lowering once a rung fails every ratio.
        kp_ref, kd_ref = self.gains[motor]
        ceiling = settings.get('kp_ceiling') or kp_ref
        limit = self.limits[motor]
        bound, lead = limit['max_tracking_error'], settings['lead_fraction'] * limit['max_tracking_error']
        step = min(settings['step_fraction'] * lead, settings['max_step_rad'])
        fed = bool(self.gravity.get(motor))  # Gravity fed forward: the position loop holds only its error.
        load = analysis.static_load(report.torque, gravity_fed=fed)
        ladder = sorted({round(f * ceiling, 3) for f in settings['kp_ladder']}, reverse=True)
        for kp in ladder:
            passed_any = False
            # Damping lighter than a ratio that overshot only overshoots more, and on a heavy joint it rings until
            # the receiver trips: left J2 overshot 18% at kp 220 x0.5, then tripped it at x0.25 (2026-10-09).
            overshot = None
            for multiplier in settings['damping']:
                if overshot is not None and multiplier < overshot:
                    continue
                kd = min(limit['max_kd'], damping_for(kp, reference=(kp_ref, kd_ref), multiplier=multiplier))
                self._task(f'{self._label(motor)}: stiffness {kp:g}, damping {kd:.2f}')
                entry = {'kp': kp, 'kd': kd, 'multiplier': multiplier, 'steps': [], 'ramp': None, 'failed': None}
                ok = yield from self._guarded(motor, self._grid(motor, kp, kd, step, load, entry))
                if not ok:
                    entry['failed'] = report.events[-1]['text'] if report.events else 'guard'
                report.grid.append(entry)
                passed_any = passed_any or (ok and all(s and s['overshoot'] < 1.0 for s in entry['steps']))
                if (
                    ok
                    and (analysis.grid_check(entry, tolerance=self._tolerance(motor), limit=math.inf) or (None,))[0]
                    == 'overshoot'
                ):
                    overshot = max(overshot or 0.0, multiplier)
            if not passed_any:
                self._event(f'stiffness {kp:g} failed with every damping ratio; not trying lower')
                break
        # Holding at the worst-gravity point, only where the predicted sag is within half the bound.
        worst = report.torque.get('gravity_worst_at')
        if worst is not None and report.torque.get('gravity_max'):
            for kp in sorted({e['kp'] for e in report.grid if not e['failed']}):
                if load / kp > 0.5 * bound:
                    continue
                best = self._best_damping(report, kp)
                if best is None:
                    continue
                self._task(f'{self._label(motor)}: hold at {worst:+.2f} rad with stiffness {kp:g}')
                holding = {}
                ok = yield from self._guarded(motor, self._hold_test(motor, worst, kp, best, holding))
                report.holds[kp] = holding.get('error') if ok else None
        gains = analysis.recommend(
            motor,
            torque=report.torque,
            grid=report.grid,
            holds=report.holds,
            speeds=[],
            decelerations=[],
            bound=bound,
            tolerance=self._tolerance(motor),
            profile_gains={'kp': kp_ref, 'kd': kd_ref},
            gravity_fed=fed,
            ripple_limit=settings['ripple_nm'],
        )
        chosen = (gains['hold_kp'], gains['hold_kd'])
        # 3. Speeds, then braking, at the chosen gains.
        yield from self._stiffen(motor, chosen)
        span_low = home - report.verified[-1]
        span_high = home + report.verified[1]
        followed, room_limited = None, False
        for speed in [s for s in settings['speeds'] if s <= settings['speed_headroom'] * limit['max_velocity'] + 1e-9]:
            low, high = self._allowed(motor, speed)
            low, high = max(low, span_low), min(high, span_high)
            # Tracking at a speed is measured in open travel: nearer the ends the braking curve slows the joint,
            # in teleop as here, whatever its cap (the full range is covered by characterising and verifying).
            open_low, open_high = self._open_travel(motor, speed)
            low, high = max(low, open_low), min(high, open_high)
            accel = settings['acceleration']
            need = speed * speed / accel + speed * settings['cruise_s']
            if high - low < need:
                self._event(f'{speed:g} rad/s needs {need:.2f} rad of verified room; stopping the speed ladder')
                room_limited = True
                break
            self._task(f'{self._label(motor)}: {speed:g} rad/s')
            results = []
            ok = yield from self._guarded(motor, self._speed_test(motor, low, high, speed, accel, results))
            if not ok:  # A guard stopped it: the speed was not followed, whichever direction it had measured.
                results.append(
                    {
                        'speed': None,
                        'mean_lag': None,
                        'max_lag': None,
                        'peak_effort': None,
                        'target_speed': speed,
                        'direction': 0,
                    }
                )
            report.speeds += results
            self._fit_inertia(motor, report)  # Fed forward from the next test on.
            if not ok or any(
                r['max_lag'] is None or r['max_lag'] > 0.5 * bound or (r['speed'] or 0.0) < 0.85 * speed
                for r in results
            ):
                break  # Lagged, or could not reach the speed (the plan waited for it).
            followed = speed
        if followed:
            low, high = self._allowed(motor, followed)
            low, high = max(low, span_low), min(high, span_high)
            open_low, open_high = self._open_travel(motor, followed)
            low, high = max(low, open_low), min(high, open_high)
            for deceleration in settings['decelerations']:
                self._task(f'{self._label(motor)}: braking at {deceleration:g} rad/s2 from {followed:g} rad/s')
                results = []
                ok = yield from self._guarded(
                    motor, self._brake_test(motor, low, high, followed, deceleration, settings['acceleration'], results)
                )
                report.decelerations += results
                self._fit_inertia(motor, report)
                if not ok or any(r is None or r['max_lag'] > 0.5 * bound for r in results):
                    break
        report.recommendation = analysis.recommend(
            motor,
            torque=report.torque,
            grid=report.grid,
            holds=report.holds,
            speeds=report.speeds,
            decelerations=report.decelerations,
            bound=bound,
            tolerance=self._tolerance(motor),
            profile_gains={'kp': kp_ref, 'kd': kd_ref},
            gravity_fed=fed,
            ripple_limit=settings['ripple_nm'],
        )
        # 4. Verify the whole verified range at the recommended settings. The pass across the range is the
        # last word on lag: over half the bound, it steps down to the next slower tested speed (twice at most).
        recommendation = report.recommendation
        # A short joint runs out of room for the faster speeds, not out of speed: everything it had room for
        # was followed, so the pass across its range tries its cap (the braking curve slows it near each end,
        # in teleop as here) and steps down if it lags.
        cap = limit['max_velocity'] / OVERSPEED_HEADROOM
        if room_limited and followed and recommendation.get('max_velocity') == followed and cap > followed + 1e-9:
            recommendation['notes'].append(
                f'every speed with room to test was followed, up to {followed:g} rad/s; '
                f'the pass across the range tries the cap, {cap:g} rad/s'
            )
            recommendation['max_velocity'] = cap
        yield from self._stiffen(motor, (recommendation['hold_kp'], recommendation['hold_kd']))
        top = recommendation['max_velocity']
        tries = (sorted({top, *(s for s in settings['speeds'] if s < top)}, reverse=True)[:3] if top else []) or [slow]
        for speed in tries:
            self._task(f'{self._label(motor)}: verify at {speed:g} rad/s')
            verification = {}
            ok = yield from self._guarded(motor, self._verify(motor, span_low, span_high, speed, verification))
            lag = verification.get('max_lag')
            if not ok or lag is None:
                verification['reason'] = (
                    'a guard stopped the pass across the range'
                    if not ok
                    else 'no lag measured on the pass across the range'
                )
                ok = False
                break
            if lag <= 0.5 * bound:
                break
            ok = False
            verification['reason'] = (
                f'the pass across the range at {speed:g} rad/s lagged {lag:.3f} rad, over '
                f'half the tracking bound ({0.5 * bound:.3f})'
            )
            recommendation['notes'].append(verification['reason'])
        if ok and top:
            if speed < top - 1e-9:
                recommendation['notes'].append(f'speed stepped down to {speed:g} rad/s by the pass across the range')
                recommendation['max_velocity'] = speed
            lags = [
                r['max_lag']
                for r in report.speeds
                if r.get('max_lag') is not None and abs((r.get('target_speed') or 0.0) - speed) < 1e-9
            ]
            tracking = min(bound, max(0.03, 2 * max(lags + [lag])))
            if tracking > (recommendation['max_tracking_error'] or 0.0) + 1e-9:
                recommendation['notes'].append(
                    f'the pass across the range lagged {lag:.3f} rad; tracking bound {tracking:.3f}'
                )
            recommendation['max_tracking_error'] = tracking
        verification['passed'] = bool(ok)
        report.verification = verification
        self.test_gains.pop(motor, None)
        self._task(f'{self._label(motor)}: back to the reference')
        yield from self._go(motor, home, slow)
        yield from self._hold(motor, settings['rest_s'])

    def _jog_joint(self, motor, report):
        """The head's test (the user, 2026-10-29: never sweep the head): the joint alone, from its reference slowly
        to one end of its usable range, back, to the other end and back, every other joint held at its reference.
        Turned and tilted down together, the head reaches its shoulder; one joint from the reference never does."""
        settings, home = self.settings[motor], self.home[motor]
        speed = settings['characterize_speed']
        self._task(f'{self._label(motor)}: to the reference')
        yield from self._go(motor, home, speed)
        yield from self._hold(motor, settings['rest_s'])
        low, high = self._allowed(motor)
        reached, lag = {}, 0.0
        for end, name in ((low, 'lower'), (high, 'upper')):
            self._task(f'{self._label(motor)}: slowly to its {name} limit')
            for _ in self._go(motor, end, speed):
                measured = self.measured(motor)
                if measured is not None:
                    lag = max(lag, abs(self.targets[motor] - measured))
                yield
            yield from self._hold(motor, 1.0)
            measured = self.measured(motor)
            reached[name] = None if measured is None else measured - home
            self._task(f'{self._label(motor)}: back to the reference')
            yield from self._go(motor, home, speed)
            yield from self._hold(motor, settings['rest_s'])
        report.jog = {'speed': speed, 'lower': low - home, 'upper': high - home, 'reached': reached, 'max_lag': lag}

    def _verify_joint(self, motor, report):
        """Minerva Check's live sweep of one joint: a short out-and-back for friction, then a pass across
        its range at its speed, judged against CHECK_LAG_SHARE of its tracking bound and its saved sweep."""
        settings, home, limit = self.settings[motor], self.home[motor], self.limits[motor]
        slow, bound = settings['characterize_speed'], limit['max_tracking_error']
        saved = self.calibration.get(motor)
        measured = (saved or {}).get('measured') or {}
        # A sweep made under the old position-only commands measured another control law: its speed and lag
        # do not carry over (teleop does not use its speed either, guarded_config.CONTROL_LAW).
        same_law = (saved or {}).get('control') == CONTROL_LAW
        self._task(f'{self._label(motor)}: to the reference')
        yield from self._go(motor, home, slow)
        yield from self._hold(motor, settings['rest_s'])
        low, high = self._allowed(motor)
        char = []
        for direction in (1, -1):
            room = (high - home) if direction > 0 else (home - low)
            amplitude = min(settings['check_span_rad'], 0.8 * room)
            if amplitude < 0.02:
                continue
            target = home + direction * amplitude
            clear, why = yield from self._clear(motor, home, target)
            if not clear:
                self._event(f'friction check skipped: {why}')
                continue
            self._task(f'{self._label(motor)}: friction {direction * amplitude:+.2f} rad')
            segments = []

            def out_and_back(target=target, direction=direction, segments=segments):
                segments.append(
                    (
                        yield from self._measure(
                            motor, 'ramp', self._go(motor, target, slow), direction=direction, speed=slow
                        )
                    )
                )
                yield from self._hold(motor, settings['rest_s'])
                segments.append(
                    (
                        yield from self._measure(
                            motor, 'ramp', self._go(motor, home, slow), direction=-direction, speed=slow
                        )
                    )
                )
                yield from self._hold(motor, settings['rest_s'])

            if (yield from self._guarded(motor, out_and_back())):
                report.verified[direction] = amplitude
            char += segments
        index = self.names.index(motor)
        report.torque = analysis.torque_map(
            [
                {'rows': s.rows, 'direction': s.params['direction'], 'speed': s.params['speed']}
                for s in char
                if s.rows is not None
            ],
            index,
        )
        if saved is not None and not limit.get('gripper'):  # The friction teleop feeds forward: its saved sweep's.
            self.friction[motor] = (measured.get('torque') or {}).get('friction') or 0.0
        # The pass: the range the joint was swept over (or the friction span), at its speed.
        swept = measured.get('verified') or {}
        up = min(swept.get('up', report.verified[1]), high - home)
        down = min(swept.get('down', report.verified[-1]), home - low)
        speed = min(
            ((saved or {}).get('max_velocity') if same_law else None) or 0.5 * limit['max_velocity'],
            settings['speed_headroom'] * limit['max_velocity'],
        )
        self._task(f'{self._label(motor)}: pass at {speed:.2f} rad/s')
        verification = {}
        ok = yield from self._guarded(motor, self._verify(motor, home - down, home + up, speed, verification))
        verification['passed'] = bool(ok)
        report.verification = verification
        lag, friction = verification.get('max_lag'), report.torque.get('friction')
        reasons = ['guard: ' + event['text'] for event in report.events]
        if lag is None:
            reasons.append('no pass across the range')
        elif lag > CHECK_LAG_SHARE * bound:
            reasons.append(
                f'lagged {lag:.3f} rad ({CHECK_LAG_SHARE:.0%} of the tracking bound is {CHECK_LAG_SHARE * bound:.3f})'
            )
        swept_lag = (measured.get('verification') or {}).get('max_lag') if same_law else None
        if lag is not None and swept_lag is not None and lag > 1.5 * swept_lag + 0.01:
            reasons.append(f'lagged {lag:.3f} rad, up from {swept_lag:.3f} when swept')
        swept_friction = (measured.get('torque') or {}).get('friction')
        if friction is not None and swept_friction is not None and friction > 1.5 * swept_friction + 0.1:
            reasons.append(f'friction {friction:.2f} Nm, up from {swept_friction:.2f} when swept')
        report.check = {
            'passed': not reasons,
            'reasons': reasons,
            'lag': lag,
            'friction': friction,
            'speed': speed,
            'calibrated': saved is not None,
        }
        self._task(f'{self._label(motor)}: back to the reference')
        yield from self._go(motor, home, slow)
        yield from self._hold(motor, settings['rest_s'])

    def _travel(self, motor, end, tolerance, result):
        """A gripper's command to `end` at GRIPPER_TRAVEL_SPEED, then held until the gripper is within `tolerance`
        of it or GRIPPER_TRAVEL_S has passed. `result` gets whether it reached it, how long it took and the
        measured position nearest the end."""
        direction = 1 if end > self.targets[motor] else -1
        cycles, nearest = 0, None

        def near():
            q = self.measured(motor)
            return nearest if q is None or (nearest is not None and abs(end - nearest) <= abs(end - q)) else q

        while (end - self.targets[motor]) * direction > 1e-9:
            self.targets[motor] += direction * min(
                (end - self.targets[motor]) * direction, GRIPPER_TRAVEL_SPEED * self.period
            )
            self.velocity[motor] = direction * GRIPPER_TRAVEL_SPEED
            nearest, cycles = near(), cycles + 1
            yield
        self.targets[motor], self.velocity[motor] = end, 0.0
        for _ in range(self._cycles(GRIPPER_TRAVEL_S)):
            nearest = near()
            if nearest is not None and abs(end - nearest) <= tolerance:
                break
            cycles += 1
            yield
        result.update(
            reached=nearest is not None and abs(end - nearest) <= tolerance,
            seconds=round(cycles * self.period, 2),
            position=nearest,
        )

    def _close_firmly(self, motor):
        """A gripper at its reference (closed), pushed there at its stiffest gain for GRIPPER_CLOSE_S, so it rests
        inside a live start's gate; then its profile's stiffness, which friction holds it against."""
        self.targets[motor], self.velocity[motor] = self.home[motor], 0.0
        kp, kd = self.test_gains.get(motor, self.gains[motor])
        stiffest = self.limits[motor]['max_kp']
        steps = self._cycles(GAIN_RAMP_S)
        for k in range(1, steps + 1):
            self.test_gains[motor] = (kp + (stiffest - kp) * k / steps, kd)
            yield
        yield from self._hold(motor, GRIPPER_CLOSE_S)
        self.test_gains[motor] = (kp, kd)

    def _verify_gripper(self, motor, report):
        """Minerva Check's live sweep of a gripper: open from its swept min to its swept max, close again, each
        end reached in time. No stiffness, lag or friction test: it is not swept."""
        limit, home = self.limits[motor], self.home[motor]
        swept = (self.travel.get(motor) or {}).get('swept') or (limit['lower'], limit['upper'])
        ends = {'open': min(limit['upper'], max(swept)), 'close': max(limit['lower'], min(swept))}
        tolerance = (1 - GRIPPER_REACHED_SHARE) * (ends['open'] - ends['close'])
        travel, reasons = {}, []
        for label, end in ends.items():
            clear, why = yield from self._clear(motor, self.targets[motor], end)
            if not clear:
                reasons.append(f'{label} skipped: {why}')
                break
            self._task(f'{self._label(motor)}: {label} to its swept {"max" if label == "open" else "min"}')
            result = travel[label] = {'end': end}
            try:
                yield from self._travel(motor, end, tolerance, result)
            except Abort as exc:  # A guard (a jammed gripper pushing ever harder): it returns, and fails.
                reasons.append(f'did not {label}: {exc}')
                yield from self._recover(motor)
                break
            if not result['reached']:
                got = 'no reading' if result['position'] is None else f'got to {result["position"]:+.2f}'
                reasons.append(
                    f'did not {label} to within {tolerance:.2f} rad of {end:+.2f} rad in {GRIPPER_TRAVEL_S:g} s ({got})'
                )
        self._task(f'{self._label(motor)}: back to the reference')
        yield from self._travel(motor, home, tolerance, {})
        yield from self._close_firmly(motor)
        travel['rest'] = self.measured(motor)
        report.verification = {'travel': travel, 'span': (ends['close'], ends['open']), 'passed': not reasons}
        report.check = {
            'passed': not reasons,
            'reasons': reasons,
            'lag': None,
            'friction': None,
            'speed': GRIPPER_TRAVEL_SPEED,
            'calibrated': None,
            'travel': travel,
        }

    def _fit_inertia(self, motor, report):
        """Refit the joint's inertia from its moves so far that sped up and slowed down (speed tests and braking),
        into its torque map (saved with its calibration) and its acceleration feed-forward from here on."""
        rows = [
            segment.rows
            for segment in self.segments
            if segment.joint == motor
            and segment.kind in ('ramp', 'brake')
            and (segment.params.get('speed') or 0.0) >= 0.3
        ]
        inertia = analysis.inertia_fit(
            rows,
            self.names.index(motor),
            gravity_fit=report.torque.get('gravity_fit'),
            friction=report.torque.get('friction') or 0.0,
        )
        if inertia is not None:
            self.inertia[motor] = report.torque['inertia'] = inertia

    def _tolerance(self, motor):
        return self.settings[motor].get('tolerance') or 0.03

    def _best_damping(self, report, kp):
        entries = [
            e
            for e in report.grid
            if e['kp'] == kp
            and not e['failed']
            and e['steps']
            and all(s and s['settle_s'] is not None for s in e['steps'])
        ]
        limit = self.settings[report.motor]['ripple_nm']
        quiet = [e for e in entries if (e.get('ripple') or {}).get('std', 0.0) <= limit]  # Not buzzing at rest.
        if not entries:
            return None
        return analysis.best_damping(quiet or entries)['kd']

    # -- tests ---------------------------------------------------------------------------------

    def _grid(self, motor, kp, kd, step, load, entry):
        home, settings = self.home[motor], self.settings[motor]
        index = self.names.index(motor)
        yield from self._stiffen(motor, (kp, kd))
        try:
            yield from self._hold(motor, settings['rest_s'])
            noise = yield from self._measure(motor, 'hold', self._hold(motor, settings['rest_s']), position=home)
            if noise.rows is not None and len(noise.rows):
                entry['ripple'] = analysis.effort_ripple(noise.rows, index)
                if entry.get('noise') is None:
                    entry['noise'] = analysis.speed_noise(noise.rows, index)
            for target in (home + step, home, home - step, home):
                start = self.targets[motor]

                def jump(target=target):
                    self.targets[motor] = target
                    self.velocity[motor] = 0.0
                    yield from self._hold(motor, settings['hold_s'])

                segment = yield from self._measure(motor, 'step', jump(), start=start, target=target)
                entry['steps'].append(
                    analysis.step_response(segment.rows, index, target=target, start=start)
                    if segment.rows is not None and len(segment.rows)
                    else None
                )
            # A short ramp, no farther than the torque map lets this stiffness hold within half the lead cap.
            limit = self.limits[motor]
            reach = settings['grid_ramp_rad']
            if load > 0:
                reach = min(
                    reach,
                    0.5 * settings['lead_fraction'] * limit['max_tracking_error'] * kp / load * reach
                    if load * reach > 0
                    else reach,
                )
            low, high = self._allowed(motor, settings['grid_ramp_speed'])
            target = min(high, home + reach)
            if target - home > 2 * step:
                clear, why = yield from self._clear(motor, home, target)
                if clear:
                    speed = settings['grid_ramp_speed']
                    ramp = yield from self._measure(
                        motor, 'ramp', self._go(motor, target, speed), speed=speed, direction=1
                    )
                    yield from self._go(motor, home, speed)
                    yield from self._hold(motor, settings['rest_s'])
                    if ramp.rows is not None and len(ramp.rows):
                        entry['ramp'] = analysis.ramp_lag(ramp.rows, index, speed=speed)
        finally:
            self.test_gains[motor] = self.gains[motor]

    def _hold_test(self, motor, position, kp, kd, result):
        settings = self.settings[motor]
        index = self.names.index(motor)
        clear, why = yield from self._clear(motor, self.home[motor], position)
        if not clear:
            self._event(f'hold test skipped: {why}')
            return
        yield from self._go(motor, position, settings['characterize_speed'])
        yield from self._stiffen(motor, (kp, kd))
        try:
            yield from self._hold(motor, 0.3)
            segment = yield from self._measure(motor, 'hold', self._hold(motor, 1.0), position=position, kp=kp)
            if segment.rows is not None and len(segment.rows):
                q = analysis.column(segment.rows, index, analysis.POSITION)
                result['error'] = float(np.mean(np.abs(position - q[len(q) // 2 :])))
        finally:
            self.test_gains[motor] = self.gains[motor]
        yield from self._go(motor, self.home[motor], settings['characterize_speed'])
        yield from self._hold(motor, settings['rest_s'])

    def _speed_test(self, motor, low, high, speed, acceleration, results):
        index = self.names.index(motor)
        settings = self.settings[motor]
        for end in (high, low):
            clear, why = yield from self._clear(motor, self.targets[motor], end)
            if not clear:
                self._event(f'speed test shortened: {why}')
                return
            segment = yield from self._measure(
                motor,
                'ramp',
                self._go(motor, end, speed, acceleration=acceleration, deceleration=acceleration),
                speed=speed,
                direction=1 if end == high else -1,
            )
            yield from self._hold(motor, settings['rest_s'])
            lag = (
                analysis.ramp_lag(segment.rows, index, speed=speed)
                if segment.rows is not None and len(segment.rows)
                else None
            )
            results.append(
                dict(
                    lag or {'speed': None, 'mean_lag': None, 'max_lag': None, 'peak_effort': None},
                    target_speed=speed,
                    direction=1 if end == high else -1,
                )
            )
        yield from self._go(motor, self.home[motor], settings['characterize_speed'])

    def _brake_test(self, motor, low, high, speed, deceleration, acceleration, results):
        index = self.names.index(motor)
        settings = self.settings[motor]
        high = low + 0.8 * (high - low)  # Brake short of the end: braking is measured, not the curve's edge.
        yield from self._go(motor, low, settings['characterize_speed'])
        yield from self._hold(motor, settings['rest_s'])
        braking_distance = speed * speed / (2 * deceleration)
        brake_at = high - braking_distance
        if brake_at <= low + speed * speed / (2 * acceleration):
            self._event(f'no room to reach {speed:g} rad/s before braking at {deceleration:g} rad/s2')
            return
        clear, why = yield from self._clear(motor, low, high)
        if not clear:
            self._event(f'braking test skipped: {why}')
            return
        yield from self._go(motor, brake_at, speed, acceleration=acceleration, stop=False)
        segment = yield from self._measure(
            motor,
            'brake',
            self._go(motor, high, speed, deceleration=deceleration),
            speed=speed,
            deceleration=deceleration,
            stop_at=high,
        )
        yield from self._hold(motor, settings['hold_s'])
        if segment.rows is not None and len(segment.rows):
            stop = analysis.braking(self.recording.between(segment.t0, self.recording.last_t), index, stop_at=high)
            if stop is not None:
                stop['deceleration'] = deceleration
            results.append(stop)
        yield from self._go(motor, self.home[motor], settings['characterize_speed'])
        yield from self._hold(motor, settings['rest_s'])

    def _verify(self, motor, low, high, speed, result):
        index = self.names.index(motor)
        settings = self.settings[motor]
        lags = []
        for end in (high, low, self.home[motor]):
            clear, why = yield from self._clear(motor, self.targets[motor], end)
            if not clear:
                self._event(f'verification shortened: {why}')
                break
            segment = yield from self._measure(
                motor,
                'ramp',
                self._go(
                    motor, end, speed, acceleration=settings['acceleration'], deceleration=settings['acceleration']
                ),
                speed=speed,
            )
            yield from self._hold(motor, settings['hold_s'])
            if segment.rows is not None and len(segment.rows):
                lag = np.abs(
                    analysis.column(segment.rows, index, analysis.COMMAND)
                    - analysis.column(segment.rows, index, analysis.POSITION)
                )
                lags.append(float(lag.max()))
        result.update(speed=speed, max_lag=max(lags) if lags else None, span=(low, high))

    # -- views -----------------------------------------------------------------------------

    def progress(self):
        done = sum(report.status in ('done', 'stopped') for report in self.reports.values())
        return {
            'task': self.task,
            'motor': self.current,
            'joints_done': done,
            'joints': len(self.sweep),
            'recovering': self.recovering,
            'events': self.events[-8:],
            'rows': self.recording.rows_total,
            'dropped': self.recording.dropped,
        }

    def _usable(self, motor, report):
        """The joint's usable range today and at the recommended settings (rad), and its swept travel."""
        row, rec = self.travel.get(motor), report.recommendation
        if row is None or self.receiver is None or rec is None or self.limits[motor].get('gripper'):
            return None
        from robot_platform.control.guarded_config import usable_margin

        limit = self.limits[motor]
        lower, upper = row['operational']
        settings = {
            'max_tracking_error': rec.get('max_tracking_error') or limit['max_tracking_error'],
            'max_velocity': rec.get('max_velocity') or limit['max_velocity'] / OVERSPEED_HEADROOM,
            'stop_acceleration': rec.get('stop_acceleration') or limit['stop_acceleration'],
        }
        return {
            'swept': row['swept'][1] - row['swept'][0],
            'today': row['usable'][1] - row['usable'][0],
            'recommended': max(0.0, upper - lower - 2 * usable_margin(settings, self.receiver)),
        }

    def summary(self):
        """Per joint: the recommendation, the measurements behind it and what happened."""
        result = {}
        for motor, report in self.reports.items():
            result[motor] = {
                'label': self._label(motor),
                'current': {
                    'hold_kp': self.gains[motor][0],
                    'hold_kd': self.gains[motor][1],
                    **{key: self.limits[motor][key] for key in ('max_tracking_error', 'stop_acceleration')},
                    # Commanded, as the recommendation's is.
                    'max_velocity': self.limits[motor]['max_velocity'] / OVERSPEED_HEADROOM,
                    **((self.travel.get(motor) or {}).get('today') or {}),
                },
                'status': report.status,
                'verified': {'up': report.verified[1], 'down': report.verified[-1]},
                'torque': None
                if report.torque is None
                else {
                    k: report.torque.get(k)
                    for k in ('gravity_max', 'gravity_worst_at', 'friction', 'span', 'gravity_fit')
                }
                | ({'inertia': report.torque['inertia']} if 'inertia' in report.torque else {}),
                'grid': [
                    {k: e.get(k) for k in ('kp', 'kd', 'multiplier', 'failed')}
                    | {'ripple': (e.get('ripple') or {}).get('std')}
                    | {
                        'overshoot': max((s['overshoot'] for s in e['steps'] if s), default=None),
                        # None: a step never came to rest.
                        'settle_s': (
                            max(s['settle_s'] for s in e['steps'])
                            if e['steps'] and all(s and s['settle_s'] is not None for s in e['steps'])
                            else None
                        ),
                        'steady_error': max(
                            (s['steady_error'] for s in e['steps'] if s and s['steady_error'] is not None), default=None
                        ),
                        'ramp_lag': (e.get('ramp') or {}).get('max_lag'),
                        'why_not': (
                            analysis.grid_check(
                                e,
                                tolerance=self._tolerance(motor),
                                limit=0.5 * self.limits[motor]['max_tracking_error'],
                                ripple_limit=self.settings[motor]['ripple_nm'],
                            )
                            or (None, None)
                        )[1],
                    }
                    for e in report.grid
                ],
                'holds': {str(kp): error for kp, error in report.holds.items()},
                'speeds': report.speeds,
                'decelerations': report.decelerations,
                'verification': report.verification,
                'recommendation': report.recommendation,
                'check': report.check,
                'jog': report.jog,
                'usable': self._usable(motor, report),
                'events': report.events,
            }
        return result

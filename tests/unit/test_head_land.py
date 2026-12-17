"""A head's process never cuts the torque of a head it still holds (helm.head_teleop.land): before it closes, a
powered head goes back as Return (X) takes it, and a faulted one is re-armed first where its receiver holds it. On
2026-12-14 a head that faulted on a late cycle was closed as it was, and fell from straight ahead onto its rest."""

from robot_platform.helm import head_teleop
from robot_platform.helm.head_teleop import land


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Head:
    """HeadTeleop's face to land(): its fault, state and return. A posted 'shutdown' takes it, cycle by cycle, back to
    its reference, then down to its rest, then limp, as its loop would (`steps` sleeps each); `stuck` never gets
    there."""

    def __init__(self, clock, *, fault=None, state='TELEOP', stuck=False):
        self.clock, self.fault, self._state, self.stuck = clock, fault, state, stuck
        self.session, self.restartable, self.returning = object(), True, None
        self.posted, self.restarts, self._finish = [], 0, None

    @property
    def state(self):
        if self._finish is not None and self.clock() >= self._finish and not self.stuck:
            self._state, self.returning = 'DISABLED', None
        return self._state

    def shutdown(self):
        self.posted.append('shutdown')
        self._state, self.returning, self._finish = 'TELEOP', 'centre', self.clock() + 3.0


class Loop:
    def __init__(self, head, name='first'):
        self.head, self.name = head, name

    def post(self, action):
        assert action == 'shutdown'
        self.head.shutdown()


def restarter(refusals):
    """_restart's stand-in: refuses with each of `refusals` in turn, then re-arms (the head holds, a new loop)."""
    refusals = list(refusals)

    def restart(head, loop, placement):
        if refusals:
            return loop, refusals.pop(0)
        head.fault, head._state, head.restarts = None, 'HOLD', head.restarts + 1
        return Loop(head, 'restarted'), None

    return restart


def run(head, clock, **options):
    return land(head, Loop(head), None, clock=clock, sleep=clock.sleep, **options)


def test_a_faulted_head_is_rearmed_where_it_is_held_and_lowered_before_its_torque_goes():
    clock = Clock()
    head = Head(clock, fault='Head receiver stopping: requested_stop · GUI teleoperation cycle exceeded its deadline')
    still = 'Its receiver is still stopping the head: restart it again in a moment'
    loop, unlanded = run(head, clock, restart=restarter([still, still]))
    assert unlanded is None and head.restarts == 1 and loop.name == 'restarted'
    assert head.posted == ['shutdown'] and head.state == 'DISABLED'  # Down at its rest, then limp.
    assert 3.0 <= clock() < 4.0


def test_a_receiver_that_will_not_rearm_leaves_the_head_as_it_is_and_says_why():
    clock = Clock()
    head = Head(clock, fault='Head receiver fault: servo_error')
    loop, unlanded = run(head, clock, restart=restarter(['the receiver cut the torque'] * 1000), rearm_s=2.0)
    assert unlanded == 'the receiver cut the torque' and head.posted == [] and loop.name == 'first'
    assert 2.0 <= clock() < 2.5  # Asked again for rearm_s first: a refusal may pass (a re-arm's late first cycle).
    still = 'Its receiver is still stopping the head: restart it again in a moment'
    head = Head(clock, fault='Head: late')  # Braking for longer than a re-arm waits.
    _, unlanded = run(head, clock, restart=restarter([still] * 1000), rearm_s=1.0)
    assert unlanded == still and head.posted == []


def test_a_powered_head_is_returned_and_a_limp_or_unbuilt_one_is_left():
    clock = Clock()
    head = Head(clock, state='HOLD')
    _, unlanded = run(head, clock, restart=restarter([]))
    assert unlanded is None and head.posted == ['shutdown'] and head.restarts == 0
    for state in head_teleop.LIMP:
        limp = Head(clock, state=state)
        assert run(limp, clock, restart=restarter([]))[1] is None and limp.posted == []
    unbuilt = Head(clock)
    unbuilt.session = None
    assert run(unbuilt, clock, restart=restarter([]))[1] is None and unbuilt.posted == []


def test_a_head_that_does_not_reach_its_rest_in_time_is_reported():
    clock = Clock()
    head = Head(clock, state='TELEOP', stuck=True)
    _, unlanded = run(head, clock, restart=restarter([]), land_s=5.0)
    assert unlanded == 'it was still TELEOP after 5 s' and head.posted == ['shutdown']  # Asked once, not again.


def test_a_rearm_whose_first_cycle_came_late_is_asked_again_and_the_head_lowered():
    # 2026-12-14: the head's restart at close failed once ("GUI teleoperation cycle exceeded its deadline") and the
    # head was closed where it was held, straight ahead: it fell. Asked again, it re-arms and goes down.
    clock = Clock()
    head = Head(clock, fault='Head receiver stopping: requested_stop')
    late = 'GUI teleoperation cycle exceeded its deadline'
    loop, unlanded = run(head, clock, restart=restarter([late, late]))
    assert unlanded is None and head.restarts == 1 and head.posted == ['shutdown'] and head.state == 'DISABLED'


def test_a_restart_times_its_first_cycle_from_after_the_rearm():
    from types import SimpleNamespace

    from robot_platform.helm.head_teleop import HeadTeleop

    times, cycles = iter([10.0, 10.08, 10.09]), []

    class Session:
        lifecycle = SimpleNamespace(state='HOLD')
        controller = SimpleNamespace(status={})

        def recover(self):
            return True  # A slow re-arm: the clock moves on 80 ms meanwhile.

        def cycle(self, *, action, started_at, **options):
            cycles.append((action, started_at))
            return {'action': action}

    head = object.__new__(HeadTeleop)
    head._aims = 0
    head.fault, head.session, head.receiver, head.restarts = (
        'Head receiver stopping: requested_stop',
        Session(),
        object(),
        0,
    )
    head.clock = lambda: next(times)
    head.restart()
    assert head.fault is None and cycles == [('disengage', 10.0)]  # Its deadline runs from after the re-arm.


def test_closing_disables_a_head_only_at_its_rest_and_leaves_one_held_elsewhere_to_its_service():
    # Anywhere but its rest the head's service parks it before the torque goes (head_controller); a disable sent
    # here would drop it from where it is held (2026-12-14).
    from types import SimpleNamespace

    from robot_platform.helm.head_teleop import HeadTeleop

    def head(position, state='HOLD'):
        sent = []
        h = object.__new__(HeadTeleop)
        h.session = SimpleNamespace(
            owned=True,
            last_feedback=[{'name': 'head_pan', 'position': 3.13}, {'name': 'head_tilt', 'position': position}],
            lifecycle=SimpleNamespace(state=state),
            controller=SimpleNamespace(disable=lambda: sent.append('disable')),
        )
        h.names, h.tolerance = ['head_pan', 'head_tilt'], {'head_pan': 0.05, 'head_tilt': 0.05}
        h.rest, h.rest_target = {'head_pan': 3.132, 'head_tilt': 2.211}, {'head_pan': 3.132, 'head_tilt': 2.211}
        h._closers = []
        h.close()
        return sent

    assert head(3.129) == []  # Held straight ahead: left to its service, which parks it.
    assert head(2.22) == ['disable']  # At its rest: its torque may go.
    assert head(3.129, state='DISABLED') == ['disable']  # Limp already: nothing to drop.


def test_the_heads_service_is_given_time_to_park_before_it_is_killed():
    from robot_platform.control.live_receiver import LiveReceiver
    from robot_platform.neck.head import HeadReceiver

    # Two servos, at most 4 s each (feetech::PARK_SERVO_S), with room for its last report.
    assert HeadReceiver.CLOSE_WAIT_S >= 2 * 4.0 + 2 and LiveReceiver.CLOSE_WAIT_S == 3.0

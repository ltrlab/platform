"""The Agent input end to end on the virtual receiver: an agent's checked moves (helm.agent.AgentPlanner) drive the
actual Rust receiver through the lifecycle in place of the leaders. The agent engages from Hold only and Engage moves
nothing; a move reaches its goal on a smooth path; a move that brings the hands together is refused before it is sent;
the agent's Hold holds, its look steers the head, and its frames are labelled agent."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_platform.helm.agent import AgentError, AgentPlanner
from robot_platform.helm.session import HelmSession
from robot_platform.helm.teleop import TeleopCore, TeleopSession
from robot_platform.simulation.control_harness import default_binary
from robot_platform.simulation.native_collision import library_path
from robot_platform.teleop.agent_source import shortest_duration, shortest_path_duration
from robot_platform.teleop.headset_source import READY

ROOT = Path(__file__).resolve().parents[2]
DEVICES = ROOT / 'config/devices'
SEED = ROOT / 'docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json'

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not default_binary().is_file() or not library_path().is_file(),
        reason='Build control_harness and the robot_collision library first',
    ),
]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture(scope='module')
def agent(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('agent')
    helm = HelmSession(
        DEVICES / 'minerva-joint-calibration.json',
        runs=tmp_path / 'runs',
        limits=DEVICES / 'minerva-production-01-joint-limits.json',
        seed=SEED,
    )
    assert helm.saved_limits is not None, helm.saved_limits_error
    session = TeleopSession(
        helm,
        DEVICES / 'minerva-teleop.json',
        runs=tmp_path / 'runs',
        leaders=SimpleNamespace(saved=None, missing=lambda routes: []),
    )
    clock = Clock()
    core = TeleopCore(dict(session._bundle(), source={'kind': 'agent'}), clock=clock)
    core.build()
    yield SimpleNamespace(core=core, clock=clock)
    core.close()
    helm.close()


def state(core):
    return core.session.lifecycle.state


def run(core, clock, key=None, *, until=None, seconds=None, limit=4000):
    cycles = limit if seconds is None else max(1, round(seconds / core.period_s))
    for _ in range(cycles):
        core.tick(key, clock())
        key = None
        clock.now += core.period_s
        assert core.fault is None, core.fault
        if until is not None and until(core):
            return
    assert until is None, f'still {state(core)}: {core.message}'


def target(core, clock):
    return core.source.snapshot(clock(), core._measured())['target']


def test_the_agent_engages_from_hold_only_and_engage_moves_nothing(agent):
    core, clock = agent.core, agent.clock
    run(core, clock, 'I', until=lambda c: state(c) == 'IDLE')
    with pytest.raises(ValueError, match='Hold only'):  # Engage from Idle would enable the motors: the operator's.
        core.agent_command({'op': 'engage'})
    with pytest.raises(ValueError, match='move, path, stop, engage, hold or look'):
        core.agent_command({'op': 'enable'})
    run(core, clock, 'E', until=lambda c: state(c) == 'HOLD')
    before = core._measured()
    assert core.agent_command({'op': 'engage'}) == {'asked': 'engage'}
    run(core, clock, until=lambda c: state(c) == 'TELEOP')
    run(core, clock, seconds=0.2)
    after = core._measured()
    assert max(abs(after[name] - before[name]) for name in before) < 1e-3
    assert core._capture_label() == {'authority': 'agent', 'lifecycle': 'TELEOP'}
    assert core.view()['agent']['following'] is True


def test_a_checked_move_reaches_its_goal_through_the_receiver(agent):
    core, clock = agent.core, agent.clock
    planner = AgentPlanner(core.agent_command({'op': 'setup'}))
    assert set(planner.arms) == {'left', 'right'} and set(planner.grippers) == {'left', 'right'}
    start = target(core, clock)
    goal = planner.named('ready')
    checked = planner.check(start, goal, named=True)
    assert checked['samples'] > 10
    duration = shortest_duration(start, goal, planner.speeds)
    with pytest.raises(ValueError, match='Too fast'):  # The loop times it again.
        core.agent_command({'op': 'move', 'goal': goal, 'duration_s': duration / 2})
    assert core.agent_command({'op': 'move', 'goal': goal, 'duration_s': duration})['move'] == 1
    run(core, clock, seconds=duration + 0.5)
    assert core.source.finished['reached'] is True
    for arm in ('left', 'right'):
        assert planner.cad(arm, core._measured()) == pytest.approx(READY[arm], abs=1e-3)
    # The hands sit where the headset's ready pose puts them: ahead of the shoulders (-y), one each side of x.
    left, right = planner.hand('left', core._measured())[0], planner.hand('right', core._measured())[0]
    assert left[0] > 0.2 and right[0] < -0.2 and left[1] < -0.25 and right[1] < -0.25


def test_a_move_that_brings_the_hands_together_is_refused_before_it_is_sent(agent):
    core, clock = agent.core, agent.clock
    planner = AgentPlanner(core.agent_command({'op': 'setup'}))
    pose = target(core, clock)
    for _ in range(2):  # Each hand 12 cm toward the other, twice: they would meet.
        goal = dict(planner.motors('left', planner.reach('left', pose, [-0.12, 0.0, 0.0])))
        goal.update(planner.motors('right', planner.reach('right', pose, [0.12, 0.0, 0.0])))
        try:
            planner.check(pose, goal)
        except AgentError as exc:
            assert 'within' in str(exc) and 'choose another way' in str(exc)
            break
        pose = {**pose, **goal}
    else:
        pytest.fail('The hands met and nothing refused it')
    with pytest.raises(AgentError, match='Too far at once'):
        planner.check(pose, dict(planner.motors('left', [0.8, -0.3, -1.6, -0.7, 0.0, 0.0])))
    with pytest.raises(AgentError, match='usable range'):
        planner.check(pose, {'left_arm_j1': 3.0})


def test_a_checked_path_is_followed_through_its_waypoints_without_stopping(agent):
    core, clock = agent.core, agent.clock
    planner = AgentPlanner(core.agent_command({'op': 'setup'}))
    start = target(core, clock)
    left = planner.cad('left', start)
    # Out along J1 and J4 and back by another way: 12 fine waypoints, ending where it began on J1.
    ways = [[left[0] + 0.05 * min(k, 12 - k), *left[1:3], left[3] + 0.04 * k, *left[4:]] for k in range(1, 13)]
    points = [planner.motors('left', way) for way in ways]
    checked = planner.check_path(start, points)
    assert checked['samples'] >= len(points)
    duration = shortest_path_duration(start, points, planner.speeds)
    with pytest.raises(ValueError, match='Too fast'):
        core.agent_command({'op': 'path', 'points': points, 'duration_s': duration / 2})
    answer = core.agent_command({'op': 'path', 'points': points, 'duration_s': duration})
    assert answer['points'] == 12
    # Midway the commanded arm is moving, not parked on a waypoint.
    run(core, clock, seconds=duration / 2)
    here = target(core, clock)
    run(core, clock, seconds=0.05)
    assert max(abs(target(core, clock)[name] - here[name]) for name in points[0]) > 0.005
    run(core, clock, seconds=duration / 2 + 0.5)
    assert core.source.finished == {'id': answer['move'], 'reached': True, 'at': core.source.finished['at']}
    assert planner.cad('left', core._measured()) == pytest.approx(ways[-1], abs=2e-3)
    assert planner.cad('right', core._measured()) == pytest.approx(planner.cad('right', start), abs=1e-3)
    # A path is checked along its whole length: one that ends clear but passes out of range is refused.
    with pytest.raises(AgentError, match='usable range at point 0'):
        planner.check_path(target(core, clock), [{'left_arm_j1': 3.0}, {'left_arm_j1': 0.0}])


def test_the_agents_hold_holds_and_its_look_steers_the_head(agent):
    core, clock = agent.core, agent.clock
    core.agent_command({'op': 'look', 'yaw': 0.2, 'pitch': -0.1})
    run(core, clock, seconds=0.5)
    head = core.view()['head']
    assert head['source'] == 'headset' and head['joints']['neck_z'] == pytest.approx(0.2, abs=1e-6)
    core.agent_command({'op': 'move', 'goal': {'left_arm_j1': -0.2}, 'duration_s': 5.0})
    run(core, clock, seconds=0.5)
    core.agent_command({'op': 'hold'})
    run(core, clock, until=lambda c: state(c) == 'HOLD')
    run(core, clock, seconds=0.05)  # The next cycle sees Hold and drops the move.
    assert core.source.move is None and core.source.finished['reached'] is False
    assert 'Held by the agent' in core.message
    with pytest.raises(ValueError, match='only while engaged'):
        core.agent_command({'op': 'move', 'goal': {'left_arm_j1': 0.0}, 'duration_s': 5.0})

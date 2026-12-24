"""The agent's moves as the loop's target (teleop.agent_source), without a receiver: what each lifecycle state gives,
what a move may ask, and the requests an agent may make."""

import math

import pytest

from robot_platform.teleop.agent_source import (
    AGENT_MAX_RAD_S,
    AgentSource,
    MAX_DURATION_S,
    MIN_DURATION_S,
    PEAK,
    joint_speeds,
    min_jerk,
    shortest_duration,
    validate_request,
)

NAMES = ('left_arm_j1', 'left_arm_j2', 'left_gripper')
REPORT = [
    {'motor': 'left_arm_j1', 'usable': [-1.0, 1.0], 'receiver_cap': 0.8, 'opens': None},
    {'motor': 'left_arm_j2', 'usable': [-1.5, 0.5], 'receiver_cap': 4.0, 'opens': None},
    {'motor': 'left_gripper', 'usable': [0.0, 5.0], 'receiver_cap': 10.0, 'opens': 1},
]
MEASURED = {'left_arm_j1': 0.1, 'left_arm_j2': -0.2, 'left_gripper': 0.0}


def positions(rows):
    return {row['name']: row['position'] for row in rows}


def following(source, now=0.0):
    """Engaged: ENGAGING aligns to where the arms are, then TELEOP follows."""
    source.target('HOLD', now, MEASURED)
    source.target('ENGAGING', now, MEASURED)
    source.target('TELEOP', now, MEASURED)
    return source


def test_a_minimum_jerk_move_starts_and_ends_at_rest_and_its_speeds_stay_under_the_caps():
    assert min_jerk(0.0) == 0.0 and min_jerk(1.0) == 1.0 and min_jerk(0.5) == pytest.approx(0.5)
    assert min_jerk(-1) == 0.0 and min_jerk(2) == 1.0
    speeds = joint_speeds(REPORT, NAMES)
    # Half the receiver's cap, an arm joint's never over AGENT_MAX_RAD_S; a gripper's motor turns faster.
    assert speeds == {'left_arm_j1': 0.4, 'left_arm_j2': AGENT_MAX_RAD_S, 'left_gripper': 5.0}
    assert shortest_duration(MEASURED, {'left_arm_j1': 0.9}, speeds) == pytest.approx(PEAK * 0.8 / 0.4)
    assert shortest_duration(MEASURED, {'left_arm_j1': 0.1}, speeds) == MIN_DURATION_S
    with pytest.raises(ValueError, match='no receiver speed cap'):
        joint_speeds([dict(REPORT[0], receiver_cap=None)], NAMES[:1])
    assert validate_request({'kind': 'agent'}) == {'kind': 'agent'}
    with pytest.raises(ValueError, match='no options'):
        validate_request({'kind': 'agent', 'speed': 2})


def test_held_the_target_is_where_the_arms_are_and_engage_moves_nothing():
    source = AgentSource(NAMES, REPORT)
    assert source.target('IDLE', 0.0, {'left_arm_j1': 0.1}) is None  # No complete reading yet.
    assert positions(source.target('HOLD', 0.0, MEASURED)) == MEASURED
    moved = dict(MEASURED, left_arm_j1=0.3)
    assert positions(source.target('ENGAGING', 0.1, moved)) == moved  # Aligned to where the arms are.
    assert positions(source.target('ENGAGING', 0.2, MEASURED)) == moved  # Held while it aligns.
    assert positions(source.target('TELEOP', 0.3, MEASURED)) == moved
    assert source.target('DISABLED', 0.4, MEASURED) is None
    assert source.aligned is None  # Disabled: the next Engage aligns anew.


def test_a_move_follows_a_smooth_path_to_its_goal_then_holds_it():
    source = following(AgentSource(NAMES, REPORT))
    answer = source.command({'op': 'move', 'goal': {'left_arm_j1': 0.5}, 'duration_s': 2.0}, 'TELEOP', 1.0)
    assert answer == {'move': 1, 'duration_s': 2.0}
    halfway = positions(source.target('TELEOP', 2.0, MEASURED))
    assert halfway['left_arm_j1'] == pytest.approx(0.3) and halfway['left_arm_j2'] == -0.2  # The others stay.
    assert positions(source.target('TELEOP', 2.5, MEASURED))['left_arm_j1'] == pytest.approx(0.1 + 0.4 * min_jerk(0.75))
    assert positions(source.target('TELEOP', 3.0, MEASURED))['left_arm_j1'] == pytest.approx(0.5)
    assert source.finished == {'id': 1, 'reached': True, 'at': 3.0} and source.move is None
    assert positions(source.target('TELEOP', 9.0, MEASURED))['left_arm_j1'] == pytest.approx(0.5)  # Held.
    view = source.snapshot(9.0, MEASURED)
    assert view['following'] and view['move'] is None and view['finished'] == {'id': 1, 'reached': True}
    assert view['target']['left_arm_j1'] == pytest.approx(0.5) and view['measured'] == MEASURED


def test_a_new_move_starts_where_the_last_one_got_to_and_stop_ends_it_there():
    source = following(AgentSource(NAMES, REPORT))
    source.command({'op': 'move', 'goal': {'left_arm_j1': 0.9}, 'duration_s': 4.0}, 'TELEOP', 0.0)
    source.target('TELEOP', 2.0, MEASURED)
    midway = source.position(2.0)['left_arm_j1']
    source.command({'op': 'move', 'goal': {'left_arm_j1': -0.5}, 'duration_s': 5.0}, 'TELEOP', 2.0)
    assert source.finished == {'id': 1, 'reached': False, 'at': 2.0}  # Replaced before its end.
    assert positions(source.target('TELEOP', 2.0, MEASURED))['left_arm_j1'] == pytest.approx(midway)  # No step.
    assert source.command({'op': 'stop'}, 'TELEOP', 3.0) == {'stopped': 2}
    stopped = source.position(3.0)['left_arm_j1']
    assert positions(source.target('TELEOP', 6.0, MEASURED))['left_arm_j1'] == pytest.approx(stopped)
    assert source.command({'op': 'stop'}, 'TELEOP', 6.0) == {'stopped': None}


def test_a_hold_drops_the_move_and_engage_aligns_again_from_where_the_arms_are():
    source = following(AgentSource(NAMES, REPORT))
    source.command({'op': 'move', 'goal': {'left_arm_j1': 0.9}, 'duration_s': 4.0}, 'TELEOP', 0.0)
    source.target('TELEOP', 1.0, MEASURED)
    assert positions(source.target('HOLD', 1.1, MEASURED)) == MEASURED
    assert source.move is None and source.finished['reached'] is False
    moved = dict(MEASURED, left_arm_j2=0.0)
    assert positions(source.target('ENGAGING', 2.0, moved)) == moved


@pytest.mark.parametrize(
    ('request_', 'state', 'message'),
    [
        ({'op': 'move', 'goal': {'left_arm_j1': 0.2}, 'duration_s': 1.0}, 'HOLD', 'only while engaged'),
        ({'op': 'move', 'goal': {'head_pan': 0.2}, 'duration_s': 1.0}, 'TELEOP', 'no head_pan'),
        ({'op': 'move', 'goal': {'left_arm_j1': 1.2}, 'duration_s': 9.0}, 'TELEOP', 'outside its usable range'),
        ({'op': 'move', 'goal': {'left_arm_j1': math.nan}, 'duration_s': 9.0}, 'TELEOP', 'outside its usable range'),
        ({'op': 'move', 'goal': {'left_arm_j1': 0.9}, 'duration_s': 1.0}, 'TELEOP', 'Too fast'),
        ({'op': 'move', 'goal': {'left_arm_j1': 0.2}, 'duration_s': MAX_DURATION_S + 1}, 'TELEOP', 'takes'),
        ({'op': 'move', 'goal': {}, 'duration_s': 1.0}, 'TELEOP', 'at least one motor'),
        ({'op': 'move', 'goal': {'left_arm_j1': 0.2}}, 'TELEOP', 'goal and a duration'),
        ({'op': 'engage'}, 'IDLE', 'Hold only'),
        ({'op': 'engage'}, 'DISABLED', 'Hold only'),
        ({'op': 'hold'}, 'HOLD', 'not engaged'),
        ({'op': 'look', 'yaw': 0.1}, 'TELEOP', 'yaw and pitch'),
        ({'op': 'look', 'yaw': 4.0, 'pitch': 0.0}, 'TELEOP', 'half turn'),
        ({'op': 'enable'}, 'IDLE', 'move, path, stop, engage, hold or look'),
        ({'op': 'disable'}, 'TELEOP', 'move, path, stop, engage, hold or look'),
    ],
)
def test_requests_the_agent_may_not_make_are_refused_and_change_nothing(request_, state, message):
    source = following(AgentSource(NAMES, REPORT))
    with pytest.raises(ValueError, match=message):
        source.command(request_, state, 0.0)
    assert source.move is None and source.wanted is None and source.look is None


def test_engage_and_hold_are_asked_once_and_only_where_they_apply():
    source = AgentSource(NAMES, REPORT)
    assert source.command({'op': 'engage'}, 'HOLD', 0.0) == {'asked': 'engage'}
    assert source.action_wanted('IDLE') is None  # Never Engage from Idle, which would enable the motors.
    source.command({'op': 'engage'}, 'HOLD', 0.0)
    assert source.action_wanted('HOLD') == 'engage' and source.action_wanted('HOLD') is None
    source.command({'op': 'hold'}, 'TELEOP', 0.0)
    assert source.action_wanted('TELEOP') == 'disengage'


def test_a_look_is_handed_to_the_head_about_every_20_ms():
    source = AgentSource(NAMES, REPORT)
    assert source.look_due(0.0) is None
    source.command({'op': 'look', 'yaw': 0.3, 'pitch': -0.2}, 'HOLD', 0.0)
    assert source.look_due(1.0) == (0.3, -0.2)
    assert source.look_due(1.01) is None and source.look_due(1.02) == (0.3, -0.2)


def test_a_path_goes_through_its_waypoints_without_stopping_and_stays_under_the_speeds():
    from robot_platform.teleop.agent_source import (
        MAX_PATH_SEGMENT_RAD,
        PATH_RAMP_S,
        path_lengths,
        path_share,
        shortest_path_duration,
    )

    source = following(AgentSource(NAMES, REPORT))
    speeds = joint_speeds(REPORT, NAMES)
    points = [
        {'left_arm_j1': 0.3, 'left_arm_j2': -0.2},
        {'left_arm_j1': 0.3, 'left_arm_j2': -0.5},
        {'left_arm_j1': 0.5, 'left_arm_j2': -0.6},
    ]
    lengths = path_lengths(MEASURED, points, speeds)
    assert lengths == pytest.approx([0.5, 1.25, 1.75])  # Each stretch as long as its slowest joint at 0.4 rad/s.
    fastest = shortest_path_duration(MEASURED, points, speeds)
    assert fastest == pytest.approx(1.75 + PATH_RAMP_S)
    with pytest.raises(ValueError, match='Too fast'):
        source.command({'op': 'path', 'points': points, 'duration_s': fastest * 0.9}, 'TELEOP', 1.0)
    answer = source.command({'op': 'path', 'points': points, 'duration_s': fastest}, 'TELEOP', 1.0)
    assert answer == {'move': 1, 'duration_s': fastest, 'points': 3}
    # Sampled finely: every joint under its speed the whole way, moving through the waypoints (no stop there), and
    # each waypoint passed through exactly.
    step, last, fastest_seen, slowest_mid = 0.0025, dict(MEASURED), {}, None
    passed = [False] * len(points)
    for k in range(1, int(fastest / step) + 2):
        now = 1.0 + k * step
        pose = source.position(now)
        for name in ('left_arm_j1', 'left_arm_j2'):
            fastest_seen[name] = max(fastest_seen.get(name, 0.0), abs(pose[name] - last[name]) / step)
        if PATH_RAMP_S < k * step < fastest - PATH_RAMP_S:
            moved = max(abs(pose[name] - last[name]) / step / speeds[name] for name in points[0])
            slowest_mid = moved if slowest_mid is None else min(slowest_mid, moved)
        for index, point in enumerate(points):
            passed[index] |= all(abs(pose[name] - value) < 2e-3 for name, value in point.items())
        last = pose
    assert all(passed)
    assert all(fastest_seen[name] <= speeds[name] * 1.001 for name in fastest_seen)
    assert slowest_mid == pytest.approx(1.0, abs=0.01)  # Cruising at the limit between the ramps: no pause.
    assert pose['left_gripper'] == MEASURED['left_gripper']  # A motor the path does not name stays put.
    rows = positions(source.target('TELEOP', 1.0 + fastest + 0.01, MEASURED))
    assert rows['left_arm_j1'] == 0.5 and rows['left_arm_j2'] == -0.6
    assert source.snapshot()['finished'] == {'id': 1, 'reached': True} and source.move is None
    assert path_share(0.0, 3.0) == 0.0 and path_share(3.0, 3.0) == 1.0 and path_share(1.5, 3.0) == pytest.approx(0.5)
    assert path_share(0.2, 0.4) == pytest.approx(0.5)  # Shorter than two ramps: all ramp.

    # Refused: a coarse path, points naming different motors, a point out of range, an empty path.
    for bad, why in (
        ([{'left_arm_j1': 0.5 + MAX_PATH_SEGMENT_RAD + 0.05}], 'between waypoints'),
        ([{'left_arm_j1': 0.5}, {'left_arm_j2': -0.6}], 'same motors'),
        ([{'left_arm_j1': 0.7}, {'left_arm_j1': 0.9}, {'left_arm_j1': 1.1}], 'usable range'),
        ([], '1 to'),
    ):
        with pytest.raises(ValueError, match=why):
            source.command({'op': 'path', 'points': bad, 'duration_s': 20.0}, 'TELEOP', 10.0)
    assert source.move is None
    with pytest.raises(ValueError, match='Engage first'):
        source.command({'op': 'path', 'points': points, 'duration_s': 20.0}, 'HOLD', 10.0)


def test_a_path_stopped_part_way_holds_where_it_got_to():
    source = following(AgentSource(NAMES, REPORT))
    points = [{'left_arm_j1': 0.1 + 0.1 * k} for k in range(1, 6)]
    source.command({'op': 'path', 'points': points, 'duration_s': 4.0}, 'TELEOP', 0.0)
    source.target('TELEOP', 2.0, MEASURED)
    assert source.snapshot(2.0)['move']['points'] == 5
    assert source.command({'op': 'stop'}, 'TELEOP', 2.0) == {'stopped': 1}
    held = positions(source.target('TELEOP', 3.0, MEASURED))['left_arm_j1']
    assert held == pytest.approx(0.35, abs=1e-6) and source.snapshot()['finished'] == {'id': 1, 'reached': False}

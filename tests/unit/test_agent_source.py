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
        ({'op': 'enable'}, 'IDLE', 'move, stop, engage, hold or look'),
        ({'op': 'disable'}, 'TELEOP', 'move, stop, engage, hold or look'),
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

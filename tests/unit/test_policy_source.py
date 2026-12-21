"""A policy's chunks as the loop's target: aligning to a preview, following in real time from the row for now,
crossfading between chunks, and holding (no target) when chunks go stale."""

import numpy as np
import pytest

from robot_platform.teleop.policy_source import PolicySource


def positions(rows):
    return None if rows is None else [round(row['position'], 6) for row in rows]


def ramp(start, rows=11, step=0.1):
    """Two joints moving +step and -step a row from `start`: row k is meant for k * 0.1 s after the observation."""
    return [[start + k * step, -(start + k * step)] for k in range(rows)]


def source(**options):
    return PolicySource(('a', 'b'), action_dt=0.1, **options)


def test_hold_previews_the_first_row_engage_aligns_to_it_and_following_holds_it_until_the_first_chunk():
    policy = source()
    assert policy.target('IDLE', 0.0) is None and policy.wants('IDLE', 0.0) is None  # Nothing asked before Enable.
    assert policy.target('HOLD', 1.0) is None and policy.wants('HOLD', 0.0) == 'preview'
    policy.asked(1, 1.0, 'preview')
    assert policy.wants('HOLD', 0.0) is None  # One request at a time.
    assert policy.receive(1, ramp(0.5), 1.3)
    assert positions(policy.target('HOLD', 1.4)) == [0.5, -0.5]  # The preview's first row, unmoving.
    assert positions(policy.target('ENGAGING', 2.0)) == [0.5, -0.5]  # Engage aligns to it.
    assert policy.wants('HOLD', 0.0) is None  # Previewed once.
    assert positions(policy.target('TELEOP', 3.0)) == [0.5, -0.5]  # Following begins: hold it until a chunk arrives.
    assert policy.wants('TELEOP', 0.0) == 'rollout'
    policy.asked(2, 3.0, 'rollout')
    assert positions(policy.target('TELEOP', 3.5)) == [0.5, -0.5]


def test_a_late_chunk_starts_at_the_row_for_now_and_the_next_crossfades_in():
    policy = source(blend_s=0.2)
    policy.target('HOLD', 0.0)
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, ramp(0.0), 0.2)
    policy.target('TELEOP', 1.0)
    policy.asked(2, 1.0, 'rollout')  # Observed at 1.0 s...
    assert policy.receive(2, ramp(1.0), 1.25)  # ...answered 0.25 s later.
    # The first crossfades from the row the arms aligned to, never a step onto it (0.17 rad on the arms, 2026-12-21).
    assert positions(policy.target('TELEOP', 1.25)) == pytest.approx([0.0, 0.0])
    assert positions(policy.target('TELEOP', 1.35)) == pytest.approx([0.675, -0.675])
    assert positions(policy.target('TELEOP', 1.45)) == [1.45, -1.45]  # Row 4.5: the rows already past are skipped.
    policy.asked(3, 1.5, 'rollout')
    policy.receive(3, ramp(2.0), 1.6)  # It disagrees: 2.0 + 0.1 * 1 at 1.6 s against 1.6 from the first.
    assert positions(policy.target('TELEOP', 1.6)) == [1.6, -1.6]  # Arrival: still all the old chunk,
    assert positions(policy.target('TELEOP', 1.7)) == pytest.approx([1.95, -1.95])  # then half way at 0.1 s,
    assert positions(policy.target('TELEOP', 1.8)) == pytest.approx([2.3, -2.3])  # then only the new one.
    sequences = [policy.target('TELEOP', 1.8 + i / 100)[0]['sequence'] for i in range(5)]
    assert sequences == sorted(set(sequences))  # A new sample every cycle: never counted as a miss.


def test_a_stale_chunk_gives_no_target_and_a_dead_worker_is_given_up():
    policy = source(max_age_s=0.5)
    policy.target('HOLD', 0.0)
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, ramp(0.0), 0.1)
    policy.target('TELEOP', 1.0)
    policy.asked(2, 1.0, 'rollout')
    policy.receive(2, ramp(1.0), 1.1)
    assert policy.target('TELEOP', 1.4) is not None
    assert policy.target('TELEOP', 1.6) is None  # Past max_age_s from its observation: hold, as for lost leaders.
    assert policy.stale_cycles == 1
    policy.asked(3, 1.6, 'rollout')
    assert policy.wants('TELEOP', 0.0) is None
    policy.target('TELEOP', 2.2)  # Unanswered for over max_age_s: given up, asked again.
    assert policy.wants('TELEOP', 0.0) == 'rollout' and 'did not answer' in policy.last_error
    assert not policy.receive(3, ramp(9.0), 2.3)  # Its late answer is dropped.


def test_following_before_any_chunk_holds_the_aligned_row_only_briefly():
    policy = source(max_age_s=0.5)
    policy.target('HOLD', 0.0)
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, ramp(0.2), 0.1)
    assert positions(policy.target('TELEOP', 1.0)) == [0.2, -0.2]
    assert positions(policy.target('TELEOP', 1.4)) == [0.2, -0.2]
    assert policy.target('TELEOP', 1.6) is None  # No rollout chunk within max_age_s of following: hold.


def test_hold_ends_the_rollout_and_engage_aligns_anew_from_where_the_arms_are():
    policy = source()
    policy.target('HOLD', 0.0)
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, ramp(0.0), 0.1)
    policy.target('TELEOP', 1.0)
    policy.asked(2, 1.0, 'rollout')
    policy.receive(2, ramp(1.0), 1.1)
    assert policy.target('TELEOP', 1.2) is not None
    assert policy.target('HOLD', 1.3) is None  # Paused: the rollout's chunks are not followed again,
    assert policy.wants('HOLD', 0.0) == 'preview'  # and a new preview is asked for from where the arms hold.
    policy.asked(3, 1.3, 'preview')
    policy.receive(3, ramp(1.3), 1.5)
    assert positions(policy.target('ENGAGING', 1.6)) == [1.3, -1.3]
    assert policy.target('DISABLED', 2.0) is None and policy.wants('HOLD', 0.0) == 'preview'  # Disabled: all forgotten.


def test_answers_are_matched_to_their_request_and_checked():
    policy = source()
    policy.target('HOLD', 0.0)
    assert not policy.receive(7, ramp(0.0), 0.1)  # Nothing asked.
    policy.asked(1, 0.0, 'preview')
    assert not policy.receive(2, ramp(0.0), 0.1)  # Another request's answer.
    with pytest.raises(ValueError, match=r'finite \(rows, 2\) chunk'):
        policy.receive(1, [[0.0, 1.0, 2.0]], 0.1)
    policy.asked(2, 0.2, 'preview')
    with pytest.raises(ValueError, match='finite'):
        policy.receive(2, [[0.0, float('nan')]], 0.3)
    policy.asked(3, 0.4, 'preview')
    policy.failed(3, 'CUDA out of memory')
    assert policy.wants('HOLD', 0.0) == 'preview' and policy.last_error == 'CUDA out of memory'
    policy.asked(4, 0.5, 'preview')  # A one-row chunk is a pose: held.
    assert policy.receive(4, np.array([0.3, -0.3]), 0.6)
    assert positions(policy.target('HOLD', 0.7)) == [0.3, -0.3]
    for bad in ({'action_dt': 0}, {'action_dt': 0.1, 'max_age_s': -1}, {'action_dt': 0.1, 'blend_s': float('nan')}):
        with pytest.raises(ValueError):
            PolicySource(('a',), **bad)


def test_a_simulated_policy_starts_where_its_demonstrations_did_the_first_time_only():
    """The arms hang when a session opens: Engage raises them to the pose, and after that it plans from where they are."""
    policy = source(start=[0.7, -0.7])
    policy.target('IDLE', 0.0)
    policy.target('HOLD', 1.0)
    assert policy.wants('HOLD', 0.0) is None  # It asks the policy nothing from the hanging pose.
    assert positions(policy.target('HOLD', 1.1)) == [0.7, -0.7]
    assert positions(policy.target('ENGAGING', 2.0)) == [0.7, -0.7]
    assert positions(policy.target('TELEOP', 3.0)) == [0.7, -0.7] and policy.wants('TELEOP', 0.0) == 'rollout'
    policy.target('HOLD', 4.0)  # Held, perhaps with the cube in hand.
    assert policy.wants('HOLD', 0.0) == 'preview'
    for wrong in ([0.7], [0.7, float('nan')]):
        with pytest.raises(ValueError, match='position for each'):
            source(start=wrong)


def test_disabling_before_the_first_rollout_keeps_the_start():
    policy = source(start=[0.7, -0.7])
    policy.target('HOLD', 0.0)
    policy.wants('HOLD', 0.0)
    policy.target('DISABLED', 1.0)
    policy.target('HOLD', 2.0)
    assert policy.wants('HOLD', 0.0) is None and positions(policy.target('HOLD', 2.1)) == [0.7, -0.7]


def test_a_policy_is_followed_for_as_long_as_it_asks_before_it_is_asked_again():
    """Asked again at once, one that learned to wait a moment and then move waits for ever."""
    policy = source(replan_s=0.6)
    policy.target('HOLD', 0.0)
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, ramp(0.0), 0.1)
    policy.target('TELEOP', 1.0)
    assert policy.wants('TELEOP', 1.0) == 'rollout'  # Nothing to follow yet.
    policy.asked(2, 1.0, 'rollout')
    policy.receive(2, ramp(1.0), 1.1)
    assert policy.wants('TELEOP', 1.1) is None and policy.wants('TELEOP', 1.59) is None
    assert policy.wants('TELEOP', 1.6) == 'rollout'  # 0.6 s after what it saw, not after it answered.
    policy.target('HOLD', 1.7)
    policy.target('TELEOP', 1.8)
    assert policy.wants('TELEOP', 1.8) == 'rollout'  # A new rollout starts from where the arms are now.
    assert source().wants('HOLD', 0.0) == 'preview' and source().replan_s == 0.0
    for wrong in (-0.1, 1.0, float('nan'), '0.5'):
        with pytest.raises(ValueError, match='replan_s'):
            source(replan_s=wrong)


def test_a_target_just_past_a_joints_end_is_held_there_and_one_far_past_it_is_left_for_the_lifecycle_to_refuse():
    policy = source(ranges=[(0.0, 5.0), (-1.0, 1.0)])
    policy.asked(1, 0.0, 'preview')
    policy.receive(1, [[-0.4, 0.5]], 0.0)
    assert positions(policy.target('HOLD', 0.1)) == [0.0, 0.5]  # Engage aligns to the end, too.
    assert policy.snapshot()['at_end'] == ['a']
    for request, (answer, target, held) in enumerate(
        [
            ([-0.0953, 1.15], [0.0, 1.0], ['a', 'b']),  # Either end, within a tenth of each range.
            ([0.2, -1.0], [0.2, -1.0], []),  # Inside, and at an end exactly: as answered.
            ([-0.6, 1.3], [-0.6, 1.3], []),  # Further out than prediction error: the lifecycle refuses it.
        ],
        start=2,
    ):
        policy.asked(request, request, 'rollout')
        policy.receive(request, [answer], request)
        policy.previous = None  # No crossfade: this chunk alone.
        assert positions(policy.target('TELEOP', request)) == target
        assert policy.snapshot()['at_end'] == held
    unbounded = source()
    unbounded.asked(1, 0.0, 'preview')
    unbounded.receive(1, [[-0.4, 9.0]], 0.0)
    assert positions(unbounded.target('HOLD', 0.1)) == [-0.4, 9.0] and unbounded.snapshot()['at_end'] == []
    for bad in ([(0.0, 5.0)], [(0.0, 5.0), (1.0, 1.0)], [(0.0, 5.0), (-1.0, float('nan'))]):
        with pytest.raises(ValueError, match='range for each'):
            source(ranges=bad)

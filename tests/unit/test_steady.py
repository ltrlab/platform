"""Steady arms (teleop.steady): the wobble's band taken out of the leaders' targets, at a known delay, touching nothing
else; its level is kept and changes only while the arms follow nothing."""

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_platform.teleop.steady import CENTRE_HZ, GAP_S, LEVELS, SteadyArms, delay_ms, level

ROOT = Path(__file__).resolve().parents[2]
ARM, OTHER, GRIPPER = 'left_arm_j2', 'right_arm_j5', 'left_gripper'
LIMITS = {ARM: (-1.0, 1.0), OTHER: (-3.0, 3.0), GRIPPER: (0.0, 5.0)}


def rows(position, n=1):
    return [
        {'name': name, 'position': position, 'sampled_at': 0.01 * n, 'sequence': n} for name in (ARM, OTHER, GRIPPER)
    ]


def follow(value, motion, seconds=8.0, period=0.01):
    """The filter's answer to `motion(t)`: (times, inputs, {name: outputs})."""
    steady = SteadyArms(period, LIMITS, value)
    times = [n * period for n in range(round(seconds / period))]
    out = [steady.apply(rows(motion(t), n), 5.0 + t, following=True) for n, t in enumerate(times)]
    return (
        times,
        [motion(t) for t in times],
        {row['name']: [r[i]['position'] for r in out] for i, row in enumerate(out[0])},
    )


def swing(values):
    kept = values[len(values) // 2 :]  # Once it has settled.
    return (max(kept) - min(kept)) / 2


@pytest.mark.parametrize('value, left', [('light', 0.36), ('strong', 0.18)])
@pytest.mark.parametrize('period', [0.01, 0.02])
def test_the_wobbles_band_is_cut_and_the_rest_kept(value, left, period):
    shake = lambda hz: lambda t: 0.1 * math.sin(2 * math.pi * hz * t)  # noqa: E731
    _, _, cut = follow(value, shake(CENTRE_HZ), period=period)
    assert swing(cut[ARM]) / 0.1 == pytest.approx(left, abs=0.03)
    for hz, kept in ((3.0, 0.65), (4.5, 0.65)):  # Where the wobble goes with the arms' pose.
        _, _, near = follow(value, shake(hz), period=period)
        assert swing(near[ARM]) / 0.1 < (kept if value == 'light' else 0.45)
    _, _, slow = follow(value, shake(0.5), period=period)
    assert swing(slow[ARM]) / 0.1 > 0.95
    _, shaken, out = follow(value, shake(CENTRE_HZ), period=period)
    assert out[GRIPPER] == shaken  # A gripper is never filtered.
    assert out[OTHER] == out[ARM]  # Each arm joint alike: the hand's path keeps its shape.


@pytest.mark.parametrize('value', ['light', 'strong'])
def test_a_steady_motion_comes_out_delayed_as_said_and_a_stop_settles_where_the_leader_stopped(value):
    _, asked, got = follow(value, lambda t: 0.05 * t, seconds=6.0)
    assert (asked[-1] - got[ARM][-1]) / 0.05 * 1000 == pytest.approx(delay_ms(value), abs=1.0)
    _, _, stopped = follow(value, lambda t: min(0.3 * t, 0.6), seconds=6.0)
    assert stopped[ARM][-1] == pytest.approx(0.6, abs=1e-4)
    assert max(stopped[ARM]) < 0.6 + 0.02


def test_it_starts_where_the_leaders_are_and_again_after_a_gap_and_keeps_the_joints_range():
    steady = SteadyArms(0.01, LIMITS, 'strong')
    assert steady.apply(rows(0.7), 5.0, following=False)[0]['position'] == pytest.approx(0.7)
    assert steady.apply(rows(0.2, 2), 5.0 + GAP_S + 0.02, following=False)[0]['position'] == pytest.approx(0.2)
    for n in range(50):
        position = steady.apply(rows(0.2 + 0.1 * n, n), 6.0 + 0.01 * n, following=True)[0]['position']
        assert position <= 1.0
    assert position == 1.0


def test_stamps_stay_the_leaders_and_off_hands_the_targets_on_untouched():
    target = rows(0.4, 7)
    filtered = SteadyArms(0.01, LIMITS, 'strong').apply(target, 5.0, following=True)
    assert [(r['sampled_at'], r['sequence']) for r in filtered] == [(0.07, 7)] * 3
    assert SteadyArms(0.01, LIMITS).apply(target, 5.0, following=True) is target


def test_a_sample_given_again_gets_the_same_target_and_the_filter_waits_for_the_next():
    # Live 2026-12-20 (live-20261220T212357Z), level light: one cycle had no new GELLO sample and reused the last; the
    # filter stepped anyway, the target moved under the same sample number, and the lifecycle stopped the session.
    steady, again = SteadyArms(0.01, LIMITS, 'light'), SteadyArms(0.01, LIMITS, 'light')
    for n in range(1, 40):
        steady.apply(rows(0.02 * n, n), 5.0 + 0.01 * n, following=True)
        again.apply(rows(0.02 * n, n), 5.0 + 0.01 * n, following=True)
    first = steady.apply(rows(0.8, 40), 5.4, following=True)
    repeated = steady.apply(rows(0.8, 40), 5.41, following=True)
    assert [r['position'] for r in repeated] == [r['position'] for r in first]
    assert first[0]['position'] != 0.8  # Filtered, and still moving.
    # The filter took no step for it: the next sample comes out as if the repeat had not been there.
    after = steady.apply(rows(0.82, 41), 5.42, following=True)
    again.apply(rows(0.8, 40), 5.4, following=True)
    assert after[0]['position'] == again.apply(rows(0.82, 41), 5.42, following=True)[0]['position']
    # Per joint: one leader's sample can repeat while the other's is new.
    mixed = [dict(r, sequence=42 if r['name'] == ARM else 41) for r in rows(0.9, 42)]
    out = {r['name']: r['position'] for r in steady.apply(mixed, 5.43, following=True)}
    assert out[OTHER] == after[1]['position'] and out[ARM] != after[0]['position']


def test_switched_off_a_sample_given_again_still_gets_the_filtered_target_it_had():
    steady = SteadyArms(0.01, LIMITS, 'strong')
    for n in range(1, 30):
        last = steady.apply(rows(0.03 * n, n), 5.0 + 0.01 * n, following=True)
    steady.set('off')
    held = steady.apply(rows(0.03 * 29, 29), 5.3, following=False)
    assert held[0]['position'] == last[0]['position'] != 0.03 * 29
    target = rows(0.5, 30)
    assert steady.apply(target, 5.31, following=False) is target  # A new sample: off hands it on untouched.


def test_a_level_changes_only_while_the_arms_follow_nothing():
    steady = SteadyArms(0.01, LIMITS)
    steady.set('strong')
    moving = rows(0.4)
    assert steady.apply(moving, 5.0, following=True) is moving
    assert steady.snapshot() == {'level': 'off', 'wanted': 'strong', 'delay_ms': 0}
    steady.apply(rows(0.4, 2), 5.01, following=False)
    assert steady.snapshot() == {'level': 'strong', 'wanted': 'strong', 'delay_ms': 43}
    for wrong in ('max', None, 1, ['off']):
        with pytest.raises(ValueError, match='Steady arms is off, light, strong'):
            steady.set(wrong)
    assert {level(name) for name in LEVELS} == {'off', 'light', 'strong'}


def test_helm_keeps_the_level_for_every_later_session_and_gives_it_to_the_running_one(tmp_path):
    from robot_platform.helm.teleop import TeleopSession
    from tests.unit.test_grip_feedback import FakeCore

    helm = SimpleNamespace(
        profile_path=ROOT / 'config/devices/minerva-joint-calibration.json',
        bindings={},
        mapping={},
        saved_limits={'joints': {}},
        asset_id='minerva-production-01',
    )
    fake, asked = FakeCore(), []
    fake.set_steady = lambda value: asked.append(value) or {'level': value}
    inner = fake.view
    fake.view = lambda: dict(inner(), steady={'level': 'off', 'wanted': 'off'})
    leaders = SimpleNamespace(saved=None, missing=lambda routes: [], store_reference=lambda zero: None)
    make = lambda: TeleopSession(  # noqa: E731
        helm,
        ROOT / 'config/devices/minerva-teleop.json',
        runs=tmp_path,
        leaders=leaders,
        core_factory=lambda bundle: fake,
    )
    session = make()
    assert session.snapshot()['steady_level'] == 'off'
    assert session.steady({'level': 'light'}) == 'light' and asked == []  # No session: for the next one.
    session.start()
    try:
        deadline = time.monotonic() + 5.0
        while session.snapshot()['phase'] != 'running':
            assert time.monotonic() < deadline
            time.sleep(0.01)
        session.steady({'level': 'strong'})
        assert asked == ['strong']
        for wrong in ({}, {'level': 'max'}, {'level': 'off', 'more': 1}, 'off'):
            with pytest.raises(ValueError, match='Steady arms'):
                session.steady(wrong)
    finally:
        session.stop()
    assert make().snapshot()['steady_level'] == 'strong'
    session.steady_path.write_text(json.dumps({'level': 'max'}), encoding='utf-8')
    assert make().snapshot()['steady_level'] == 'off'

"""The workcell's placeholders filled from measurements (real2sim.measure): bench values written with their sources
and their history, the tilt test, and the tag rectangle's place from fingertip touches."""

import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from robot_platform.real2sim import measure

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


@pytest.fixture
def workcell(tmp_path):
    path = tmp_path / 'workcell.json'
    shutil.copy(MEASURED, path)
    return path


def test_a_bench_value_replaces_a_placeholder_with_its_source_and_a_measured_one_only_on_purpose(workcell):
    old, new = measure.set_value(workcell, 'cube.mass', 0.0312, 'kitchen scale, 2026-12-12: 31.2 g')
    assert old['source'].startswith('placeholder') and new['value'] == 0.0312
    document = json.loads(workcell.read_text())
    assert document['cube']['mass'] == {'value': 0.0312, 'source': 'kitchen scale, 2026-12-12: 31.2 g'}
    with pytest.raises(measure.MeasureError, match='measured already'):
        measure.set_value(workcell, 'cube.mass', 0.03, 'again')
    measure.set_value(workcell, 'cube.mass', 0.0309, 'a better scale', replace=True)
    history = [
        json.loads(line) for line in workcell.with_name(workcell.name + '.history.jsonl').read_text().splitlines()
    ]
    assert [entry['new']['value'] for entry in history] == [0.0312, 0.0309]
    assert history[1]['old'] == {'value': 0.0312, 'source': 'kitchen scale, 2026-12-12: 31.2 g'}


def test_a_value_the_workcell_cannot_take_is_refused_and_the_file_left_alone(workcell):
    before = workcell.read_text()
    with pytest.raises(measure.MeasureError, match='takes 3 numbers'):
        measure.set_value(workcell, 'cube.friction', [0.6], 'tilt test')
    with pytest.raises(measure.MeasureError, match='invalid'):
        measure.set_value(workcell, 'cube.mass', -1.0, 'wrong')
    with pytest.raises(measure.MeasureError, match='no cube.colour'):
        measure.set_value(workcell, 'cube.colour', 1.0, 'wrong')
    assert workcell.read_text() == before


def test_a_tilt_test_gives_the_tangent_of_its_angle():
    assert measure.tilt_friction(45.0) == pytest.approx(1.0)
    assert measure.tilt_friction(26.57) == pytest.approx(0.5, abs=1e-3)
    with pytest.raises(measure.MeasureError):
        measure.tilt_friction(85.0)


def test_holds_are_the_stretches_the_arm_stood_still_for_long_enough():
    times = np.arange(0, 10, 0.05)
    q = np.zeros((len(times), 6))
    q[:, 0] = np.where(
        times < 2, 0.0, np.where(times < 3, (times - 2) * 0.5, np.where(times < 3.5, 0.5, 0.5 + (times - 3.5)))
    )
    found = measure.holds(times, q)
    assert [(round(times[a], 2), round(times[b], 2)) for a, b in found] == [(0.0, 2.0)]


def test_touches_place_the_rectangle_as_it_was_placed():
    centres = np.array([[0.02159, 0.02159], [0.62841, 0.02159], [0.62841, 0.41941], [0.3237, 0.0224]])
    c, d, yaw = 0.31, 0.37, math.radians(1.5)
    turn = math.pi + yaw
    rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    points = centres @ rotation.T + (c, -d)
    points = np.column_stack([points + np.random.default_rng(1).normal(scale=0.0005, size=points.shape), [0.512] * 4])
    fit = measure.fit_touches(points, centres)
    assert fit['robot_offsets'] == pytest.approx([c, d], abs=0.002)
    assert fit['yaw_deg'] == pytest.approx(1.5, abs=0.3) and fit['top_z'] == pytest.approx(0.512)
    assert fit['rms_m'] < 0.001


def test_a_touchoff_finds_each_touch_by_its_hold_at_the_table_and_writes_them(workcell, monkeypatch):
    from robot_platform.simulation.task_scene import MinervaTaskScene

    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    stack = {'names': NAMES, 'derived': {'joint_map': mapping}}
    poses = [np.asarray(w['q'], float) for w in FIXTURE['waypoints'][:4]]
    scene = MinervaTaskScene(mapping, NAMES, width=32, height=24, workcell=workcell)
    try:
        tips = [measure.fingertip(scene, q, 'left') for q in poses]
    finally:
        scene.close()
    rows, times = [], []
    t = 0.0
    for q in poses:
        for _ in range(30):  # 1.5 s still at 20 Hz.
            rows.append(q)
            times.append(t)
            t += 0.05
        for k in range(1, 6):  # Then moving on.
            rows.append(q + 0.05 * k)
            times.append(t)
            t += 0.05
    recording = {'telem': np.array(times), 'qpos': np.array(rows, np.float32)}
    monkeypatch.setattr('robot_platform.data.lerobot_export.read_episode', lambda path, joints: recording)
    monkeypatch.setattr(measure, 'TOUCH_BAND_M', 10.0)  # Every hold a touch: the fixture's poses are not at a table.
    with pytest.raises(measure.MeasureError, match='4 touches found'):
        measure.touchoff('touch.hdf5', [0, 1, 2], 'left', workcell, stack=stack)
    result = measure.touchoff('touch.hdf5', [0, 1, 2, 3], 'left', workcell, stack=stack)
    assert [row[0] for row in result['rows']] == [0, 35, 70, 105]
    assert np.allclose(result['fingertips'], tips, atol=1e-6)
    expected = measure.fit_touches(tips, measure.rectangle_centres(json.loads(workcell.read_text()), [0, 1, 2, 3]))
    assert result['robot_offsets'] == pytest.approx(expected['robot_offsets'])
    # The fixture's poses are nowhere near the table: the place they fit puts the tags off it, and is refused.
    with pytest.raises(measure.MeasureError, match='off the table top'):
        measure.write_touchoff(workcell, result)


def test_a_touchoff_is_written_with_its_recording_as_the_source(workcell):
    result = {
        'episode': 'touch.hdf5',
        'side': 'left',
        'tags': [0, 1, 2, 3],
        'robot_offsets': [0.322, 0.363],
        'yaw_deg': 0.8,
        'top_z': 0.5105,
        'top_z_spread_m': 0.0021,
        'rms_m': 0.0012,
    }
    _written, kept = measure.write_touchoff(workcell, result)
    document = json.loads(workcell.read_text())
    rectangle = document['fiducials']['rectangle']
    assert rectangle['robot_offsets']['value'] == [0.322, 0.363] and rectangle['yaw_deg']['value'] == 0.8
    assert rectangle['robot_offsets']['source'].startswith('touch-off touch.hdf5 (left fingertip on tags [0, 1, 2, 3])')
    # The table's height was measured already (the user's, 2026-10-16): it is kept, and replaced only on purpose.
    assert kept == ['table.top_z'] and document['table']['top_z']['value'] == 0.512
    measure.write_touchoff(workcell, result, replace=True)
    assert json.loads(workcell.read_text())['table']['top_z']['value'] == 0.5105

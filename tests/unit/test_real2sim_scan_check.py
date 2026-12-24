"""A placed scan as an independent check (real2sim.scan_check): the table top's outline, the floor, and where the
robot stands relative to the tags, recovered from synthetic scans whose truth is known."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robot_platform.real2sim import scan_check as c
from robot_platform.real2sim.geometry import apply
from robot_platform.real2sim.register import rectangle_frame
from robot_platform.simulation.task_scene import MinervaTaskScene
from robot_platform.simulation.workcell import load_workcell

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


def fixture_map():
    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    return mapping


def test_the_table_top_and_the_floor_are_read_off_the_scan():
    rng = np.random.default_rng(0)
    centre, size, turn = np.array([0.31, 0.05]), (1.52, 0.76), math.radians(2.0)
    u, v = rng.uniform(-0.5, 0.5, (2, 40000)) * np.array(size)[:, None]
    ct, st = math.cos(turn), math.sin(turn)
    top = np.column_stack([centre[0] + ct * u - st * v, centre[1] + st * u + ct * v, rng.normal(0, 0.002, u.size)])
    floor = np.column_stack([rng.uniform(-2, 2, (5000, 2)), np.full(5000, -0.70) + rng.normal(0, 0.003, 5000)])
    elsewhere = np.column_stack(
        [rng.uniform(2.5, 3.0, (3000, 2)), np.zeros(3000)]
    )  # Another table, at the same height.
    points = np.concatenate([top, floor, elsewhere])
    found = c.table_top(points)
    assert found['centre'] == pytest.approx(centre, abs=0.01)
    assert found['size'] == pytest.approx(size, abs=0.015) and found['turn_deg'] == pytest.approx(2.0, abs=0.3)
    assert c.floor_below(points) == pytest.approx(0.70, abs=0.01)


def test_the_robot_is_found_where_it_stands_relative_to_the_tags():
    workcell = load_workcell(MEASURED)
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24, workcell=MEASURED)
    try:
        model = c.torso_points(scene)
    finally:
        scene.close()
    assert len(model) > 200
    # The truth: the rectangle 2 cm further left of the robot, 1.5 cm nearer, turned 1 degree more than the file says.
    (c0, d0), yaw0 = workcell.fiducials['rectangle']['origin'], math.degrees(workcell.fiducials['rectangle']['yaw'])
    rectangle = dict(workcell.fiducials['rectangle'])
    rectangle['origin'] = (c0 + 0.02, d0 + 0.015)
    rectangle['yaw'] = math.radians(yaw0 + 1.0)
    true_frame = rectangle_frame(
        type(workcell)(**{**workcell.__dict__, 'fiducials': {**workcell.fiducials, 'rectangle': rectangle}})
    )
    rng = np.random.default_rng(1)
    scan = apply(np.linalg.inv(true_frame), model + rng.normal(0, 0.003, model.shape))
    found = c.robot_place(scan, workcell, model)
    assert found['robot_offsets'] == pytest.approx([c0 + 0.02, -(d0 + 0.015)], abs=0.004)
    assert found['yaw_deg'] == pytest.approx(yaw0 + 1.0, abs=0.3)
    assert found['inliers'] > 0.8


def test_the_workcells_own_table_is_given_in_the_rectangles_frame():
    workcell = load_workcell(MEASURED)
    table = c.workcell_table(workcell)
    assert table['size'] == pytest.approx([1.524, 0.762])
    # The table's centre goes back to the base frame where the workcell puts it.
    back = apply(rectangle_frame(workcell), np.array([[*table['centre'], 0.0]]))[0]
    assert back[:2] == pytest.approx(workcell.table_center[:2])

"""The scripted place demonstration: the arm on the block's side of the bucket picks it up and puts it in the bucket,
on the lab workcell measured 2026-12-22, from the pose the red-bird recordings start at. Planning only: no receiver."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_platform.evaluation.demonstrator import CLEARANCE
from robot_platform.evaluation.place_demonstrator import RECORDED_START, PlaceDemonstrator
from robot_platform.evaluation.plants import _Stack, derive_stack
from robot_platform.evaluation.policies import load_policy
from robot_platform.simulation.workcell import load_workcell

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'config/devices/simulation/minerva-production-01-lab-round-table-workcell.json'


@pytest.fixture(scope='module')
def planner():
    workcell = load_workcell(LAB)
    stack = derive_stack()
    limits = _Stack(stack)

    def context(x, y, yaw=0.0):
        return SimpleNamespace(
            joint_names=stack['names'],
            joint_map=stack['derived']['joint_map'],
            lower=limits.lower,
            upper=limits.upper,
            home=limits.home,
            workcell=workcell,
            period_s=limits.period_s,
            lead=limits.lead,
            cube_start={'x': x, 'y': y, 'yaw': yaw},
        )

    demo = PlaceDemonstrator()
    yield demo, context, workcell, stack
    demo.close()


@pytest.mark.parametrize(
    ('x', 'y', 'side', 'style'),
    [(0.2, -0.66, 'left', 'operator'), (-0.18, -0.66, 'right', 'operator'), (0.16, -0.5, 'left', 'above')],
)
def test_the_arm_on_the_blocks_side_picks_and_places_and_the_other_stays_at_the_recorded_start(
    planner, x, y, side, style
):
    from robot_platform.evaluation.grid import GridSpec

    demo, context, workcell, stack = planner
    # Beside the bin and close to the robot, where the real plush often starts, the block turned as the grid turns it.
    demo.reset(context(x, y, GridSpec.for_workcell(workcell).turn(x, y)))
    other = 'right' if side == 'left' else 'left'
    assert (
        demo.side == side
        and demo.grasp['arm'] == side
        and isinstance(load_policy('place_demonstrator'), PlaceDemonstrator)
    )
    labels = [frame.label for frame in demo.frames]
    assert labels[:2] == [f'{side} pre-grasp', f'{side} grasp']
    assert f'{side} over the bucket' in labels and labels[-2:] == [f'{side} returns', 'done']
    assert not any('handoff' in label or other in label for label in labels)
    # Both arms start, and the idle one stays, at the recordings' start pose (CAD angles through the joint map).
    names, joint_map = list(stack['names']), stack['derived']['joint_map']
    start = demo.start_pose(None)
    for arm, joints in RECORDED_START.items():
        for k, value in enumerate(joints, start=1):
            row = joint_map[f'{arm}_arm_j{k}']
            assert row['offset'] + row['scale'] * start[names.index(row['actuator'])] == pytest.approx(value, abs=1e-6)
    idle = demo.arms[other]
    assert all(np.allclose(frame.target[idle], start[idle]) for frame in demo.frames)
    # Every move clears the table, the bin and the other arm, and the block is carried with the jaws level.
    assert min(distance for _, distance, _, _ in demo.plan_clearance()) > CLEARANCE
    carried = [
        frame
        for frame in demo.frames
        if frame.kind == 'move' and frame.label.split(' ', 1)[1] in ('raises', 'carries', 'over the bucket')
    ]
    # From the edge of its reach it cannot rise in place first: it goes straight to the lead point.
    assert len(carried) == (3 if style == 'operator' else 2) and carried[-1].cartesian
    from robot_platform.evaluation.place_demonstrator import CARRY_ROLL

    for frame in carried:
        rolls = [abs(np.degrees(np.arcsin(np.clip(demo._ik.frame(side, q)[2][2], -1, 1)))) for q in frame.path]
        assert max(rolls) <= CARRY_ROLL
    # It lets go over the bin, as the operator does toward its near end: the pads on its long axis, the block inside
    # its walls, above its rim.
    over = next(frame for frame in demo.frames if frame.label == f'{side} over the bucket')
    pads, _, _ = demo._ik.frame(side, over.target)
    from robot_platform.simulation.workcell import bucket_frame

    across, along = bucket_frame(workcell, pads[0], pads[1])
    assert abs(across) < 0.02 and abs(along) < workcell.bucket_inner[1] / 2 - workcell.block[1] / 2
    assert pads[2] > workcell.table_top + workcell.bucket_height
    assert demo.describe()['picking_arm'] == side
    # As the operator takes it: fingers well down, the wrist housing's wide side down, and no roll over on the way.
    # Close in it swings to a pose just above the block and comes down (the reach); farther out it comes along its
    # fingers.
    assert demo.grasp['style'] == style and demo.grasp['housing'] == 'wide'
    assert -55 <= demo.grasp['finger_tilt_deg'] <= -20
    j5 = demo.arms[side][4]
    row = joint_map[f'{side}_arm_j5']
    assert max(abs(row['scale'] * (frame.target[j5] - start[j5])) for frame in demo.frames) < 1.2

"""Colours fitted per camera (real2sim.color) and the simulator's ranking checked against the robot's
(real2sim.rank)."""

import json
from pathlib import Path

import numpy as np
import pytest

from robot_platform.real2sim import color, rank

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
TRUTH = np.array([[0.9, 0.05, 0.0, 0.03], [0.02, 0.8, 0.06, 0.05], [0.0, 0.1, 0.7, 0.08]])


def test_a_colour_map_is_recovered_from_pictures_a_pixel_out_of_place():
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(3):
        # Patches of 16 x 16 pixels, as a room's surfaces are broad, with a little noise.
        sim = np.kron(rng.integers(20, 230, (6, 8, 3)), np.ones((16, 16, 1)))
        sim = np.clip(sim + rng.normal(0, 2, sim.shape), 0, 255).astype(np.uint8)
        real = color.apply(sim, TRUTH)
        real = np.roll(real, 1, axis=1)  # A pixel out of place.
        pairs.append((sim, real))
    transform, quality = color.fit(pairs)
    assert np.abs(transform - TRUTH).max() < 0.03
    assert quality['rms_after'] < 0.4 * quality['rms_before']  # What is left: the blocks a patch edge blends.


def test_the_simulator_ranks_as_the_robot_does_or_says_why_not():
    pairs = [
        {'policy': f'p{i}', 'sim': (s, 20), 'real': (r, 20)}
        for i, (s, r) in enumerate([(2, 1), (6, 4), (9, 7), (14, 10), (18, 15)])
    ]
    report = rank.rank(pairs)
    assert report['pearson_r'] > 0.95 and report['mmrv'] == 0.0 and report['trusted']
    assert report['mean_gap'] == pytest.approx((1 + 2 + 2 + 4 + 3) / 20 / 5)
    low, high = report['policies'][0]['real']['interval95']
    assert low == pytest.approx(0.00127, abs=1e-4) and high == pytest.approx(0.2487, abs=1e-3)
    swapped = pairs[:3] + [
        {'policy': 'p3', 'sim': (18, 20), 'real': (10, 20)},
        {'policy': 'p4', 'sim': (14, 20), 'real': (15, 20)},
    ]
    worse = rank.rank(swapped)
    assert worse['mmrv'] == pytest.approx((0 + 0 + 0 + 0.25 + 0.25) / 5)
    assert not rank.rank(pairs[:3])['trusted'] and 'not yet: 3 policies' in rank.rank(pairs[:3])['verdict']


def test_a_pair_is_read_from_the_simulators_report_and_the_robots(tmp_path):
    def report(folder, source, count, trials):
        folder.mkdir()
        document = {
            'source': source,
            'policy': 'lerobot:act:real-1',
            'success': {'count': count},
            'trials': {'counted': trials},
        }
        (folder / 'report.json').write_text(json.dumps(document))
        return folder

    pair = rank.from_reports(report(tmp_path / 'sim', 'simulation', 12, 20), report(tmp_path / 'real', 'real', 9, 20))
    assert pair == {'policy': 'lerobot:act:real-1', 'sim': (12, 20), 'real': (9, 20)}
    with pytest.raises(ValueError, match="simulator's"):
        rank.from_reports(tmp_path / 'real', tmp_path / 'sim')


def test_a_recordings_colours_are_fitted_against_the_simulator_posed_where_it_was(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_real2sim_backdrop import table_splat
    from test_real2sim_replay import write_recording

    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.evaluation.policies import fixture_trajectory
    from robot_platform.real2sim.backdrop import Backdrop
    from robot_platform.simulation.task_scene import MinervaTaskScene
    from robot_platform.simulation.workcell import load_workcell

    stack = derive_stack()
    workcell = load_workcell(MEASURED)
    backdrop = Backdrop(table_splat(tmp_path / 'room.ply', workcell), workcell, backend='numpy')
    rows, period = fixture_trajectory(stack['names'], stack['derived']['joint_map'])
    rows = rows[:13]
    # The "real" pictures: the simulator's own, posed at each row, through a known colour map.
    scene = MinervaTaskScene(
        stack['derived']['joint_map'],
        stack['names'],
        width=80,
        height=60,
        workcell=MEASURED,
        backdrop=backdrop,
        visual_mode='cad',
    )
    pictures = []
    try:
        x, y, yaw = workcell.cube_start
        z = workcell.table_top + workcell.cube_half + 0.002
        scene.reset(cube={'position': (x, y, z), 'quaternion': (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))})
        for q in rows:
            scene._pose(np.asarray(q, float))
            scene.mj.mj_forward(scene.model, scene.data)
            images, _ = scene.render()
            pictures.append({role: color.apply(image, TRUTH) for role, image in images.items()})
        from robot_platform.real2sim.backdrop import camera_pinhole
        from robot_platform.real2sim.geometry import pose_list

        _k, head = camera_pinhole(scene.model, scene.data, 'head', 80, 60)
    finally:
        scene.close()
    path = write_recording(
        tmp_path / 'episodes', rows, 1 / period, stack['names'], images=pictures, head=pose_list(head)
    )
    document = color.fit_recordings(
        [path], MEASURED, backdrop, tmp_path / 'colours.json', stack=stack, cubes={path.name: workcell.cube_start}
    )
    # A wrist sees few colours, so its map is set only along them: judge it by the pictures it makes.
    for role, entry in document['cameras'].items():
        assert entry['rms_after'] < 0.01 < entry['rms_before'], role
    assert backdrop.color == {}  # The backdrop's own fit is left as it was.

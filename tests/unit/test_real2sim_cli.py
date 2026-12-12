"""The real-to-sim steps as commands (python -m robot_platform.real2sim), and the evaluator drawing a scanned room."""

import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from robot_platform.real2sim import splat as s
from robot_platform.real2sim.__main__ import main

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
sys.path.insert(0, str(Path(__file__).parent))
from test_real2sim_backdrop import table_splat  # noqa: E402


def test_a_bench_value_and_a_tilt_test_from_the_command_line(tmp_path, capsys):
    workcell = tmp_path / 'workcell.json'
    shutil.copy(MEASURED, workcell)
    assert (
        main(
            [
                'measure',
                'set',
                'cube.friction',
                '[0.62, 0.005, 0.0001]',
                '--source',
                'tilt 31.8 deg',
                '--workcell',
                str(workcell),
            ]
        )
        == 0
    )
    assert json.loads(workcell.read_text())['cube']['friction']['value'] == [0.62, 0.005, 0.0001]
    assert main(['measure', 'tilt', '45']) == 0
    assert 'friction 1.000' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(['measure', 'set', 'cube.mass', 'heavy', '--source', 'x', '--workcell', str(workcell)])


def test_a_map_is_cleaned_and_keeps_its_report(tmp_path, capsys):
    from robot_platform.simulation.workcell import load_workcell

    room = table_splat(tmp_path / 'room.ply', load_workcell(MEASURED))
    data = s.read_ply(room)
    lifted = data.copy()
    lifted['z'] += 0.2  # The same Gaussians again, over the table: they go.
    s.write_ply(room, np.concatenate([data, lifted]))
    assert main(['clean', str(room), '--out', str(tmp_path / 'clean.ply')]) == 0
    assert len(s.read_ply(tmp_path / 'clean.ply')) == len(data)
    report = json.loads((tmp_path / 'clean.json').read_text())
    assert report['world'] == 'rectangle' and report['cleaned']['over_table'] == len(data)


def test_ranks_from_the_command_line(tmp_path, capsys):
    pairs = []
    for i, (sim, real) in enumerate([(2, 1), (8, 5), (15, 12)]):
        for name, source, count in (('sim', 'simulation', sim), ('real', 'real', real)):
            folder = tmp_path / f'{name}{i}'
            folder.mkdir()
            document = {'source': source, 'policy': f'p{i}', 'success': {'count': count}, 'trials': {'counted': 20}}
            (folder / 'report.json').write_text(json.dumps(document))
        pairs += ['--pair', str(tmp_path / f'sim{i}'), str(tmp_path / f'real{i}')]
    assert main(['rank', *pairs]) == 0
    assert 'not yet: 3 policies' in capsys.readouterr().out


def test_the_preview_shows_mujocos_room_above_and_the_scanned_one_below(tmp_path):
    from PIL import Image

    from robot_platform.simulation.workcell import load_workcell

    room = table_splat(tmp_path / 'room.ply', load_workcell(MEASURED))
    assert main(['preview', str(room), '--size', '64x48', '--out', str(tmp_path / 'preview.png')]) == 0
    picture = np.asarray(Image.open(tmp_path / 'preview.png'))
    assert picture.shape == (96, 192, 3)
    top, bottom = picture[:48].astype(int), picture[48:].astype(int)
    green = lambda image: ((image[..., 1] > 150) & (image[..., 0] < 80)).mean()  # noqa: E731
    assert green(bottom) > 0.2 > green(top)


class LooksAtTheHead:
    """Holds still and keeps what the head camera showed it."""

    name = 'looks'
    camera_roles = ('head',)

    def __init__(self):
        self.seen = []

    def reset(self, context):
        self.home = context.home.copy()

    def start_pose(self, context):
        return self.home

    def __call__(self, observation):
        self.seen.append(observation['images']['head'])
        return self.home[None, :]


def test_the_evaluator_shows_a_policy_the_scanned_room(tmp_path):
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.evaluation.runner import RunConfig, evaluate
    from robot_platform.simulation.workcell import load_workcell

    room = table_splat(tmp_path / 'room.ply', load_workcell(MEASURED))
    policy = LooksAtTheHead()
    config = RunConfig(
        plant='ideal', timeout_s=0.2, trials=(0,), workcell=MEASURED, backdrop=str(room), camera_size=(64, 48)
    )
    report = evaluate(policy, config, stack=derive_stack())
    assert policy.seen and str(room).replace('\\', '\\\\') in json.dumps(report, default=str)
    head = policy.seen[0].astype(int)
    assert ((head[..., 1] > 150) & (head[..., 0] < 80)).mean() > 0.2


def test_a_splat_is_drawn_from_frames_it_did_not_train_on_and_an_unplaced_one_is_not_cleaned(tmp_path, capsys):
    from PIL import Image

    from robot_platform.real2sim import geometry as g
    from robot_platform.real2sim.views import HOLD_OUT
    from robot_platform.simulation.workcell import load_workcell

    room = table_splat(tmp_path / 'room.ply', load_workcell(MEASURED))
    centre = np.mean(s.load(room).means, axis=0)
    renderer = s.Renderer(s.load(room), 'numpy')
    k = np.array([[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]])
    down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # OpenCV axes looking down
    scene = tmp_path / 'scene'
    (scene / 'color').mkdir(parents=True)
    frames = []
    for i in range(HOLD_OUT):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = down, centre + (0.05 * i - 0.2, 0.0, 0.6)
        rgb, _, _ = renderer.render(pose, k, 64, 48)
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(scene / 'color' / f'{i}.png')
        frames.append(
            {'color': f'color/{i}.png', 'pose': g.pose_list(pose), 'color_intrinsics': g.intrinsics_dict(k, 64, 48)}
        )
    document = {'kind': 'phone_scene', 'world': 'rectangle', 'frames': frames}
    (scene / 'scene.json').write_text(json.dumps(document))
    out = tmp_path / 'views.png'
    assert main(['views', str(room), str(scene), '--out', str(out), '--backend', 'numpy', '--width', '64']) == 0
    assert np.asarray(Image.open(out)).shape == (96, 64, 3)  # The held-out picture above, the splat below.
    (score,) = json.loads(out.with_suffix('.json').read_text())['views']
    assert score['picture'] == f'color/{HOLD_OUT - 1}.png' and score['psnr_db'] > 40 and score['covered'] > 0.9
    # A scene in another world than the splat's is refused; an unplaced splat or scene is neither cleaned nor checked.
    (scene / 'scene.json').write_text(json.dumps(dict(document, world='phone')))
    with pytest.raises(SystemExit, match='world'):
        main(['views', str(room), str(scene), '--out', str(out), '--backend', 'numpy'])
    with pytest.raises(SystemExit, match='not placed'):
        main(['check', str(scene)])
    room.with_suffix('.json').write_text(json.dumps({'world': 'phone'}))
    with pytest.raises(SystemExit, match='not placed'):
        main(['clean', str(room), '--out', str(tmp_path / 'clean.ply')])


def test_a_splat_is_exported_compact_for_a_viewer_its_floor_at_zero_and_cut_to_a_size(tmp_path, capsys):
    from robot_platform.real2sim import export as e

    # An unplaced room: a floor of Gaussians 0.93 m under the phone's origin, centred at (3, -2), and a wall over it.
    xs, ys = np.meshgrid(np.linspace(1, 5, 40), np.linspace(-4, 0, 40))
    floor = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, -0.93)], 1)
    wall = np.stack([np.full(400, 1.0), np.linspace(-4, 0, 400), np.linspace(-0.9, 1.5, 400)], 1)
    points = np.concatenate([floor, wall])
    names = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity'] + [f'scale_{i}' for i in range(3)]
    data = np.zeros(len(points), dtype=[(n, '<f4') for n in names + [f'rot_{i}' for i in range(4)]])
    data['x'], data['y'], data['z'] = points.T
    data['opacity'] = 3.0
    data['scale_0'] = data['scale_1'] = math.log(0.03)
    data['scale_2'] = math.log(0.005)
    data['scale_0'][: len(floor) // 2] = math.log(0.06)  # Half the floor bigger: the most visible, kept first.
    data['rot_0'] = 1.0
    room = tmp_path / 'room.ply'
    s.write_ply(room, data)
    room.with_suffix('.json').write_text(json.dumps({'world': 'phone'}))
    out = tmp_path / 'room.splat'
    limit = 1000
    assert main(['export', str(room), '--out', str(out), '--max-mb', str(limit * e.SPLAT_BYTES / 1e6)]) == 0
    records = e.read_splat(out.read_bytes())
    report = json.loads(out.with_suffix('.json').read_text())
    assert len(records) == limit == report['gaussians'] and report['of'] == len(points)
    assert report['floor_z_m'] == pytest.approx(-0.93, abs=0.02) and report['world'] == 'phone'
    kept_floor = records[np.abs(records['mean'][:, 2]) < 0.02]
    assert len(kept_floor) > 0.5 * limit  # The floor is at z = 0 now, its middle near the origin.
    assert np.abs(np.median(records['mean'][:, :2], axis=0)).max() < 0.5
    assert np.all(records['scale'][:800, 0] == pytest.approx(0.06))  # The biggest first.
    assert np.all(records['rot'][:, 0] == 255) and np.all(records['rgba'][:, 3] == round(255 / (1 + math.exp(-3))))
    # A placed map keeps its frame.
    room.with_suffix('.json').write_text(json.dumps({'world': 'rectangle'}))
    assert main(['export', str(room), '--out', str(out)]) == 0
    assert json.loads(out.with_suffix('.json').read_text())['moved_by_m'] == [0.0, 0.0, 0.0]
    assert e.read_splat(out.read_bytes())['mean'][:, 2].min() == pytest.approx(-0.93)

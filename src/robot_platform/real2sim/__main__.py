"""python -m robot_platform.real2sim <step>: from the real workcell to the simulated one (docs/simulation/REAL2SIM.md).

  measure set KEY VALUE --source TEXT   a bench value into the workcell file (--replace for a measured one)
  measure tilt DEGREES                  the friction a tilt test gives
  touchoff RECORDING --tags 0,1,2,3     the tag rectangle's place and the table top from fingertip touches
  import CAPTURE --out SCENE            a phone capture placed on the table's tags, as the splat trainer reads it
                                        (--no-tags: not placed, in the phone's own world, upright)
  check SCENE                           a placed scan against the workcell file: table, floor, robot
  train SCENE MAP.ply                   the splat, trained on this PC's WSL (gsplat) or here on Linux
  views MAP.ply SCENE --out VIEWS.png   the splat from frames it did not train on, beside the phone's pictures
  clean MAP.ply --out ROOM.ply          the splat without the robot and the air over the table
  export MAP.ply --out SCAN.splat       a compact .splat for a viewer: The Kitchen's 3D lab, Helm's headset
  preview ROOM.ply --out PREVIEW.png    the three cameras with the scanned room behind the robot
  replay RECORDING... --out DIR         the real demonstrations played open-loop in the simulator
  colours RECORDING... --backdrop ROOM.ply --out COLOURS.json   each camera's colours fitted to the real ones
  rank --pair SIM REAL ...              does the simulator order policies as the robot does?

Every step takes --workcell (default: Minerva's workcell file). Nothing here talks to the robot.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
WORKCELL = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
TRAINER = ROOT / 'scripts/splat/train_head_scene.py'
WSL_PYTHON = '~/minerva-splat/venv/bin/python'  # scripts/splat/install_wsl.sh's venv.


def _number(text):
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not (
        isinstance(value, (int, float)) or (isinstance(value, list) and all(isinstance(v, (int, float)) for v in value))
    ):
        raise argparse.ArgumentTypeError('a number, or numbers as a JSON list: 0.035 or [0.6, 0.005, 0.0001]')
    return value


def _cube(text):
    name, _, place = text.partition('=')
    try:
        x, y, yaw = (float(v) for v in place.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('RECORDING=x,y,yaw (metres and radians, the robot frame)') from exc
    return name, (x, y, yaw)


def _print(value):
    print(json.dumps(value, indent=1, default=float))


def measure(args):
    from . import measure as m

    if args.what == 'tilt':
        print(f'friction {m.tilt_friction(float(args.key)):.3f} (tan of {float(args.key)} degrees)')
        return 0
    if args.value is None or not args.source:
        raise SystemExit('measure set KEY VALUE --source TEXT')
    try:
        value = _number(args.value)
    except argparse.ArgumentTypeError as exc:
        raise SystemExit(f'{args.key}: {exc}') from exc
    old, new = m.set_value(args.workcell, args.key, value, args.source, replace=args.replace)
    print(f'{args.key}: {old["value"]} ({old["source"]}) -> {new["value"]} ({new["source"]})')
    return 0


def touchoff(args):
    from . import measure as m

    tags = [int(t) for t in args.tags.split(',')]
    result = m.touchoff(args.recording, tags, args.side, args.workcell)
    _print(result)
    if args.write:
        written, kept = m.write_touchoff(args.workcell, result, replace=args.replace)
        for key, old, new in written:
            print(f'{key}: {old["value"]} -> {new["value"]}')
        for key in kept:
            print(f'{key}: measured already, kept (--replace to replace it)')
    return 0


def import_(args):
    from .register import import_capture

    report = import_capture(
        args.capture,
        args.workcell,
        args.out,
        tags=not args.no_tags,
        step_m=args.step_m,
        step_deg=args.step_deg,
        limit=args.limit,
        max_width=args.max_width,
    )
    print(
        f'scene: {Path(args.out) / "scene.json"}; train it: python -m robot_platform.real2sim train {args.out} MAP.ply'
    )
    if not report['placed']:
        print(
            f'then compare it with the pictures: python -m robot_platform.real2sim views MAP.ply {args.out} --out V.png'
        )
    return 0


def _placed(world, what, path):
    from .register import WORLD

    if world != WORLD:
        raise SystemExit(
            f"{path} is not placed on the table's tags (world {world!r}): {what} needs a scan placed on them "
            '(import without --no-tags)'
        )


def check(args):
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.simulation.task_scene import MinervaTaskScene
    from robot_platform.simulation.workcell import load_workcell

    from . import scan_check as c

    scene = json.loads((Path(args.scene) / 'scene.json').read_text(encoding='utf-8'))
    _placed(scene.get('world'), '`check`', args.scene)
    workcell = load_workcell(args.workcell)
    points = c.scene_points(args.scene)
    report = {'points': len(points), 'table': c.table_top(points), 'workcell_table': c.workcell_table(workcell)}
    below = c.floor_below(points)
    report['floor_below_table_m'] = below
    report['workcell_floor_below_table_m'] = workcell.table_top - workcell.floor_z
    stack = derive_stack()
    scene = MinervaTaskScene(stack['derived']['joint_map'], stack['names'], width=32, height=24, workcell=args.workcell)
    try:
        model = c.torso_points(scene)
    finally:
        scene.close()
    try:
        report['robot'] = c.robot_place(points, workcell, model)
    except ValueError as exc:
        report['robot'] = {'error': str(exc)}
    rectangle = workcell.fiducials['rectangle']
    report['workcell_robot'] = {
        'robot_offsets': [rectangle['origin'][0], -rectangle['origin'][1]],
        'yaw_deg': math.degrees(rectangle['yaw']),
    }
    _print(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    return 0


def _wsl_path(path):
    path = Path(path).resolve()
    drive = path.drive.rstrip(':').lower()
    return f'/mnt/{drive}/' + '/'.join(path.parts[1:]).replace('\\', '/')


def train(args):
    command = [str(TRAINER), str(args.scene), str(args.out), '--steps', str(args.steps)]
    for also in args.also:
        command += ['--also', str(also)]
    if sys.platform == 'win32':
        converted = [_wsl_path(c) if Path(c).exists() or c == str(args.out) else c for c in command]
        line = ' '.join([WSL_PYTHON] + [f"'{c}'" for c in converted])
        return subprocess.call(['wsl.exe', '-e', 'bash', '-lc', line])
    return subprocess.call([sys.executable, *command])


def clean(args):
    from robot_platform.simulation.workcell import load_workcell

    from . import splat as s
    from .register import rectangle_frame

    report_in = Path(args.map).with_suffix('.json')
    report = json.loads(report_in.read_text(encoding='utf-8')) if report_in.exists() else {}
    _placed(report.get('world'), '`clean`', args.map)
    workcell = load_workcell(args.workcell)
    data = s.read_ply(args.map)
    keep, why = s.clean(s.gaussians(data), rectangle_frame(workcell), workcell)
    s.write_ply(args.out, data[keep])
    report['cleaned'] = dict(why, from_map=Path(args.map).name, workcell=Path(args.workcell).name)
    Path(args.out).with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(
        f'kept {why["kept"]} of {why["of"]}: {why["robot"]} on the robot, {why["over_table"]} over the table, '
        f'{why["faint"]} faint, {why["huge"]} huge'
    )
    return 0


def export(args):
    from .export import export as write

    report = write(args.map, args.out, max_mb=args.max_mb, keep_origin=True if args.keep_origin else None)
    floor = report['floor_z_m']
    print(
        f'{args.out}: {report["gaussians"]:,} of {report["of"]:,} Gaussians, {report["bytes"] / 1e6:.1f} MB'
        + (f'; the floor (z {floor:+.3f} m) moved to z = 0 and the middle over the origin' if floor is not None else '')
    )
    return 0


def views(args):
    from PIL import Image

    from .views import compare

    try:
        sheet, scores = compare(args.map, args.scene, count=args.count, width=args.width, backend=args.backend)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    Image.fromarray(sheet).save(args.out)
    for score in scores:
        print(f'{score["picture"]}: PSNR {score["psnr_db"]:.1f} dB, {score["covered"] * 100:.0f}% covered')
    mean = sum(score['psnr_db'] for score in scores) / len(scores)
    print(f"{args.out}: the phone's pictures above, the splat below, from frames it did not train on ({mean:.1f} dB)")
    report = Path(args.out).with_suffix('.json')
    report.write_text(json.dumps({'map': str(args.map), 'scene': str(args.scene), 'views': scores}, indent=1) + '\n')
    return 0


def preview(args):
    import numpy as np
    from PIL import Image

    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.simulation.task_scene import MinervaTaskScene
    from robot_platform.simulation.workcell import load_workcell

    from .backdrop import Backdrop

    workcell = load_workcell(args.workcell)
    backdrop = Backdrop(args.backdrop, workcell, color_fit=args.colours)
    stack = derive_stack()
    width, height = (int(v) for v in args.size.split('x'))
    pictures = []
    for drawn in (None, backdrop):
        scene = MinervaTaskScene(
            stack['derived']['joint_map'],
            stack['names'],
            width=width,
            height=height,
            workcell=args.workcell,
            backdrop=drawn,
            visual_mode='cad',
        )
        try:
            images, _ = scene.render()
        finally:
            scene.close()
        pictures.append(np.concatenate([images[r] for r in ('left_wrist', 'head', 'right_wrist')], axis=1))
    Image.fromarray(np.concatenate(pictures, axis=0)).save(args.out)
    print(f"{args.out}: MuJoCo's room above, the scanned room below ({backdrop.renderer.ops.name} renderer)")
    return 0


def replay(args):
    from .replay import replay as run

    report = run(args.recordings, args.workcell, args.out, plant=args.plant, cubes=dict(args.cube))
    print(f'{report["in_the_box"]} of {report["recordings"]} put the cube in the box in the simulator')
    return 0


def colours(args):
    from robot_platform.simulation.workcell import load_workcell

    from .backdrop import Backdrop
    from .color import fit_recordings

    backdrop = Backdrop(args.backdrop, load_workcell(args.workcell))
    document = fit_recordings(args.recordings, args.workcell, backdrop, args.out, cubes=dict(args.cube))
    for role, entry in document['cameras'].items():
        print(
            f'{role}: colour miss {entry["rms_before"]:.3f} -> {entry["rms_after"]:.3f} over {entry["pixels"]} blocks'
        )
    return 0


def rank(args):
    from . import rank as r

    report = r.rank([r.from_reports(sim, real) for sim, real in args.pair])
    _print(report)
    print(report['verdict'])
    return 0


def parser():
    p = argparse.ArgumentParser(prog='python -m robot_platform.real2sim', description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='command', required=True)

    def add(name, function, help_text):
        command = sub.add_parser(name, help=help_text)
        command.add_argument('--workcell', default=str(WORKCELL), help="the workcell file (default: Minerva's)")
        command.set_defaults(function=function)
        return command

    m = add('measure', measure, 'a bench value into the workcell file, or a tilt test')
    m.add_argument('what', choices=('set', 'tilt'))
    m.add_argument('key', help="set: the value's key (cube.mass, bucket.wall, ...); tilt: the angle, degrees")
    m.add_argument('value', nargs='?', help='set: the value: a number, or a JSON list')
    m.add_argument('--source', help='set: where the value came from (the tool, the date)')
    m.add_argument('--replace', action='store_true', help='replace a value measured already')

    t = add('touchoff', touchoff, 'the tag rectangle and the table top from fingertip touches')
    t.add_argument('recording')
    t.add_argument('--tags', required=True, help='the tags touched, in order: 0,1,2,3')
    t.add_argument('--side', choices=('left', 'right'), default='left')
    t.add_argument('--write', action='store_true', help='put the result into the workcell file')
    t.add_argument('--replace', action='store_true', help='with --write: replace values measured already')

    i = add('import', import_, "a phone capture (Stray Scanner) placed on the table's tags")
    i.add_argument('capture')
    i.add_argument('--out', required=True)
    i.add_argument('--step-m', type=float, default=0.05, help='keep a frame when the phone moved this far (m)')
    i.add_argument('--step-deg', type=float, default=5.0, help='or turned this far (degrees)')
    i.add_argument('--limit', type=int, default=400, help='frames kept, at most')
    i.add_argument('--max-width', type=int, default=960, help='pictures for the trainer, at most this wide')
    i.add_argument('--no-tags', action='store_true', help="not placed: the phone's own world, for a room without tags")

    c = add('check', check, 'a placed scan against the workcell file')
    c.add_argument('scene')
    c.add_argument('--out', help='also write the report here')

    tr = add('train', train, 'train the splat (WSL gsplat on Windows)')
    tr.add_argument('scene')
    tr.add_argument('out', help='the map, a .ply')
    tr.add_argument('--also', action='append', default=[], help='another scene in the same world (repeatable)')
    tr.add_argument('--steps', type=int, default=7000)

    vw = add('views', views, "the splat from frames it did not train on, beside the phone's pictures")
    vw.add_argument('map')
    vw.add_argument('scene')
    vw.add_argument('--out', required=True)
    vw.add_argument('--count', type=int, default=4, help='frames drawn, at most')
    vw.add_argument('--width', type=int, default=480, help='drawn about this wide')
    vw.add_argument('--backend', default='auto', choices=('auto', 'numpy', 'torch'))

    ex = add('export', export, "a compact .splat for a viewer (The Kitchen's 3D lab, Helm's headset)")
    ex.add_argument('map')
    ex.add_argument('--out', required=True)
    ex.add_argument('--max-mb', type=float, default=44.0, help='at most this big (the Kitchen keeps 45 MB a scan)')
    ex.add_argument('--keep-origin', action='store_true', help="an unplaced scan too stays in the phone's frame")

    cl = add('clean', clean, 'the splat without the robot and the air over the table')
    cl.add_argument('map')
    cl.add_argument('--out', required=True)

    pv = add('preview', preview, 'the cameras with and without the scanned room')
    pv.add_argument('backdrop')
    pv.add_argument('--colours', help='a colour fit to apply')
    pv.add_argument('--size', default='320x240')
    pv.add_argument('--out', required=True)

    rp = add('replay', replay, 'real demonstrations played open-loop in the simulator')
    rp.add_argument('recordings', nargs='+')
    rp.add_argument('--out', required=True)
    rp.add_argument('--plant', default='armplant', choices=('armplant', 'ideal'))
    rp.add_argument('--cube', type=_cube, action='append', default=[], help='RECORDING=x,y,yaw where it cannot be seen')

    co = add('colours', colours, "each camera's colours fitted to the real ones")
    co.add_argument('recordings', nargs='+')
    co.add_argument('--backdrop', required=True)
    co.add_argument('--out', required=True)
    co.add_argument('--cube', type=_cube, action='append', default=[], help='RECORDING=x,y,yaw where it cannot be seen')

    rk = add('rank', rank, 'does the simulator order policies as the robot does?')
    rk.add_argument(
        '--pair',
        nargs=2,
        action='append',
        required=True,
        metavar=('SIM', 'REAL'),
        help="a policy's simulator report and its robot report (report.json or their folders)",
    )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    return args.function(args)


if __name__ == '__main__':
    sys.exit(main())

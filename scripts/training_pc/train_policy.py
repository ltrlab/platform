"""From demonstrations to a policy, on one Windows PC with an NVIDIA GPU: simulated ones first, then the robot's own.

    python scripts/training_pc/train_policy.py setup                  the training software, once (about 6 GB)
    python scripts/training_pc/train_policy.py keep FOLDER            where to keep what it makes, if not on this drive
    python scripts/training_pc/train_policy.py new NAME               a project: what is taught, and how much of it
    python scripts/training_pc/train_policy.py status [NAME]          where everything is
    python scripts/training_pc/train_policy.py all NAME               every step left, one after another (hours)

One step at a time:

    record NAME       demonstrations, made in simulation (about 2.4 minutes each, several at once)
    dataset NAME      the demonstrations as a LeRobot dataset
    check NAME        everything but the training
    train NAME        train ACT (about 5 hours); a training that was stopped goes on from its last copy
    package NAME      the newest copy, as a policy Helm and `score` run
    score NAME        that policy on the simulated task, on tables it has not seen

To look at it:

    serve             what The Kitchen's Policies page reads (--allow-start lets it start these steps too)
    helm [NAME]       Helm on the simulated arms, able to run the policies and replay NAME's demonstrations

From the robot (docs/operator/LIVE_POLICY_RUN.md). Only fetch and install reach it, over the pinned SSH of `deploy`:

    fetch NAME        copy the recordings marked Keep off the robot; it changes nothing there
    inspect NAME      check the recordings copied here, as EPISODE_FORMAT.md's first live check asks
    preflight NAME    what can be checked of a policy before it drives the arms
    install NAME      copy the packaged policy to the robot (asks first)
    try NAME HOW      write down how a try on the real arms went

Run it from the repository root with any Python 3.11 or newer: it needs only the standard library, and runs each step
in the training environment `setup` builds. Everything large lives in one folder, $MINERVA_TRAINING (default
~/minerva-training). README.md says what each step does.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from robot_platform.training import jobs  # noqa: E402
from robot_platform.training.store import Store, StoreError  # noqa: E402

LEROBOT = 'lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
TORCH = ['torch==2.6.0', 'torchvision==0.21.0']
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'


def run(*command, env=None):
    command = [str(part) for part in command]
    print('>', subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def setup(store, args):
    store.home.mkdir(parents=True, exist_ok=True)
    if not store.python.exists():
        run(sys.executable, '-m', 'venv', store.home / 'venv', env=dict(os.environ))
    online = {key: value for key, value in store.environment().items() if key != 'HF_HUB_OFFLINE'}
    online.pop('PYTHONPATH')
    pip = (store.python, '-m', 'pip', 'install')
    run(*pip, '--upgrade', 'pip', 'wheel', env=online)
    run(*pip, *TORCH, '--index-url', TORCH_INDEX, env=online)
    run(*pip, LEROBOT, *TORCH, '-r', HERE / 'requirements.txt', env=dict(online, GIT_LFS_SKIP_SMUDGE='1'))
    weights = 'import torchvision; torchvision.models.resnet18(weights="ResNet18_Weights.IMAGENET1K_V1")'
    run(store.python, '-c', weights, env=online)
    ready = (
        'import torch; from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION; '
        'print("LeRobot datasets", CODEBASE_VERSION, "torch", torch.__version__, "GPU", torch.cuda.is_available())'
    )
    run(store.python, '-c', ready, env=store.environment())


def keep(store, args):
    store.keep_in(args.folder)
    print(f'Recordings, datasets, trainings and scores go in {store.data}')


def new(store, args):
    project = store.create(
        args.name,
        title=args.title,
        source='robot' if args.robot else 'simulation',
        wanted=args.wanted,
        learn_from=args.learn_from,
        table='fixed' if args.fixed_table else None,
        co_train=args.co_train,
        sim_share=args.sim_share if args.co_train else None,
    )
    origin = 'the robot' if project['source'] == 'robot' else 'simulation'
    table = ', on the one fixed table' if project['table'] == 'fixed' else ''
    print(f'{project["name"]}: {project["title"]}, about {project["wanted"]} demonstrations from {origin}{table}')
    if project['learn_from']:
        print(f'Its training starts from the policy {project["learn_from"]} learned.')
    if project.get('co_train'):
        mix = project['co_train']
        print(f"Its dataset mixes in {mix['project']}'s simulated demonstrations, {mix['share']:.0%} of the whole.")


def step(store, args):
    """Do one step here and now, as a job anyone looking can watch."""
    if not store.python.exists():
        raise StoreError('The training software is not set up here yet: run `setup`')
    options = {key: getattr(args, key) for key in jobs.LIMITS[args.command] if getattr(args, key, None)}
    if args.background:
        job = jobs.start(store, args.name, args.command, options)
        print(f'{job["title"]}, on its own: `status` says how it is getting on, `stop` ends it')
        return 0
    return 0 if jobs.perform(store, args.name, args.command, options) else 1


def stop(store, args):
    job = jobs.current(store)
    if job is None:
        print('Nothing is running')
    else:
        print(f'{jobs.stop(store, job["id"])["title"]}: stopped')


def environment(store, *command):
    """Run a module in the training environment, which has what it needs."""
    if not store.python.exists():
        raise StoreError('The training software is not set up here yet: run `setup`')
    subprocess.run(
        [str(part) for part in (store.python, '-m', *command)], cwd=ROOT, env=store.environment(), check=True
    )


def status(store, args):
    environment(store, 'robot_platform.training.say', *([args.name] if args.name else []))


def serve(store, args):
    command = ['robot_platform.training.say', '--serve', '--host', args.host, '--port', args.port]
    environment(store, *command, *(['--allow-start'] if args.allow_start else []))


def helm(store, args):
    """Helm in the training environment: the development one has no torch, which a trained policy needs."""
    devices = 'config/devices/minerva-'
    command = ['robot_platform', 'helm', '--sim', '--port', args.port]
    if args.name:
        store.project(args.name)
        store.recordings(args.name).mkdir(parents=True, exist_ok=True)
        command += ['--episodes', store.recordings(args.name)]
    environment(
        store, *command, '--profile', f'{devices}joint-calibration.json', '--teleop', f'{devices}teleop-direct.json'
    )


def robot(store, args):
    """What reaches the robot, or is about what it recorded (training.robot_data)."""
    command = ['robot_platform.training.robot_data', args.command, args.name]
    command += [args.outcome] if args.command == 'try' else []
    for key in ('address', 'session', 'note', 'seconds', 'step'):
        value = getattr(args, key, None)
        if value is not None:
            command += [f'--{key}', value]
    for key in ('unreviewed', 'yes', 'pickup', 'handoff', 'dry_run'):
        if getattr(args, key, False):
            command += ['--' + key.replace('_', '-')]
    environment(store, *command)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True, metavar='STEP')

    def add(name, handler, text, *, project=True):
        each = commands.add_parser(name, help=text)
        if project:
            each.add_argument('name', metavar='NAME', help='the project')
        each.set_defaults(handler=handler)
        return each

    add('setup', setup, 'build the training environment (about 6 GB)', project=False)
    each = add('keep', keep, 'keep recordings and trainings in another folder', project=False)
    each.add_argument(
        'folder', metavar='FOLDER', help='on a drive with room: 100 demonstrations and a training take 15 GB'
    )
    each = add('new', new, 'make a project')
    each.add_argument('--title', help='what it is called (default: Cube handoff)')
    each.add_argument('--robot', action='store_true', help="it learns from the robot's recordings, not the simulator's")
    each.add_argument('--wanted', type=int, help='how many demonstrations (default 100)')
    each.add_argument('--learn-from', metavar='PROJECT', help="start its training from that project's policy")
    each.add_argument(
        '--fixed-table',
        action='store_true',
        help='record and score on the one measured table, the cube in a few places (from the robot: always)',
    )
    each.add_argument(
        '--co-train',
        metavar='PROJECT',
        help="with --robot: mix that simulation project's demonstrations into the dataset (docs/simulation/REAL2SIM.md)",
    )
    each.add_argument(
        '--sim-share',
        type=float,
        default=0.5,
        help='with --co-train: the simulated share of the demonstrations (default 0.5)',
    )
    for name, text in (
        ('record', 'make demonstrations in simulation'),
        ('dataset', 'make them a dataset'),
        ('check', 'everything but the training'),
        ('train', 'train ACT on the dataset'),
        ('package', 'make the newest copy a policy Helm and `score` run'),
        ('score', 'run that policy on the simulated task'),
        ('preflight', 'check a policy before it drives the real arms'),
        ('all', 'every step left, one after another'),
    ):
        each = add(name, step, text)
        each.add_argument('--background', action='store_true', help='on its own: it goes on when this window closes')
        if name in ('record', 'all'):
            each.add_argument('--episodes', type=int, help="how many (default: up to the project's number)")
            each.add_argument('--workers', type=int, help='how many at once')
        if name in ('check', 'train', 'all'):
            each.add_argument('--steps', type=int, help='training steps (default 80000)')
            each.add_argument('--batch', type=int, help='frames a step (default 32)')
        if name == 'train':
            each.add_argument('--fresh', action='store_true', help='start over, beside the training before')
        if name == 'package':
            each.add_argument('--step', type=int, help='the saved copy at this step (default: the newest)')
        if name in ('score', 'all'):
            each.add_argument('--tries', type=int, help='how many tries (default 10)')
        if name == 'score':
            each.add_argument('--fixed', action='store_true', help='on the one measured table, not a new one each try')
    add('stop', stop, 'stop what is running', project=False)
    each = add('status', status, 'where everything is', project=False)
    each.add_argument('name', nargs='?', metavar='NAME')
    each = add('serve', serve, 'report to The Kitchen', project=False)
    each.add_argument(
        '--host', default='127.0.0.1', help="other computers need this; their token is the data folder's report-token"
    )
    each.add_argument('--port', type=int, default=8796)
    each.add_argument('--allow-start', action='store_true', help='let it start and stop the steps above')
    each = add('helm', helm, 'open Helm on the simulated arms', project=False)
    each.add_argument('name', nargs='?', metavar='NAME', help='list its demonstrations in Replay')
    each.add_argument('--port', type=int, default=8760)
    each = add('fetch', robot, "copy the robot's recordings here")
    each.add_argument('--address', help='the robot (default: over its USB tether)')
    each.add_argument('--session', help='only this recording session (live-...)')
    each.add_argument('--unreviewed', action='store_true', help='also those not marked yet')
    each.add_argument('--dry-run', action='store_true', help='say what it would copy')
    add('inspect', robot, 'check the recordings copied here')
    each = add('install', robot, 'copy the packaged policy to the robot')
    each.add_argument('--address', help='the robot (default: over its USB tether)')
    each.add_argument('--step', type=int, help='the policy at this step (default: the newest)')
    each.add_argument('--yes', action='store_true', help='do not ask first')
    each = add('try', robot, 'write down a try on the real arms')
    each.add_argument(
        'outcome', metavar='HOW', choices=('success', 'dropped_cube', 'hit_something', 'timeout', 'stopped')
    )
    each.add_argument('--pickup', action='store_true', help='it picked the cube up')
    each.add_argument('--handoff', action='store_true', help='it passed it over')
    each.add_argument('--seconds', type=float)
    each.add_argument('--note')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    try:
        return args.handler(Store(), args) or 0
    except StoreError as exc:
        print(exc, file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        return exc.returncode or 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())

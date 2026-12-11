"""From generated demonstrations to a policy the simulated Minerva runs, on one Windows PC with an NVIDIA GPU.

    python scripts/training_pc/train_policy.py setup                     the training software, once
    python scripts/training_pc/train_policy.py dataset NAME RUN          a generated run's folder -> a LeRobot dataset
    python scripts/training_pc/train_policy.py check NAME                everything but the training
    python scripts/training_pc/train_policy.py train NAME [--steps N]    train ACT (hours)
    python scripts/training_pc/train_policy.py package NAME              its newest checkpoint -> a policy Helm lists
    python scripts/training_pc/train_policy.py score NAME                that policy, closed loop in the simulation
    python scripts/training_pc/train_policy.py helm                      Helm on the simulated arms, able to run it

Run it from the repository root with any Python 3.12: it needs only the standard library, and runs each step in the
training environment `setup` builds. Everything large lives in one folder, $MINERVA_TRAINING (default
~/minerva-training): venv/, datasets/, checkpoints/ and torch/ (the ResNet weights ACT starts from). A policy is
packaged into calibration_runs/policies/, where `helm --sim` looks for them. README.md says what each step does.
Nothing here reaches a robot or the network, except `setup`.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LEROBOT = 'lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
TORCH = ['torch==2.6.0', 'torchvision==0.21.0']
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'
WORKCELL = 'config/devices/simulation/minerva-production-01-workcell.json'
JOINTS = 'left,right'  # Both arms and their grippers: the 14 axes the simulation and Helm's policy mode drive.
UNTRAINED = '-untrained'  # `check` saves the policy it built, before any training, under this name.


def folder():
    return Path(os.environ.get('MINERVA_TRAINING') or Path.home() / 'minerva-training').expanduser().resolve()


def python():
    return folder() / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def environment():
    """The steps' environment: this checkout's source, the weights `setup` fetched, and no network."""
    return dict(
        os.environ,
        PYTHONPATH=str(ROOT / 'src'),
        PYTHONUTF8='1',
        PYTHONUNBUFFERED='1',
        TORCH_HOME=str(folder() / 'torch'),
        HF_HUB_OFFLINE='1',
        HF_HOME=str(folder() / 'huggingface'),
        WANDB_MODE='disabled',
    )


def run(*command, env=None):
    command = [str(part) for part in command]
    print('>', subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env or environment(), check=True)


def need(path, hint):
    if not path.exists():
        raise SystemExit(f'no {path}: {hint}')
    return path


def dataset_folder(name):
    return need(folder() / 'datasets' / name, f'make it with `dataset {name} <generated run>`')


def newest_checkpoint(name):
    """The run's latest checkpoint. LeRobot's own `last` link is not relied on: Windows does not let it be made."""
    checkpoints = need(folder() / 'checkpoints' / name / 'checkpoints', f'train it with `train {name}`')
    steps = [path for path in checkpoints.iterdir() if path.name.isdigit()]
    if not steps:
        raise SystemExit(f'no checkpoint in {checkpoints} yet')
    return max(steps, key=lambda path: int(path.name))


def lerobot_options(name, dataset, *, steps, batch, workers=4, save_every=10000):
    """LeRobot's training options, as scripts/training_server/train_act.sh gives them, for this PC's GPU."""
    return [
        '--policy.type=act',
        '--policy.device=cuda',
        f'--dataset.repo_id=minerva/{dataset}',  # Only a label: the dataset is the folder below.
        f'--dataset.root={folder() / "datasets" / dataset}',
        '--dataset.video_backend=pyav',  # LeRobot's torchcodec has no Windows build.
        f'--batch_size={batch}',
        f'--steps={steps}',
        f'--save_freq={min(save_every, steps)}',
        '--log_freq=100',
        '--seed=1000',
        f'--num_workers={workers}',
        '--eval_freq=0',
        '--wandb.enable=false',
        '--job_name=act',
        f'--output_dir={folder() / "checkpoints" / name}',
    ]


def setup(args):
    home = folder()
    home.mkdir(parents=True, exist_ok=True)
    if not python().exists():
        run(sys.executable, '-m', 'venv', home / 'venv', env=dict(os.environ))
    online = {key: value for key, value in environment().items() if not key.startswith('HF_HUB_OFFLINE')}
    online.pop('PYTHONPATH')
    pip = (python(), '-m', 'pip', 'install')
    run(*pip, '--upgrade', 'pip', 'wheel', env=online)
    run(*pip, *TORCH, '--index-url', TORCH_INDEX, env=online)
    run(*pip, LEROBOT, *TORCH, '-r', HERE / 'requirements.txt', env=dict(online, GIT_LFS_SKIP_SMUDGE='1'))
    weights = 'import torchvision; torchvision.models.resnet18(weights="ResNet18_Weights.IMAGENET1K_V1")'
    run(python(), '-c', weights, env=online)
    ready = (
        'import torch; from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION; '
        'print("LeRobot datasets", CODEBASE_VERSION, "torch", torch.__version__, "GPU", torch.cuda.is_available())'
    )
    run(python(), '-c', ready)


def dataset(args):
    source = need(args.run.resolve(), 'give a folder `python -m robot_platform.evaluation generate --out` made')
    out = folder() / 'datasets' / args.name
    if out.exists():
        raise SystemExit(f'{out} exists: pick another name')
    out.parent.mkdir(parents=True, exist_ok=True)
    run(
        *(python(), '-m', 'robot_platform.data.lerobot_export', '--evidence', source, '--out', out),
        *('--repo-id', f'minerva/{args.name}', '--joints', JOINTS, '--include-unreviewed'),
    )
    # The dataset, as LeRobot loads it, against the recording its first episode came from.
    first = json.loads((out / 'meta/minerva_provenance.json').read_text(encoding='utf-8'))['episodes'][0]['source']
    session, episode = first.split('/')
    place = source if (source / 'episodes').is_dir() else source / session
    checker = ROOT / 'scripts/training_server/check_lerobot_dataset.py'
    run(python(), checker, out, place / 'episodes' / f'{episode}.hdf5')


def check(args):
    """The dataset loaded, the policy built, its loss and gradients on real batches and a checkpoint saved and read
    back: everything training does but change a weight."""
    name = args.name + UNTRAINED
    data = args.dataset or args.name
    dataset_folder(data)
    shutil.rmtree(folder() / 'checkpoints' / name, ignore_errors=True)  # Only ever an earlier check's.
    options = lerobot_options(name, data, steps=args.steps, batch=args.batch)
    run(python(), HERE / 'lerobot_act.py', 'check', *options)


def train(args):
    data = args.dataset or args.name
    dataset_folder(data)
    if args.name.endswith(UNTRAINED):
        raise SystemExit(f'{UNTRAINED} names what `check` saves: pick another name')
    command = [python(), HERE / 'lerobot_act.py', 'train']
    if args.resume:
        config = newest_checkpoint(args.name) / 'pretrained_model/train_config.json'
        command += [f'--config_path={config}', '--resume=true', f'--steps={args.steps}']
    else:
        if (folder() / 'checkpoints' / args.name).exists():
            raise SystemExit(f'{args.name} has been trained: add --resume, or pick another name')
        command += lerobot_options(args.name, data, steps=args.steps, batch=args.batch)
    run(*command)


def policy_folder(name):
    return ROOT / 'calibration_runs/policies' / name  # What helm --sim lists (docs/operator/POLICY_MODE.md).


def package(args):
    data = dataset_folder(args.dataset or args.name)
    checkpoint = newest_checkpoint(args.name)
    info = data / 'meta/info.json'
    fps = json.loads(info.read_text(encoding='utf-8'))['fps']
    run(
        *(python(), '-m', 'robot_platform.data.lerobot_policy', 'export', checkpoint / 'pretrained_model'),
        *(policy_folder(args.name), '--dataset-info', info, '--fps', fps),
    )
    run(python(), HERE / 'lerobot_act.py', 'start', data, policy_folder(args.name))
    print(f'{args.name}, from step {int(checkpoint.name)}: in Helm, Teleop > Mode: Policy')


def score_command(name, trials=None):
    """The evaluator as the demonstrations were recorded: the measured bench, grippers that stall on the cube, and
    the cameras' recorded size and look."""
    command = ['-m', 'robot_platform.evaluation', 'run', '--policy', f'lerobot:{policy_folder(name)}']
    command += ['--workcell', WORKCELL, '--grippers', 'driven', '--timeout', '90']
    command += ['--camera-size', '320x240', '--visual-mode', 'cad']
    return command if trials is None else command + ['--trials', trials]


def score(args):
    need(policy_folder(args.name) / 'policy.pt', f'make it with `package {args.name}`')
    run(python(), *score_command(args.name, args.trials))


def helm(args):
    """Helm in the training environment: the development one has no torch, which a trained policy needs."""
    devices = 'config/devices/minerva-'
    command = ['-m', 'robot_platform', 'helm', '--sim', '--port', args.port]
    run(python(), *command, '--profile', f'{devices}joint-calibration.json', '--teleop', f'{devices}teleop-direct.json')


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('setup', help='build the training environment (about 6 GB)').set_defaults(handler=setup)
    step = commands.add_parser('dataset', help="turn a generated run's demonstrations into a dataset")
    step.add_argument('name')
    step.add_argument('run', type=Path, help="the run's folder (evaluation generate --out)")
    step.set_defaults(handler=dataset)
    for name, handler, text in (
        ('check', check, 'everything but the training'),
        ('train', train, 'train ACT on the dataset'),
    ):
        step = commands.add_parser(name, help=text)
        step.add_argument('name')
        step.add_argument('--dataset', help='the dataset, if not of the same name')
        step.add_argument('--steps', type=int, default=100000, help="training steps (default 100000, LeRobot's)")
        step.add_argument('--batch', type=int, default=8, help='frames a step (default 8)')
        step.set_defaults(handler=handler)
    step.add_argument('--resume', action='store_true', help='go on from the newest checkpoint')
    step = commands.add_parser('package', help='make the newest checkpoint a policy Helm and `score` load')
    step.add_argument('name')
    step.add_argument('--dataset', help='the dataset it trained on, if not of the same name')
    step.set_defaults(handler=package)
    step = commands.add_parser('score', help='run the packaged policy on the simulated task')
    step.add_argument('name')
    step.add_argument('--trials', help='comma-separated trials (default: all ten)')
    step.set_defaults(handler=score)
    step = commands.add_parser('helm', help='open Helm on the simulated arms with the packaged policies')
    step.add_argument('--port', type=int, default=8760)
    step.set_defaults(handler=helm)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    try:
        args.handler(args)
    except subprocess.CalledProcessError as exc:
        return exc.returncode or 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

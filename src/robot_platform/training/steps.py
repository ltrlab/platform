"""What each job does: demonstrations, a dataset, a training, a packaged policy and its score.

Each step works out from what is already there what is left to do, so asking twice does it once, and a step that was
stopped goes on from where it can. scripts/training_pc/README.md says what each is for.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .jobs import StepFailed, end
from .store import ROOT, STEPS, iso, read_json, read_lines, stamp, write_json

HERE = ROOT / 'scripts/training_pc'
WORKCELL = 'config/devices/simulation/minerva-production-01-workcell.json'
RANDOMIZE = 'config/devices/simulation/minerva-production-01-randomization.json'
JOINTS = 'left,right'  # Both arms and their grippers: the 14 axes the simulation and Helm's policy mode drive.
EPISODE_GB, SPARE_GB, TRAINING_GB = 0.09, 5.0, 4.0  # Measured: a demonstration's size; a training's copies.
POLL_S = 2.0  # How often a recording's progress is read.
WANDER_RAD = 0.04  # How far a demonstration is pushed off its path on the way, to show the way back.
BATCH = 32  # Frames a step: with 16-bit arithmetic the RTX 3080 learns from nearly three times as many a second as 8.
CHUNK = 45  # How far ahead a policy plans, in frames: 3 s, of which a rollout follows under one (REPLAN_S).
RATE, VISION_RATE, LAST_RATE = 3e-5, 1e-5, 3e-6  # Learning rates: the start, the cameras' network, the end.
HOLD_OUT = 10  # Of the robot's recordings, one in this many is kept back, to check the policy on.
# How long a rollout follows each answer, in Helm (the packaged policy says so) and in a score. Asked again every
# 0.2 s, the first policy stood still before its next move or wandered into the table, 0 of 10; every second, 4 of 10.
REPLAN_S = 0.7
LATENCY_S = 0.05  # And its answer takes this long, as on the robot's computer (about 37 ms) and a little over.


def room(store, gigabytes, what):
    free = store.free_gb()
    if free < gigabytes + SPARE_GB:
        raise StepFailed(
            f'Not enough disk: {what} takes about {gigabytes:.0f} GB, and {free:.0f} GB is free. '
            f'{SPARE_GB:.0f} GB is kept spare'
        )


# -- demonstrations ------------------------------------------------------------------------------------------------


def generate_command(store, folder, episodes, seed, plant_seed, *, fixed=False):
    """`fixed`: on the one measured table and box, the cube over its grid of places (jittered by `seed`), as a first
    try on the robot would be recorded; else a new table, box and cube for every demonstration."""
    return [
        *(store.python, '-m', 'robot_platform.evaluation', 'generate', '--episodes', episodes, '--out', folder),
        *('--workcell', WORKCELL, *(() if fixed else ('--randomize', RANDOMIZE))),
        *('--seed', seed, '--plant-seed', plant_seed, '--one-start', '--wander', WANDER_RAD),
    ]


def fixed_table(project):
    return project.get('table') == 'fixed'


def made(folder):
    """How many demonstrations a generating worker has finished."""
    return sum(1 for row in read_lines(Path(folder) / 'manifest.jsonl') if row.get('episode'))


def record(job):
    store, project = job.store, job.project
    if project['source'] == 'robot':
        raise StepFailed("This project's demonstrations are recorded on the robot: copy them here with `fetch`")
    have = len(store.usable(project))
    wanted = job.options.get('episodes') or max(0, project['wanted'] - have)
    if not wanted:
        job.log(f'{have} demonstrations are recorded: none are left to make')
        return
    room(store, wanted * EPISODE_GB, f'recording {wanted} demonstrations')
    workers = min(job.options.get('workers') or max(1, min(4, (os.cpu_count() or 4) // 3)), wanted)
    earlier, when, folders, done = len(store.sessions(project['name'])), stamp(), [], 0
    job.progress(0, wanted, 'demonstrations')
    while done < wanted:
        if folders:
            # One that died, for want of memory perhaps, has left its share unmade: the others' room may be enough.
            workers = max(1, workers - 1)
            job.log(f'{done} of {wanted} demonstrations recorded: recording the rest, {workers} at a time')
        before = done
        _record(job, wanted, min(workers, wanted - done), done, folders, earlier, when)
        done = sum(made(folder) for folder in folders)
        if done == before:
            break  # None of them worked: another go would be the same.
    job.progress(done, wanted, 'demonstrations')
    job.log(f'{done} demonstrations recorded')
    if not done:
        words = [(folder / 'log.txt').read_text(encoding='utf-8', errors='replace') for folder in folders]
        last = next((text.strip().splitlines()[-1] for text in words if text.strip()), 'nothing was printed')
        raise StepFailed(f'No demonstration worked: {last[:300]}')


def _record(job, wanted, workers, done, folders, earlier, when):
    """Share what is left of `wanted` among this many workers, each with a new session in `folders`, until they end."""
    store, name, left = job.store, job.project['name'], wanted - done
    processes = []
    try:
        for k in range(workers):
            share = left // workers + (k < left % workers)
            folder = store.recordings(name) / f'{when}-w{len(folders)}'
            folder.mkdir(parents=True)
            folders.append(folder)
            # Every session draws its layouts from a seed of its own: no two demonstrations are the same one.
            number = earlier + len(folders)
            seed, fixed = 1000 + 100 * number, fixed_table(job.project)
            command = [str(part) for part in generate_command(store, folder, share, seed, number, fixed=fixed)]
            job.log('> ' + subprocess.list2cmdline(command))
            log = open(folder / 'log.txt', 'w', encoding='utf-8')
            process = subprocess.Popen(
                command, cwd=ROOT, env=store.environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=log
            )
            processes.append((process, log))
        while any(process.poll() is None for process, _ in processes):
            time.sleep(POLL_S)
            job.progress(sum(made(folder) for folder in folders), wanted, 'demonstrations')
    finally:
        for process, log in processes:
            end(process)
            log.close()


# -- the dataset ---------------------------------------------------------------------------------------------------


def sources(dataset):
    """The recordings a dataset was made from: {'<session>/<episode>'}, those it kept back included."""
    meta = read_json(Path(dataset) / 'meta/minerva_provenance.json') or {}
    return {row['source'] for row in meta.get('episodes', [])} | {row['source'] for row in meta.get('held_out', [])}


def chosen(store, project):
    """The recordings a project's dataset is made from: its own usable ones and, when it mixes in simulation
    (`co_train`), an even pick of that project's, as many as make its share of the whole."""
    own = store.usable(project)
    mix = project.get('co_train')
    if not mix or not own:
        return own
    others = store.usable(store.project(mix['project']))
    count = min(len(others), round(mix['share'] / (1 - mix['share']) * len(own)))
    return own + [others[int(i * len(others) / count)] for i in range(count)]


def mixed_evidence(store, project, out, recordings):
    """A folder of the chosen recordings, each a link to the file it is (its session's name kept), for the exporter
    to read as one evidence folder."""
    import os

    folder = store.data / 'mixes' / out.name
    for path in recordings:
        target = folder / path.parent.parent.name / 'episodes' / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:  # Another drive, or a file system without links.
            shutil.copy2(path, target)
    return folder


def up_to_date(store, project):
    """The project's newest dataset, if it was made from just the recordings training would use now; else None."""
    datasets = store.datasets(project['name'])
    wanted = {f'{path.parent.parent.name}/{path.stem}' for path in chosen(store, project)}
    if not datasets or not wanted:
        return None
    meta = read_json(datasets[-1] / 'meta/minerva_checked.json') or {}
    # What it was asked to hold: a recording the exporter refused is in neither list, and is not a reason to redo it.
    return datasets[-1] if set(meta.get('asked', [])) == wanted else None


def dataset(job):
    store, project = job.store, job.project
    usable = chosen(store, project)
    if not usable:
        raise StepFailed(
            'There are no demonstrations yet'
            if project['source'] == 'simulation'
            else 'No recording from the robot is marked Keep yet'
        )
    current = up_to_date(store, project)
    if current is not None:
        job.log(f'{current.name} holds all {len(usable)} demonstrations already')
        return
    room(store, 0.01 * len(usable) + 1, f'a dataset of {len(usable)} demonstrations')
    out = store.new_dataset(project['name'])
    out.parent.mkdir(parents=True, exist_ok=True)
    mix = project.get('co_train')
    evidence = store.recordings(project['name'])
    if mix:  # Only the chosen recordings are linked there: every one of them is used.
        evidence = mixed_evidence(store, project, out, usable)
    command = [store.python, '-m', 'robot_platform.data.lerobot_export', '--evidence', evidence, '--out', out]
    command += ['--repo-id', f'minerva/{out.name}', '--joints', JOINTS, '--task', project['task']]
    if project['source'] == 'simulation' or mix:
        command += ['--include-unreviewed']
    if project['source'] == 'robot' and len(usable) >= HOLD_OUT:
        command += ['--hold-out', HOLD_OUT]

    def line(text):
        words = text.split()
        if words[:2] == ['wrote', 'demonstration']:
            job.progress(int(words[2]), int(words[4]), 'demonstrations')

    try:
        job.run(*command, on_line=line, cwd=ROOT)
        meta = read_json(out / 'meta/minerva_provenance.json')
        if not meta:
            raise StepFailed('The dataset was not finished')
        session, episode = meta['episodes'][0]['source'].split('/')
        checker = ROOT / 'scripts/training_server/check_lerobot_dataset.py'
        job.run(store.python, checker, out, evidence / session / 'episodes' / f'{episode}.hdf5', cwd=ROOT)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # Half a dataset is nothing: the next try starts afresh.
        if mix:
            shutil.rmtree(evidence, ignore_errors=True)
        raise
    asked = sorted(f'{path.parent.parent.name}/{path.stem}' for path in usable)
    checked = {'checked': iso(), 'asked': asked}
    if mix:
        own = len(store.usable(project))
        checked['co_train'] = dict(mix, real=own, simulated=len(usable) - own)
    write_json(out / 'meta/minerva_checked.json', checked)


# -- training ------------------------------------------------------------------------------------------------------


def lerobot_options(store, run, data, *, steps, batch, learn_from=None, workers=4, save_every=10000):
    """LeRobot's training options for this PC's GPU. A training that starts from another's policy keeps its shape."""
    policy = ['--policy.type=act', f'--policy.chunk_size={CHUNK}', f'--policy.n_action_steps={CHUNK}']
    policy = policy if learn_from is None else [f'--policy.path={learn_from}']
    return policy + [
        '--policy.device=cuda',
        '--policy.use_amp=true',
        '--use_policy_training_preset=false',  # ACT's own never slows down; a slower end leaves it finer.
        '--optimizer.type=adamw',
        f'--optimizer.lr={RATE}',
        '--optimizer.weight_decay=1e-4',
        f'--policy.optimizer_lr_backbone={VISION_RATE}',
        '--scheduler.type=cosine_decay_with_warmup',
        '--scheduler.num_warmup_steps=500',
        f'--scheduler.num_decay_steps={steps}',
        f'--scheduler.peak_lr={RATE}',
        f'--scheduler.decay_lr={LAST_RATE}',
        f'--dataset.repo_id=minerva/{Path(data).name}',  # Only a label: the dataset is the folder below.
        f'--dataset.root={data}',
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
        f'--output_dir={store.data / "checkpoints" / run}',
    ]


def need_dataset(store, project):
    datasets = store.datasets(project['name'])
    if not datasets:
        raise StepFailed('There is no dataset yet: make it first')
    return datasets[-1]


def starting_policy(store, project):
    """(the policy this project's training starts from, its project), or (None, None) to start from nothing."""
    name = project.get('learn_from')
    if not name:
        return None, None
    for run in reversed(store.runs(name)):
        copies = store.copies(run)
        if copies:
            return copies[-1][1] / 'pretrained_model', name
    raise StepFailed(
        f'This is to start from the policy {name} learns, and {name} has not been trained yet: train it first, or make '
        'a project with no --learn-from'
    )


def check(job):
    """The dataset loaded, the policy built, its loss and gradients on real batches and a checkpoint saved and read
    back: everything training does but change a weight."""
    store, project = job.store, job.project
    data, run = need_dataset(store, project), f'{project["name"]}-untrained'
    folder = store.data / 'checkpoints' / run
    shutil.rmtree(folder, ignore_errors=True)  # Only ever an earlier check's.
    start, _ = starting_policy(store, project)
    steps, batch = job.options.get('steps') or STEPS, job.options.get('batch') or BATCH
    try:
        job.run(
            *(store.python, HERE / 'lerobot_act.py', 'check'),
            *lerobot_options(store, run, data, steps=steps, batch=batch, learn_from=start),
            cwd=ROOT,
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def latest(store, project, data):
    """(run, its run.json, the step of its newest copy) of the project's newest training on this dataset, or None."""
    runs = store.runs(project['name'])
    info = store.run(runs[-1]) if runs else {}
    if not runs or info.get('dataset') != Path(data).name:
        return None
    copies = store.copies(runs[-1])
    return runs[-1], info, copies[-1][0] if copies else 0


def trained(store, project, data):
    """Whether the project's newest training finished, on this dataset."""
    found = latest(store, project, data)
    return found is not None and found[2] >= found[1].get('steps', 0) > 0


def train(job):
    store, project = job.store, job.project
    data, asked = need_dataset(store, project), job.options.get('steps')
    going = None if job.options.get('fresh') else latest(store, project, data)
    if going is not None and going[2] >= (asked or going[1]['steps']):
        job.log(f'{going[0]} is trained on {data.name} already: `--fresh` trains it again')
        return
    room(store, TRAINING_GB, 'training')
    options, first = [store.python, HERE / 'lerobot_act.py', 'train'], 0
    if going is not None:
        run, info, first = going
        info['steps'] = asked or info['steps']
        if first:  # From its newest copy.
            config = store.copies(run)[-1][1] / 'pretrained_model/train_config.json'
            options += [f'--config_path={config}', '--resume=true', f'--steps={info["steps"]}']
            if (read_json(config) or {}).get('scheduler'):
                options += [f'--scheduler.num_decay_steps={info["steps"]}']  # It slows down towards the new end.
        else:  # It stopped before its first copy: there is nothing to go on from.
            shutil.rmtree(store.data / 'checkpoints' / run, ignore_errors=True)
            start = starting_policy(store, project)[0] if info.get('from') else None
            options += lerobot_options(store, run, data, steps=info['steps'], batch=info['batch'], learn_from=start)
    else:
        start, start_name = starting_policy(store, project)
        run = store.new_run(project['name'])
        info = {
            'run': run,
            'project': project['name'],
            'dataset': data.name,
            'demonstrations': len(sources(data)),
            'steps': asked or STEPS,
            'batch': job.options.get('batch') or BATCH,
            'method': 'ACT',
            'from': start_name,
            'started': iso(),
        }
        options += lerobot_options(store, run, data, steps=info['steps'], batch=info['batch'], learn_from=start)
    folder = store.data / 'trainings' / run
    write_json(folder / 'run.json', info)
    job.title(f'Training {run}')
    progress = folder / 'progress.jsonl'
    rows = [row for row in read_lines(progress) if row.get('step', 0) <= first]
    progress.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    job.progress(first, info['steps'], 'steps')

    def line(text):
        if not text.startswith('@train '):
            return None
        row = json.loads(text[len('@train ') :])
        with progress.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(dict(row, at=iso())) + '\n')
        job.progress(row['step'], info['steps'], 'steps')
        return False  # It is in progress.jsonl; the log keeps what a person reads.

    job.run(*options, on_line=line, cwd=ROOT)
    copies = store.copies(run)
    if not copies or copies[-1][0] < info['steps']:
        raise StepFailed('The training ended before its last step')


# -- the policy ----------------------------------------------------------------------------------------------------


def newest_copy(store, project, step=None):
    """(run, step, folder) of the project's newest saved copy, or the one at `step`."""
    for run in reversed(store.runs(project['name'])):
        copies = [c for c in store.copies(run) if step is None or c[0] == step]
        if copies:
            return run, copies[-1][0], copies[-1][1]
    raise StepFailed('Nothing has been trained yet' if step is None else f'There is no saved copy at step {step:,}')


def package(job):
    store, project = job.store, job.project
    run, step, copy = newest_copy(store, project, job.options.get('step'))
    out = store.policies / f'{run}-{step}'
    if (out / 'minerva_policy.json').is_file():
        job.log(f'{out.name} is packaged already')
        return
    data = store.data / 'datasets' / store.run(run)['dataset']
    info = data / 'meta/info.json'
    if not info.is_file():
        raise StepFailed(f'{data.name}, the dataset it learned from, is gone')
    fps = json.loads(info.read_text(encoding='utf-8'))['fps']
    partial = store.policies / f'{out.name}.partial'
    shutil.rmtree(partial, ignore_errors=True)
    command = [store.python, '-m', 'robot_platform.data.lerobot_policy', 'export', copy / 'pretrained_model', partial]
    job.run(*command, '--dataset-info', info, '--fps', fps, cwd=ROOT)
    job.run(store.python, HERE / 'lerobot_act.py', 'start', data, partial, cwd=ROOT)
    path = partial / 'minerva_policy.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    meta['replan_s'] = REPLAN_S
    meta['learned_from'] = {
        'project': project['name'],
        'source': project['source'],
        'dataset': data.name,
        'demonstrations': len(sources(data)),
        'run': run,
        'step': step,
        'packaged': iso(),
    }
    path.write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    partial.rename(out)
    job.log(f'{out.name}: in Helm, Teleop > Mode: Policy')


# -- the score -----------------------------------------------------------------------------------------------------


def score_command(store, policy, out, *, tries=10, fixed=False):
    """The evaluator as the demonstrations were recorded: the measured bench, grippers that stall on the cube, and
    the cameras' recorded size and look. Each try on a table of its own, none a demonstration's; `fixed`: the one
    measured table, the cube moved over it. The policy is asked again as Helm asks it, and answers as late."""
    command = [store.python, '-m', 'robot_platform.evaluation', 'run', '--policy', f'lerobot:{policy}', '--out', out]
    command += ['--workcell', WORKCELL, '--grippers', 'driven', '--timeout', '90', '--video']
    command += ['--camera-size', '320x240', '--visual-mode', 'cad', '--replan', REPLAN_S, '--latency', LATENCY_S]
    if fixed:
        return command + ['--trials', ','.join(str(k) for k in range(min(tries, 10)))]
    return command + ['--randomize', RANDOMIZE, '--layouts', tries]


def score(job):
    store, project = job.store, job.project
    packaged = store.packaged(project['name'])
    if not packaged:
        raise StepFailed('There is no packaged policy yet')
    policy, fixed = packaged[0], bool(job.options.get('fixed')) or fixed_table(project)
    tries = min(job.options.get('tries') or 10, 10 if fixed else 200)
    out = store.data / 'scores' / project['name'] / stamp()
    job.title(f'Scoring {policy["run"]}, step {policy["step"]:,}')
    about = {
        'run': policy['run'],
        'step': policy['step'],
        'policy': f'{policy["run"]}@{policy["step"]}',
        'layouts': 'fixed' if fixed else 'random',
        'tries': tries,
        'started': iso(),
    }
    write_json(out / 'score.json', about)
    done = [0]
    job.progress(0, tries, 'tries')

    def line(text):
        if text.startswith('trial '):
            done[0] += 1
            job.progress(done[0], tries, 'tries')

    job.run(*score_command(store, policy['path'], out, tries=tries, fixed=fixed), on_line=line, cwd=ROOT)
    write_json(out / 'score.json', dict(about, ended=iso()))


def preflight(job):
    """What can be checked of a policy before it drives the real arms (training.preflight)."""
    store, project = job.store, job.project
    if not store.packaged(project['name']):
        raise StepFailed('There is no packaged policy yet')
    job.run(store.python, '-m', 'robot_platform.training.preflight', project['name'], cwd=ROOT)


# -- everything ----------------------------------------------------------------------------------------------------


def everything(job):
    """Every step left, one after another, each as it is on its own."""
    options, store, project = job.options, job.store, job.project

    def do(step, title, *names):
        job.options = {key: options[key] for key in names if key in options}
        job.title(title)
        step(job)

    name = project['name']
    if project['source'] == 'simulation':
        do(record, f'Recording demonstrations for {name}', 'episodes', 'workers')
    do(dataset, f'Making the dataset for {name}')
    if not trained(store, project, need_dataset(store, project)):
        do(check, f'Checking {name} can train', 'steps', 'batch')
        do(train, f'Training {name}', 'steps', 'batch')
    do(package, f'Packaging the policy for {name}')
    if project['source'] == 'simulation':
        do(score, f'Scoring {name}', 'tries')
    else:
        do(preflight, f'Checking {name} before a live run')


DO = {
    'record': record,
    'dataset': dataset,
    'check': check,
    'train': train,
    'package': package,
    'score': score,
    'preflight': preflight,
    'all': everything,
}

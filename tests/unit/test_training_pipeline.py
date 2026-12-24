"""The training PC's pipeline (robot_platform.training): what it keeps, the jobs it runs and what it reports, without
the training environment: no step here generates, trains or scores."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from robot_platform.data import lerobot_export as export
from robot_platform.data.task_capture import TaskEpisodeWriter
from robot_platform.evaluation.__main__ import parser as evaluation_parser
from robot_platform.training import jobs, steps
from robot_platform.training.report import Report, title_of
from robot_platform.training.store import Store, StoreError, iso, write_json

ARMS = export.resolve_joints('left,right')
ROSTER = ARMS + ('head_pan', 'head_tilt')
ROLES = ('left_wrist', 'right_wrist', 'head')
LAYOUT = {
    'seed': [1000, 1, 0],
    'cube': {'size_m': [0.047, 0.032, 0.041], 'mass_kg': 0.039, 'yaw_deg': 21.4, 'start_m': [0.393, -0.494]},
    'bucket': {'inner_length_m': 0.232, 'inner_width_m': 0.151, 'yaw_deg': -24.9, 'center_m': [-0.139, -0.577]},
    'table_offset': {'x_m': -0.026, 'y_m': -0.004, 'yaw_deg': -2.0},
}
GENERATED = {
    'data_source': 'simulation',
    'evidence': 'synthetic',
    'run_id': 'scene-1',
    'collection_mode': 'scripted_demonstrator',
    'layout': LAYOUT,
}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / 'training', policies=tmp_path / 'policies')


def record(
    store,
    name,
    session='20261210T000000Z-w0',
    rows=30,
    metadata=GENERATED,
    authority='policy',
    lifecycle=None,
    command=None,
):
    """A recording of `rows` frames in a project's session; its path. `authority`: who drove every row, or a list of
    who drove each; `lifecycle`: each row's lifecycle state, as a policy session records it; `command(i)`: row i's
    command (default: every joint 0.01 rad further each row)."""
    writer = TaskEpisodeWriter(
        store.recordings(name) / session / 'episodes',
        ROSTER,
        dict(metadata, camera_roles=list(ROLES)),
        hz=15.0,
        max_pending=256,
    )
    for i in range(rows):
        t = 100.0 + i / 15
        writer.append(
            q=[0.01 * i + j / 100 for j in range(16)],
            qcmd=command(i) if command else [0.01 * (i + 1) + j / 100 for j in range(16)],
            source_time=t,
            torques=[0.1] * 16,
            velocities=[0.15] * 16,
            head=dict(time=t - 0.01, angles=[0.1, -0.2], camera_pose=[0.05, -0.1, 0.6, 0.0, 0.0, 0.0, 1.0]),
            scene_time=i / 15 if metadata is GENERATED else None,
            images={role: np.full((6, 8, 3), i % 250, dtype=np.uint8) for role in ROLES},
            camera_times={role: t - 0.02 for role in ROLES},
            task_state={
                'head': {'age_at_cutoff_s': 0.02},
                'events': [{'kind': 'reset', 'scene_time': 0.0}, {'kind': 'pickup', 'scene_time': 0.5}],
                **({'lifecycle': lifecycle[i]} if lifecycle else {}),
            },
            authority=authority if isinstance(authority, str) else authority[i],
        )
    return Path(writer.finish())


def made_dataset(store, project, name=None):
    """A finished dataset of the project's recordings, as steps.dataset leaves one."""
    out = store.data / 'datasets' / name if name else store.new_dataset(project['name'])
    found = [f'{path.parent.parent.name}/{path.stem}' for path in store.usable(project)]
    write_json(out / 'meta/info.json', {'total_frames': 1514, 'fps': 15})
    rows = [{'source': source, 'frames': 28} for source in found]
    write_json(
        out / 'meta/minerva_provenance.json',
        {'episodes': rows, 'held_out': [], 'joints': list(ARMS), 'cameras': list(ROLES)},
    )
    write_json(out / 'meta/minerva_checked.json', {'asked': sorted(found)})
    return out


def copy(store, run, step):
    folder = store.data / 'checkpoints' / run / 'checkpoints' / f'{step:06d}'
    (folder / 'pretrained_model').mkdir(parents=True)
    (folder / 'pretrained_model/train_config.json').write_text('{}', encoding='utf-8')
    return folder


def packaged(store, run, step, **meta):
    folder = store.policies / f'{run}-{step}'
    folder.mkdir(parents=True)
    (folder / 'policy.pt').write_bytes(b'weights')
    write_json(folder / 'minerva_policy.json', dict(meta, checkpoint_sha256='ab' * 32))
    return folder


class Doing:
    """A job for a step to run in: every command kept in `.ran`, and done by `does(command)`."""

    def __init__(self, store, project, options=None, does=None):
        self.store, self.project, self.options = store, project, options or {}
        self.ran, self.lines, self.does = [], [], does
        self.reached = None

    def run(self, *command, on_line=None, cwd=None):
        command = [str(part) for part in command]
        self.ran.append(command)
        for line in (self.does(command) if self.does else None) or ():
            on_line(line)

    def log(self, line):
        self.lines.append(line)

    def title(self, words):
        self.titled = words

    def progress(self, done, total, unit):
        self.reached = (done, total, unit)


# -- what it keeps ---------------------------------------------------------------------------------------------------


def test_a_project_is_made_once_and_named_plainly(store):
    made = store.create('handoff-1')
    assert (made['source'], made['wanted'], made['title']) == ('simulation', 100, 'Cube handoff')
    assert store.project('handoff-1') == made and store.projects() == [made]
    for name, why in (
        ('handoff-1', 'already'),
        ('../up', 'small letters'),
        ('Handoff', 'small letters'),
        ('', 'small'),
    ):
        with pytest.raises(StoreError, match=why):
            store.create(name)
    with pytest.raises(StoreError, match='no project'):
        store.project('other')
    with pytest.raises(StoreError, match='no project'):
        store.create('handoff-2', learn_from='other')
    robot = store.create('handoff-robot', source='robot', learn_from='handoff-1')
    assert (robot['wanted'], robot['learn_from'], robot['table']) == (100, 'handoff-1', 'fixed')


def test_what_it_makes_can_be_kept_on_another_drive_but_never_half_moved(store, tmp_path):
    store.keep_in(tmp_path / 'other')
    store.create('handoff-1')
    again = Store(store.home)
    assert again.data == (tmp_path / 'other').resolve() and again.project('handoff-1')
    assert again.python.parent.parent == store.home / 'venv'  # The software stays where it is.
    with pytest.raises(StoreError, match='already'):
        again.keep_in(tmp_path / 'third')


def test_with_the_data_on_another_drive_nothing_is_written_to_a_full_one(store, tmp_path):
    """Found when the first drive filled up in the middle of the work (2026-12-10)."""
    assert not Path(store.environment().get('TMP', '')).is_relative_to(store.data)
    store.keep_in(tmp_path / 'other')
    environment = store.environment()
    for name in ('TMP', 'TEMP', 'TMPDIR', 'HF_DATASETS_CACHE'):
        assert Path(environment[name]).is_relative_to(store.data)
    assert Path(environment['TMP']).is_dir() and environment['MINERVA_TRAINING'] == str(store.home)


def test_training_uses_every_simulated_demonstration_but_a_discarded_one_and_only_the_robots_kept_ones(store):
    for name, source in (('sim', 'simulation'), ('real', 'robot')):
        project = store.create(name, source=source)
        paths = [record(store, name) for _ in range(3)]
        session = paths[0].parent.parent
        rows = [{'episode': paths[0].stem, 'verdict': 'keep'}, {'episode': paths[1].stem, 'verdict': 'keep'}]
        rows.append({'episode': paths[1].stem, 'verdict': 'discard'})  # The last word on it.
        (session / 'reviews.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\ncut sh', encoding='utf-8')
        used = {path.stem for path in store.usable(project)}
        assert used == ({paths[0].stem, paths[2].stem} if source == 'simulation' else {paths[0].stem})


def test_datasets_and_trainings_are_numbered_and_the_newest_counts(store):
    project = store.create('handoff')
    store.create('handoff-d2x')  # Another project's name is never taken for one of these.
    record(store, 'handoff')
    assert store.new_dataset('handoff').name == 'handoff'
    assert made_dataset(store, project).name == 'handoff'
    assert made_dataset(store, project).name == 'handoff-d2'
    (store.data / 'datasets/handoff-d3').mkdir()  # Never finished: it does not count, and its name is not reused.
    made_dataset(store, project, 'handoff-d2x')
    assert [path.name for path in store.datasets('handoff')] == ['handoff', 'handoff-d2']
    assert store.new_dataset('handoff').name == 'handoff-d4'


def test_the_newest_copy_is_the_highest_step_and_never_lerobots_link(store):
    for step in (10000, 100000, 20000):
        copy(store, 'handoff', step)
    (store.data / 'checkpoints/handoff/checkpoints/last').mkdir()
    (store.data / 'checkpoints/handoff/checkpoints/110000').mkdir()  # Half written: it has no model yet.
    assert [step for step, _ in store.copies('handoff')] == [10000, 20000, 100000]


# -- the jobs --------------------------------------------------------------------------------------------------------


def test_one_job_runs_at_a_time_and_says_how_it_went(store, monkeypatch):
    store.create('handoff')
    seen = []

    def work(job):
        job.progress(0, 10, 'tries')
        job.progress(5, 10, 'tries')
        seen.append((jobs.running(store), jobs.current(store)['state']))
        with pytest.raises(jobs.Busy, match='still running'):
            jobs.record_job(store, 'handoff', 'score')

    monkeypatch.setitem(steps.DO, 'score', work)
    assert jobs.perform(store, 'handoff', 'score', echo=False)
    (job,) = jobs.listing(store)
    assert seen == [(job['id'], 'running')] and jobs.running(store) is None and jobs.current(store) is None
    assert (job['state'], job['progress'], job['message']) == ('done', {'done': 5, 'total': 10, 'unit': 'tries'}, None)
    assert job['started'] and job['ended'] and job['eta'] is None

    def broken(job):
        raise jobs.StepFailed('There are no demonstrations yet')

    monkeypatch.setitem(steps.DO, 'dataset', broken)
    assert not jobs.perform(store, 'handoff', 'dataset', echo=False)
    failed = next(job for job in jobs.listing(store, 'handoff') if job['step'] == 'dataset')
    assert (failed['state'], failed['message']) == ('failed', 'There are no demonstrations yet')


def test_the_computer_is_kept_awake_while_a_job_runs(store, monkeypatch):
    store.create('handoff')
    asked = []
    monkeypatch.setattr(jobs, 'stay_awake', lambda: asked.append(jobs.running(store)))
    monkeypatch.setitem(steps.DO, 'score', lambda job: None)
    jobs.perform(store, 'handoff', 'score', echo=False)
    assert asked == [jobs.listing(store)[0]['id']]


def test_a_letter_the_console_lacks_does_not_end_the_work(store, monkeypatch):
    """Found on a Windows console: the trainer's progress bar ended the dataset it was making."""
    import io

    store.create('handoff')
    console = io.TextIOWrapper(io.BytesIO(), encoding='cp1252')
    monkeypatch.setattr(sys, 'stdout', console)
    monkeypatch.setitem(steps.DO, 'score', lambda job: job.log('Map: \u2588\u258d 12%'))
    assert jobs.perform(store, 'handoff', 'score')
    (job,) = jobs.listing(store)
    assert '\u2588' in (store.data / 'jobs' / job['id'] / 'log.txt').read_text(encoding='utf-8')


def test_a_job_that_died_without_a_word_is_never_still_running(store):
    store.create('handoff')
    write_json(
        store.data / 'jobs/20261210T000000Z-train-handoff/job.json',
        dict(
            id='20261210T000000Z-train-handoff',
            project='handoff',
            step='train',
            title='Training handoff',
            state='running',
        ),
    )
    (job,) = jobs.listing(store)
    assert job['state'] == 'failed' and 'without saying why' in job['message']
    assert jobs.record_job(store, 'handoff', 'train')['state'] == 'waiting'  # And it stands in nobody's way.


def test_a_jobs_options_are_checked_before_anything_runs(store):
    store.create('handoff')
    assert jobs.check_options('train', {'steps': 500, 'fresh': True, 'batch': None}) == {'steps': 500, 'fresh': True}
    for step, options in (
        ('train', {'steps': 0}),
        ('train', {'steps': '500'}),
        ('train', {'steps': True}),
        ('train', {'fresh': 1}),
        ('record', {'out': 'C:/'}),
        ('dataset', {'steps': 5}),
        ('score', 'tries'),
    ):
        with pytest.raises(StoreError):
            jobs.check_options(step, options)
    with pytest.raises(StoreError, match='one of'):
        jobs.record_job(store, 'handoff', 'deploy')


def test_a_started_job_is_a_process_of_its_own_and_can_be_stopped(store, monkeypatch):
    """The real thing: a process that takes the lock, fails for want of demonstrations, and one that is stopped."""
    store.create('handoff')
    monkeypatch.setattr(Store, 'python', property(lambda self: Path(sys.executable)))
    started = jobs.start(store, 'handoff', 'dataset')
    assert started['state'] in ('waiting', 'running', 'failed')
    deadline = time.monotonic() + 30
    while jobs.view(store, started['id'])['state'] in ('waiting', 'running') and time.monotonic() < deadline:
        time.sleep(0.1)
    ended = jobs.view(store, started['id'])
    assert (ended['state'], ended['message']) == ('failed', 'There are no demonstrations yet')
    assert (store.data / 'jobs' / started['id'] / 'log.txt').is_file()
    stopped = jobs.stop(store, started['id'])
    assert stopped['state'] == 'failed'  # It had ended: how it ended stands.
    with pytest.raises(StoreError, match='no such job'):
        jobs.stop(store, 'other')


# -- the steps -------------------------------------------------------------------------------------------------------


def test_every_recording_session_draws_its_own_layouts(store):
    """Two demonstrations on one layout would be the same demonstration twice."""
    seeds = set()
    for number in range(1, 9):
        command = [str(p) for p in steps.generate_command(store, Path('out'), 25, 1000 + 100 * number, number)]
        taken = evaluation_parser().parse_args(command[3:])
        assert (taken.command, taken.episodes) == ('generate', 25)
        assert Path(steps.ROOT / taken.workcell).is_file() and Path(steps.ROOT / taken.randomize).is_file()
        assert taken.one_start and taken.wander == steps.WANDER_RAD
        seeds.add(taken.seed)
    from robot_platform.evaluation.layout_trials import SEED

    assert len(seeds) == 8 and max(seeds) < SEED  # A score's layouts are none of them.


def test_a_fixed_table_project_records_and_scores_on_the_measured_table(store):
    """As a first try on the robot is recorded: one table and box, the cube over the grid's places."""
    project = store.create('fixed', table='fixed')
    assert steps.fixed_table(project) and not steps.fixed_table(store.create('random'))
    assert not steps.fixed_table({'name': 'older'})  # A project from before there was a choice: a new table each.
    with pytest.raises(StoreError, match='fixed table'):
        store.create('other', table='round')
    command = [str(p) for p in steps.generate_command(store, Path('out'), 25, 1100, 1, fixed=True)]
    taken = evaluation_parser().parse_args(command[3:])
    assert taken.randomize is None and Path(steps.ROOT / taken.workcell).is_file()
    assert taken.seed == 1100 and taken.one_start and taken.wander == steps.WANDER_RAD
    score = evaluation_parser().parse_args(
        [str(p) for p in steps.score_command(store, Path('p'), Path('o'), fixed=True)][3:]
    )
    assert taken.seed != score.seed  # Its cube places are jittered unlike a score's.


def worker(monkeypatch, plan):
    """Stand in for the recording workers: each makes as many of its share as `plan(session name, share)` says."""
    program = (
        'import json, sys; folder, count = sys.argv[1], int(sys.argv[2])\n'
        "with open(folder + '/manifest.jsonl', 'w') as rows:\n"
        "    rows.writelines(json.dumps({'episode': f'{k}.hdf5'}) + chr(10) for k in range(count))\n"
        "print('Could not allocate memory') if not count else None\n"
    )
    asked = []

    def command(store, folder, episodes, seed, plant_seed, fixed=False):
        asked.append((folder.name.rsplit('-', 1)[1], episodes, seed))
        return [sys.executable, '-c', program, folder, plan(asked[-1][0], episodes)]

    monkeypatch.setattr(steps, 'generate_command', command)
    monkeypatch.setattr(steps, 'POLL_S', 0.05)
    return asked


def test_what_a_dead_recorder_left_unmade_is_recorded_by_the_rest(store, monkeypatch):
    """A worker that dies at its start, for want of memory, takes its share with it unless it is made again."""
    project = store.create('handoff')
    asked = worker(monkeypatch, lambda session, share: 0 if session == 'w1' else share)
    job = Doing(store, project, {'episodes': 8, 'workers': 4})
    steps.record(job)
    assert [(name, share) for name, share, _ in asked] == [
        ('w0', 2),
        ('w1', 2),
        ('w2', 2),
        ('w3', 2),
        ('w4', 1),
        ('w5', 1),
    ]
    assert len({seed for _, _, seed in asked}) == len(asked)
    assert job.reached == (8, 8, 'demonstrations') and job.lines[-1] == '8 demonstrations recorded'


def test_recording_that_gets_nowhere_stops_and_says_why(store, monkeypatch):
    asked = worker(monkeypatch, lambda session, share: 0)
    with pytest.raises(jobs.StepFailed, match='Could not allocate memory'):
        steps.record(Doing(store, store.create('handoff'), {'episodes': 4, 'workers': 2}))
    assert len(asked) == 2


def test_a_step_that_would_fill_the_disk_is_refused(store, monkeypatch):
    project = store.create('handoff')
    monkeypatch.setattr(Store, 'free_gb', lambda self: 6.0)
    with pytest.raises(jobs.StepFailed, match='Not enough disk'):
        steps.record(Doing(store, project))
    assert not store.recordings('handoff').exists()


def test_a_dataset_is_made_once_from_the_recordings_there_are(store):
    project = store.create('handoff')
    record(store, 'handoff')

    def export_it(command):
        if '--out' in command:
            made_dataset(store, project, Path(command[command.index('--out') + 1]).name)
            return ['wrote demonstration 1 of 1']

    job = Doing(store, project, does=export_it)
    steps.dataset(job)
    (exported, checked) = job.ran
    assert (
        '--include-unreviewed' in exported and '--hold-out' not in exported and job.reached == (1, 1, 'demonstrations')
    )
    assert checked[1].endswith('check_lerobot_dataset.py')
    steps.dataset(job)
    assert len(job.ran) == 2  # Nothing is new: nothing is made.
    record(store, 'handoff')
    steps.dataset(job)
    assert [path.name for path in store.datasets('handoff')] == ['handoff', 'handoff-d2']

    def fails(command):
        (store.data / 'datasets/handoff-d3/meta').mkdir(parents=True, exist_ok=True)
        raise jobs.StepFailed('it broke')

    record(store, 'handoff')
    with pytest.raises(jobs.StepFailed):
        steps.dataset(Doing(store, project, does=fails))
    assert not (store.data / 'datasets/handoff-d3').exists()  # Half a dataset is never left to be trained on.


def test_the_robots_dataset_keeps_some_recordings_back_and_only_its_kept_ones_are_in_it(store):
    project = store.create('real', source='robot')
    with pytest.raises(jobs.StepFailed, match='marked Keep'):
        steps.dataset(Doing(store, project))
    real = {'data_source': 'real'}
    for _ in range(10):
        path = record(store, 'real', 'live-20261210T120000Z', metadata=real, authority='human')
        with (path.parent.parent / 'reviews.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'episode': path.stem, 'verdict': 'keep'}) + '\n')
    job = Doing(store, project, does=lambda command: made_dataset(store, project, 'real') and None)
    steps.dataset(job)
    assert '--include-unreviewed' not in job.ran[0] and job.ran[0][job.ran[0].index('--hold-out') + 1] == '10'
    plans, back = export.hold_out(list(range(25)), 10)
    assert back == [9, 19] and plans == [n for n in range(25) if n not in back]
    assert export.hold_out([1, 2], 10) == ([1, 2], []) and export.hold_out([1, 2], None) == ([1, 2], [])
    with pytest.raises(export.ExportError):
        export.hold_out([1, 2], 1)


def trains(store, to=None):
    """A trainer that logs its loss every 100 steps and saves a copy at the end (or at `to`, where it stops)."""

    def does(command):
        options = dict(part.lstrip('-').split('=', 1) for part in command if '=' in part)
        run = Path(options.get('output_dir') or options['config_path'].split('checkpoints', 2)[1].strip('\\/')).name
        last = to or int(options['steps'])
        copy(store, run, last)
        return [f'@train {json.dumps({"step": step, "loss": 1000 / step})}' for step in (100, 200, last)]

    return does


def test_a_training_goes_on_from_its_last_copy_and_is_never_started_over_by_accident(store):
    project = store.create('handoff')
    record(store, 'handoff')
    data = made_dataset(store, project)
    job = Doing(store, project, {'steps': 500}, trains(store, to=300))
    with pytest.raises(jobs.StepFailed, match='before its last step'):
        steps.train(job)
    (command,) = job.ran
    assert command[2] == 'train' and f'--dataset.root={data}' in command and '--steps=500' in command
    assert '--policy.type=act' in command and '--save_freq=500' in command
    assert job.reached == (300, 500, 'steps') and job.titled == 'Training handoff'

    job = Doing(store, project, does=trains(store))
    steps.train(job)  # It remembers how far it was to go.
    (command,) = job.ran
    config = store.data / 'checkpoints/handoff/checkpoints/000300/pretrained_model/train_config.json'
    assert f'--config_path={config}' in command and '--resume=true' in command and '--steps=500' in command
    training = Report(store).training('handoff')
    assert (training['state'], training['step'], training['steps']) == ('done', 500, 500)
    assert [step for step, _ in training['losses']] == [100, 200, 300, 100, 200, 500]
    steps.train(job)
    assert len(job.ran) == 1 and 'already' in job.lines[-1]
    steps.train(Doing(store, project, {'fresh': True, 'steps': 200}, trains(store)))
    assert store.runs('handoff') == ['handoff', 'handoff-r2']
    record(store, 'handoff')
    made_dataset(store, project)
    steps.train(Doing(store, project, {'steps': 100}, trains(store)))  # A new dataset is a new training.
    assert store.run('handoff-r3')['dataset'] == 'handoff-d2'


def test_a_training_can_start_from_another_projects_policy(store):
    first = store.create('sim')
    record(store, 'sim')
    made_dataset(store, first)
    project = store.create('real', learn_from='sim')
    record(store, 'real')
    made_dataset(store, project)
    with pytest.raises(jobs.StepFailed, match='has not been trained yet'):
        steps.train(Doing(store, project, {'steps': 100}, trains(store)))
    steps.train(Doing(store, first, {'steps': 100}, trains(store)))
    job = Doing(store, project, {'steps': 200}, trains(store))
    steps.train(job)
    start = store.data / 'checkpoints/sim/checkpoints/000100/pretrained_model'
    assert f'--policy.path={start}' in job.ran[0] and '--policy.type=act' not in job.ran[0]
    assert store.run('real')['from'] == 'sim'


def test_a_policy_is_packaged_whole_and_says_where_it_learned(store):
    project = store.create('handoff')
    record(store, 'handoff')
    made_dataset(store, project)
    steps.train(Doing(store, project, {'steps': 100}, trains(store)))

    def does(command):
        if 'export' in command:
            out = Path(command[command.index('export') + 2])
            out.mkdir(parents=True)
            (out / 'policy.pt').write_bytes(b'weights')
            write_json(out / 'minerva_policy.json', {'joints': []})

    steps.package(Doing(store, project, does=does))
    (policy,) = store.packaged('handoff')
    assert (policy['run'], policy['step'], policy['path'].name) == ('handoff', 100, 'handoff-100')
    learned = policy['meta']['learned_from']
    assert (learned['source'], learned['dataset'], learned['demonstrations']) == ('simulation', 'handoff', 1)
    again = Doing(store, project)
    steps.package(again)
    assert again.ran == [] and [path.name for path in store.policies.iterdir()] == ['handoff-100']


def test_a_training_slows_down_to_its_end_and_one_that_starts_from_another_keeps_its_shape(store):
    options = steps.lerobot_options(store, 'handoff', store.data / 'datasets/handoff', steps=5000, batch=32)
    assert f'--policy.chunk_size={steps.CHUNK}' in options and '--scheduler.num_decay_steps=5000' in options
    assert steps.CHUNK / 15 > steps.REPLAN_S  # A rollout never runs past a chunk's end.
    again = steps.lerobot_options(store, 'real', 'd', steps=5000, batch=32, learn_from='copy/pretrained_model')
    assert '--policy.path=copy/pretrained_model' in again and not any('chunk' in option for option in again)


def test_the_score_is_an_evaluation_as_the_demonstrations_were_recorded(store):
    """The evaluator's own command line takes it, with the generator's grippers, cameras and bench."""
    parse = evaluation_parser().parse_args
    command = [str(part) for part in steps.score_command(store, Path('policy'), Path('out'), tries=12)]
    scored, recorded = parse(command[3:]), parse(['generate', '--episodes', '1'])
    assert (scored.camera_size, scored.visual_mode) == (recorded.camera_size, recorded.visual_mode)
    assert (scored.grippers, scored.layouts, scored.video) == ('driven', 12, True)
    assert scored.randomize == steps.RANDOMIZE and scored.policy == 'lerobot:policy'
    fixed = parse([str(part) for part in steps.score_command(store, Path('p'), Path('out'), tries=3, fixed=True)][3:])
    assert (fixed.randomize, fixed.trials) == (None, '0,1,2')


# -- what it reports -------------------------------------------------------------------------------------------------


def step_states(report, project):
    return {step['key']: step['state'] for step in report.brief(project)['steps']}


def test_a_report_follows_a_project_from_nothing_to_a_score(store):
    project, report = store.create('handoff', wanted=2), Report(store)
    assert step_states(report, project) == dict(demonstrations='todo', dataset='todo', training='todo', score='todo')
    assert report.brief(project)['next']['step'] == 'record'
    first = record(store, 'handoff')
    assert step_states(report, project)['demonstrations'] == 'working'
    assert report.brief(project)['next']['words'].startswith('There is 1 so far')
    second = record(store, 'handoff')
    found = report.project('handoff')['demonstrations']
    assert [item['name'] for item in found['items']] == ['Demonstration 2', 'Demonstration 1']
    item = found['items'][1]
    assert set(item) == {
        *('id', 'name', 'recorded', 'seconds', 'frames', 'events', 'outcome', 'layout', 'review', 'reviewable'),
        *('helm_episode', 'video'),
    }
    assert (
        item['id'] in (first.stem, second.stem)
        and item['frames'] == 30
        and item['seconds'] == pytest.approx(1.9, abs=0.1)
    )
    assert [event['title'] for event in item['events']] == ['Picked up', 'In the box'] and item['outcome'] == 'success'
    assert item['layout']['cube']['x'] == 0.393 and item['layout']['box']['size'] == [0.151, 0.232]
    assert item['helm_episode'] == f'20261210T000000Z-w0/{item["id"]}'
    assert found['area']['table']['size'][0] > 1 and len(found['area']['cube']) >= 3
    assert report.brief(project)['next']['step'] == 'dataset'
    made_dataset(store, project)
    assert step_states(report, project)['dataset'] == 'done' and report.brief(project)['next']['step'] == 'train'
    steps.train(Doing(store, project, {'steps': 300}, trains(store)))
    training = report.project('handoff')['training']
    assert (training['state'], training['step'], training['copies'][0]['step']) == ('done', 300, 300)
    assert report.brief(project)['next']['step'] == 'package'
    packaged(store, 'handoff', 300)
    assert report.policies('handoff')[0]['id'] == 'handoff@300' and report.brief(project)['next']['step'] == 'score'
    score(store, 'handoff', '20261212T150000Z', 'handoff@300')
    brief = report.brief(project)
    assert brief['next'] is None and {step['state'] for step in brief['steps']} == {'done'}
    assert brief['steps'][-1]['value'] == '1 of 2'
    json.dumps(report.project('handoff'), allow_nan=False)  # As it is sent.
    record(store, 'handoff')  # A new demonstration: the dataset no longer holds them all.
    assert step_states(report, project)['dataset'] == 'attention'


def score(store, name, when, policy):
    """A score of two tries, as evaluation.run and steps.score leave one."""
    from robot_platform.evaluation.report import build_report

    folder = store.data / 'scores' / name / when
    trials = [
        dict(
            trial=k,
            source='simulation',
            outcome=outcome,
            eligible=True,
            stages=stages,
            duration_s=46.0,
            cube_start={'x': 0.17, 'y': -0.48, 'yaw': 0.0, 'cell': 'layout'},
            layout=LAYOUT,
        )
        for k, (outcome, stages) in enumerate(
            [('success', dict(pickup=10.0, handoff=27.0, bucket=46.0)), ('timeout', dict(pickup=12.0))]
        )
    ]
    write_json(folder / 'report.json', build_report(trials))
    write_json(folder / 'score.json', {'policy': policy, 'step': 300, 'layouts': 'random'})
    (folder / 'videos').mkdir()
    (folder / 'videos/try-00.mp4').write_bytes(b'video')
    return folder


def test_a_score_says_what_happened_in_each_try(store):
    store.create('handoff')
    score(store, 'handoff', '20261212T150000Z', 'handoff@300')
    report = Report(store)
    (found,) = report.scores('handoff')
    assert found['success']['count'] == 1 and found['success']['of'] == 2 and 0 < found['success']['low'] < 0.5
    assert [stage['count'] for stage in found['stages']] == [2, 1, 1] and found['layouts'] == 'random'
    worked, missed = found['tries']
    assert (worked['n'], worked['title'], worked['video']) == (1, 'In the box', True)
    assert (missed['n'], missed['title'], missed['ok'], missed['video']) == (2, 'Never passed it over', False, False)
    assert missed['box']['x'] == -0.139 and report.try_video('handoff', found['id'], '1').name == 'try-00.mp4'
    for number in ('2', '0', '../1'):
        with pytest.raises(StoreError):
            report.try_video('handoff', found['id'], number)
    with pytest.raises(StoreError):
        report.try_video('handoff', '../handoff', '1')
    assert title_of('timeout', {}) == 'Never picked it up' and title_of('dropped_cube', {}) == 'Dropped it'


def test_the_status_says_why_the_last_job_failed_and_where_its_log_is(store, monkeypatch):
    from robot_platform.training.say import words

    store.create('handoff')
    report = Report(store)
    monkeypatch.setattr(report, '_gpu', lambda: None)
    monkeypatch.setattr(report, '_helm', lambda: None)
    assert any('Next: Record demonstrations' in line for line in words(report))
    jobs.perform(store, 'handoff', 'dataset', echo=False)
    said = list(words(report, 'handoff'))
    assert any('failed. Making the dataset for handoff: There are no demonstrations yet' in line for line in said)
    assert any(line.endswith('log.txt') for line in said)
    with pytest.raises(StoreError, match='no project'):
        list(words(report, 'other'))


def test_a_training_that_stopped_says_so_and_what_to_do(store):
    project, report = store.create('handoff', wanted=1), Report(store)
    record(store, 'handoff')
    made_dataset(store, project)
    with pytest.raises(jobs.StepFailed):
        steps.train(Doing(store, project, {'steps': 500}, trains(store, to=300)))
    brief = report.brief(project)
    assert step_states(report, project)['training'] == 'attention'
    assert brief['next']['step'] == 'train' and brief['next']['title'] == 'Go on training'
    assert (brief['next']['done'], brief['next']['total']) == (300, 500)


def test_a_robot_project_asks_for_what_a_person_does(store):
    project, report = store.create('real', source='robot', wanted=5), Report(store)
    assert list(step_states(report, project)) == ['demonstrations', 'dataset', 'training', 'robot']
    following = report.brief(project)['next']
    assert following['step'] is None and 'fetch real' in following['words']
    record(store, 'real', 'live-20261210T120000Z', metadata={'data_source': 'real'}, authority='human')
    (item,) = report.project('real')['demonstrations']['items']
    assert (item['outcome'], item['layout'], item['events']) == (None, None, [])  # Nothing there judges it.
    assert report.brief(project)['steps'][0]['detail'].endswith('1 not marked Keep')
    assert iso() >= item['recorded']


def test_a_damaged_recording_is_listed_and_breaks_nothing(store):
    store.create('handoff')
    path = record(store, 'handoff')
    path.write_bytes(path.read_bytes()[:200])
    (item,) = Report(store).project('handoff')['demonstrations']['items']
    assert item['frames'] == 0 and not item['video'] and not item['reviewable']


def test_a_robot_project_mixes_in_simulated_demonstrations_for_the_share_asked(store):
    sim = store.create('sim')
    for _ in range(9):
        record(store, 'sim')
    with pytest.raises(StoreError, match='robot project mixes'):
        store.create('also-sim', co_train='sim', sim_share=0.5)
    with pytest.raises(StoreError, match='at most 0.95'):
        store.create('too-much', source='robot', co_train='sim', sim_share=0.99)
    project = store.create('real', source='robot', co_train='sim', sim_share=0.5)
    assert project['co_train'] == {'project': 'sim', 'share': 0.5} and sim['source'] == 'simulation'
    real = {'data_source': 'real'}
    for _ in range(3):
        path = record(store, 'real', 'live-20261210T120000Z', metadata=real, authority='human')
        with (path.parent.parent / 'reviews.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'episode': path.stem, 'verdict': 'keep'}) + '\n')
    job = Doing(store, project, does=lambda command: made_dataset(store, project, 'real') and None)
    steps.dataset(job)
    exported = job.ran[0]
    evidence = Path(exported[exported.index('--evidence') + 1])
    linked = sorted(path.parent.parent.name for path in evidence.glob('*/episodes/*.hdf5'))
    assert linked == ['20261210T000000Z-w0'] * 3 + ['live-20261210T120000Z'] * 3
    assert '--include-unreviewed' in exported and '--hold-out' not in exported
    checked = json.loads((store.datasets('real')[-1] / 'meta/minerva_checked.json').read_text())
    assert checked['co_train'] == {'project': 'sim', 'share': 0.5, 'real': 3, 'simulated': 3}
    steps.dataset(job)
    assert len(job.ran) == 2  # The same recordings: nothing new is made.

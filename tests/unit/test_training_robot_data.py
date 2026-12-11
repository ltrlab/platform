"""The robot's recordings and a policy on its way there (training.robot_data, training.preflight), with no robot: a
folder stands in for its files and a list for its commands."""

import json
from pathlib import Path, PurePosixPath
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from robot_platform.ops import ssh
from robot_platform.training import preflight, robot_data
from robot_platform.training.store import Store, StoreError, write_json
from tests.unit.test_training_pipeline import ARMS, GENERATED, ROLES, packaged, record

LIVE = 'live-20261210T120000Z'
REAL = {'data_source': 'real'}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / 'training', policies=tmp_path / 'policies')


class Files:
    """The robot's files, as paramiko's SFTP reads them."""

    def __init__(self, root):
        self.root, self.copied = Path(root), []

    def _at(self, path):
        return self.root / PurePosixPath(path)

    def listdir(self, path):
        return [p.name for p in self._at(path).iterdir()]

    def listdir_attr(self, path):
        return [
            SimpleNamespace(filename=p.name, st_size=p.stat().st_size, st_mtime=p.stat().st_mtime)
            for p in self._at(path).iterdir()
        ]

    def open(self, path, mode):
        return open(self._at(path), mode)

    def get(self, source, target):
        self.copied.append(source)
        shutil.copyfile(self._at(source), target)


@pytest.fixture
def robot(tmp_path):
    """The robot's evidence: three recordings of one session, one kept, one discarded and one not marked."""
    home = Store(tmp_path / 'robot')
    paths = [record(home, 'x', LIVE, metadata=REAL, authority='human') for _ in range(3)]
    evidence = tmp_path / 'minerva/evidence'
    evidence.mkdir(parents=True)
    shutil.move(str(home.recordings('x') / LIVE), evidence / LIVE)
    marks = [
        {'episode': paths[0].stem, 'verdict': 'keep', 'at': '1'},
        {'episode': paths[1].stem, 'verdict': 'discard', 'at': '2'},
    ]
    (evidence / LIVE / 'reviews.jsonl').write_text('\n'.join(map(json.dumps, marks)) + '\n', encoding='utf-8')
    (evidence / LIVE / 'setup.json').write_text('{}', encoding='utf-8')
    (evidence / LIVE / 'episodes' / ('task_episode_' + 'a' * 32 + '.partial.hdf5')).write_bytes(b'half')
    (evidence / 'head-20261210T120000Z').mkdir()
    return SimpleNamespace(files=Files(tmp_path), stems=[p.stem for p in paths], evidence=evidence)


def test_only_recordings_marked_keep_are_copied_and_only_once(store, robot):
    project, words = store.create('real', source='robot'), []
    assert robot_data.fetch(store, project, robot.files, dry_run=True, say=words.append) == 0
    assert '1 recordings to copy' in words[0] and '1 are not marked' in words[0] and not store.episodes('real')
    assert robot_data.fetch(store, project, robot.files, say=words.append) == 1
    assert [path.stem for path in store.episodes('real')] == [robot.stems[0]]
    assert store.usable(project) == store.episodes('real')  # Its mark came with it.
    assert (store.recordings('real') / LIVE / 'setup.json').is_file()
    assert store.episodes('real')[0].stat().st_mtime == pytest.approx(
        (robot.evidence / LIVE / 'episodes' / f'{robot.stems[0]}.hdf5').stat().st_mtime, abs=2
    )
    copies = len(robot.files.copied)
    assert robot_data.fetch(store, project, robot.files, say=words.append) == 0 and len(robot.files.copied) == copies
    assert robot_data.fetch(store, project, robot.files, unreviewed=True, say=words.append) == 1
    assert {path.stem for path in store.episodes('real')} == {robot.stems[0], robot.stems[2]}
    assert not list(store.recordings('real').rglob('*.copying'))


def test_a_recording_that_did_not_copy_whole_is_not_kept(store, robot, monkeypatch):
    project = store.create('real', source='robot')
    monkeypatch.setattr(robot.files, 'get', lambda source, target: Path(target).write_bytes(b'cut short'))
    with pytest.raises(StoreError, match='did not copy whole'):
        robot_data.fetch(store, project, robot.files, say=lambda words: None)
    assert not store.episodes('real') and not list(store.recordings('real').rglob('*.copying'))


def test_marks_made_here_and_on_the_robot_are_both_kept(store, robot):
    project = store.create('real', source='robot')
    robot_data.fetch(store, project, robot.files, say=lambda words: None)
    here = store.recordings('real') / LIVE / 'reviews.jsonl'
    with here.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'episode': robot.stems[0], 'verdict': 'discard', 'at': '3'}) + '\n')
    robot_data.fetch(store, project, robot.files, say=lambda words: None)
    assert store.usable(project) == []  # The discard here is the later word.
    robot_data.merge_reviews(here, (robot.evidence / LIVE / 'reviews.jsonl').read_text(encoding='utf-8'))
    assert len(here.read_text(encoding='utf-8').splitlines()) == 3  # Nothing twice.


def test_only_a_project_that_learns_from_the_robot_takes_its_recordings(store, robot):
    with pytest.raises(StoreError, match='learns from simulation'):
        robot_data.fetch(store, store.create('sim'), robot.files)
    project = store.create('real', source='robot')
    for session in ('../up', 'live-20200101T000000Z'):
        with pytest.raises(StoreError):
            robot_data.fetch(store, project, robot.files, session=session)


def test_the_robot_is_left_alone_while_a_session_runs(monkeypatch):
    closed, ran = [], []

    def answers(text, status):
        def run(client, command, **_):
            ran.append(command)
            return status, text, ''

        return run

    client = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(ssh, 'connect', lambda address: client)
    monkeypatch.setattr(ssh, 'run', answers('4711\n', 0))
    with pytest.raises(StoreError, match='session or Minerva Check is running'):
        robot_data.connect()
    assert closed and ran == [robot_data.BUSY]
    monkeypatch.setattr(ssh, 'run', answers('', 1))
    assert robot_data.connect() is client
    import re

    pattern = re.search(r"'(.*)'", robot_data.BUSY).group(1)
    assert re.search(pattern, 'python3 -m robot_platform.helm.edge') and not re.search(pattern, robot_data.BUSY)

    def refused(address):
        raise OSError('no route')

    monkeypatch.setattr(ssh, 'connect', refused)
    with pytest.raises(StoreError, match='cannot be reached'):
        robot_data.connect()


def test_recordings_are_checked_as_the_first_live_check_asks(store):
    project = store.create('real', source='robot')
    with pytest.raises(StoreError, match='no recordings here yet'):
        robot_data.inspect(store, project)
    record(store, 'real', LIVE, metadata=REAL, authority='human')
    result = robot_data.inspect(store, project)
    found = {item['title']: item for item in result['items']}
    assert result['ok'], result
    assert found['Format 9, with all 16 joints']['words'] == 'Yes' and found['Training can read it']['ok']
    import h5py

    path = record(store, 'real', LIVE, metadata=REAL, authority='human')
    with h5py.File(path, 'r+') as f:
        f['observations/torque_valid'][3, 2] = False
        f['timestamps/head_valid'][5] = False
        f['observations/images/head'][:] = 7
        f['observations/qpos'][:, :7] = 0.0
    result = robot_data.inspect(store, project)
    found = {item['title']: item for item in result['items']}
    assert not result['ok']
    for title, words in (
        ("The arms' effort is there", '1 rows without it'),
        ('The head is there, and fresh', '1 rows without it'),
        ('All three cameras moving', 'head stood still'),
        ('Both arms moved', 'the left arm stood still'),
    ):
        assert not found[title]['ok'] and words in found[title]['words'] and found[title]['words'].startswith('1 of 2')
    assert found['Format 9, with all 16 joints']['ok']


class Robot:
    """The robot's commands and the files put on it."""

    def __init__(self, existing=(), corrupt=False):
        self.existing, self.corrupt, self.ran, self.files = set(existing), corrupt, [], {}

    def open_sftp(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def put(self, source, target):
        self.files[PurePosixPath(target).name] = Path(source).read_bytes()

    def run(self, client, command, **_):
        import hashlib

        self.ran.append(command)
        if command.startswith('test -e'):
            return (0 if command.split()[-1] in self.existing else 1), '', ''
        if 'sha256sum' in command:
            extra = b'!' if self.corrupt else b''
            sums = (f'{hashlib.sha256(data + extra).hexdigest()}  {name}' for name, data in self.files.items())
            return 0, '\n'.join(sums), ''
        return 0, '', ''


def test_a_policy_goes_to_the_robot_whole_and_never_over_another(store, monkeypatch):
    project = store.create('real', source='robot')
    (store.data / 'trainings/real').mkdir(parents=True)
    with pytest.raises(StoreError, match='no packaged policy'):
        robot_data.ready_to_install(store, project)
    packaged(store, 'real', 100)
    policy, checks = robot_data.ready_to_install(store, project)
    assert checks is None  # Nothing has been checked: do_install refuses it.
    with pytest.raises(StoreError, match='has not been checked yet'):
        robot_data.do_install(store, project, SimpleNamespace(step=None, yes=True, address=None))
    write_json(store.data / 'checks/real/20261212T000000Z.json', {'policy': 'real@90', 'ok': True, 'items': []})
    assert robot_data.ready_to_install(store, project)[1] is None  # Another policy's checks are not this one's.
    write_json(store.data / 'checks/real/20261213T000000Z.json', {'policy': 'real@100', 'ok': True, 'items': []})
    assert robot_data.ready_to_install(store, project)[1]['ok']

    there = Robot()
    monkeypatch.setattr(ssh, 'run', there.run)
    assert robot_data.install(policy, there, say=lambda words: None) == 'real-100'
    assert set(there.files) == {'policy.pt', 'minerva_policy.json'} and there.ran[-1].startswith('mv -T')
    there = Robot(existing=['minerva/policies/real-100'])
    monkeypatch.setattr(ssh, 'run', there.run)
    with pytest.raises(StoreError, match='already'):
        robot_data.install(policy, there)
    assert not there.files
    there = Robot(corrupt=True)
    monkeypatch.setattr(ssh, 'run', there.run)
    with pytest.raises(StoreError, match='did not arrive whole'):
        robot_data.install(policy, there, say=lambda words: None)
    assert there.ran[-1].startswith('rm -rf') and not any(command.startswith('mv') for command in there.ran)


class Policy:
    """A policy that answers as `does(q)` says."""

    joints, camera_roles, action_dt = ARMS, ROLES, 1 / 15

    def __init__(self, does):
        self.does = does

    def __call__(self, observation):
        assert set(observation['images']) == set(ROLES)
        return self.does(np.asarray(observation['q']))


def ready(store, *, held_out=True, source='robot'):
    project = store.create('real', source='robot')
    path = record(store, 'real', LIVE, rows=60, metadata=REAL, authority='human')
    (store.data / 'trainings/real').mkdir(parents=True)
    write_json(
        store.data / 'datasets/real/meta/minerva_provenance.json',
        {'episodes': [], 'held_out': [{'source': f'{LIVE}/{path.stem}'}] if held_out else []},
    )
    learned = {'dataset': 'real', 'source': source, 'demonstrations': 1}
    meta = {
        'joints': list(ARMS),
        'camera_roles': list(ROLES),
        'image_shape_chw': [3, 240, 320],
        'learned_from': learned,
    }
    packaged(store, 'real', 100, **meta)
    (store.recordings('real') / LIVE / 'reviews.jsonl').write_text(
        json.dumps({'episode': path.stem, 'verdict': 'keep'}) + '\n', encoding='utf-8'
    )
    return project


def checks(store, project, does):
    result = preflight.preflight(store, project, load=lambda path: Policy(does))
    return result, {item['title']: item['ok'] for item in result['items']}


def forward(q, step=0.01):
    """What the recordings do: every joint 0.01 rad further each frame."""
    return q + step * np.arange(1, 101)[:, None]


def test_a_policy_that_does_what_people_did_passes(store):
    result, found = checks(store, ready(store), forward)
    assert result['ok'] and found['It does what the person did'] is True, result
    assert found['It starts gently'] and found['It moves no faster than people did'] and result['policy'] == 'real@100'


def test_a_policy_that_leaps_or_stands_still_does_not(store):
    project = ready(store)
    result, found = checks(store, project, lambda q: forward(q, 0.2))
    assert not result['ok'] and found['It moves no faster than people did'] is False
    result, found = checks(store, project, lambda q: np.tile(q + 1.0, (100, 1)))
    assert found['It starts gently'] is False and found['It does what the person did'] is False
    result, found = checks(store, project, lambda q: np.tile(q + 9.0, (100, 1)))
    assert found["It stays inside the joints' limits"] is False


def test_a_corrected_try_is_checked_on_what_the_person_did_alone(store):
    """A round of corrections keeps back the last policy's tries: the policy drove until the operator took over. Only
    the take-over is what a person did; the last policy's own moves (here, holding one pose) are not."""
    project = ready(store)
    drivers = ['policy'] * 45 + ['correction'] * 45
    held = lambda i: [j / 100 for j in range(16)]  # noqa: E731
    path = record(
        store,
        'real',
        LIVE,
        rows=90,
        metadata=REAL,
        authority=drivers,
        lifecycle=['TELEOP'] * 90,
        command=lambda i: held(i) if i < 45 else [0.01 * (i + 1) + j / 100 for j in range(16)],
    )
    write_json(
        store.data / 'datasets/real/meta/minerva_provenance.json',
        {'episodes': [], 'held_out': [{'source': f'{LIVE}/{path.stem}'}]},
    )
    assert preflight.driven(path, ARMS, 15.0) == [(45, 88)]  # The last row has no next command.
    result, found = checks(store, project, forward)
    assert found['It does what the person did'] is True, result
    result, found = checks(store, project, lambda q: np.tile(q, (100, 1)))
    assert found['It does what the person did'] is False  # Holding still, as the last policy did, is not.


def test_a_policy_checked_on_what_it_trained_on_proves_nothing(store):
    result, found = checks(store, ready(store, held_out=False), forward)
    assert found['It does what the person did'] is None and result['ok']


def test_a_policy_that_only_saw_the_simulation_is_marked_so(store):
    result, found = checks(store, ready(store, source='simulation'), forward)
    assert found['It learned from the robot'] is False and not result['ok']


def test_a_policy_that_does_not_fit_the_robot_or_load_is_found_out(store):
    project = ready(store)
    path = store.policies / 'real-100/minerva_policy.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    write_json(path, dict(meta, joints=[*ARMS, 'head_pan'], camera_roles=['left_wrist', 'ceiling']))

    def broken(_path):
        raise ValueError('not a policy')

    result = preflight.preflight(store, project, load=broken)
    found = {item['title']: item['ok'] for item in result['items']}
    assert not result['ok'] and found['It loads and answers'] is False
    assert found['Its joints are the ones Helm drives'] is False and found['It sees what the robot records'] is False
    assert GENERATED['data_source'] == 'simulation'

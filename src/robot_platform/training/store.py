"""What the training PC keeps, and where: projects, recordings, datasets, trainings, policies, scores and jobs.

The training software lives in one folder, $MINERVA_TRAINING (default ~/minerva-training), and so does everything
else unless `keep_in` named another drive for it (data.json says which):

    projects/<project>.json                   what is being taught, and from which demonstrations
    recordings/<project>/<session>/           episodes/*.hdf5 and reviews.jsonl, generated here or copied off the robot
    datasets/<project>[-d<k>]/                LeRobot datasets, each made once
    trainings/<project>[-r<k>]/               run.json and progress.jsonl: one training
    checkpoints/<project>[-r<k>]/             its saved copies, as LeRobot writes them
    scores/<project>/<when>/                  one score: trials.jsonl, report.json, videos/
    tries/<project>.jsonl                     tries on the real arms, as a person saw them
    checks/<project>/<when>.json              what was checked before a live run
    jobs/<id>/                                job.json and log.txt: one piece of work (training.jobs)
    cache/                                    videos made for looking at; safe to delete

A packaged policy goes to calibration_runs/policies/<run>-<step> in this checkout, where `helm --sim` lists it. A
project may make several datasets and trainings: the newest is the one that counts. Only the standard library is
imported here, so any Python can run the commands that start the rest.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,47}$')
SOURCES = ('simulation', 'robot')
TABLES = ('random', 'fixed')  # A new table for every demonstration and try, or the one measured table.
TASK = 'Pick up the cube with the left hand, pass it to the right, and drop it in the box.'
STEPS = 80_000  # Each of steps.BATCH frames.


class StoreError(ValueError):
    """Something a person asked for that cannot be done, in words."""


def now():
    return datetime.now(timezone.utc)


def iso(when=None):
    return (when or now()).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def stamp(when=None):
    return (when or now()).astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def modified(path):
    return iso(datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc))


def read_json(path, default=None):
    """A JSON file, or `default` when it is missing or half written."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    """Whole or not at all: a reader never sees half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.name}.{os.getpid()}.partial')
    partial.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8')
    for attempt in range(20):
        try:
            partial.replace(path)
            return
        except PermissionError:  # Windows, while someone is reading it.
            if attempt == 19:
                raise
            import time

            time.sleep(0.05)


def read_lines(path):
    """A .jsonl file's objects; a line cut short is passed over."""
    rows = []
    try:
        text = Path(path).read_text(encoding='utf-8')
    except OSError:
        return rows
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def home_folder():
    return Path(os.environ.get('MINERVA_TRAINING') or Path.home() / 'minerva-training').expanduser().resolve()


class Store:
    def __init__(self, home=None, policies=None):
        self.home = Path(home).resolve() if home else home_folder()
        elsewhere = (read_json(self.home / 'data.json') or {}).get('folder')
        self.data = Path(elsewhere) if elsewhere else self.home
        self.policies = Path(policies) if policies else ROOT / 'calibration_runs/policies'

    # -- the environment -------------------------------------------------------------------------------------

    @property
    def python(self):
        return self.home / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')

    def environment(self):
        """The steps' environment: this checkout's source, the weights `setup` fetched, and no network. With the data on
        another drive, what they write for a while goes there too: this one may be full."""
        elsewhere = {}
        if self.data != self.home:
            scratch = self.data / 'cache/scratch'
            scratch.mkdir(parents=True, exist_ok=True)
            elsewhere = dict.fromkeys(('TMP', 'TEMP', 'TMPDIR'), str(scratch))
            elsewhere['HF_DATASETS_CACHE'] = str(self.data / 'cache/huggingface')
        return dict(
            os.environ,
            PYTHONPATH=str(ROOT / 'src'),
            PYTHONUTF8='1',
            PYTHONUNBUFFERED='1',
            MINERVA_TRAINING=str(self.home),
            TORCH_HOME=str(self.home / 'torch'),
            HF_HUB_OFFLINE='1',
            HF_HOME=str(self.home / 'huggingface'),
            WANDB_MODE='disabled',
            **elsewhere,
        )

    def free_gb(self):
        import shutil

        self.data.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.data).free / 1e9

    def keep_in(self, folder):
        """Keep the recordings and all that is made from them in `folder`, say on another drive. What is here already
        stays where it is, so it is asked for before there is any."""
        folder = Path(folder).expanduser().resolve()
        if self.projects():
            raise StoreError(f'There are projects in {self.data} already: move that folder by hand, then ask again')
        folder.mkdir(parents=True, exist_ok=True)
        write_json(self.home / 'data.json', {'folder': str(folder)})
        self.data = folder

    # -- projects --------------------------------------------------------------------------------------------

    def projects(self):
        found = [read_json(path) for path in sorted((self.data / 'projects').glob('*.json'))]
        found = [p for p in found if isinstance(p, dict) and NAME.match(str(p.get('name')))]
        return sorted(found, key=lambda p: p.get('created') or '', reverse=True)

    def project(self, name):
        if not NAME.match(str(name)):
            raise StoreError('A project is named with small letters, numbers and dashes')
        value = read_json(self.data / 'projects' / f'{name}.json')
        if not isinstance(value, dict):
            raise StoreError(f'There is no project {name}: make it with `new {name}`')
        return value

    def create(
        self,
        name,
        *,
        title=None,
        source='simulation',
        wanted=None,
        learn_from=None,
        task=TASK,
        table=None,
        co_train=None,
        sim_share=None,
    ):
        """A new project. From the robot it starts as others have shown a first try should: about 100 recordings on
        one fixed table (docs/operator/LIVE_POLICY_RUN.md). `co_train` mixes a simulation project's demonstrations
        into its dataset, `sim_share` of them (docs/simulation/REAL2SIM.md, Co-train)."""
        if not NAME.match(str(name)):
            raise StoreError('A project is named with small letters, numbers and dashes')
        if source not in SOURCES:
            raise StoreError('A project learns from simulation or from the robot')
        table = table or ('fixed' if source == 'robot' else 'random')
        if table not in TABLES:
            raise StoreError('A project is on a new table each time, or on the one fixed table')
        if (self.data / 'projects' / f'{name}.json').exists():
            raise StoreError(f'There is a project {name} already')
        if wanted is None:
            wanted = 100
        if type(wanted) is not int or not 1 <= wanted <= 10000:
            raise StoreError('A project wants between 1 and 10,000 demonstrations')
        if learn_from is not None:
            self.project(learn_from)
        if co_train is not None:
            if source != 'robot' or self.project(co_train)['source'] != 'simulation':
                raise StoreError("A robot project mixes in a simulation project's demonstrations")
            if type(sim_share) not in (int, float) or not 0 < sim_share <= 0.95:
                raise StoreError('The simulated share of its demonstrations is more than 0 and at most 0.95')
        title = ' '.join(str(title or 'Cube handoff').split())[:80]
        value = {
            'name': name,
            'title': title,
            'task': task,
            'robot': 'Minerva',
            'source': source,
            'wanted': wanted,
            'learn_from': learn_from,
            'table': table,
            'co_train': None if co_train is None else {'project': co_train, 'share': float(sim_share)},
            'created': iso(),
        }
        write_json(self.data / 'projects' / f'{name}.json', value)
        return value

    # -- recordings ------------------------------------------------------------------------------------------

    def recordings(self, name):
        return self.data / 'recordings' / name

    def sessions(self, name):
        folder = self.recordings(name)
        return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []

    def episodes(self, name):
        """The project's finished recordings, oldest first."""
        found = [
            path
            for session in self.sessions(name)
            for path in (session / 'episodes').glob('task_episode_*.hdf5')
            if not path.name.endswith('.partial.hdf5')
        ]
        return sorted(found, key=lambda path: (path.stat().st_mtime, path.name))

    def reviews(self, session):
        """{episode: 'keep', 'discard' or None} from a session's reviews.jsonl: the last word on each."""
        latest = {}
        for row in read_lines(Path(session) / 'reviews.jsonl'):
            if isinstance(row.get('episode'), str) and row.get('verdict') in ('keep', 'discard', None):
                latest[row['episode']] = row['verdict']
        return latest

    def usable(self, project):
        """The recordings training would use: never a discarded one; from the robot, only those marked Keep."""
        chosen = []
        for path in self.episodes(project['name']):
            verdict = self.reviews(path.parent.parent).get(path.stem)
            if verdict == 'keep' or (verdict is None and project['source'] == 'simulation'):
                chosen.append(path)
        return chosen

    # -- datasets, trainings and policies --------------------------------------------------------------------

    @staticmethod
    def _numbered(folder, name, letter):
        """`name`, then `name-<letter>2`, `name-<letter>3`...: those there are, in that order."""
        pattern = re.compile(rf'^{re.escape(name)}(?:-{letter}(\d+))?$')
        found = []
        for path in Path(folder).iterdir() if Path(folder).is_dir() else ():
            match = pattern.match(path.name)
            if match and path.is_dir():
                found.append((int(match.group(1) or 1), path))
        return [path for _, path in sorted(found)]

    def _next(self, folder, name, letter):
        numbered = self._numbered(folder, name, letter)
        if not numbered:
            return Path(folder) / name
        match = re.search(rf'-{letter}(\d+)$', numbered[-1].name)
        return Path(folder) / f'{name}-{letter}{int(match.group(1)) + 1 if match else 2}'

    def datasets(self, name):
        """The project's finished datasets, oldest first."""
        return [
            p
            for p in self._numbered(self.data / 'datasets', name, 'd')
            if (p / 'meta/minerva_provenance.json').is_file()
        ]

    def new_dataset(self, name):
        return self._next(self.data / 'datasets', name, 'd')

    def runs(self, name):
        """The project's trainings, oldest first."""
        return [p.name for p in self._numbered(self.data / 'trainings', name, 'r')]

    def new_run(self, name):
        return self._next(self.data / 'trainings', name, 'r').name

    def run(self, run):
        return read_json(self.data / 'trainings' / run / 'run.json', {})

    def copies(self, run):
        """A training's saved copies, oldest first: [(step, folder)]. LeRobot's own `last` link is not relied on:
        Windows does not let it be made."""
        folder = self.data / 'checkpoints' / run / 'checkpoints'
        found = [p for p in folder.iterdir() if p.name.isdigit()] if folder.is_dir() else []
        return sorted((int(p.name), p) for p in found if (p / 'pretrained_model').is_dir())

    def packaged(self, name):
        """The project's packaged policies, newest first: [{run, step, path, meta}]."""
        found = []
        for run in self.runs(name):
            pattern = re.compile(rf'^{re.escape(run)}-(\d+)$')
            for path in self.policies.iterdir() if self.policies.is_dir() else ():
                match = pattern.match(path.name)
                meta = read_json(path / 'minerva_policy.json') if match else None
                if meta and (path / 'policy.pt').is_file():
                    found.append({'run': run, 'step': int(match.group(1)), 'path': path, 'meta': meta})
        return sorted(found, key=lambda p: (p['path'] / 'minerva_policy.json').stat().st_mtime, reverse=True)

    def scores(self, name):
        """The project's finished scores, newest first."""
        folder = self.data / 'scores' / name
        found = (
            [p for p in folder.iterdir() if (p / 'report.json').is_file() and (p / 'score.json').is_file()]
            if folder.is_dir()
            else []
        )
        return sorted(found, key=lambda p: p.name, reverse=True)

"""What the training PC has, as docs/data/PIPELINE_REPORT.md gives it: read from the files, changing none of them."""

from datetime import datetime
import json
import re
import socket
import subprocess
import time

from . import jobs, steps
from .store import ROOT, STEPS, StoreError, iso, modified, read_json, read_lines

SCHEMA = 'minerva_pipeline/1'
EPISODE = re.compile(r'^[A-Za-z0-9_-]{1,80}$')
STAGES = (('pickup', 'Picked up'), ('handoff', 'Passed over'), ('bucket', 'In the box'))
LOSSES = 400  # A chart's points.
OUTCOMES = {
    'success': 'In the box',
    'dropped_cube': 'Dropped it',
    'forbidden_penetration': 'Hit something',
    'hit_something': 'Hit something',
    'incomplete_sequence': 'Skipped a step',
    'source_gap_or_abort': 'Stopped early',
    'stopped': 'Stopped by hand',
    'invalid_start': 'Could not start',
}


def plural(count, word):
    return f'{count:,} {word}' + ('' if count == 1 else 's')


def hours(seconds):
    """A length of time as a person says it."""
    if seconds is None:
        return None
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return plural(minutes, 'minute')
    whole, rest = divmod(minutes, 60)
    return plural(whole, 'hour') + (f' {rest} min' if rest and whole < 10 else '')


def when(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


def title_of(outcome, stages):
    """What happened in one try, in a few words."""
    if outcome != 'timeout':
        return OUTCOMES.get(outcome, 'Did not finish')
    if stages.get('pickup') is None:
        return 'Never picked it up'
    return 'Never passed it over' if stages.get('handoff') is None else 'Never put it in the box'


def events_of(stages):
    return [
        {'kind': key, 'title': title, 'at': round(float(stages[key]), 1)}
        for key, title in STAGES
        if stages.get(key) is not None
    ]


def drawn(layout):
    """A layout (simulation.layouts' describe) as a drawing needs it."""
    if not isinstance(layout, dict) or 'cube' not in layout:
        return None
    cube, bucket, table = layout['cube'], layout['bucket'], layout['table_offset']
    return {
        'cube': {
            'x': cube['start_m'][0],
            'y': cube['start_m'][1],
            'yaw': cube['yaw_deg'],
            'size': cube['size_m'],
            'mass_kg': cube['mass_kg'],
        },
        'box': {
            'x': bucket['center_m'][0],
            'y': bucket['center_m'][1],
            'yaw': bucket['yaw_deg'],
            'size': [bucket['inner_width_m'], bucket['inner_length_m']],
        },
        'table': {'x': table['x_m'], 'y': table['y_m'], 'yaw': table['yaw_deg']},
    }


def facts(path):
    """What a recording says of itself."""
    import h5py

    def text(value):
        return value.decode(errors='replace') if isinstance(value, bytes) else value

    with h5py.File(path, 'r') as f:
        telem = f['timestamps/telem']
        rows = int(telem.shape[0])
        seconds = float(telem[rows - 1] - telem[0]) if rows > 1 else 0.0
        metadata = json.loads(text(f.attrs.get('metadata_json', '{}')) or '{}')
        state = json.loads(text(f.attrs.get('final_task_state', '{}')) or '{}')
        simulated = text(f.attrs.get('data_source')) == 'simulation'
        generated = metadata.get('collection_mode') == 'scripted_demonstrator'
        stages = {}
        if simulated:
            for event in state.get('events') or ():
                stages.setdefault(event.get('kind'), event.get('scene_time'))
            if generated:  # It ends as the cube settles in the box: that is what it was kept for.
                stages['bucket'] = stages.get('bucket_settled', seconds)
        return {
            'recorded': iso(datetime.fromisoformat(text(f.attrs['collected_at'])))
            if 'collected_at' in f.attrs
            else None,
            'seconds': round(seconds, 1),
            'frames': rows,
            'complete': bool(f.attrs.get('complete', False)),
            'events': events_of(stages),
            'outcome': 'success' if generated else None,
            'layout': drawn(metadata.get('layout')),
        }


class Report:
    def __init__(self, store, *, title='Training PC', allow_start=False):
        self.store, self.title, self.allow_start = store, title, allow_start
        self._facts, self._kept = {}, {}

    def _hold(self, key, seconds, make):
        """`make()`, made again at most every `seconds`."""
        kept = self._kept.get(key)
        if kept is None or time.monotonic() - kept[0] > seconds:
            kept = self._kept[key] = (time.monotonic(), make())
        return kept[1]

    # -- the computer ----------------------------------------------------------------------------------------

    @staticmethod
    def _gpu():
        fields = 'name,memory.used,memory.total,utilization.gpu'
        try:
            out = subprocess.run(
                ['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            ).stdout
            name, used, total, busy = (part.strip() for part in out.strip().splitlines()[0].split(','))
            return {
                'name': name,
                'used_gb': round(int(used) / 1024, 1),
                'total_gb': round(int(total) / 1024, 1),
                'busy_percent': int(busy),
            }
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    @staticmethod
    def _helm(port=8760):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.3):
                return f'http://127.0.0.1:{port}'
        except OSError:
            return None

    def status(self):
        free = self.store.free_gb()
        return {
            'schema': SCHEMA,
            'now': iso(),
            'computer': {
                'title': self.title,
                'gpu': self._hold('gpu', 4, self._gpu),
                'disk_free_gb': round(free, 1),
                'disk_low': free < steps.TRAINING_GB + steps.SPARE_GB,
            },
            'starts': {
                'allowed': self.allow_start,
                'why': None if self.allow_start else 'This computer only shows its work: start it there',
            },
            'helm_url': self._hold('helm', 5, self._helm),
            'job': jobs.current(self.store),
            'projects': [self.brief(project) for project in self.store.projects()],
        }

    # -- demonstrations ----------------------------------------------------------------------------------------

    def _known(self, path):
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._facts:
            try:
                self._facts[key] = facts(path)
            except Exception as exc:  # noqa: BLE001 - a damaged file is listed as one.
                self._facts[key] = {
                    'recorded': modified(path),
                    'seconds': 0.0,
                    'frames': 0,
                    'complete': False,
                    'events': [],
                    'outcome': None,
                    'layout': None,
                    'error': f'{type(exc).__name__}: {exc}',
                }
        return self._facts[key]

    def demonstrations(self, name):
        """Newest first; the first recorded is Demonstration 1, whatever comes after."""
        items, reviews = [], {}
        for number, path in enumerate(self.store.episodes(name), start=1):
            session = path.parent.parent
            if session not in reviews:
                reviews[session] = self.store.reviews(session)
            known = self._known(path)
            items.append(
                {
                    'id': path.stem,
                    'name': f'Demonstration {number}',
                    **{key: known[key] for key in ('recorded', 'seconds', 'frames', 'events', 'outcome', 'layout')},
                    'review': reviews[session].get(path.stem),
                    'reviewable': known['complete'],
                    'helm_episode': f'{session.name}/{path.stem}',
                    'video': known['complete'] and known['frames'] > 1,
                }
            )
        return items[::-1]

    def episode(self, name, episode):
        """A demonstration's file, by its id."""
        if not EPISODE.match(str(episode)):
            raise StoreError('There is no such demonstration')
        for path in self.store.episodes(name):
            if path.stem == episode:
                return path
        raise StoreError('There is no such demonstration')

    def area(self, project):
        if project['source'] != 'simulation':
            return None

        def make():
            from robot_platform.simulation.layouts import LayoutSampler

            try:
                sampler = LayoutSampler(ROOT / steps.WORKCELL, ROOT / steps.RANDOMIZE)
                cell = read_json(ROOT / steps.WORKCELL) or {}
                from robot_platform.simulation.workcell import resolve

                cell = resolve(ROOT / steps.WORKCELL)
                regions = sampler.randomization.regions
                return {
                    'table': {
                        'center': [float(v) for v in cell.table_center],
                        'size': [float(v) for v in cell.table_size],
                    },
                    'cube': [[float(v) for v in point] for point in regions['cube.region']],
                    'box': [[float(v) for v in point] for point in regions['bucket.region']],
                }
            except (OSError, ValueError, KeyError, AttributeError):
                return None

        return self._hold('area', 3600, make)

    # -- the dataset, the training and the policies --------------------------------------------------------------

    def dataset(self, name):
        datasets = self.store.datasets(name)
        if not datasets:
            return None
        folder = datasets[-1]
        info = read_json(folder / 'meta/info.json') or {}
        meta = read_json(folder / 'meta/minerva_provenance.json') or {}
        return {
            'name': folder.name,
            'made': modified(folder / 'meta/minerva_provenance.json'),
            'demonstrations': len({row['source'] for row in meta.get('episodes', [])}),
            'held_out': len(meta.get('held_out', [])),
            'frames': info.get('total_frames'),
            'rate_hz': info.get('fps'),
            'joints': len(meta.get('joints', [])),
            'cameras': meta.get('cameras', []),
            'checked': (folder / 'meta/minerva_checked.json').is_file(),
        }

    def training(self, name, job=None):
        runs = self.store.runs(name)
        if not runs:
            return None
        run = runs[-1]
        info, copies = self.store.run(run), self.store.copies(run)
        rows = [r for r in read_lines(self.store.home / 'trainings' / run / 'progress.jsonl') if 'step' in r]
        total = info.get('steps') or STEPS
        step = max([rows[-1]['step'] if rows else 0, copies[-1][0] if copies else 0])
        running = bool(
            job and job['project'] == name and job['state'] == 'running' and job['title'] == f'Training {run}'
        )
        state = 'running' if running else 'done' if copies and copies[-1][0] >= total else 'stopped'
        pace = None
        if len(rows) > 1 and rows[-1]['step'] > rows[-2]['step']:
            recent = rows[-10:]
            passed = when(recent[-1]['at']) - when(recent[0]['at'])
            pace = round(passed / max(1, recent[-1]['step'] - recent[0]['step']), 3)
        stride = -(-len(rows) // LOSSES) or 1
        shown = rows[::-1][::stride][::-1]  # The newest always among them.
        return {
            'state': state,
            'step': step,
            'steps': total,
            'started': info.get('started'),
            'ended': None if running else rows[-1]['at'] if rows else None,
            'eta': job['eta'] if running else None,
            'seconds_per_step': pace,
            'losses': [[row['step'], row['loss']] for row in shown],
            'copies': [{'step': at, 'saved': modified(path / 'pretrained_model')} for at, path in reversed(copies)],
            'dataset': info.get('dataset'),
            'demonstrations': info.get('demonstrations'),
            'method': info.get('method', 'ACT'),
            'batch': info.get('batch'),
            'from': info.get('from'),
            'name': run,
        }

    def policies(self, name):
        return [
            {
                'id': f'{p["run"]}@{p["step"]}',
                'step': p['step'],
                'packaged': (p['meta'].get('learned_from') or {}).get('packaged') or modified(p['path']),
                'sha256': p['meta'].get('checkpoint_sha256'),
                'helm_name': p['path'].name,
            }
            for p in self.store.packaged(name)
        ]

    # -- scores --------------------------------------------------------------------------------------------------

    @staticmethod
    def _score(identity, when_, source, policy, step, layouts, tries):
        from robot_platform.evaluation.stats import wilson_interval

        counted = [t for t in tries if t['outcome'] != 'invalid_start']
        worked = sum(t['ok'] for t in counted)
        low, high = wilson_interval(worked, len(counted)) if counted else (0.0, 1.0)

        def reached(t, stage):
            kinds = [event['kind'] for event in t['events']]
            return stage in kinds

        return {
            'id': identity,
            'when': when_,
            'source': source,
            'policy': policy,
            'step': step,
            'layouts': layouts,
            'success': {'count': worked, 'of': len(counted), 'low': round(low, 3), 'high': round(high, 3)},
            'stages': [
                {'key': key, 'title': title, 'count': sum(reached(t, key) for t in counted)} for key, title in STAGES
            ],
            'tries': tries,
        }

    def _simulated(self, folder):
        about, report = read_json(folder / 'score.json') or {}, read_json(folder / 'report.json') or {}
        tries = []
        for trial in report.get('trials_detail', []):
            number, layout = trial['trial'] + 1, drawn(trial.get('layout'))
            # A stage counts only once every stage before it was reached.
            reached = {
                key: at for key, at in (trial.get('stages') or {}).items() if (trial.get('reached') or {}).get(key)
            }
            start = trial.get('cube_start') or {}
            tries.append(
                {
                    'n': number,
                    'ok': trial['outcome'] == 'success',
                    'outcome': trial['outcome'],
                    'title': title_of(trial['outcome'], reached),
                    'detail': trial.get('detail'),
                    'seconds': None if trial.get('duration_s') is None else round(trial['duration_s'], 1),
                    'events': events_of(reached),
                    'cube': layout['cube']
                    if layout
                    else {key: start.get(key) for key in ('x', 'y')}
                    if start
                    else None,
                    'box': layout['box'] if layout else self._fixed_box(report),
                    'video': (folder / 'videos' / f'try-{trial["trial"]:02d}.mp4').is_file(),
                }
            )
        made = report.get('generated_at')
        return self._score(
            folder.name,
            iso(datetime.fromisoformat(made)) if made else modified(folder / 'report.json'),
            'simulation',
            about.get('policy'),
            about.get('step'),
            about.get('layouts', 'fixed'),
            tries,
        )

    @staticmethod
    def _fixed_box(report):
        cell = (((report.get('provenance') or {}).get('scene') or {}).get('workcell')) or {}
        try:
            across, deep = cell['bucket_inner']
            x, y = cell['bucket_center']
            return {
                'x': x,
                'y': y,
                'yaw': round(float(cell.get('bucket_yaw') or 0) * 57.29578, 1),
                'size': [across, deep],
            }
        except (KeyError, TypeError, ValueError):
            return None

    def _on_the_robot(self, name):
        by_policy = {}
        for row in read_lines(self.store.home / 'tries' / f'{name}.jsonl'):
            by_policy.setdefault(row.get('policy') or 'unnamed', []).append(row)
        scores = []
        for policy, rows in by_policy.items():
            tries = []
            for number, row in enumerate(rows, start=1):
                stages = {'pickup': 0.0 if row.get('pickup') else None, 'handoff': 0.0 if row.get('handoff') else None}
                stages['bucket'] = 0.0 if row['outcome'] == 'success' else None
                tries.append(
                    {
                        'n': number,
                        'ok': row['outcome'] == 'success',
                        'outcome': row['outcome'],
                        'title': title_of(row['outcome'], stages),
                        'detail': row.get('note') or None,
                        'seconds': row.get('seconds'),
                        # A person saw that it happened, not when.
                        'events': [{'kind': k, 'title': t, 'at': None} for k, t in STAGES if stages.get(k) is not None],
                        'cube': None,
                        'box': None,
                        'video': False,
                    }
                )
            run, _, step = policy.partition('@')
            identity = re.sub(r'[^A-Za-z0-9_-]+', '-', f'robot-{run}-{step}')[:80]
            step = int(step) if step.isdigit() else None
            scores.append(self._score(identity, rows[-1].get('at'), 'robot', policy, step, 'robot', tries))
        return sorted(scores, key=lambda s: s['when'] or '', reverse=True)

    def scores(self, name):
        found = []
        for folder in self.store.scores(name):
            stat = (folder / 'report.json').stat()
            key = ('score', str(folder), stat.st_mtime_ns)
            if key not in self._facts:
                self._facts[key] = self._simulated(folder)
            found.append(self._facts[key])
        return sorted(found + self._on_the_robot(name), key=lambda s: s['when'] or '', reverse=True)

    def try_video(self, name, score, number):
        """A try's video file, if there is one."""
        if not EPISODE.match(str(score)) or not re.match(r'^[0-9]{1,4}$', str(number)) or int(number) < 1:
            raise StoreError('There is no such try')
        path = self.store.home / 'scores' / name / score / 'videos' / f'try-{int(number) - 1:02d}.mp4'
        if not path.is_file():
            raise StoreError('There is no video of that try')
        return path

    # -- a project ---------------------------------------------------------------------------------------------

    def brief(self, project):
        name, robot = project['name'], project['source'] == 'robot'
        job = jobs.current(self.store)
        job = job if job and job['project'] == name else None
        usable, every = len(self.store.usable(project)), len(self.store.episodes(name))
        data, training, policies = self.dataset(name), self.training(name, job), self.policies(name)
        scores = self.scores(name)
        rolling, live = (
            [s for s in scores if s['source'] == 'simulation'],
            [s for s in scores if s['source'] == 'robot'],
        )
        wanted = project['wanted']

        def step(key, title, state, value, detail):
            return {'key': key, 'title': title, 'state': state, 'value': value, 'detail': detail}

        doing = job['title'] if job else ''
        recording = doing.startswith('Recording')
        # -- demonstrations
        if robot:
            unmarked = every - usable
            detail = f'About {wanted} wanted' + (f', {unmarked} not marked Keep' if unmarked else '')
            first = step('demonstrations', 'Recordings', '', f'{usable} kept' if every else 'None yet', detail)
        else:
            first = step('demonstrations', 'Demonstrations', '', f'{usable} recorded', f'About {wanted} wanted')
            if usable >= wanted:
                first['detail'] = 'All put the cube in the box'
        first['state'] = 'done' if usable >= wanted and not recording else 'working' if every or recording else 'todo'
        # -- the dataset
        if data is None:
            second = step('dataset', 'Dataset', 'todo', 'Not made yet', None)
        else:
            current = steps.up_to_date(self.store, project) is not None
            frames = f'{data["frames"]:,} frames' + (', checked' if data['checked'] else '') if data['frames'] else None
            second = step('dataset', 'Dataset', 'done' if current else 'attention', f'Ready: {data["name"]}', frames)
            if not current:
                second['detail'] = f'From {data["demonstrations"]} demonstrations; there are {usable} now'
        if doing.startswith('Making'):
            second.update(state='working', value='Being made')
        # -- training
        if training is None:
            third = step('training', 'Training', 'todo', 'Not started', None)
        elif training['state'] == 'running':
            left = when(training['eta']) - time.time() if training['eta'] else None
            done = f'{100 * training["step"] // max(1, training["steps"])}% done'
            third = step('training', 'Training', 'working', done, f'About {hours(left)} left' if left else None)
        elif training['state'] == 'done':
            third = step('training', 'Training', 'done', 'Finished', f'{training["steps"]:,} steps')
        else:
            at = f'Stopped at step {training["step"]:,} of {training["steps"]:,}'
            third = step('training', 'Training', 'attention', 'Stopped', at)
        # -- the score
        if rolling:
            newest, of = rolling[0], rolling[0]['success']
            mine = bool(policies and newest['policy'] == policies[0]['id'])
            fourth = step('score', 'Score', 'done' if mine else 'attention', f'{of["count"]} of {of["of"]}', None)
            fourth['detail'] = 'Newest policy' if mine else 'An older policy'
        else:
            why = None if policies else 'Needs a trained policy'
            fourth = step('score', 'Score', 'todo', 'No score yet', why)
        if doing.startswith('Scoring'):
            fourth.update(state='working', value='Being scored')
        found = [first, second, third]
        if not robot or rolling:
            found.append(fourth)
        if robot:
            checks = self.checks(name)
            fifth = step('robot', 'On the robot', 'todo', 'Not tried yet', None)
            if live:
                of = live[0]['success']
                fifth.update(state='done', value=f'{of["count"]} of {of["of"]} worked')
            elif checks:
                passed = checks[0]['ok']
                words = 'Checked: ready to try' if passed else 'The checks found something'
                fifth.update(state='working' if passed else 'attention', detail=words)
            found.append(fifth)
        return {
            **{key: project[key] for key in ('name', 'title', 'task', 'robot', 'source')},
            'steps': found,
            'next': self._next(project, usable, data, training, policies, rolling, job),
        }

    def _next(self, project, usable, data, training, policies, rolling, job):
        name, wanted, robot = project['name'], project['wanted'], project['source'] == 'robot'
        if job is not None:
            progress = job['progress'] or {}
            return {
                'step': None,
                'title': job['title'],
                'words': 'It carries on by itself.',
                'done': progress.get('done'),
                'total': progress.get('total'),
            }

        def say(step, title, words, done=None, total=None):
            return {'step': step, 'title': title, 'words': words, 'done': done, 'total': total}

        if usable < wanted and not (training and training['state'] in ('stopped', 'done')):
            left = wanted - usable
            so_far = 'There are none yet' if not usable else f'There {"is" if usable == 1 else "are"} {usable} so far'
            if robot:
                return say(
                    None,
                    'Record on the robot',
                    f'{so_far}, and about {wanted} is a good first try. Record in Helm on Minerva, mark the good ones '
                    f'Keep in Replay, then copy them here: train_policy.py fetch {name}',
                    usable,
                    wanted,
                )
            pace = left * 2.4 * 60 / 3  # Measured: 2.4 minutes each, several at once.
            return say(
                'record',
                'Record more demonstrations' if usable else 'Record demonstrations',
                f'{so_far}, and about {wanted} is a good first try. The other {left} take roughly {hours(pace)} and keep '
                "this computer busy, so run them when the robot isn't using it.",
                usable,
                wanted,
            )
        if data is None or steps.up_to_date(self.store, project) is None:
            if not (training and training['state'] == 'stopped'):
                return say(
                    'dataset',
                    'Make the dataset',
                    f'It puts {plural(usable, "demonstration")} in the form training reads.',
                )
        if training is None or training['state'] == 'stopped' or (data and training['dataset'] != data['name']):
            if training and training['state'] == 'stopped':
                words = (
                    f'It stopped at step {training["step"]:,} of {training["steps"]:,}, and goes on from its last copy.'
                )
                return say('train', 'Go on training', words, training['step'], training['steps'])
            words = "It takes about 5 hours and keeps this computer busy, so run it when the robot isn't using it."
            return say('train', 'Train the policy', words)
        newest = f'{training["name"]}@{training["copies"][0]["step"]}' if training['copies'] else None
        if newest and (not policies or policies[0]['id'] != newest):
            return say('package', 'Package the policy', 'It makes the newest copy one that Helm and the score can run.')
        if robot:
            if not self.checks(name):
                return say('preflight', 'Check it before a live run', 'It checks all that can be without the robot.')
            return say(
                None,
                'Try it on the robot',
                f'Copy it to Minerva with: train_policy.py install {name}. Then follow the live run guide.',
            )
        if policies and not any(score['policy'] == policies[0]['id'] for score in rolling):
            return say(
                'score',
                'Score the policy',
                'It tries the task 10 times in simulation, each on a new table. About 30 minutes.',
            )
        return None

    def checks(self, name):
        folder = self.store.home / 'checks' / name
        found = [read_json(path) for path in sorted(folder.glob('*.json'), reverse=True)] if folder.is_dir() else []
        return [check for check in found if isinstance(check, dict)][:20]

    def project(self, name):
        project = self.store.project(name)
        job = jobs.current(self.store)
        items = self.demonstrations(name)
        outcomes = {}
        attempts = 0
        for session in self.store.sessions(name):
            for row in read_lines(session / 'manifest.jsonl'):
                attempts += 1
                outcomes[row.get('outcome')] = outcomes.get(row.get('outcome'), 0) + 1
        return {
            **self.brief(project),
            'wanted': project['wanted'],
            'demonstrations': {
                'wanted': project['wanted'],
                'attempts': attempts or len(items),
                'outcomes': outcomes,
                'items': items,
                'area': self.area(project),
            },
            'dataset': self.dataset(name),
            'training': self.training(name, job),
            'policies': self.policies(name),
            'scores': self.scores(name),
            'checks': self.checks(name),
            'jobs': jobs.listing(self.store, name),
        }

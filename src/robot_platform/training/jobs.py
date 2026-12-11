"""One piece of work at a time on the training PC, and how it is getting on.

A job is a process of its own with a folder, jobs/<id>/: job.json says what it is, how far it has got and how it
ended; log.txt is all it printed. A lock file held for as long as the process lives says which one is running, so a
job that dies without a word is never taken for one still going. Anyone may read; `start` and `stop` change things.
"""

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .store import StoreError, iso, now, read_json, stamp, write_json

STEPS = ('record', 'dataset', 'check', 'train', 'package', 'score', 'preflight', 'all')
TITLES = {
    'record': 'Recording demonstrations for {}',
    'dataset': 'Making the dataset for {}',
    'check': 'Checking {} can train',
    'train': 'Training {}',
    'package': 'Packaging the policy for {}',
    'score': 'Scoring {}',
    'preflight': 'Checking {} before a live run',
    'all': 'Everything left for {}',
}
STARTING_S = 30.0  # A job asked for has this long to take the lock.


class Busy(StoreError):
    """Another job is running."""


class StepFailed(StoreError):
    """A job's step did not work, in words."""


class _Lock:
    """Held while a job runs; the system lets go of it however the process ends."""

    def __init__(self, path):
        self.path, self._file = Path(path), None

    def take(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, 'a+b')
        try:
            if os.name == 'nt':
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def free(self):
        if self._file is not None:
            if os.name == 'nt':
                import msvcrt

                self._file.seek(0)
                try:
                    msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            self._file.close()
            self._file = None


def stay_awake():
    """Ask Windows not to put the computer to sleep while this process lives: a training takes hours with nobody at
    the keyboard. The screen may still go off, and nothing is changed for longer than the job. Whether it was asked."""
    if os.name != 'nt':
        return False
    import ctypes

    continuous, system_required = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required))


def _folder(store):
    return store.data / 'jobs'


def running(store):
    """The id of the job running now, or None. It tries the lock for an instant: whoever wants it tries again."""
    lock = _Lock(_folder(store) / 'lock')
    if not (_folder(store) / 'lock').exists():
        return None
    if lock.take():
        lock.free()
        return None
    return (read_json(_folder(store) / 'running.json') or {}).get('id')


def view(store, job_id, current=...):
    """A job as docs/data/PIPELINE_REPORT.md gives it, or None. One that says it runs and does not has failed."""
    record = read_json(_folder(store) / str(job_id) / 'job.json')
    if not isinstance(record, dict):
        return None
    current = running(store) if current is ... else current
    if record['state'] in ('waiting', 'running') and current != record['id']:
        young = record['state'] == 'waiting' and time.time() - record.get('asked_at', 0) < STARTING_S
        if not young:
            record['state'] = 'failed'
            record['message'] = record.get('message') or 'It ended without saying why: its log has what it printed'
            record['eta'] = None
    return {
        key: record.get(key)
        for key in ('id', 'project', 'step', 'title', 'state', 'started', 'ended', 'progress', 'eta', 'message')
    }


def listing(store, project=None, limit=20):
    """The newest jobs (of one project, or all), newest first."""
    folder = _folder(store)
    current = running(store)
    found = []
    for path in sorted((p for p in folder.iterdir() if p.is_dir()), reverse=True) if folder.is_dir() else ():
        job = view(store, path.name, current)
        if job and (project is None or job['project'] == project):
            found.append(job)
            if len(found) >= limit:
                break
    return found


def current(store):
    """The job running now (or just asked for), or None."""
    for job in listing(store, limit=3):
        if job['state'] in ('waiting', 'running'):
            return job
    return None


def record_job(store, project, step, options=None):
    """A new job's folder, waiting. Refused while another runs."""
    if step not in STEPS:
        raise StoreError(f'A job is one of: {", ".join(STEPS)}')
    project = store.project(project)
    options = check_options(step, options or {})
    busy = current(store)
    if busy is not None:
        raise Busy(f'{busy["title"]} is still running: wait for it, or stop it')
    job_id = f'{stamp()}-{step}-{project["name"]}'
    if (_folder(store) / job_id).exists():
        raise Busy('That was asked for a moment ago')
    record = {
        'id': job_id,
        'project': project['name'],
        'step': step,
        'title': TITLES[step].format(project['name']),
        'state': 'waiting',
        'started': None,
        'ended': None,
        'progress': None,
        'eta': None,
        'message': None,
        'options': options,
        'asked_at': time.time(),
    }
    write_json(_folder(store) / job_id / 'job.json', record)
    return record


LIMITS = {
    'record': {'episodes': (1, 2000), 'workers': (1, 8)},
    'train': {'steps': (1, 2_000_000), 'batch': (1, 256), 'fresh': bool},
    'check': {'steps': (1, 2_000_000), 'batch': (1, 256)},
    'package': {'step': (1, 2_000_000)},
    'score': {'tries': (1, 200), 'fixed': bool},
    'dataset': {},
    'preflight': {},
    'all': {'episodes': (1, 2000), 'workers': (1, 8), 'steps': (1, 2_000_000), 'tries': (1, 200), 'batch': (1, 256)},
}


def check_options(step, options):
    if not isinstance(options, dict):
        raise StoreError("A job's options are named values")
    allowed, checked = LIMITS[step], {}
    for key, value in options.items():
        if value is None:
            continue
        if key not in allowed:
            raise StoreError(f'{step} takes no option {key}')
        if allowed[key] is bool:
            if type(value) is not bool:
                raise StoreError(f'{key} is yes or no')
        else:
            low, high = allowed[key]
            if type(value) is not int or not low <= value <= high:
                raise StoreError(f'{key} is a whole number from {low:,} to {high:,}')
        checked[key] = value
    return checked


def start(store, project, step, options=None):
    """Start a job in a process of its own, which goes on when this one ends. The job, waiting."""
    if not store.python.exists():
        raise StoreError('The training software is not set up here yet: run `train_policy.py setup`')
    record = record_job(store, project, step, options)
    flags = {}
    if os.name == 'nt':
        flags['creationflags'] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        flags['start_new_session'] = True
    command = [str(store.python), '-m', 'robot_platform.training.jobs', record['id']]
    options = dict(
        env=store.environment(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        subprocess.Popen(command, **options, **flags)
    except OSError:
        if os.name != 'nt':
            raise
        # A terminal that forbids its programs to outlive it: start it as an ordinary one.
        flags['creationflags'] &= ~subprocess.CREATE_BREAKAWAY_FROM_JOB
        subprocess.Popen(command, **options, **flags)
    return view(store, record['id'])


def stop(store, job_id):
    """Stop a running job and everything it started. The job, stopped."""
    path = _folder(store) / str(job_id) / 'job.json'
    record = read_json(path)
    if not isinstance(record, dict):
        raise StoreError('There is no such job')
    holder = read_json(_folder(store) / 'running.json') or {}
    if running(store) == record['id'] and holder.get('id') == record['id']:
        # The lock is held, and by this job: its pid is its own, never one the system has given to something else.
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(int(holder['pid'])), '/T', '/F'], capture_output=True, timeout=30)
        else:
            import signal

            os.killpg(int(holder['pid']), signal.SIGTERM)
        deadline = time.monotonic() + 15
        while running(store) == record['id'] and time.monotonic() < deadline:
            time.sleep(0.2)
    record = read_json(path, record)
    if record['state'] in ('waiting', 'running'):
        record.update(state='stopped', ended=iso(), eta=None, message='Stopped')
        write_json(path, record)
    return view(store, job_id)


class Job:
    """The running side: what a step (training.steps) is given to do its work with."""

    def __init__(self, store, record, *, echo=False):
        self.store, self.record, self.echo = store, record, echo
        self.options, self.folder = record.get('options') or {}, _folder(store) / record['id']
        self.project = store.project(record['project'])
        self._log = None
        self._written = 0.0
        self._mark = None  # (time, done): where this step's pace is measured from.

    # -- saying how it is going -----------------------------------------------------------------------------

    def log(self, line):
        if self._log is not None:
            self._log.write(line.rstrip('\n') + '\n')
            self._log.flush()
        if self.echo:
            # A Windows console has not every letter the trainer prints: one it lacks must not end the work.
            coding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
            print(line.rstrip('\n').encode(coding, 'replace').decode(coding), flush=True)

    def title(self, words):
        self.record.update(title=words, progress=None, eta=None)
        self._mark = None
        self._save()

    def progress(self, done, total, unit):
        """`done` of `total` `unit`s. When it will end is worked out from the pace since the first call."""
        clock = time.monotonic()
        if self._mark is None or done < self._mark[1]:
            self._mark = (clock, done)
        eta = None
        if done > self._mark[1] and total:
            seconds = (total - done) * (clock - self._mark[0]) / (done - self._mark[1])
            from datetime import timedelta

            eta = iso(now() + timedelta(seconds=max(0.0, seconds)))
        self.record.update(progress={'done': done, 'total': total, 'unit': unit}, eta=eta)
        if clock - self._written > 1.0 or done >= total:
            self._save()

    def _save(self):
        self._written = time.monotonic()
        write_json(self.folder / 'job.json', self.record)

    # -- doing it -------------------------------------------------------------------------------------------

    def run(self, *command, on_line=None, cwd=None):
        """Run a command to its end, its output in the log and each line given to `on_line`; StepFailed unless it
        worked."""
        command = [str(part) for part in command]
        self.log('> ' + subprocess.list2cmdline(command))
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=self.store.environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding='utf-8',
            errors='replace',
        )
        tail = []
        try:
            for line in process.stdout:
                line = line.rstrip('\n')
                if on_line is None or on_line(line) is not False:
                    self.log(line)
                if line.strip():
                    tail = (tail + [line.strip()])[-3:]
        except BaseException:
            end(process)
            raise
        if process.wait():
            raise StepFailed(tail[-1][:300] if tail else f'{Path(command[0]).name} ended with {process.returncode}')

    def perform(self):
        """Run the job here, to its end; whether it worked."""
        from . import steps

        lock = _Lock(_folder(self.store) / 'lock')
        deadline = time.monotonic() + 5
        while not lock.take():  # Someone looking holds it for an instant; a running job for good.
            if time.monotonic() > deadline:
                self.record.update(state='failed', ended=iso(), message='Another job is running')
                self._save()
                return False
            time.sleep(0.05 + 0.05 * (os.getpid() % 3))
        try:
            write_json(_folder(self.store) / 'running.json', {'id': self.record['id'], 'pid': os.getpid()})
            self.folder.mkdir(parents=True, exist_ok=True)
            self._log = open(self.folder / 'log.txt', 'a', encoding='utf-8')
            self.record.update(state='running', started=iso(), pid=os.getpid())
            self._save()
            stay_awake()
            try:
                steps.DO[self.record['step']](self)
            except KeyboardInterrupt:
                self.record.update(state='stopped', ended=iso(), eta=None, message='Stopped')
                self.log('stopped')
                self._save()
                return False
            except Exception as exc:  # noqa: BLE001 - whatever went wrong is the job's to say.
                import traceback

                words = str(exc) if isinstance(exc, (StoreError, OSError)) else f'{type(exc).__name__}: {exc}'
                self.record.update(state='failed', ended=iso(), eta=None, message=words[:500])
                self.log(traceback.format_exc() if not isinstance(exc, StoreError) else f'failed: {words}')
                self._save()
                return False
            self.record.update(state='done', ended=iso(), eta=None, message=None)
            self._save()
            return True
        finally:
            if self._log is not None:
                self._log.close()
            lock.free()


def end(process):
    """End a process and what it started."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
    else:
        process.terminate()
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()


def perform(store, project, step, options=None, *, echo=True):
    """Do a step here and now, as a job anyone can watch; whether it worked."""
    return Job(store, record_job(store, project, step, options), echo=echo).perform()


def main(argv=None):
    """`python -m robot_platform.training.jobs <id>`: the process `start` starts."""
    from .store import Store

    job_id = (sys.argv[1:] if argv is None else argv)[0]
    store = Store()
    record = read_json(_folder(store) / job_id / 'job.json')
    if not isinstance(record, dict) or record['state'] != 'waiting':
        raise SystemExit(f'no job {job_id} is waiting')
    # Its parent's console may be gone: nothing is printed, all of it is in the log.
    threading.current_thread().name = job_id
    return 0 if Job(store, record).perform() else 1


if __name__ == '__main__':
    sys.exit(main())

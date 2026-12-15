"""`train_policy.py status` and `serve`: where everything is, in words or for The Kitchen to read."""

import argparse
import sys

from . import jobs
from .report import Report, hours, when
from .store import Store, StoreError

MARKS = {'done': '[x]', 'working': '[~]', 'attention': '[!]', 'todo': '[ ]'}


def words(report, name=None):
    import time

    status = report.status()
    job, computer = status['job'], status['computer']
    if job:
        line = job['title']
        if job['progress']:
            line += f': {job["progress"]["done"]:,} of {job["progress"]["total"]:,} {job["progress"]["unit"]}'
        if job['eta']:
            line += f', about {hours(max(60, when(job["eta"]) - time.time()))} left'
        yield f'Running: {line}'
    else:
        yield 'Nothing is running.'
    yield f'Disk: {computer["disk_free_gb"]:.0f} GB free' + (' (low)' if computer['disk_low'] else '')
    found = [p for p in status['projects'] if name is None or p['name'] == name]
    if name is not None and not found:
        raise StoreError(f'There is no project {name}')
    if not found:
        yield 'There are no projects yet: make one with `new NAME`.'
    for project in found:
        yield ''
        origin = 'the robot' if project['source'] == 'robot' else 'simulation'
        table = ', on the one fixed table' if project.get('table') == 'fixed' else ''
        if project.get('co_train'):
            table += f', {project["co_train"]["share"]:.0%} mixed in from {project["co_train"]["project"]}'
        yield f'{project["name"]}: {project["title"]}, from {origin}{table}'
        for step in project['steps']:
            detail = f' ({step["detail"]})' if step['detail'] else ''
            yield f'  {MARKS[step["state"]]} {step["title"]}: {step["value"]}{detail}'
        last = next(iter(jobs.listing(report.store, project['name'], limit=1)), None)
        if last and last['state'] == 'failed':
            yield f'  The last job failed. {last["title"]}: {last["message"]}'
            yield f'  Its log: {report.store.data / "jobs" / last["id"] / "log.txt"}'
        if project['next']:
            yield f'  Next: {project["next"]["title"]}. {project["next"]["words"]}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', nargs='?')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8796)
    parser.add_argument('--allow-start', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.serve:
            from .report_server import serve, token_for

            store = Store()
            token = token_for(store, args.host)
            serve(store, host=args.host, port=args.port, token=token, allow_start=args.allow_start)
        else:
            for line in words(Report(Store()), args.name):
                print(line)
    except StoreError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

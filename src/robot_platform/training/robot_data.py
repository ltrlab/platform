"""The robot's recordings, and a policy on its way there: train_policy.py's fetch, inspect, install and try.

`fetch` and `install` reach the robot over the pinned SSH that `deploy` uses (ops.ssh: its host key and machine id
checked), and refuse while a teleop session or Minerva Check runs there. `fetch` only reads. `install` adds one
folder under ~/minerva/policies and never replaces one. Nothing here starts, stops or moves anything.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys

from .store import Store, StoreError, iso, read_json, stamp, write_json

SESSION = re.compile(r'^live-\d{8}T\d{6}Z$')
EPISODE = re.compile(r'^task_episode_[0-9a-f]{32}\.hdf5$')
EVIDENCE, POLICIES = 'minerva/evidence', 'minerva/policies'  # Under the robot's home folder.
# A session's loop or Minerva Check; the brackets keep the search from finding itself.
BUSY = "pgrep -f 'robot_platform[.]helm[.]edge|robot_platform[.]ops[.]probe'"
KEPT = ('setup.json',)  # Of a session, what else is worth having beside its episodes.
ARMS = 14  # Both arms and their grippers, first in every recording.
MAX_HEAD_AGE_S, MAX_GAP_PERIODS = 0.1, 2.5  # EPISODE_FORMAT.md's first live check; the exporter's own bound.


def connect(address=None):
    """An SSH connection to the robot, with no session running there."""
    from robot_platform.ops.ssh import TETHER, connect as pinned, run

    try:
        client = pinned(address=address or TETHER)
    except Exception as exc:
        raise StoreError(f'The robot cannot be reached at {address or TETHER}: {exc}') from exc
    status, out, _err = run(client, BUSY)
    if status == 0 and out.strip():
        client.close()
        raise StoreError('A session or Minerva Check is running on the robot: end it first')
    return client


# -- copying recordings off ------------------------------------------------------------------------------------------


def latest_verdicts(text):
    """{episode: verdict} from a reviews.jsonl's text: the last word on each."""
    verdicts = {}
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get('episode'), str):
            verdicts[row['episode']] = row.get('verdict')
    return verdicts


def merge_reviews(path, text):
    """Add the robot's reviews to the ones here, in the order they were made; neither side's are lost."""
    here = path.read_text(encoding='utf-8') if path.is_file() else ''
    lines = dict.fromkeys(line for line in (here + '\n' + text).splitlines() if line.strip())

    def made(line):
        try:
            return str(json.loads(line).get('at') or '')
        except (ValueError, AttributeError):
            return ''

    merged = '\n'.join(sorted(lines, key=made)) + '\n' if lines else ''
    if merged and merged != here:
        path.write_text(merged, encoding='utf-8')


def whole(path):
    """Whether a copied recording opens and says it was finished."""
    import h5py

    try:
        with h5py.File(path, 'r') as f:
            return bool(f.attrs.get('complete', False)) and int(f['timestamps/telem'].shape[0]) > 1
    except (OSError, KeyError, ValueError):
        return False


def fetch(store, project, sftp, *, session=None, unreviewed=False, dry_run=False, say=print):
    """Copy the recordings marked Keep (and, asked to, those not marked) that are not here yet. How many came."""
    if project['source'] != 'robot':
        raise StoreError(
            "This project learns from simulation: make one for the robot's recordings with `new NAME --robot`"
        )
    if session is not None and not SESSION.match(session):
        raise StoreError('A session is named like live-20261210T120000Z')
    try:
        names = sorted(name for name in sftp.listdir(EVIDENCE) if SESSION.match(name))
    except OSError as exc:
        raise StoreError('The robot has no recordings') from exc
    if session is not None:
        names = [name for name in names if name == session]
        if not names:
            raise StoreError(f'The robot has no session {session}')
    wanted, unmarked = [], 0
    for name in names:
        folder = f'{EVIDENCE}/{name}'
        try:
            entries = [e for e in sftp.listdir_attr(f'{folder}/episodes') if EPISODE.match(e.filename)]
        except OSError:
            continue  # A session nothing was recorded in.
        if not entries:
            continue
        try:
            with sftp.open(f'{folder}/reviews.jsonl', 'rb') as handle:
                reviews = handle.read().decode('utf-8', errors='replace')
        except OSError:
            reviews = ''
        verdicts = latest_verdicts(reviews)
        local = store.recordings(project['name']) / name
        for entry in sorted(entries, key=lambda e: e.st_mtime):
            verdict = verdicts.get(entry.filename[: -len('.hdf5')])
            if verdict == 'keep' or (verdict is None and unreviewed):
                target = local / 'episodes' / entry.filename
                if not (target.is_file() and target.stat().st_size == entry.st_size):
                    wanted.append((f'{folder}/episodes/{entry.filename}', target, entry.st_size, entry.st_mtime))
            elif verdict is None:
                unmarked += 1
        if reviews and not dry_run and local.is_dir():
            merge_reviews(local / 'reviews.jsonl', reviews)
        for extra in KEPT:
            if any(target.parent.parent == local for _, target, _, _ in wanted):
                wanted_extra = (f'{folder}/{extra}', local / extra)
                if not dry_run and not wanted_extra[1].is_file():
                    local.mkdir(parents=True, exist_ok=True)
                    try:
                        sftp.get(*map(str, wanted_extra))
                    except OSError:
                        wanted_extra[1].unlink(missing_ok=True)
        if reviews and not dry_run and any(target.parent.parent == local for _, target, _, _ in wanted):
            local.mkdir(parents=True, exist_ok=True)
            merge_reviews(local / 'reviews.jsonl', reviews)
    gigabytes = sum(size for _, _, size, _ in wanted) / 1e9
    say(
        f'{len(wanted)} recordings to copy, {gigabytes:.1f} GB'
        + (f'; {unmarked} are not marked Keep or Discard yet' if unmarked else '')
    )
    if dry_run or not wanted:
        return 0
    if store.free_gb() < gigabytes + 5:
        raise StoreError(f'Not enough disk: {store.free_gb():.0f} GB is free, and 5 GB is kept spare')
    copied = 0
    for number, (source, target, size, modified) in enumerate(wanted, start=1):
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix('.copying')
        try:
            sftp.get(source, str(partial))
            if partial.stat().st_size != size:
                raise StoreError(f'{target.stem} did not copy whole: ask again')
            if not whole(partial):
                say(f'{number} of {len(wanted)}: {target.stem} is not a finished recording, left out')
                continue
            partial.replace(target)
            os.utime(target, (modified, modified))  # Recordings are numbered in the order they were made.
            copied += 1
            say(f'{number} of {len(wanted)}: {target.stem}, {size / 1e6:.0f} MB')
        finally:
            partial.unlink(missing_ok=True)
    return copied


# -- looking at what was recorded ------------------------------------------------------------------------------------


def look(path):
    """One recording's findings, as {check: None if it is right, else what is wrong}, and its numbers."""
    import h5py
    import numpy as np

    from robot_platform.data.lerobot_export import ExportError, plan_episode, resolve_joints

    found, numbers = {}, {}
    with h5py.File(path, 'r') as f:
        version = int(f.attrs.get('format_version', 0))
        names = [n for n in str(f.attrs.get('minerva_joints', '')).split(',') if n]
        roles = json.loads(f.attrs.get('camera_roles', '[]'))
        telem = f['timestamps/telem'][:]
        gaps = np.diff(telem)
        rate = float((len(telem) - 1) / (telem[-1] - telem[0]))
        asked = float(f.attrs.get('hz', 15.0))
        numbers.update(seconds=float(telem[-1] - telem[0]), rate=rate, gap=float(gaps.max()), format=version)
        found['Format 9, with all 16 joints'] = (
            None if version == 9 and len(names) == 16 else f'format {version}, {len(names)} joints'
        )
        late = float(gaps.max()) * asked > MAX_GAP_PERIODS
        found['Steady, with no long gaps'] = f'a gap of {gaps.max() * 1000:.0f} ms' if late else None
        effort = np.asarray(f['observations/torque_valid'][:]) if 'observations/torque_valid' in f else None
        found["The arms' effort is there"] = (
            None
            if effort is not None and effort[:, :ARMS].all()
            else 'no effort was recorded'
            if effort is None
            else f'{(~effort[:, :ARMS].all(axis=1)).sum()} rows without it'
        )
        head = np.asarray(f['timestamps/head_valid'][:]) if 'timestamps/head_valid' in f else None
        ages = []
        for value in f['task_state'][:: max(1, len(telem) // 50)] if 'task_state' in f else ():
            age = ((json.loads(value).get('head')) or {}).get('age_at_cutoff_s')
            if age is not None:
                ages.append(float(age))
        found['The head is there, and fresh'] = (
            'no head was recorded'
            if head is None or not head.any()
            else f'{int((~head).sum())} rows without it'
            if not head.all()
            else f'up to {max(ages):.2f} s old'
            if ages and max(ages) > MAX_HEAD_AGE_S
            else None
        )
        frozen = []
        for role in roles:
            data = f[f'observations/images/{role}']
            rows = range(0, len(data) - 1, max(1, len(data) // 40))
            same = sum(bool(np.array_equal(data[r], data[r + 1])) for r in rows)
            if same > len(rows) // 4:
                frozen.append(role)
        found['All three cameras moving'] = (
            f'only {", ".join(roles) or "none"}'
            if len(roles) != 3
            else f'{", ".join(frozen)} stood still'
            if frozen
            else None
        )
        span = np.ptp(f['observations/qpos'][:, :ARMS], axis=0)
        numbers['moved'] = {'left': float(span[:7].max()), 'right': float(span[7:].max())}
        idle = [side for side, moved in numbers['moved'].items() if moved < 0.05]
        found['Both arms moved'] = f'the {" and ".join(idle)} arm stood still' if idle else None
    try:
        plan = plan_episode(path, 15, joints=list(resolve_joints('left,right')))
        numbers['frames'] = sum(len(stretch['rows']) for stretch in plan['stretches'])
        found['Training can read it'] = None
    except ExportError as exc:
        found['Training can read it'] = str(exc).split(': ', 1)[-1]
    return found, numbers


def inspect(store, project):
    """What the recordings here are like: {'when', 'title', 'ok', 'items'}."""
    paths = store.episodes(project['name'])
    if not paths:
        raise StoreError('There are no recordings here yet: copy them with `fetch`')
    wrong, seconds, rates = {}, 0.0, []
    for path in paths:
        try:
            found, numbers = look(path)
        except Exception as exc:  # noqa: BLE001 - a file that cannot be read is the finding.
            found, numbers = {'Every file opens': f'{type(exc).__name__}: {exc}'}, {'seconds': 0.0, 'rate': math.nan}
        seconds += numbers['seconds']
        rates.append(numbers['rate'])
        for check, problem in found.items():
            wrong.setdefault(check, []).append((path.stem[-6:], problem))
    items = []
    for check, rows in wrong.items():
        bad = [(name, problem) for name, problem in rows if problem]
        if bad:
            words = f'{len(bad)} of {len(rows)}: ' + '; '.join(f'...{name} {problem}' for name, problem in bad[:3])
        else:
            words = f'All {len(rows)}' if len(rows) > 1 else 'Yes'
        items.append({'title': check, 'ok': not bad, 'words': words[:300]})
    steady = [rate for rate in rates if math.isfinite(rate)]
    words = f'{len(paths)} recordings, {seconds / 60:.1f} minutes' + (
        f', {min(steady):.1f} to {max(steady):.1f} frames a second' if steady else ''
    )
    items.insert(0, {'title': 'How much there is', 'ok': None, 'words': words})
    return {
        'when': iso(),
        'title': 'The recordings from the robot',
        'ok': all(item['ok'] is not False for item in items),
        'items': items,
    }


# -- a policy to the robot -------------------------------------------------------------------------------------------


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def ready_to_install(store, project, step=None):
    """(the packaged policy, its newest checks before a live run or None)."""
    packaged = [p for p in store.packaged(project['name']) if step is None or p['step'] == step]
    if not packaged:
        raise StoreError(
            'There is no packaged policy yet' if step is None else f'No policy at step {step:,} is packaged'
        )
    policy = packaged[0]
    identity = f'{policy["run"]}@{policy["step"]}'
    folder = store.data / 'checks' / project['name']
    for path in sorted(folder.glob('*.json'), reverse=True) if folder.is_dir() else ():
        checks = read_json(path) or {}
        if checks.get('policy') == identity:
            return policy, checks
    return policy, None


def install(policy, client, *, say=print):
    """Copy a packaged policy into ~/minerva/policies on the robot, whole or not at all. Its name there."""
    import shlex

    from robot_platform.ops.ssh import run

    name = policy['path'].name
    files = sorted(path for path in policy['path'].iterdir() if path.is_file())
    target, partial = f'{POLICIES}/{name}', f'{POLICIES}/.{name}.partial'
    q = shlex.quote
    if run(client, f'test -e {q(target)}')[0] == 0:
        raise StoreError(f'The robot has a policy {name} already: nothing was copied')
    status, _out, err = run(client, f'mkdir -p {q(POLICIES)} && rm -rf {q(partial)} && mkdir {q(partial)}')
    if status:
        raise StoreError(f'The robot would not make room for it: {err.strip()}')
    try:
        with client.open_sftp() as sftp:
            for path in files:
                say(f'{path.name}, {path.stat().st_size / 1e6:.0f} MB')
                sftp.put(str(path), f'{partial}/{path.name}')
        status, out, err = run(client, f'cd {q(partial)} && sha256sum -- *', timeout=300)
        there = dict(reversed(line.split(maxsplit=1)) for line in out.splitlines()) if status == 0 else {}
        if there != {path.name: sha256(path) for path in files}:
            raise StoreError(f'It did not arrive whole: {err.strip() or "ask again"}')
        status, _out, err = run(client, f'mv -T {q(partial)} {q(target)}')
        if status:
            raise StoreError(f'The robot would not keep it: {err.strip()}')
    except BaseException:
        run(client, f'rm -rf {q(partial)}')
        raise
    return name


# -- the command -----------------------------------------------------------------------------------------------------


def tell(result, say=print):
    say(result['title'])
    for entry in result['items']:
        mark = {True: '[x]', False: '[!]', None: '[ ]'}[entry['ok']]
        say(f'  {mark} {entry["title"]}: {entry["words"]}')


def do_fetch(store, project, args):
    client = connect(args.address)
    try:
        with client.open_sftp() as sftp:
            copied = fetch(store, project, sftp, session=args.session, unreviewed=args.unreviewed, dry_run=args.dry_run)
    finally:
        client.close()
    if copied:
        print(f'{copied} copied. Nothing on the robot was changed.')
        do_inspect(store, project, args)


def do_inspect(store, project, args):
    result = inspect(store, project)
    write_json(store.data / 'checks' / project['name'] / f'{stamp()}.json', result)
    tell(result)


def do_install(store, project, args):
    policy, checks = ready_to_install(store, project, args.step)
    if checks is None:
        raise StoreError(f'{policy["path"].name} has not been checked yet: run `preflight {project["name"]}` first')
    tell(checks)
    if not args.yes:
        question = (
            f'Copy {policy["path"].name} to Minerva'
            + ('' if checks['ok'] else ', with what is marked [!]')
            + '? (yes/no) '
        )
        if input(question).strip().lower() not in ('y', 'yes'):
            print('Nothing was copied.')
            return
    client = connect(args.address)
    try:
        name = install(policy, client)
    finally:
        client.close()
    print(f'Minerva has it: Teleop > Mode: Policy > {name} (press Refresh). Nothing was started.')


def do_try(store, project, args):
    from .report import Report
    from .report_server import note_try

    score = note_try(
        Report(store),
        project,
        {
            'outcome': args.outcome,
            'pickup': args.pickup,
            'handoff': args.handoff,
            'seconds': args.seconds,
            'note': args.note or '',
        },
    )
    print(f'{score["policy"]}: {score["success"]["count"]} of {score["success"]["of"]} worked')


DO = {'fetch': do_fetch, 'inspect': do_inspect, 'install': do_install, 'try': do_try}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=DO)
    parser.add_argument('project')
    parser.add_argument('outcome', nargs='?')
    for key in ('address', 'session', 'note'):
        parser.add_argument(f'--{key}')
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--step', type=int)
    for key in ('unreviewed', 'yes', 'pickup', 'handoff', 'dry-run'):
        parser.add_argument(f'--{key}', action='store_true')
    args = parser.parse_args(argv)
    store = Store()
    try:
        DO[args.command](store, store.project(args.project), args)
    except StoreError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

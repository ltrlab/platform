"""What can be checked of a policy before it drives the real arms, on this PC, with no robot.

    python -m robot_platform.training.preflight <project>

It says whether the newest packaged policy fits Minerva (its joints, its cameras), answers at all, and does sensible
things when shown what the robot recorded: above all recordings kept out of its training. It writes what it found
under checks/<project>/, where `status`, `install` and The Kitchen's page read it. Passing says the policy is worth
trying under supervision (docs/operator/LIVE_POLICY_RUN.md), never that it is safe or that it works.
"""

import argparse
import math
import sys
import time

from .store import ROOT, Store, StoreError, iso, read_json, stamp, write_json

CAPTURE = ROOT / 'config/devices/minerva-task-capture.json'
LIMITS = ROOT / 'config/devices/minerva-production-01-joint-limits.json'
LOOK_S = 1.0  # A recording is looked at this often, and each answer is compared over this long.
RECORDINGS = 6  # At most this many are looked at.
# A policy may start a move, or move, this much harder than the hardest the recordings do before it is remarked on.
# A judgement, not a measurement: the receiver's own speed and step limits are what protect the arms.
HARDER = 1.5


def item(title, ok, words):
    return {'title': title, 'ok': ok, 'words': words}


def degrees(radians):
    return f'{math.degrees(radians):.1f}°'


def about(meta):
    """What the description says: the joints, the cameras, and where it learned."""
    from robot_platform.data.lerobot_export import resolve_joints

    wanted, joints = set(resolve_joints('left,right')), set(meta['joints'])
    capture = read_json(CAPTURE) or {}
    width, height = capture['recording_image_size']
    missing = [role for role in meta['camera_roles'] if role not in capture['camera_roles']]
    learned = meta.get('learned_from') or {}
    found = [
        item(
            'Its joints are the ones Helm drives',
            joints == wanted,
            'Both arms and grippers, 14 in all'
            if joints == wanted
            else f'It moves {len(joints)} joints, and Helm runs a policy for both arms and grippers only',
        ),
        item(
            'It sees what the robot records',
            not missing and meta['image_shape_chw'] == [3, height, width],
            f'{len(meta["camera_roles"])} cameras at {width} x {height}'
            if not missing
            else f'Minerva records no {" or ".join(missing)} camera',
        ),
    ]
    real = learned.get('source') == 'robot'
    count = learned.get('demonstrations')
    found.append(
        item(
            'It learned from the robot',
            real,
            f'From {count} recordings made on Minerva'
            if real
            else 'It has only seen the simulation. On the real robot expect it to miss, and to move in ways you do not expect',
        )
    )
    return found


def kept_back(store, project, meta):
    """(recordings to look at, whether the policy never saw them)."""
    dataset = (meta.get('learned_from') or {}).get('dataset')
    provenance = read_json(store.data / 'datasets' / str(dataset) / 'meta/minerva_provenance.json') or {}
    by_source = {f'{path.parent.parent.name}/{path.stem}': path for path in store.episodes(project['name'])}
    held = [by_source[row['source']] for row in provenance.get('held_out', []) if row['source'] in by_source]
    if held:
        return held[-RECORDINGS:], True
    return store.usable(project)[-RECORDINGS:], False


def driven(path, joints, fps):
    """The stretches of a recording a person drove, as its dataset takes them: [(first row, last row)]. A round of
    corrections records the last policy's own moves, its holds and the take-overs too: none of them is what a
    person did. A simulated demonstration is its demonstrator's. A recording the dataset refuses has none."""
    from robot_platform.data import lerobot_export as export

    try:
        plan = export.plan_episode(path, fps, joints=joints)
    except export.ExportError:
        return []
    return [(stretch['first'], stretch['last']) for stretch in plan['stretches'] if stretch['authority'] != 'policy']


def compare(policy, episodes):
    """The policy shown moments of `episodes` (task captures), beside what a person did there (driven): errors and
    how hard it moves, in radians. Nothing it answers is followed: each moment is the recording's."""
    import h5py
    import numpy as np

    fps, joints = 1.0 / policy.action_dt, list(policy.joints)
    ahead = max(1, int(round(LOOK_S * fps)))
    errors, still, jumps, jumps_there, speeds, speeds_there, rows, times = [], [], [], [], [], [], [], []
    for path in episodes:
        spans = driven(path, joints, fps)
        if not spans:
            continue
        with h5py.File(path, 'r') as f:
            recorded = str(f.attrs['minerva_joints']).split(',')
            columns = [recorded.index(name) for name in joints]
            all_telem = f['timestamps/telem'][:]
            all_q = f['observations/qpos'][:][:, columns].astype(float)
            all_actions = f['actions'][:][:, columns].astype(float)
            for first, last in spans:
                telem, q, actions = (values[first : last + 1] for values in (all_telem, all_q, all_actions))
                jumps_there.append(np.abs(actions - q).max(axis=0))
                if len(telem) > 1:
                    step = np.diff(telem)[:, None]
                    speeds_there.append(np.abs(np.diff(actions, axis=0) / np.maximum(step, 1e-3)).max(axis=0))
                at = telem[0]
                while at < telem[-1] - LOOK_S:
                    row = int(np.searchsorted(telem, at))
                    images = {role: f[f'observations/images/{role}'][first + row] for role in policy.camera_roles}
                    started = time.perf_counter()
                    chunk = np.asarray(policy({'q': q[row], 'images': images}), dtype=float)
                    times.append(time.perf_counter() - started)
                    then = telem[row] + np.arange(min(ahead, len(chunk))) / fps
                    there = actions[np.clip(np.searchsorted(telem, then), 0, len(telem) - 1)]
                    errors.append(np.abs(chunk[: len(there)] - there).mean(axis=0))
                    still.append(np.abs(actions[row] - there).mean(axis=0))
                    jumps.append(np.abs(chunk[0] - q[row]))
                    speeds.append(
                        np.abs(np.diff(chunk[: ahead + 1], axis=0) * fps).max(axis=0) if len(chunk) > 1 else 0 * q[row]
                    )
                    rows.append(chunk[: ahead + 1])
                    at += LOOK_S
    if not errors:
        return None
    return {
        'moments': len(errors),
        'error': np.mean(errors, axis=0),
        'still': np.mean(still, axis=0),
        'jump': np.max(jumps, axis=0),
        'jump_there': np.max(jumps_there, axis=0),
        'speed': np.max(speeds, axis=0),
        'speed_there': np.max(speeds_there, axis=0),
        'low': np.min(np.concatenate(rows), axis=0),
        'high': np.max(np.concatenate(rows), axis=0),
        'seconds': float(np.median(times)),
        'joints': joints,
    }


def harder(name, mine, there, unit, joints):
    import numpy as np

    over = [k for k in range(len(joints)) if mine[k] > HARDER * there[k]]
    worst = int(np.argmax(mine))
    if over:
        worst = max(over, key=lambda k: mine[k] / max(there[k], 1e-9))
        words = f'{joints[worst]} would go {degrees(mine[worst])}{unit}; the recordings never pass {degrees(there[worst])}{unit}'
    else:
        words = f'At most {degrees(mine[worst])}{unit}, on {joints[worst]}'
    return item(name, not over, words)


def behaves(seen, unseen):
    """What the comparison says, as checks."""
    import numpy as np

    error, still = float(seen['error'].mean()), float(seen['still'].mean())
    words = (
        f'Over the next second it is {degrees(error)} from what the person did, on average; holding still would be '
        f'{degrees(still)} ({seen["moments"]} moments)'
    )
    found = [
        item(
            'It does what the person did',
            bool(error < still) if unseen else None,
            words
            if unseen
            else words
            + '. It trained on these recordings, so this proves nothing: 10 or more are needed to keep one back',
        )
    ]
    limits = (read_json(LIMITS) or {}).get('joints') or {}
    outside = []
    for k, name in enumerate(seen['joints']):
        if name in limits:
            low, high = limits[name]['min_rad'], limits[name]['max_rad']
            past = max(low - seen['low'][k], seen['high'][k] - high)
            if past > 0:
                outside.append((past, name))
    if not limits:
        found.append(item("It stays inside the joints' limits", None, 'The limits file could not be read'))
    else:
        past, name = max(outside, default=(0, ''))
        words = (
            f'{name} would go {degrees(past)} past its end of travel'
            if outside
            else 'Every move it made was inside them'
        )
        found.append(item("It stays inside the joints' limits", not outside, words))
    found.append(harder('It starts gently', seen['jump'], seen['jump_there'], '', seen['joints']))
    found.append(
        harder('It moves no faster than people did', seen['speed'], seen['speed_there'], ' a second', seen['joints'])
    )
    milliseconds = 1000 * seen['seconds']
    ok = bool(np.isfinite(milliseconds) and milliseconds < 500)
    found.append(
        item('It answers in time', ok, f'{milliseconds:.0f} ms on this PC. Minerva is slower: watch it in Helm')
    )
    return found


def preflight(store, project, *, load=None):
    """The newest packaged policy's checks: {'when', 'title', 'policy', 'ok', 'items'}."""
    packaged = store.packaged(project['name'])
    if not packaged:
        raise StoreError('There is no packaged policy yet')
    policy = packaged[0]
    items = about(policy['meta'])
    try:
        if load is None:
            from robot_platform.data.lerobot_policy import ExportedPolicy as load
        loaded = load(policy['path'])
        items.append(item('It loads and answers', True, f'{policy["path"].name} loaded here'))
    except Exception as exc:  # noqa: BLE001 - a policy that does not load is the finding.
        loaded = None
        items.append(item('It loads and answers', False, f'{type(exc).__name__}: {exc}'[:300]))
    episodes, unseen = kept_back(store, project, policy['meta'])
    if loaded is not None and episodes:
        seen = compare(loaded, episodes)
        if seen is not None:
            items += behaves(seen, unseen)
    elif not episodes:
        items.append(item('It does what the person did', None, 'There are no recordings here to show it'))
    return {
        'when': iso(),
        'title': f'{policy["path"].name}, before a live run',
        'policy': f'{policy["run"]}@{policy["step"]}',
        'ok': all(entry['ok'] is not False for entry in items),
        'items': items,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('project')
    args = parser.parse_args(argv)
    store = Store()
    try:
        project = store.project(args.project)
        result = preflight(store, project)
    except StoreError as exc:
        print(exc, file=sys.stderr)
        return 1
    write_json(store.data / 'checks' / project['name'] / f'{stamp()}.json', result)
    print(result['title'])
    for entry in result['items']:
        mark = {True: '[x]', False: '[!]', None: '[ ]'}[entry['ok']]
        print(f'  {mark} {entry["title"]}: {entry["words"]}')
    print('Nothing stops a supervised try.' if result['ok'] else 'Read what is marked [!] before trying it.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

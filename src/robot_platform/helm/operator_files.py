"""Helm on Minerva: the operator's saved files kept beside the release, never in it.

Helm saves three files that sit beside the profiles in this repository: the joint limits (Limits tab), the servo
calibration (Tune tab) and the leader ranges (Leaders tab). On Minerva, Helm runs from a verified release, which must
not change (ops.release.verify_tree: a changed file stops every session from starting), so `helm --operator-files DIR`
reads and saves them in DIR instead. The arms' mechanical reference is kept there too, as
`<asset>-arms-reference.json` (control.joint_calibration.operator_reference): a copy of the profile's, until Joint zero
records a new revision (helm.joint_zero).

Each start reconciles DIR with the release it runs (prepare):
- a file DIR lacks is copied from the release;
- a release whose copy differs from the one DIR's file started from replaces it, as a deploy did on the operator PC:
  a committed change takes effect. If the operator had saved over the old copy, that save is moved to DIR/replaced/
  first, never lost, and a notice says where;
- otherwise DIR's copy, the operator's last save, stands.
DIR/operator-files.json records which release copy each file started from.

Copies are compared as text whatever their line endings: a release built from a Windows checkout writes CRLF, one built
from another LF, and on 2026-12-21 a release that changed only that took the place of the joint limits saved on
Minerva (re-swept right J4 and J5), as a new copy would; the save was kept aside and put back. The record keeps the
LF form's SHA-256; one an earlier Helm wrote, of either form, still matches.
"""

import hashlib
import json
import os
from pathlib import Path
import time

REGISTRY = 'operator-files.json'


def operator_files(profile_path, asset_id, teleop_path=None):
    """{file name: the copy beside the profiles} of the joint limits, servo calibration, arms' reference and (with a
    teleop profile) leader ranges."""
    from robot_platform.control.joint_calibration import arms_reference_name

    profile_path = Path(profile_path).resolve()
    files = {name: profile_path.parent / name for name in (f'{asset_id}-joint-limits.json', f'{asset_id}-servo.json')}
    reference = json.loads(profile_path.read_text(encoding='utf-8'))['reference']
    files[arms_reference_name(asset_id)] = (profile_path.parent / reference).resolve()
    if teleop_path is not None:
        teleop_path = Path(teleop_path).resolve()
        ranges = json.loads(teleop_path.read_text(encoding='utf-8')).get('leader_ranges')
        if ranges:
            files[Path(ranges).name] = (teleop_path.parent / ranges).resolve()
    return files


def _sha(path):
    """A file's text digests whatever its line endings: {'lf': the LF form's SHA-256, 'any': that of its bytes, its LF
    form and its CRLF form}, or None for a missing file."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    lf = data.replace(b'\r\n', b'\n')
    digest = {'lf': hashlib.sha256(lf).hexdigest()}
    digest['any'] = {
        digest['lf'],
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest(),
    }
    return digest


def _is(digest, recorded):
    """Whether a file (_sha) is the recorded copy, in any line endings."""
    return digest is not None and recorded is not None and recorded in digest['any']


def _write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def prepare(files, directory, *, clock=time.time):
    """Reconcile `directory` with the release's copies (`files`, as operator_files gives them); returns a notice
    ({'file', 'kind': 'updated' | 'replaced', 'message', 'kept'}) for each file it changed."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        registry = json.loads((directory / REGISTRY).read_text(encoding='utf-8'))
    except FileNotFoundError:
        registry = {}
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(clock()))
    notices = []
    for name, source in files.items():
        state = directory / name
        release, mine = _sha(source), _sha(state)
        entry = registry.get(name)
        recorded = (entry or {}).get('release_sha256')
        if mine is None:
            if release is not None:
                _write(state, Path(source).read_bytes())
        elif entry is None or release is None or _is(release, recorded):
            # Placed here by hand (a migration), dropped from the release, or the release did not change it (line
            # endings aside): the operator's copy stands.
            if entry is not None and (release is None or recorded == release['lf']):
                continue
        elif _is(mine, recorded):
            _write(state, Path(source).read_bytes())  # Never saved over: the release's new copy takes its place.
            notices.append(
                {'file': name, 'kind': 'updated', 'kept': None, 'message': f'{name}: updated from the release'}
            )
        elif mine['lf'] != release['lf']:
            kept = directory / 'replaced' / f'{stamp}-{name}'
            kept.parent.mkdir(exist_ok=True)
            os.replace(state, kept)
            _write(state, Path(source).read_bytes())
            notices.append(
                {
                    'file': name,
                    'kind': 'replaced',
                    'kept': str(kept),
                    'message': f'{name}: the release brought a new copy; the one saved on Minerva before is '
                    f'kept at {kept}',
                }
            )
        registry[name] = {'release_sha256': release['lf'] if release else None}
    _write(directory / REGISTRY, (json.dumps(registry, indent=1, sort_keys=True) + '\n').encode())
    return notices

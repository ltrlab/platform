"""Build the GELLO bridge's download for another operator computer, and publish it as a release on the forge.

    python scripts/release_gello_bridge.py --version 1.0.0 --package build/gello-bridge/gello-bridge-<commit>.zip
    python scripts/release_gello_bridge.py --version 1.0.0 --package ... --publish

The package is the one `python -m robot_platform.ops.helm_robot bridge` makes from a commit. The download holds it beside
its own installer, a double-click starter and a README. Publishing tags the package's commit, which the forge must have
already: this pushes no code. It signs in to the forge as git does here (`git credential`), or with FORGE_TOKEN."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / 'scripts' / 'gello_bridge_release'
STARTER, README = 'Install GELLO bridge.bat', 'README.txt'
INSTALLER = 'scripts/install_gello_bridge.ps1'
HOST, REPOSITORY = 'code.ltr.dev', 'ltrlabs/platform'
STAMP = (2026, 1, 1, 0, 0, 0)  # The same bytes from the same commit, as the package itself.


def read_package(path):
    """(commit, its installer's bytes) of a bridge package, every file checked against its manifest."""
    with zipfile.ZipFile(path) as package:
        manifest = json.loads(package.read('gello-bridge.json'))
        commit = manifest.get('commit', '')
        if manifest.get('kind') != 'gello_bridge_package' or not re.fullmatch('[0-9a-f]{40}', commit):
            raise ValueError(f'{path} is not a GELLO bridge package')
        if set(package.namelist()) != {*manifest['files'], 'gello-bridge.json'}:
            raise ValueError(f'{path} holds other files than its manifest lists')
        for name, digest in manifest['files'].items():
            if hashlib.sha256(package.read(name)).hexdigest() != digest:
                raise ValueError(f'{path}: {name} differs from its manifest')
        return commit, package.read(INSTALLER)


def build(package, version, out):
    """[the download, its checksums]: what a release holds."""
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise ValueError('A version is like 1.0.0')
    package, out = Path(package), Path(out)
    commit, installer = read_package(package)
    out.mkdir(parents=True, exist_ok=True)
    stem = f'gello-bridge-v{version}-windows'
    readme = (PARTS / README).read_text(encoding='utf-8').replace('{version}', version).replace('{commit}', commit[:10])
    windows = {STARTER: (PARTS / STARTER).read_text(encoding='utf-8'), README: readme}
    files = {name: '\r\n'.join(text.splitlines()).encode() + b'\r\n' for name, text in windows.items()}
    files[Path(INSTALLER).name] = installer
    files[f'gello-bridge-{commit[:10]}.zip'] = package.read_bytes()
    download = out / f'{stem}.zip'
    with zipfile.ZipFile(download, 'w') as bundle:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(f'{stem}/{name}', date_time=STAMP)
            entry.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(entry, data)
    sums = out / 'SHA256SUMS.txt'
    sums.write_text(
        f'{hashlib.sha256(download.read_bytes()).hexdigest()}  {download.name}\n', encoding='ascii', newline='\n'
    )
    return commit, [download, sums]


# -- the forge ---------------------------------------------------------------------------------------------------------


def _sign_in():
    token = os.environ.get('FORGE_TOKEN')
    if token:
        return f'token {token.strip()}'
    asked = f'protocol=https\nhost={HOST}\n\n'
    said = subprocess.run(['git', 'credential', 'fill'], input=asked, text=True, capture_output=True, check=True).stdout
    kept = dict(line.split('=', 1) for line in said.splitlines() if '=' in line)
    if not kept.get('username') or not kept.get('password'):
        raise RuntimeError(f'git has no login for {HOST}: push there once, or set FORGE_TOKEN')
    return 'Basic ' + base64.b64encode(f'{kept["username"]}:{kept["password"]}'.encode()).decode()


def _ask(method, path, auth, body=None, kind='application/json'):
    headers = {'Authorization': auth, 'Accept': 'application/json', **({'Content-Type': kind} if body else {})}
    url = f'https://{HOST}/api/v1/repos/{REPOSITORY}{path}'
    with urllib.request.urlopen(urllib.request.Request(url, body, headers, method=method), timeout=120) as answer:
        data = answer.read()
    return json.loads(data) if data else {}


def publish(version, commit, files, notes):
    """A new release with these files: its page. One that is there already is never changed: make a newer version."""
    auth, tag = _sign_in(), f'gello-bridge-v{version}'
    _ask('GET', f'/git/commits/{commit}?stat=false&files=false', auth)  # The forge has it, or this says so.
    try:
        there = _ask('GET', f'/releases/tags/{urllib.parse.quote(tag, safe="")}', auth)
        raise RuntimeError(f'{tag} is published already: {there.get("html_url")}')
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    asked = {
        'tag_name': tag,
        'target_commitish': commit,
        'name': f'GELLO bridge {version}',
        'body': notes,
        'draft': True,
    }
    release = _ask('POST', '/releases', auth, json.dumps(asked).encode())
    for path in files:  # A draft until every file is there, so nobody finds half a release.
        edge = f'gello-{os.urandom(8).hex()}'
        head = f'--{edge}\r\nContent-Disposition: form-data; name="attachment"; filename="{path.name}"\r\n'
        body = (
            f'{head}Content-Type: application/octet-stream\r\n\r\n'.encode()
            + path.read_bytes()
            + f'\r\n--{edge}--\r\n'.encode()
        )
        name = urllib.parse.quote(path.name)
        _ask(
            'POST', f'/releases/{release["id"]}/assets?name={name}', auth, body, f'multipart/form-data; boundary={edge}'
        )
    return _ask('PATCH', f'/releases/{release["id"]}', auth, json.dumps({'draft': False}).encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', required=True, help='Like 1.0.0')
    parser.add_argument('--package', type=Path, required=True, help='build/gello-bridge/gello-bridge-<commit>.zip')
    parser.add_argument('--out', type=Path, default=ROOT / 'build' / 'gello-bridge-release')
    parser.add_argument('--notes', type=Path, help="The release page's words, in Markdown")
    parser.add_argument('--publish', action='store_true', help='Publish it on the forge')
    args = parser.parse_args(argv)
    commit, files = build(args.package, args.version, args.out)
    for path in files:
        print(f'{path}  {path.stat().st_size:,} bytes')
    if args.publish:
        if args.notes is None:
            parser.error('--publish needs --notes')
        release = publish(args.version, commit, files, args.notes.read_text(encoding='utf-8'))
        print(release.get('html_url'), [each['name'] for each in release.get('assets') or ()])
    return 0


if __name__ == '__main__':
    sys.exit(main())

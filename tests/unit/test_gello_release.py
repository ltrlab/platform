"""The GELLO bridge's download for another computer (scripts/release_gello_bridge.py): what is in it, and what stops it."""

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMIT = 'ab' * 20


@pytest.fixture(scope='module')
def release():
    spec = importlib.util.spec_from_file_location('release_gello_bridge', ROOT / 'scripts/release_gello_bridge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(tmp_path, *, files=None, kind='gello_bridge_package', **extra):
    files = files or {'scripts/install_gello_bridge.ps1': b'param()\n', 'src/robot_platform/__init__.py': b''}
    listed = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    path = tmp_path / 'package.zip'
    with zipfile.ZipFile(path, 'w') as bundle:
        for name, data in {**files, **extra.get('also', {})}.items():
            bundle.writestr(name, extra.get('changed', {}).get(name, data))
        bundle.writestr('gello-bridge.json', json.dumps({'kind': kind, 'commit': COMMIT, 'files': listed}))
    return path


def test_the_download_holds_the_package_its_own_installer_a_starter_and_the_readme(release, tmp_path):
    made = package(tmp_path)
    commit, (download, sums) = release.build(made, '1.2.3', tmp_path / 'out')
    assert commit == COMMIT and download.name == 'gello-bridge-v1.2.3-windows.zip'
    with zipfile.ZipFile(download) as bundle:
        held = {name.partition('/')[2]: bundle.read(name) for name in bundle.namelist()}
    assert set(held) == {
        'Install GELLO bridge.bat',
        'README.txt',
        'install_gello_bridge.ps1',
        f'gello-bridge-{COMMIT[:10]}.zip',
    }
    assert (
        held[f'gello-bridge-{COMMIT[:10]}.zip'] == made.read_bytes()
        and held['install_gello_bridge.ps1'] == b'param()\n'
    )
    starter, readme = held['Install GELLO bridge.bat'], held['README.txt'].decode()
    assert starter.count(b'\n') == starter.count(b'\r\n')  # cmd.exe loses its place in a file with bare newlines.
    assert '1.2.3' in readme and COMMIT[:10] in readme and '{' not in readme and 'ONE COMPUTER AT A TIME' in readme
    assert sums.read_text() == f'{hashlib.sha256(download.read_bytes()).hexdigest()}  {download.name}\n'
    first = download.read_bytes()
    release.build(made, '1.2.3', tmp_path / 'out')
    assert download.read_bytes() == first  # The same commit gives the same download.


@pytest.mark.parametrize(
    ('change', 'words'),
    [
        ({'kind': 'something'}, 'not a GELLO bridge package'),
        ({'also': {'extra.py': b'x'}}, 'other files than its manifest'),
        ({'changed': {'src/robot_platform/__init__.py': b'x'}}, 'differs from its manifest'),
    ],
)
def test_a_package_that_is_not_as_its_manifest_says_makes_no_download(release, tmp_path, change, words):
    with pytest.raises(ValueError, match=words):
        release.build(package(tmp_path, **change), '1.0.0', tmp_path / 'out')
    with pytest.raises(ValueError, match='like 1.0.0'):
        release.build(package(tmp_path), 'v1', tmp_path / 'out')

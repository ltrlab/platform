"""A successful pytest process cannot turn missing required evidence into a pass."""

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('aizee_dev_gate', ROOT / 'scripts/dev.py')
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


@pytest.mark.parametrize('marker', ['skip', 'xfail'])
def test_successful_pytest_with_missing_evidence_fails_required_gate(tmp_path, marker):
    case = '<testcase name="release"><skipped type="pytest.' + marker + '"/></testcase>'
    path = tmp_path / 'tests.xml'
    path.write_text('<testsuites><testsuite>' + case + '</testsuite></testsuites>')
    with pytest.raises(RuntimeError, match='must execute every test'):
        dev.required_test_results(path)


def test_empty_required_suite_is_not_evidence(tmp_path):
    path = tmp_path / 'tests.xml'
    path.write_text('<testsuites/>')
    with pytest.raises(RuntimeError, match='must execute every test'):
        dev.required_test_results(path)


def test_required_suite_counts_executed_cases(tmp_path):
    path = tmp_path / 'tests.xml'
    path.write_text('<testsuites><testsuite><testcase name="release"/></testsuite></testsuites>')
    assert dev.required_test_results(path) == {'collected': 1, 'skipped': []}


def test_both_phases_count_and_a_skip_in_either_fails(tmp_path):
    def junit(name, body):
        path = tmp_path / name
        path.write_text(f'<testsuites><testsuite>{body}</testsuite></testsuites>', encoding='utf-8')
        return path

    parallel, serial = junit('p.xml', '<testcase name="a"/><testcase name="b"/>'), junit('s.xml', '')
    assert dev.required_test_results([parallel, serial]) == {'collected': 2, 'skipped': []}  # No serial test: fine.
    skipped = junit('k.xml', '<testcase name="c"><skipped message="x"/></testcase>')
    with pytest.raises(RuntimeError, match='skipped'):
        dev.required_test_results([parallel, skipped])


def test_the_parallel_phase_uses_half_the_cpus_up_to_six_unless_told(monkeypatch):
    monkeypatch.delenv('ROBOT_GATE_WORKERS', raising=False)
    monkeypatch.setattr(dev.os, 'cpu_count', lambda: 22)
    assert dev.workers(['t'] * 100) == 6 and dev.workers(['t'] * 3) == 3
    monkeypatch.setattr(dev.os, 'cpu_count', lambda: 8)
    assert dev.workers(['t'] * 100) == 4
    monkeypatch.setenv('ROBOT_GATE_WORKERS', '9')
    assert dev.workers(['t'] * 100) == 9


def test_the_parallel_phase_runs_one_blas_thread_per_worker_and_stops_at_a_crash(tmp_path):
    # 11 workers with a BLAS pool each reached Windows' commit limit, and xdist's replacement for the worker that
    # crashed then broke its scheduler (2026-11-01). The serial phase keeps the environment it was given.
    calls = []
    (tmp_path / 'tests.xml').write_text(
        '<testsuites><testsuite><testcase name="a"/></testsuite></testsuites>', encoding='utf-8'
    )
    (tmp_path / 'tests-serial.xml').write_text('<testsuites><testsuite/></testsuites>', encoding='utf-8')
    dev.run_tests(
        lambda args, env, ok: calls.append((list(map(str, args)), env)),
        {'KEEP': '1'},
        tmp_path,
        ['tests/unit/test_x.py'],
        None,
    )
    (parallel, parallel_env), (serial, serial_env) = calls
    assert parallel[parallel.index('--max-worker-restart') + 1] == '0'
    assert parallel_env == {
        'KEEP': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'ROBOT_GATE_SERIAL_FILES': str(tmp_path / 'serial-files.json'),
    } and serial_env == {'KEEP': '1'}
    assert '-n' not in serial and '--no-loadscope-reorder' in parallel
    assert serial[-1] == 'tests/unit/test_x.py'  # No record of the serial tests: every file given, as before.


def test_the_serial_marker_is_registered_for_strict_markers():
    assert 'serial:' in (ROOT / 'pyproject.toml').read_text(encoding='utf-8')


def test_the_parallel_phase_keeps_each_file_on_one_worker(tmp_path):
    # tests/conftest.py groups each file's tests; xdist's workers apply the groups, so a grouping that only the
    # controller saw split a file's dependent tests across workers (a skip, 2026-10-30).
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tmp_path / 'pytest.ini').write_text('[pytest]\n', encoding='utf-8')
    (tests / 'conftest.py').write_bytes((ROOT / 'tests' / 'conftest.py').read_bytes())
    for name in ('test_a.py', 'test_b.py'):
        (tests / name).write_text(''.join(f'def test_{i}():\n    pass\n' for i in range(4)), encoding='utf-8')
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-v', '-p', 'no:cacheprovider', '-n', '2', '--dist', 'loadgroup', 'tests'],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    ran = re.findall(r'\[(gw\d+)\].*PASSED (tests/test_\w\.py)::test_\d@(\S+)', result.stdout)
    assert len(ran) == 8 and all(path == group for _, path, group in ran), result.stdout
    assert all(
        len({worker for worker, path, _ in ran if path == name}) == 1 for name in ('tests/test_a.py', 'tests/test_b.py')
    ), result.stdout


def test_release_preflight_refuses_an_empty_checkout_before_native_build(tmp_path):
    # Exercise the real release validator in a subprocess, with an isolated empty target.
    script = (
        'from robot_platform.ops import release; '
        f'release.ROOT = __import__("pathlib").Path({str(tmp_path)!r}); '
        'release.check_binaries({"bin/guarded_controller": release.ROOT / "missing"}, release.ROOT)'
    )
    for folder in ('rust/control_core', 'rust/collision'):
        source = tmp_path / folder / 'lib.rs'
        source.parent.mkdir(parents=True)
        source.write_text('// source')
    import subprocess

    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'missing or not an AArch64 build' in result.stderr


def test_qualified_reference_bytes_survive_both_git_checkout_policies(tmp_path):
    """A fresh checkout must still satisfy the recorded calibration checksum."""
    relative = Path('config/devices/minerva-reference-20261009.json')
    expected = json.loads(
        (ROOT / 'config/devices/minerva-production-01-joint-limits.json').read_text(encoding='utf-8')
    )['reference_sha256']
    repository = tmp_path / 'repository'
    target = repository / relative
    target.parent.mkdir(parents=True)
    target.write_bytes((ROOT / relative).read_bytes())
    (repository / '.gitattributes').write_bytes((ROOT / '.gitattributes').read_bytes())

    def git(*args):
        subprocess.run(['git', '-C', str(repository), *args], check=True, capture_output=True)

    git('init', '--quiet')
    git('-c', 'core.autocrlf=true', 'add', '.gitattributes', relative.as_posix())
    for policy in ('true', 'false'):
        checkout = tmp_path / ('checkout-' + policy)
        checkout.mkdir()
        git('-c', 'core.autocrlf=' + policy, 'checkout-index', '--all', '--prefix=' + checkout.as_posix() + '/')
        assert hashlib.sha256((checkout / relative).read_bytes()).hexdigest() == expected


# -- the quick lane ----------------------------------------------------------------------------------------------


def test_the_quick_lane_refuses_the_motion_contract_and_the_locks():
    for path in (
        'rust/control_core/src/lib.rs',
        'src/robot_platform/control/approach.py',
        'src/robot_platform/control/collision_envelope.py',
        'src/robot_platform/control/guarded_config.py',
        'src/robot_platform/teleop/guarded_lifecycle.py',
        'requirements/dev.lock',
        'pyproject.toml',
    ):
        assert path.startswith(dev.MOTION_CONTRACT), path
    for path in (
        'src/robot_platform/teleop/grip_feedback.py',
        'src/robot_platform/helm/static/helm.js',
        'src/robot_platform/helm/teleop.py',
        'docs/DEVELOPMENT.md',
    ):
        assert not path.startswith(dev.MOTION_CONTRACT), path


def test_the_quick_lane_runs_the_tests_a_change_touches_or_the_ones_named():
    assert dev.module_name('src/robot_platform/teleop/grip_feedback.py') == 'robot_platform.teleop.grip_feedback'
    assert dev.module_name('src/robot_platform/helm/__init__.py') == 'robot_platform.helm'
    found = dev.select_tests(['src/robot_platform/teleop/grip_feedback.py'])
    assert 'tests/unit/test_grip_feedback.py' in found and 'tests/contract/test_collision_envelope.py' not in found
    assert set(found) <= set(dev.CORE)
    assert dev.select_tests(['docs/DEVELOPMENT.md']) == []
    assert dev.select_tests(['src/robot_platform/helm/static/grip.js']) == ['tests/unit/test_browser_scripts.py']
    assert 'tests/unit/test_gate_time_study.py' in dev.select_tests(['scripts/gate_time_study.py'])
    # Named: just those, with every changed test and, for a changed page, the page checks.
    assert dev.select_tests(
        [
            'src/robot_platform/helm/teleop.py',
            'src/robot_platform/helm/static/helm.js',
            'tests/unit/test_grip_feedback.py',
        ],
        ['tests/unit/test_helm_teleop.py'],
    ) == ['tests/unit/test_browser_scripts.py', 'tests/unit/test_grip_feedback.py', 'tests/unit/test_helm_teleop.py']


def test_the_quick_lane_compares_with_the_last_passing_check(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, 'ROOT', tmp_path)
    assert dev.last_passed_commit() is None
    for name, gate, passed, commit in (
        ('20261024T010000Z-a', 'offline-control', True, 'older'),
        ('20261024T020000Z-b', 'offline-control', True, 'latest'),
        ('20261024T030000Z-c', 'offline-control', False, 'failed'),
    ):
        folder = tmp_path / 'build/dev-check' / name
        folder.mkdir(parents=True)
        (folder / 'report.json').write_text(
            json.dumps({'gate': gate, 'passed': passed, 'source_before': {'commit': commit}})
        )
    assert dev.last_passed_commit() == 'latest'


spec_conftest = importlib.util.spec_from_file_location('aizee_gate_conftest', ROOT / 'tests' / 'conftest.py')
conftest = importlib.util.module_from_spec(spec_conftest)
spec_conftest.loader.exec_module(conftest)


class Item:
    def __init__(self, nodeid, serial=False):
        self.nodeid, self.serial = nodeid, serial

    def get_closest_marker(self, name):
        return object() if name == 'serial' and self.serial else None


def test_the_heaviest_units_go_out_first_each_file_in_its_own_order():
    # xdist sorted the units by their number of tests, so the 12 one-test rehearsal units (340 s) and the 131 s
    # demonstrator test went out last while the other workers idled (2026-12-14).
    items = [
        Item('tests/unit/test_light.py::test_1'),
        Item('tests/unit/test_light.py::test_2'),
        Item('tests/unit/test_heavy.py::test_b'),
        Item('tests/unit/test_heavy.py::test_a'),
        Item('tests/contract/test_rehearsal.py::test_sweep[1]'),
        Item('tests/contract/test_rehearsal.py::test_sweep[2]'),
        Item('tests/unit/test_new.py::test_1'),
    ]
    durations = {
        'tests/unit/test_light.py': 1.0,
        'tests/unit/test_heavy.py': 100.0,
        'tests/contract/test_rehearsal.py::test_sweep[1]': 10.0,
        'tests/contract/test_rehearsal.py::test_sweep[2]': 50.0,
    }
    order = [item.nodeid for item in conftest.heaviest_first(items, durations)]
    assert order == [
        'tests/unit/test_heavy.py::test_b',  # A file's tests stay together, in their own order.
        'tests/unit/test_heavy.py::test_a',
        'tests/contract/test_rehearsal.py::test_sweep[2]',  # A split file's tests go out one by one.
        'tests/unit/test_new.py::test_1',  # Not in the table: the median, 30 s.
        'tests/contract/test_rehearsal.py::test_sweep[1]',
        'tests/unit/test_light.py::test_1',
        'tests/unit/test_light.py::test_2',
    ]
    assert [item.nodeid for item in conftest.heaviest_first(items, {})] == [item.nodeid for item in items]


def test_the_parallel_phase_records_which_files_hold_the_serial_tests(tmp_path, monkeypatch):
    target = tmp_path / 'serial-files.json'
    items = [Item('tests/a.py::t1'), Item('tests/b.py::t2', serial=True), Item('tests/b.py::t3', serial=True)]
    monkeypatch.delenv(conftest.SERIAL_FILES_ENV, raising=False)
    conftest.record_serial_files(items)
    assert not target.exists()  # Only in the gate, which names the file.
    monkeypatch.setenv(conftest.SERIAL_FILES_ENV, str(target))
    monkeypatch.setenv('PYTEST_XDIST_WORKER', 'gw1')
    conftest.record_serial_files(items)
    assert not target.exists()  # One worker writes it.
    monkeypatch.setenv('PYTEST_XDIST_WORKER', 'gw0')
    conftest.record_serial_files(items)
    assert json.loads(target.read_text(encoding='utf-8')) == {'files': ['tests/b.py'], 'tests': 2}


def serial_run(tmp_path, record, ran):
    """run_tests with a parallel phase that leaves `record` (None: none) and a serial phase that runs `ran` tests."""
    calls = []
    cases = '<testcase name="a"/>'

    def run(args, env, ok):
        args = list(map(str, args))
        calls.append(args)
        if '-n' in args:
            (tmp_path / 'tests.xml').write_text(f'<testsuites><testsuite>{cases}</testsuite></testsuites>', 'utf-8')
            if record is not None:
                (tmp_path / 'serial-files.json').write_text(json.dumps(record), encoding='utf-8')
        else:
            rows = '<testcase name="s"/>' * ran
            (tmp_path / 'tests-serial.xml').write_text(
                f'<testsuites><testsuite>{rows}</testsuite></testsuites>', 'utf-8'
            )

    tests = ['tests/unit/test_x.py', 'tests/contract']
    return calls, (lambda: dev.run_tests(run, {}, tmp_path, tests, None))


def test_the_serial_phase_collects_only_the_files_holding_serial_tests_and_runs_them_all(tmp_path):
    calls, go = serial_run(tmp_path, {'files': ['tests/contract/test_s.py'], 'tests': 2}, ran=2)
    assert go()['collected'] == 3
    serial = calls[1]
    assert serial[serial.index('serial') + 1 :] == [
        '--basetemp',
        str(tmp_path / 'pytest-serial'),
        '--junitxml',
        str(tmp_path / 'tests-serial.xml'),
        'tests/contract/test_s.py',
    ]


def test_a_serial_phase_that_ran_other_than_it_was_told_fails_the_gate(tmp_path):
    _, go = serial_run(tmp_path, {'files': ['tests/contract/test_s.py'], 'tests': 3}, ran=2)
    with pytest.raises(RuntimeError, match='ran 2 tests where the parallel phase found 3'):
        go()


def test_with_no_serial_test_the_serial_phase_does_not_run(tmp_path):
    calls, go = serial_run(tmp_path, {'files': [], 'tests': 0}, ran=0)
    assert go()['collected'] == 1 and len(calls) == 1


def test_a_serial_record_naming_other_files_or_malformed_fails_the_gate(tmp_path):
    _, go = serial_run(tmp_path, {'files': ['tests/elsewhere/test_s.py'], 'tests': 1}, ran=1)
    with pytest.raises(RuntimeError, match='was not given'):
        go()
    _, go = serial_run(tmp_path, {'files': ['tests/contract/test_s.py'], 'tests': 0}, ran=0)
    with pytest.raises(RuntimeError, match='malformed'):
        go()


def test_xdist_runs_the_heaviest_file_first_and_the_serial_record_is_written(tmp_path):
    # The real conftest, xdist and its loadgroup scheduler with its reorder off, as the gate runs them: one worker
    # takes the units in the order handed out.
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tmp_path / 'pytest.ini').write_text('[pytest]\nmarkers =\n    serial: alone\n', encoding='utf-8')
    (tests / 'conftest.py').write_bytes((ROOT / 'tests' / 'conftest.py').read_bytes())
    (tests / 'gate_durations.json').write_text(
        json.dumps({'units': {'tests/test_a.py': 1.0, 'tests/test_b.py': 9.0}}), encoding='utf-8'
    )
    for name in ('test_a.py', 'test_b.py'):
        (tests / name).write_text(''.join(f'def test_{i}():\n    pass\n' for i in range(3)), encoding='utf-8')
    (tests / 'test_s.py').write_text(
        'import pytest\n\n@pytest.mark.serial\ndef test_alone():\n    pass\n', encoding='utf-8'
    )
    record = tmp_path / 'serial-files.json'
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            '-v',
            '-p',
            'no:cacheprovider',
            '-n',
            '1',
            '--dist',
            'loadgroup',
            '--no-loadscope-reorder',
            '-m',
            'not serial',
            'tests',
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, 'ROBOT_GATE_SERIAL_FILES': str(record)},
        check=False,
    )
    ran = re.findall(r'PASSED (tests/test_\w)\.py', result.stdout)
    assert ran == ['tests/test_b'] * 3 + ['tests/test_a'] * 3, result.stdout
    assert json.loads(record.read_text(encoding='utf-8')) == {'files': ['tests/test_s.py'], 'tests': 1}

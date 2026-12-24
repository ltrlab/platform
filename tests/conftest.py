"""The gate's parallel phase (scripts/dev.py run_tests: pytest-xdist with --dist loadgroup): each test file stays on one
worker, in order, as in a single process (some tests need the one before them, others share a module's fixtures),
except SPLIT's files, whose tests are independent and long enough to spread across the workers.

The heaviest work goes out first (heaviest_first, by gate_durations.json; run_tests turns off xdist's own reorder),
and the parallel phase writes down which files hold the serial tests, so the serial phase collects only those."""

import ctypes
import json
import os
from pathlib import Path
import statistics
import sys

import pytest

# Files whose tests may run on any worker, in any order: each sets up its own receiver and simulation. Add a file only
# after checking it has no module-scoped fixture and no test that relies on another.
SPLIT = {'tests/contract/test_rehearsal.py'}

# Each test file's seconds, and each SPLIT test's, from a passing gate run's reports (python scripts/gate_time_study.py
# --durations RUN). xdist hands its units of work out in the order they come: by default it sorts them by their number
# of tests, which sent the 12 one-test rehearsal units (340 s) and the 131 s demonstrator test out last while the other
# workers sat idle (2026-12-14). Out of date, it still orders well: the heavy files stay heavy.
DURATIONS = Path(__file__).with_name('gate_durations.json')
# The parallel phase writes the files holding serial tests here (scripts/dev.py run_tests), with how many there are.
SERIAL_FILES_ENV = 'ROBOT_GATE_SERIAL_FILES'

# Where glibc is the allocator; elsewhere nothing needs asking.
TRIM_HEAP = getattr(ctypes.CDLL(None), 'malloc_trim', None) if sys.platform.startswith('linux') else None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol():
    # Tests build and drop scenes and models by the gigabyte, and glibc keeps what is freed for reuse. With 1.5 GB live,
    # each of two workers held 9-10 GB free on a 16 GB CI runner, whose service stops the job at one out-of-memory kill
    # (2026-11-07); malloc_trim took them to 1.4 GB.
    result = yield
    if TRIM_HEAP is not None:
        TRIM_HEAP(0)
    return result


@pytest.hookimpl(tryfirst=True)  # Before xdist's own hook, which turns each test's group mark into its group.
def pytest_collection_modifyitems(config, items):
    # The workers collect, and see the controller's --dist loadgroup as option.loadgroup: their option.dist is 'no'.
    # Read from option.dist, the groups never took, and a file's dependent tests split across workers (2026-10-30).
    if not getattr(config.option, 'loadgroup', False):
        return
    record_serial_files(items)
    for item in items:
        path = item.nodeid.split('::')[0]
        if path not in SPLIT:
            item.add_marker(pytest.mark.xdist_group(path))
    items[:] = heaviest_first(items, load_durations())


def unit_of(nodeid):
    """The unit of work xdist hands out: a file, or one test of a SPLIT file."""
    path = nodeid.split('::')[0]
    return nodeid if path in SPLIT else path


def load_durations(path=DURATIONS):
    try:
        table = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {str(k): float(v) for k, v in (table.get('units') or {}).items() if isinstance(v, (int, float))}


def heaviest_first(items, durations):
    """`items` with their units of work heaviest first, each unit's tests in their own order. Every worker collects
    the same table and sorts the same way, so xdist's check that they collected alike still holds. A unit the table
    does not know (a new file) counts as a typical one: the table's median."""
    typical = statistics.median(durations.values()) if durations else 0.0
    first = {}
    for index, item in enumerate(items):
        unit = unit_of(item.nodeid)
        if unit not in first:
            first[unit] = (-durations.get(unit, typical), index)
    return sorted(items, key=lambda item: first[unit_of(item.nodeid)])


def record_serial_files(items):
    """In the gate's parallel phase (one worker writes it), the files holding tests marked serial and how many: the
    serial phase then collects those files alone, and checks it ran exactly that many."""
    target = os.environ.get(SERIAL_FILES_ENV)
    if not target or os.environ.get('PYTEST_XDIST_WORKER', 'gw0') != 'gw0':
        return
    serial = [item.nodeid for item in items if item.get_closest_marker('serial') is not None]
    files = sorted({nodeid.split('::')[0] for nodeid in serial})
    temporary = Path(target).with_name(Path(target).name + '.tmp')
    temporary.write_text(json.dumps({'files': files, 'tests': len(serial)}, indent=1) + '\n', encoding='utf-8')
    os.replace(temporary, target)

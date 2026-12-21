"""Helm on Minerva: a login and one device in control (stopping always allowed), the robot connection that counts as
wired, Check's tether item, and teleop through the GELLO bridge (refused without one, its link bound on the tether)."""

import asyncio
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import pytest

from robot_platform.helm.access import Access, save_password, stop_request
from robot_platform.helm.server import LOGIN_FILES, ROBOT_PLATE, STATIC, create_app, robot_plate
from robot_platform.helm.session import WIRED, HelmSession
from robot_platform.helm.teleop import TeleopSession
from robot_platform.ops.ssh import TETHER

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / 'config/devices/minerva-joint-calibration.json'
TELEOP = ROOT / 'config/devices/minerva-teleop.json'


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_password_logs_a_device_in_and_one_device_at_a_time_is_in_control(tmp_path):
    with pytest.raises(ValueError, match='at least 8'):
        save_password(tmp_path / 'access.json', 'short')
    save_password(tmp_path / 'access.json', 'minerva-helm')
    clock = Clock()
    access = Access(tmp_path / 'access.json', clock=clock)
    tablet = access.login('minerva-helm', device='Tablet', address='192.0.2.50')
    pc = access.login('minerva-helm', device='Operator PC', address='10.42.0.33')
    assert access.view(tablet) == {'enabled': True, 'device': 'Tablet', 'in_control': False, 'holder': None}
    access.claim(tablet)
    assert access.in_control(tablet) and not access.in_control(pc)
    assert access.view(pc)['holder']['device'] == 'Tablet'
    access.claim(pc)  # Taking control from another device.
    assert access.in_control(pc) and not access.in_control(tablet)
    access.logout(pc)
    assert access.view(tablet)['holder'] is None and access.session(pc) is None
    clock.now += 13 * 3600.0
    assert access.session(tablet) is None  # Twelve hours unused: logged out.
    with pytest.raises(PermissionError, match='Log in first'):
        access.claim(tablet)


def test_wrong_passwords_wait_longer_each_time(tmp_path):
    save_password(tmp_path / 'access.json', 'minerva-helm')
    clock = Clock()
    access = Access(tmp_path / 'access.json', clock=clock)
    with pytest.raises(ValueError, match='Wrong password'):
        access.login('guess-one', device='x', address='192.0.2.99')
    with pytest.raises(PermissionError, match='try again'):
        access.login('minerva-helm', device='x', address='192.0.2.99')  # Even the right one, too soon.
    clock.now += 1.1
    with pytest.raises(ValueError):
        access.login('guess-two', device='x', address='192.0.2.99')
    clock.now += 1.1
    with pytest.raises(PermissionError):
        access.login('minerva-helm', device='x', address='192.0.2.99')  # Two failures: a two-second wait.
    clock.now += 1.0
    assert access.login('minerva-helm', device='x', address='192.0.2.99')
    assert access.login('minerva-helm', device='y', address='192.0.2.98')  # Another address never waited.


def test_only_stopping_is_a_stop():
    assert stop_request('/api/helm/teleop/key', {'key': 'H'}) and stop_request('/api/helm/tune/key', {'key': 'X'})
    for path, payload in (
        ('/api/helm/teleop/key', {'key': 'T'}),
        ('/api/helm/teleop/key', {'key': 'H', 'x': 1}),
        ('/api/helm/teleop/start', {'key': 'H'}),
        ('/api/helm/teleop/key', None),
    ):
        assert not stop_request(path, payload)


class Teleop:
    active = False

    def __init__(self):
        self.keys = []

    def key(self, key):
        self.keys.append(key)

    def stop(self):
        pass

    def snapshot(self):
        return {'phase': 'running', 'receiver': None}

    def guide(self):
        return None


class Link:
    running = False

    def disconnect(self):
        pass


def test_the_login_page_asks_for_exactly_what_is_served_before_a_login():
    page = (STATIC / 'login.html').read_text(encoding='utf-8')
    asked = set(re.findall(r"""(?:src="|href="|url\()(/helm/[^")]+)""", page))
    assert asked == LOGIN_FILES  # Nothing the page needs is behind the login, and nothing more is before it.
    assert all((STATIC / path.removeprefix('/helm/')).is_file() for path in LOGIN_FILES)
    # What the login itself needs is still on the page: the device's name, the password and where they are sent.
    assert all(part in page for part in ('id="device"', 'id="password"', "fetch('/api/helm/login'", 'id="error"'))
    assert f"fetch('{ROBOT_PLATE}'" in page  # Which robot this is, at the top of the card: its one request.
    # Its heading is the robot's host name, from the same request.
    assert '<h1 id="robot-host">' in page and "getElementById('robot-host').textContent = card.host" in page
    form = page[page.index('<form id="login"') : page.index('</form>')]
    assert all(f'id="plate-{name}"' in form for name in ('name', 'unit', 'status', 'battery', 'jetson', 'up'))
    # The fonts the page uses come with their licences, which need no login to be owed.
    assert {path.name for path in (STATIC / 'fonts').glob('OFL-*.txt')} >= {
        'OFL-Jersey15.txt',
        'OFL-AtkinsonHyperlegibleNext.txt',
        'OFL-AtkinsonHyperlegibleMono.txt',
    }


def test_the_robot_plate_says_which_robot_and_how_it_is_and_nothing_a_login_keeps():
    device = {
        'robot': 'minerva',
        'hostname': 'aizee-rover',
        'address': '192.0.2.7',
        'machine_id': 'ab' * 16,
        'module_serial': '1234567890123',
    }
    ups = {
        'status': 'ok',
        'state': {
            'sensor': 'ok',
            'source': 'battery',
            'charge': 'discharging',
            'level': 'low',
            'percent': 22,
            'minutes_left': 41,
            'voltage_v': 10.91,
            'shutdown': None,
        },
        'host': {'uptime_s': 670000, 'temperatures_c': {'cpu-thermal': 47.2, 'tj-thermal': 48.9}},
    }
    card = robot_plate(device, 'minerva-production-01', ups)
    assert card == {
        'robot': 'Minerva',
        'unit': 'minerva-production-01',
        'host': 'aizee-rover',
        'mode': 'robot',
        'reading': 'ok',
        'battery': {
            'percent': 22,
            'source': 'battery',
            'charge': 'discharging',
            'level': 'low',
            'minutes_left': 41,
            'shutting_down': False,
        },
        'jetson': {'temperature_c': 48.9, 'uptime_s': 670000},  # Its hottest zone.
    }
    assert all(kept not in json.dumps(card) for kept in ('192.0.2.7', 'ab' * 16, '1234567890123', '10.91'))
    shutting = dict(ups, state=dict(ups['state'], level='critical', shutdown={'stage': 'pending'}))
    assert robot_plate(device, 'u', shutting)['battery']['shutting_down'] is True
    # Not heard: the robot's name still, and its battery and Jetson unknown, never an old reading.
    card = robot_plate(device, 'u', {'status': 'unreachable', 'state': None, 'host': None})
    assert (card['robot'], card['reading'], card['battery'], card['jetson']) == ('Minerva', 'unreachable', None, None)
    sensorless = robot_plate(device, 'u', dict(ups, state={'sensor': 'error', 'error': 'I2C'}))
    assert sensorless['battery'] is None and sensorless['jetson']['uptime_s'] == 670000
    simulated = robot_plate(device, 'u', None, simulation=True)
    assert (simulated['mode'], simulated['reading'], simulated['battery']) == ('simulation', None, None)


def test_the_page_needs_a_login_and_changes_need_control_but_any_device_may_stop(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    save_password(tmp_path / 'access.json', 'minerva-helm')
    session = HelmSession(PROFILE, runs=tmp_path / 'runs', limits=tmp_path / 'limits.json', on_robot=True)
    teleop = Teleop()

    async def scenario(client):
        page = await client.get('/', allow_redirects=False)
        assert page.status == 302 and page.headers['Location'] == '/login'
        # Before a login: the login page's type, its sky, its logo and the script that draws the stars.
        for name in ('jersey-15', 'atkinson-hyperlegible-next', 'atkinson-hyperlegible-mono'):
            font = await client.get(f'/helm/fonts/{name}.woff2')
            assert font.status == 200 and (await font.read())[:4] == b'wOF2'
        for path, starts in (
            ('/helm/brand/sign-in-sky.jpg', b'\xff\xd8'),
            ('/helm/brand/ltr-white-bare.png', b'\x89PNG'),
            ('/helm/sky.js', b'//'),
        ):
            served = await client.get(path)
            assert served.status == 200 and (await served.read()).startswith(starts)
            # Validated by what is in it, not by its file's time, which is 0 in every release.
            assert 'Last-Modified' not in served.headers
            assert (await client.get(path, headers={'If-None-Match': served.headers['ETag']})).status == 304
        for other in (
            '/helm/helm.js',
            '/helm/fonts.css',
            '/helm/brand/ltr-day.png',
            '/helm/fonts/OFL-Jersey15.txt',
        ):
            assert (await client.get(other, allow_redirects=False)).status == 302
        state = await client.get('/api/helm/state')
        assert state.status == 401 and (await state.json())['login'] is True
        # Which robot this is, for the top of the login card: read before a login, and only read.
        plate = await client.get(ROBOT_PLATE)
        assert plate.status == 200 and plate.headers['Cache-Control'] == 'no-store'
        card = await plate.json()
        # The host is her name on the network now (config/devices/...-network.json), not the device file's older one.
        assert (card['robot'], card['unit'], card['host']) == ('Minerva', session.asset_id, 'minerva')
        assert card['mode'] == 'robot' and card['reading'] is None  # This Helm has no UPS watch.
        assert (await client.post(ROBOT_PLATE, json={})).status == 401
        wrong = await client.post('/api/helm/login', json={'password': 'nope-nope', 'device': 'Tablet'})
        assert wrong.status == 401
        await asyncio.sleep(1.1)  # The wait after one wrong password.
        right = await client.post(
            '/api/helm/login',
            json={'password': 'minerva-helm', 'device': 'Tablet'},  # ltr-code: allow password-assignment (a test's)
        )
        assert right.status == 200 and 'helm_session' in right.cookies
        state = await (await client.get('/api/helm/state')).json()
        assert state['access'] == {'enabled': True, 'device': 'Tablet', 'in_control': False, 'holder': None}
        assert state['robot']['connection'] == 'robot' and state['robot']['address'] == '127.0.0.1'
        headers = {'X-Helm-Token': state['action_token']}
        refused = await client.post('/api/helm/teleop/key', json={'key': 'T'}, headers=headers)
        assert refused.status == 403 and (await refused.json())['view_only'] is True
        stop = await client.post('/api/helm/teleop/key', json={'key': 'H'}, headers=headers)
        assert stop.status != 403  # Disable reaches the session from a device that is not in control.
        claimed = await (await client.post('/api/helm/control/claim', json={}, headers=headers)).json()
        assert claimed['access']['in_control'] is True
        engaged = await client.post('/api/helm/teleop/key', json={'key': 'T'}, headers=headers)
        assert engaged.status != 403
        await client.post('/api/helm/logout', json={}, headers=headers)
        assert (await client.get('/api/helm/state')).status == 401

    async def run():
        app = create_app(
            session,
            Link(),
            teleop=teleop,
            token='secret',
            access=Access(tmp_path / 'access.json'),
            simulation_only=False,
        )
        async with TestClient(TestServer(app)) as client:
            await scenario(client)

    try:
        asyncio.run(run())
    finally:
        session.close()


def test_on_the_robot_the_connection_is_wired_and_check_passes_the_tether(tmp_path):
    session = HelmSession(PROFILE, runs=tmp_path / 'runs', limits=tmp_path / 'limits.json', on_robot=True)
    try:
        assert (session.connection, session.address, session.wired) == ('robot', '127.0.0.1', True)
        assert 'robot' in WIRED and 'wifi' not in WIRED
        with pytest.raises(ValueError):
            session.set_connection('wifi')  # There is no other way to the robot it runs on.
    finally:
        session.close()
    from robot_platform.ops import check

    status, detail = check._tether(SimpleNamespace(address='127.0.0.1', facts={}))
    assert status == check.PASS and 'Helm runs on Minerva' in detail


def test_teleop_on_the_robot_needs_the_bridge_and_binds_its_link_on_the_tether(tmp_path):
    helm = SimpleNamespace(
        profile_path=PROFILE,
        bindings={},
        mapping={},
        saved_limits={'joints': {}},
        asset_id='minerva-production-01',
        connection='robot',
        address='127.0.0.1',
    )
    bridge = SimpleNamespace(connected=False, serve_link=lambda *a, **k: None)
    made = []

    class Robot:
        def __init__(self, bundle, leader_profile, **options):
            from robot_platform.helm.edge import Inbox

            made.append(options)
            self.views, self.commands = Inbox(), SimpleNamespace(send=lambda message: None, close=lambda: None)

        def start(self):
            self.views.end('stand-in')

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    session = TeleopSession(
        helm,
        TELEOP,
        runs=tmp_path,
        target='jetson',
        edge_factory=Robot,
        bridge=bridge,
        leaders=SimpleNamespace(saved=None, missing=lambda routes: []),
    )
    helm.on_robot = True
    session.set_receiver('virtual')
    with pytest.raises(ValueError, match='never inside Helm'):
        session.set_target('pc')  # On Minerva the loop keeps to its own process on the control CPUs.
    with pytest.raises(ValueError, match='GELLO bridge is not connected'):
        session.start()
    session.start(replay={'episode': 's/e'})  # A replay needs no leaders, so no bridge.
    session.stop()
    bridge.connected = True
    session.start()
    try:
        assert made[-1]['serve_link'] is bridge.serve_link and made[-1]['link_bind'] == TETHER
    finally:
        session.stop()


# -- the operator's files, kept out of the release ---------------------------------------------------------------


def test_operator_files_start_from_the_release_and_a_release_change_wins_without_losing_a_save(tmp_path):
    from robot_platform.helm.operator_files import operator_files, prepare

    release, mine = tmp_path / 'release', tmp_path / 'operator'
    release.mkdir()
    files = {name: release / name for name in ('limits.json', 'servo.json', 'ranges.json')}
    files['limits.json'].write_text('limits v1')
    files['servo.json'].write_text('servo v1')
    assert prepare(files, mine) == []  # Seeded: the release's copies; ranges.json is in neither.
    assert (mine / 'limits.json').read_text() == 'limits v1' and not (mine / 'ranges.json').exists()
    (mine / 'limits.json').write_text('limits saved on Minerva')  # The operator saves; the release is unchanged.
    (mine / 'ranges.json').write_text('ranges swept on Minerva')
    assert prepare(files, mine) == []
    assert (mine / 'limits.json').read_text() == 'limits saved on Minerva'
    assert (mine / 'ranges.json').read_text() == 'ranges swept on Minerva'
    # A deploy brings committed copies: never saved over (servo) -> updated; saved over (limits) -> kept aside.
    files['servo.json'].write_text('servo v2')
    files['limits.json'].write_text('limits v2')
    notices = {notice['file']: notice for notice in prepare(files, mine, clock=lambda: 0.0)}
    assert notices['servo.json']['kind'] == 'updated' and (mine / 'servo.json').read_text() == 'servo v2'
    assert notices['limits.json']['kind'] == 'replaced' and (mine / 'limits.json').read_text() == 'limits v2'
    kept = Path(notices['limits.json']['kept'])
    assert kept.parent == mine / 'replaced' and kept.read_text() == 'limits saved on Minerva'
    assert prepare(files, mine) == []  # Settled.
    # The operator saved exactly what the next release brings: nothing to keep aside.
    (mine / 'servo.json').write_text('servo v3')
    files['servo.json'].write_text('servo v3')
    assert prepare(files, mine) == [] and (mine / 'servo.json').read_text() == 'servo v3'
    found = operator_files(PROFILE, 'minerva-production-01', TELEOP)
    assert set(found) == {
        'minerva-production-01-joint-limits.json',
        'minerva-production-01-servo.json',
        'minerva-production-01-arms-reference.json',
        'gello-dual-leader-ranges.json',
    }
    assert all(path.parent == PROFILE.parent.resolve() for path in found.values())
    # The arms' reference starts as the profile's own; Joint zero revises Helm's copy (helm.joint_zero).
    import json

    reference = json.loads(PROFILE.read_text(encoding='utf-8'))['reference']
    assert found['minerva-production-01-arms-reference.json'] == (PROFILE.parent / reference).resolve()


def test_a_release_that_changes_only_line_endings_leaves_the_operators_saves(tmp_path):
    # 2026-12-21: a release built from an LF checkout, after ones from a CRLF checkout, took the place of the joint
    # limits saved on Minerva. Text is compared whatever its line endings, and an older record of either form matches.
    import hashlib
    import json

    from robot_platform.helm.operator_files import REGISTRY, prepare

    release, mine = tmp_path / 'release', tmp_path / 'operator'
    release.mkdir()
    files = {name: release / name for name in ('limits.json', 'servo.json')}
    files['limits.json'].write_bytes(b'{\r\n "limits": 1\r\n}\r\n')
    files['servo.json'].write_bytes(b'{\r\n "servo": 1\r\n}\r\n')
    assert prepare(files, mine) == []
    (mine / 'limits.json').write_bytes(b'{\n "limits": "re-swept on Minerva"\n}\n')  # The operator's save.
    # An earlier Helm recorded the CRLF bytes' digest; the next release is the same text in LF.
    registry = {name: {'release_sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in files.items()}
    (mine / REGISTRY).write_text(json.dumps(registry))
    for path in files.values():
        path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
    assert prepare(files, mine) == []
    assert (mine / 'limits.json').read_bytes() == b'{\n "limits": "re-swept on Minerva"\n}\n'
    assert not (mine / 'replaced').exists()
    assert (mine / 'servo.json').read_bytes() == b'{\r\n "servo": 1\r\n}\r\n'  # Never saved over: left as it is.
    recorded = json.loads((mine / REGISTRY).read_text())
    assert recorded['limits.json']['release_sha256'] == hashlib.sha256(files['limits.json'].read_bytes()).hexdigest()
    # And back to CRLF: still the same copy. A real change still replaces, keeping the save aside.
    files['limits.json'].write_bytes(files['limits.json'].read_bytes().replace(b'\n', b'\r\n'))
    assert prepare(files, mine) == []
    files['limits.json'].write_bytes(b'{\n "limits": 2\n}\n')
    notices = prepare(files, mine, clock=lambda: 0.0)
    assert [notice['kind'] for notice in notices] == ['replaced']
    assert Path(notices[0]['kept']).read_bytes() == b'{\n "limits": "re-swept on Minerva"\n}\n'


def test_helm_reads_and_saves_the_operator_files_in_their_folder(tmp_path):
    from robot_platform.control.servo_calibration import servo_path
    from robot_platform.helm.leaders import LeaderWorkspace
    from robot_platform.ops.check import Context

    folder = tmp_path / 'operator'
    session = HelmSession(PROFILE, runs=tmp_path / 'runs', on_robot=True, operator_files=folder)
    try:
        assert session.limits_path == folder.resolve() / 'minerva-production-01-joint-limits.json'
    finally:
        session.close()
    assert servo_path(PROFILE, 'minerva-production-01', folder) == folder.resolve() / 'minerva-production-01-servo.json'
    assert servo_path(PROFILE, 'minerva-production-01') == PROFILE.parent.resolve() / 'minerva-production-01-servo.json'
    leaders = LeaderWorkspace(TELEOP, operator_files=folder)
    assert leaders.path == folder.resolve() / 'gello-dual-leader-ranges.json'
    context = Context(
        root=ROOT,
        profile=PROFILE,
        teleop=TELEOP,
        runs=tmp_path,
        limits=None,
        address=None,
        motors=False,
        open_ssh=None,
        operator_files=folder,
    )
    assert context.operator_files == folder


# -- the 3D view's meshes, converted on the build PC ---------------------------------------------------------------


def test_the_mesh_store_serves_converted_meshes_by_digest_and_revalidates(tmp_path):
    import gzip
    import hashlib
    import json
    import struct

    trimesh = pytest.importorskip('trimesh')
    from aiohttp.test_utils import TestClient, TestServer
    from robot_platform.models import ModelProfile
    from robot_platform.viewer.server import (
        ModelStore,
        coarse_payload,
        create_app as viewer_app,
        mesh_payload,
        stored_mesh_name,
    )

    trimesh.creation.box().export(tmp_path / 'shape.stl')
    (tmp_path / 'machine.urdf').write_text(
        '<robot name="m"><link name="base"><visual><geometry>'
        '<mesh filename="package://parts/shape.stl"/></geometry></visual></link></robot>'
    )
    (tmp_path / 'model.json').write_text(
        json.dumps(
            {'schema_version': 1, 'id': 'fixture', 'title': 'Box', 'urdf': 'machine.urdf', 'packages': {'parts': '.'}}
        )
    )
    profile = ModelProfile.load(tmp_path / 'model.json')
    store = tmp_path / 'meshes'
    store.mkdir()
    payload = mesh_payload(tmp_path / 'shape.stl')
    sha = hashlib.sha256((tmp_path / 'shape.stl').read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='not in the mesh store'):
        ModelStore([profile], mesh_store=store).stored_mesh('fixture', 0)
    (store / stored_mesh_name(sha)).write_bytes(gzip.compress(payload, mtime=0))
    body, etag = ModelStore([profile], mesh_store=store).stored_mesh('fixture', 0)
    assert gzip.decompress(body) == payload and sha in etag
    assert struct.unpack('<II', payload[:8])[1] == 12  # A box: twelve triangles, all kept.

    async def scenario(client):
        first = await client.get('/api/models/fixture/meshes/0')
        assert first.status == 200 and await first.read() == payload  # Sent gzip-encoded, decoded by the client.
        assert first.headers['Content-Encoding'] == 'gzip' and first.headers['ETag'] == etag
        again = await client.get('/api/models/fixture/meshes/0', headers={'If-None-Match': etag})
        assert again.status == 304  # The browser keeps what it fetched.
        plain = await client.get('/api/models/fixture/meshes/0', headers={'Accept-Encoding': 'identity'})
        assert await plain.read() == payload and 'Content-Encoding' not in plain.headers
        # The headset's coarse copy, made from the store's (no CAD on the robot), revalidated by its own tag.
        coarse = await client.get('/api/models/fixture/meshes/0?detail=coarse')
        assert coarse.status == 200 and await coarse.read() == coarse_payload(payload)
        assert sha in coarse.headers['ETag'] and coarse.headers['ETag'] != etag

    async def run():
        async with TestClient(TestServer(viewer_app([profile], mesh_store=store))) as client:
            await scenario(client)

    asyncio.run(run())


def test_a_release_that_changes_a_page_file_and_not_its_length_is_fetched_again(tmp_path):
    # Every file of a release carries the time 0 (ops/release.py), and a browser asks on each load whether its copy
    # still stands. So a page file is validated by what is in it. By its time and length, as aiohttp validates a file,
    # a release that changed "16px" to "15px" was answered "not modified", and the browser kept the old page.
    import json
    import os
    from urllib.parse import quote

    from aiohttp.test_utils import TestClient, TestServer
    from robot_platform.models import ModelProfile
    from robot_platform.viewer.server import create_app as viewer_app, page_files
    from yarl import URL

    (tmp_path / 'machine.urdf').write_text('<robot name="m"><link name="base"/></robot>')
    (tmp_path / 'model.json').write_text(
        json.dumps({'schema_version': 1, 'id': 'fixture', 'title': 'Box', 'urdf': 'machine.urdf'})
    )
    pages = tmp_path / 'pages'
    (pages / 'fonts').mkdir(parents=True)
    (tmp_path / 'outside.txt').write_text('never served')

    def release(name, text):
        (pages / name).write_text(text)
        os.utime(pages / name, (0, 0))

    async def changed(client, url, name, kinds, old, new):
        release(name, old)
        first = await client.get(url)
        assert first.status == 200 and await first.text() == old and first.headers['Content-Type'] in kinds
        assert first.headers['Cache-Control'] == 'no-cache' and 'Last-Modified' not in first.headers
        kept = await client.get(url, headers={'If-None-Match': first.headers['ETag']})
        assert kept.status == 304 and kept.headers['ETag'] == first.headers['ETag'] and await kept.read() == b''
        release(name, new)  # The same length and the same time: only what is in it differs.
        again = await client.get(url, headers={'If-None-Match': first.headers['ETag']})
        assert again.status == 200 and await again.text() == new
        assert again.headers['ETag'] != first.headers['ETag']

    async def run():
        app = viewer_app([ModelProfile.load(tmp_path / 'model.json')], index_html=pages / 'index.html')
        app.router.add_get('/helm/{name:.*}', page_files(pages))  # As helm/server.py serves its own folder.
        async with TestClient(TestServer(app)) as client:
            await changed(client, '/', 'index.html', {'text/html'}, '<p>16px</p>', '<p>15px</p>')
            await changed(client, '/helm/helm.css', 'helm.css', {'text/css'}, 'b{font-size:16px}', 'b{font-size:15px}')
            scripts = {'text/javascript', 'application/javascript'}  # Python 3.12 names it as the standard now does.
            await changed(client, '/helm/helm.js', 'helm.js', scripts, 'const size = 16;', 'const size = 15;')
            head = await client.head('/helm/helm.css')
            assert head.status == 200 and head.headers['ETag'] and await head.read() == b''
            # Nothing outside the folder, by any spelling, and no folder.
            for name in (
                '..%2Foutside.txt',
                '%2E%2E/outside.txt',
                quote(str(tmp_path / 'outside.txt'), safe=''),
                '',
                'fonts',
                'fonts/',
                'missing.css',
            ):
                assert (await client.get(URL(f'/helm/{name}', encoded=True))).status == 404, name

    asyncio.run(run())


def test_helm_serves_its_devices_and_this_computer_on_two_listeners_then_cleans_up():
    import socket
    import threading
    import urllib.request
    from aiohttp import web
    from robot_platform.helm.cli import serve

    app = web.Application()

    async def page(_request):
        return web.Response(text='helm')

    async def cleanup(_app):
        cleaned.append(True)

    app.router.add_get('/', page)
    cleaned, ports = [], []
    app.on_cleanup.append(cleanup)
    for _ in range(2):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            ports.append(probe.getsockname()[1])
    stop = threading.Event()
    thread = threading.Thread(
        target=serve,
        args=(app, [('127.0.0.1', port, None) for port in ports]),
        kwargs={'handle_signals': False, 'stop': stop},
    )
    thread.start()
    try:
        for port in ports:  # The devices' listener (HTTPS on Minerva) and this computer's plain one.
            deadline = time.monotonic() + 10.0
            while True:
                try:
                    assert urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=2.0).read() == b'helm'
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.05)
    finally:
        stop.set()
        thread.join(10.0)
    assert not thread.is_alive() and cleaned == [True]  # Helm's shutdown runs, as under run_app.


def test_a_status_only_view_keeps_the_last_pose_in_the_3d_view(tmp_path):
    # The loop sends status-only views (no pose) between full ones; the 3D view showed the live view's resting pose
    # in those gaps, flickering against the session's.
    helm = SimpleNamespace(
        profile_path=PROFILE,
        bindings={},
        mapping={},
        saved_limits={'joints': {}},
        asset_id='minerva-production-01',
        connection='robot',
        address='127.0.0.1',
    )
    session = TeleopSession(
        helm, TELEOP, runs=tmp_path, target='jetson', leaders=SimpleNamespace(saved=None, missing=lambda routes: [])
    )
    pose = {'positions': {'right_arm_j1': 0.3}, 'sequence': 1}
    later = {'positions': {'right_arm_j1': 0.4}, 'sequence': 2}
    # Between full views the loop sends the 3D views' pose alone (the arms', the neck's): it takes over.
    messages = iter(
        [
            ['view', {'phase': 'running', 'head': {'state': 'TELEOP', 'joints': {'neck_z': 0.0}}}, pose],
            ['view', {'phase': 'running', 'status_at': 2.0, 'head': {'state': 'TELEOP', 'joints': {}}}, None],
            ['guide', later, {'neck_z': 0.2, 'neck_y': -0.1}],
        ]
    )
    seen = []

    class Channel:
        def recv(self):
            seen.append(session.guide())
            try:
                return next(messages)
            except StopIteration:
                raise EOFError from None

    heads = []
    original = Channel.recv

    def recv(self):
        heads.append(session._view.get('head', {}).get('joints'))
        return original(self)

    Channel.recv = recv
    session._read(Channel())
    assert seen == [None, pose, pose, later]  # Still the session's pose after the status-only view, then the next.
    assert heads[-1] == {'neck_z': 0.2, 'neck_y': -0.1}  # The neck too, for the 3D view's head.
    assert session.guide() is None  # The session's end clears it.


def test_teleop_on_the_robot_binds_its_link_where_the_bridge_reached_minerva(tmp_path):
    helm = SimpleNamespace(
        profile_path=PROFILE,
        bindings={},
        mapping={},
        saved_limits={'joints': {}},
        asset_id='minerva-production-01',
        connection='robot',
        address='127.0.0.1',
        on_robot=True,
    )
    # The bridge reached Minerva at its network address, over Wi-Fi (helm.bridge's relay and path).
    bridge = SimpleNamespace(connected=True, serve_link=lambda *a, **k: None, robot_address='192.0.2.43', path='wifi')
    made = []

    class Robot:
        def __init__(self, bundle, leader_profile, **options):
            from robot_platform.helm.edge import Inbox

            made.append(options)
            self.views = Inbox()
            self.commands = SimpleNamespace(
                send=lambda message: message[0] == 'stop' and self.views.end('stopped'), close=lambda: None
            )

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    session = TeleopSession(
        helm,
        TELEOP,
        runs=tmp_path,
        target='jetson',
        edge_factory=Robot,
        bridge=bridge,
        leaders=SimpleNamespace(saved=None, missing=lambda routes: []),
    )
    session.set_receiver('virtual')
    session.start()
    try:
        assert made[-1]['link_bind'] == '192.0.2.43'
        assert 'leader link runs over Wi-Fi' in session.snapshot()['message']  # Allowed, and said.
    finally:
        session.stop()


def test_a_paired_device_watches_or_operates_with_its_own_token_and_never_the_password(tmp_path):
    """The Kitchen's way in (helm.pairing): a person in control makes a one-time code, the computer trades it for a
    token, and that token reads (watch) or is a device like a browser (operate). Unpairing ends it at once, control
    and all, and a device not in control may unpair, as it may stop."""
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer

    save_password(tmp_path / 'access.json', 'minerva-helm')
    session = HelmSession(PROFILE, runs=tmp_path / 'runs', limits=tmp_path / 'limits.json', on_robot=True)

    async def scenario(client):
        password = {'password': 'minerva-helm', 'device': 'Tablet'}  # ltr-code: allow password-assignment (a test's)
        await client.post('/api/helm/login', json=password)
        state = await (await client.get('/api/helm/state')).json()
        assert state['pairing'] == {'devices': [], 'codes': []}
        headers = {'X-Helm-Token': state['action_token']}
        refused = await client.post('/api/helm/pairing/code', json={'name': 'kitchen'}, headers=headers)
        assert refused.status == 403  # Making a code is a change: it needs control.
        await client.post('/api/helm/control/claim', json={}, headers=headers)
        made = await (await client.post('/api/helm/pairing/code', json={'name': 'kitchen'}, headers=headers)).json()
        assert made['pairing']['codes'][0]['name'] == 'kitchen' and made['expires_in_s'] > 590

        # The computer: no cookies, no login. The code is the check, and wrong codes are refused.
        async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar()) as computer:

            def call(method, path, **options):
                return computer.request(method, client.make_url(path), **options)

            wrong = await call('POST', '/api/helm/pair', json={'code': '0000-0000', 'device': 'Kitchen'})
            assert wrong.status == 403
            await asyncio.sleep(1.1)  # The wait after one wrong code.
            paired = await call('POST', '/api/helm/pair', json={'code': made['code'], 'device': 'Kitchen'})
            assert paired.status == 200
            watch = {'Authorization': f'Bearer {(await paired.json())["token"]}'}
            read = await call('GET', '/api/helm/state', headers=watch)
            assert read.status == 200 and (await read.json())['access']['device'] is None
            token = (await read.json())['action_token']
            for path, payload in (('/api/helm/control/claim', {}), ('/api/helm/teleop/key', {'key': 'H'})):
                changed = await call('POST', path, json=payload, headers={**watch, 'X-Helm-Token': token})
                assert changed.status == 403 and (await changed.json())['view_only'] is True
            unknown = await call('GET', '/api/helm/state', headers={'Authorization': 'Bearer nope'})
            assert unknown.status == 401 and (await unknown.json())['paired'] is False

            # One paired to operate is a device like the tablet: it takes control, and may not make codes.
            again = {'name': 'kitchen-2', 'scope': 'operate'}
            code = (await (await client.post('/api/helm/pairing/code', json=again, headers=headers)).json())['code']
            second = await (await call('POST', '/api/helm/pair', json={'code': code})).json()
            operate = {'Authorization': f'Bearer {second["token"]}', 'X-Helm-Token': token}
            claimed = await (await call('POST', '/api/helm/control/claim', json={}, headers=operate)).json()
            assert claimed['access']['device'] == 'kitchen-2' and claimed['access']['in_control'] is True
            made_by_it = await call('POST', '/api/helm/pairing/code', json={'name': 'x'}, headers=operate)
            assert made_by_it.status == 403
            # The tablet, no longer in control, unpairs it: its control and its token end at once.
            listed = (await (await client.get('/api/helm/state')).json())['pairing']['devices']
            ident = next(each['id'] for each in listed if each['name'] == 'kitchen-2')
            gone = await client.post('/api/helm/pairing/unpair', json={'id': ident}, headers=headers)
            assert gone.status == 200 and (await gone.json())['access']['holder'] is None
            assert (await call('GET', '/api/helm/state', headers=operate)).status == 401
            assert (await call('GET', '/api/helm/state', headers=watch)).status == 200  # The other stays paired.

    async def run():
        app = create_app(
            session,
            Link(),
            teleop=Teleop(),
            token='secret',
            access=Access(tmp_path / 'access.json'),
            simulation_only=False,
        )
        async with TestClient(TestServer(app)) as client:
            await scenario(client)

    try:
        asyncio.run(run())
    finally:
        session.close()

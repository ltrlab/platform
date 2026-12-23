"""Helm's MCP endpoint (helm.agent) and its stdio bridge (helm.agent_bridge), without a robot: who is answered, the
protocol, the tools' refusals when no agent session runs, the login gate leaving /mcp to the agent token, and the
bridge relaying a client's session."""

import asyncio
import io
import json
import os
import threading
from types import SimpleNamespace

import pytest

from robot_platform.helm import agent as agent_module
from robot_platform.helm.agent import AgentDesk, TOOLS, issue_token
from robot_platform.helm.agent_bridge import Bridge, serve


class FakeTeleop:
    """TeleopSession's face as the endpoint uses it."""

    def __init__(self, view=None):
        self.view = view or {'phase': 'stopped', 'state': None, 'message': 'Teleop is not running.'}
        self.sent, self.keys, self.stopped = [], [], 0

    def snapshot(self):
        return dict(self.view)

    def agent(self, payload, timeout=5.0):
        self.sent.append(payload)
        raise ValueError('This session is not an agent session: start one with the Agent input')

    def key(self, key):
        self.keys.append(key)

    def stop(self):
        self.stopped += 1


def initialize(ident=1, name='test-client'):
    return {
        'jsonrpc': '2.0',
        'id': ident,
        'method': 'initialize',
        'params': {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': name}},
    }


def call(name, arguments=None, ident=2):
    return {
        'jsonrpc': '2.0',
        'id': ident,
        'method': 'tools/call',
        'params': {'name': name, 'arguments': arguments or {}},
    }


@pytest.fixture
def desk(tmp_path):
    desk = AgentDesk(tmp_path / 'token')
    desk.bind(teleop=FakeTeleop(), simulation=False)
    return desk


def serve_desk(desk, body):
    """Run `body(client, headers)` against an aiohttp app serving the desk at /mcp."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def main():
        app = web.Application()
        app.router.add_route('*', '/mcp', desk.handle)
        async with TestClient(TestServer(app)) as client:
            return await body(client, {'Authorization': f'Bearer {desk.token}'})

    return asyncio.run(main())


def test_the_token_is_new_each_start_and_its_users_alone(tmp_path):
    first = issue_token(tmp_path / 'token')
    second = issue_token(tmp_path / 'token')
    assert first != second and (tmp_path / 'token').read_text().strip() == second and len(second) >= 40
    if os.name == 'posix':
        assert (tmp_path / 'token').stat().st_mode & 0o777 == 0o600


def test_only_a_local_process_with_the_token_is_answered(desk):
    assert desk.authorized('127.0.0.1', f'Bearer {desk.token}') and desk.authorized('::1', f'Bearer {desk.token}')
    assert not desk.authorized('203.0.113.20', f'Bearer {desk.token}')  # The network: never, token or not.
    assert not desk.authorized('127.0.0.1', 'Bearer wrong') and not desk.authorized('127.0.0.1', None)

    async def body(client, headers):
        missing = await client.post('/mcp', json=initialize())
        wrong = await client.post('/mcp', json=initialize(), headers={'Authorization': 'Bearer nope'})
        browser = await client.post('/mcp', json=initialize(), headers=dict(headers, Origin='http://evil.example'))
        stream = await client.get('/mcp', headers=headers)
        return missing.status, wrong.status, browser.status, stream.status

    assert serve_desk(desk, body) == (401, 401, 403, 405)


def test_the_protocol_opens_a_session_lists_the_tools_and_forgets_ended_sessions(desk):
    async def body(client, headers):
        opened = await client.post('/mcp', json=initialize(), headers=headers)
        session = opened.headers['Mcp-Session-Id']
        result = (await opened.json())['result']
        inside = dict(headers, **{'Mcp-Session-Id': session})
        note = await client.post('/mcp', json={'jsonrpc': '2.0', 'method': 'notifications/initialized'}, headers=inside)
        tools = await (
            await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}, headers=inside)
        ).json()
        ping = await (
            await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 3, 'method': 'ping'}, headers=inside)
        ).json()
        unknown = await (
            await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 4, 'method': 'resources/list'}, headers=inside)
        ).json()
        stranger = await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 5, 'method': 'tools/list'}, headers=headers)
        ended = await client.delete('/mcp', headers=inside)
        after = await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 6, 'method': 'tools/list'}, headers=inside)
        return result, note.status, tools, ping, unknown, stranger.status, ended.status, after.status

    result, note, tools, ping, unknown, stranger, ended, after = serve_desk(desk, body)
    assert result['protocolVersion'] == '2025-06-18' and result['capabilities'] == {'tools': {'listChanged': False}}
    assert result['serverInfo']['name'] == 'minerva-helm' and 'Someone can stop her' in result['instructions']
    assert note == 202 and ping['result'] == {} and unknown['error']['code'] == -32601
    names = [tool['name'] for tool in tools['result']['tools']]
    assert names == [tool['name'] for tool in TOOLS] and {'status', 'camera', 'move_hand', 'record'} <= set(names)
    assert all(tool['inputSchema']['type'] == 'object' for tool in tools['result']['tools'])
    assert stranger == 404 and ended == 204 and after == 404  # Initialize again: the bridge does.
    assert desk.snapshot()['connected'][0]['client'] == 'test-client'


def test_with_no_agent_session_the_tools_say_what_comes_first_and_nothing_is_sent(desk):
    async def body(client, headers):
        session = (await client.post('/mcp', json=initialize(), headers=headers)).headers['Mcp-Session-Id']
        inside = dict(headers, **{'Mcp-Session-Id': session})
        answers = {}
        for name, arguments in (
            ('status', {}),
            ('engage', {}),
            ('move_hand', {'arm': 'left', 'dz': 0.02}),
            ('move_hand', {'arm': 'left', 'dz': 0.5}),
            ('start_session', {}),
            ('power_on', {}),
            ('return_to_reference', {}),
            ('status', {'verbose': True}),
            ('nonsense', {}),
        ):
            answer = await (await client.post('/mcp', json=call(name, arguments), headers=inside)).json()
            answers[f'{name}{"+" if name in answers else ""}'] = answer
        return answers

    answers = serve_desk(desk, body)
    status = json.loads(answers['status']['result']['content'][0]['text'])
    assert status['helm'] == 'robot' and status['agent_session'] is False and 'operator starts' in status['next']
    for name in ('engage', 'move_hand', 'return_to_reference'):
        result = answers[name]['result']
        assert result['isError'] is True and 'operator starts an agent session' in result['content'][0]['text']
    for name in ('start_session', 'power_on'):  # On the robot these stay the operator's.
        assert (
            answers[name]['result']['isError'] is True and 'operator' in answers[name]['result']['content'][0]['text']
        )
    assert answers['status+']['result']['isError'] is True  # Unknown arguments are refused, not ignored.
    assert answers['nonsense']['error']['code'] == -32602
    assert desk.teleop.sent == [] and desk.teleop.keys == []  # Nothing reached the loop.
    assert desk.last_call['tool'] == 'status' and desk.last_call['ok'] is False


def test_a_hand_move_is_limited_before_anything_is_asked(desk):
    async def body(client, headers):
        session = (await client.post('/mcp', json=initialize(), headers=headers)).headers['Mcp-Session-Id']
        inside = dict(headers, **{'Mcp-Session-Id': session})
        return await (
            await client.post('/mcp', json=call('move_hand', {'arm': 'left', 'dz': 0.5}), headers=inside)
        ).json()

    answer = serve_desk(desk, body)
    assert answer['result']['isError'] and 'at most 0.15 m' in answer['result']['content'][0]['text']


def test_the_login_gate_leaves_the_mcp_endpoint_to_its_own_token(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from robot_platform.helm.access import Access, save_password
    from robot_platform.helm.server import create_app
    from robot_platform.helm.session import HelmSession
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    helm = HelmSession(
        root / 'config/devices/minerva-joint-calibration.json',
        runs=tmp_path / 'runs',
        limits=tmp_path / 'limits.json',
        seed=root / 'docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json',
    )
    save_password(tmp_path / 'access.json', 'correct horse battery')
    desk = AgentDesk(tmp_path / 'token')

    async def main():
        link = SimpleNamespace(running=False, disconnect=lambda: None)
        app = create_app(helm, link, token='secret', access=Access(tmp_path / 'access.json'), agent=desk)
        async with TestClient(TestServer(app)) as client:
            page = await client.get('/api/helm/state')
            refused = await client.post('/mcp', json=initialize())
            opened = await client.post('/mcp', json=initialize(), headers={'Authorization': f'Bearer {desk.token}'})
            return page.status, refused.status, opened.status, (await opened.json())['result']['serverInfo']

    try:
        page, refused, opened, info = asyncio.run(main())
    finally:
        helm.close()
    assert page == 401  # The page still needs a login.
    assert refused == 401 and opened == 200 and info['name'] == 'minerva-helm'
    assert desk.teleop is None  # No teleop profile: the tools say so.


def test_the_bridge_relays_a_clients_messages_and_reopens_a_forgotten_session(desk, tmp_path):
    from aiohttp import web

    ready, stop, box = threading.Event(), threading.Event(), {}

    async def run_server():
        app = web.Application()
        app.router.add_route('*', '/mcp', desk.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        box['port'] = site._server.sockets[0].getsockname()[1]
        ready.set()
        while not stop.is_set():
            await asyncio.sleep(0.02)
        await runner.cleanup()

    thread = threading.Thread(target=lambda: asyncio.run(run_server()), daemon=True)
    thread.start()
    assert ready.wait(10)
    try:
        bridge = Bridge(f'http://127.0.0.1:{box["port"]}/mcp', desk.token_path)
        lines = [
            json.dumps(initialize(1, 'stdio-client')),
            json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}),
            json.dumps({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}),
            'not json',
        ]
        out = io.StringIO()
        serve(bridge, io.StringIO('\n'.join(lines) + '\n'), out)
        answers = [json.loads(line) for line in out.getvalue().splitlines()]
        assert [a.get('id') for a in answers] == [1, 2, None]  # The notification has no answer.
        assert answers[1]['result']['tools'][0]['name'] == 'status' and answers[2]['error']['code'] == -32700
        desk.sessions.clear()  # Helm restarted: it forgot the session; the bridge opens a new one as the client did.
        again = bridge.send({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/list'})
        assert again['id'] == 3 and 'result' in again and len(desk.sessions) == 1
        status = bridge.send(call('status', ident=4))
        assert json.loads(status['result']['content'][0]['text'])['helm'] == 'robot'
    finally:
        stop.set()
        thread.join(10)


def test_the_bridge_reaches_this_computer_only():
    from robot_platform.helm.agent_bridge import main

    with pytest.raises(SystemExit):
        main(['--url', 'http://203.0.113.20:8762/mcp', 'call', 'status'])


def test_the_operators_grant_is_off_until_switched_on_and_holds_across_restarts(tmp_path):
    from robot_platform.helm.agent import AgentGrant

    path = tmp_path / 'operator' / 'agent-grant.json'
    assert AgentGrant(path).enabled is False  # No file: off.
    assert AgentGrant(None).enabled is False
    state = AgentGrant(path).set(True, 'tablet')
    assert state['enabled'] is True and state['device'] == 'tablet'
    assert AgentGrant(path).enabled is True  # Helm restarted: still on.
    AgentGrant(path).set(False, 'phone')
    assert AgentGrant(path).enabled is False
    path.write_text('{not json')
    assert AgentGrant(path).enabled is False  # Unreadable: off.
    with pytest.raises(ValueError):
        AgentGrant(path).set('yes', 'tablet')


def test_on_the_robot_starting_and_enabling_wait_for_the_grant(tmp_path):
    started, keys = [], []

    class Teleop(FakeTeleop):
        def key(self, key):
            keys.append(key)
            self.view['state'] = {'I': 'IDLE', 'E': 'HOLD'}[key]

    teleop = Teleop()
    desk = AgentDesk(tmp_path / 'token', grant_path=tmp_path / 'grant.json')

    async def start():
        started.append(True)
        teleop.view.update(phase='running', state='DISABLED', agent={'following': False}, message='started')

    desk.bind(teleop=teleop, hooks={'start_session': start}, simulation=False)

    async def run():
        refused = await desk.call('start_session', {})
        status = json.loads((await desk.call('status', {}))[0][0]['text'])
        desk.grant.set(True, 'tablet')
        opened = await desk.call('start_session', {})
        powered = await desk.call('power_on', {})
        return refused, status, opened, powered

    refused, status, opened, powered = asyncio.run(run())
    assert refused[1] is True and 'has not let the agent start sessions' in refused[0][0]['text']
    assert status['may_start_and_enable'] is False and 'operator starts' in status['next']
    assert opened[1] is False and started == [True] and desk.started is True
    assert powered[1] is False and keys == ['I', 'E']  # Idle, then Enable; never Disable.
    assert desk.snapshot()['grant']['enabled'] is True


def test_a_session_the_agent_started_is_stopped_when_the_agent_goes_quiet(tmp_path):
    from robot_platform.helm import agent as agent_module

    class Clock:
        now = 1000.0

        def __call__(self):
            return self.now

    clock, teleop = Clock(), FakeTeleop({'phase': 'running', 'state': 'TELEOP', 'agent': {'following': True}})
    desk = AgentDesk(tmp_path / 'token', clock=clock)
    desk.bind(teleop=teleop, simulation=True)
    desk.started, desk.heard = True, clock()

    async def check(after_s):
        clock.now += after_s
        await desk._check_idle()

    asyncio.run(check(agent_module.IDLE_STOP_S - 1))
    assert teleop.stopped == 0 and desk.started  # Still within the time it may be quiet.
    asyncio.run(check(2))
    assert teleop.stopped == 1 and not desk.started and desk.snapshot()['idle_stops'] == 1
    # A session the operator started is never stopped for the agent's silence.
    desk.heard = clock.now - 10 * agent_module.IDLE_STOP_S
    asyncio.run(check(1))
    assert teleop.stopped == 1


def test_taking_the_grant_back_is_a_stop_any_logged_in_device_may_make():
    from robot_platform.helm.access import stop_request

    assert stop_request('/api/helm/agent/grant', {'enabled': False})
    assert not stop_request('/api/helm/agent/grant', {'enabled': True})  # Granting needs the device in control.


def test_granting_needs_the_device_in_control_and_taking_it_back_does_not(tmp_path):
    from pathlib import Path

    from aiohttp.test_utils import TestClient, TestServer

    from robot_platform.helm.access import Access, save_password
    from robot_platform.helm.server import create_app
    from robot_platform.helm.session import HelmSession

    root = Path(__file__).resolve().parents[2]
    helm = HelmSession(
        root / 'config/devices/minerva-joint-calibration.json',
        runs=tmp_path / 'runs',
        limits=tmp_path / 'limits.json',
        seed=root / 'docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json',
    )
    save_password(tmp_path / 'access.json', 'correct horse battery')
    desk = AgentDesk(tmp_path / 'token', grant_path=tmp_path / 'operator' / 'agent-grant.json')
    headers = {'X-Helm-Token': 'secret'}

    async def main():
        link = SimpleNamespace(running=False, disconnect=lambda: None)
        server = TestServer(create_app(helm, link, token='secret', access=Access(tmp_path / 'access.json'), agent=desk))
        async with TestClient(server) as tablet, TestClient(server) as phone:
            anonymous = await phone.post('/api/helm/agent/grant', json={'enabled': True}, headers=headers)
            for client, device in ((tablet, 'tablet'), (phone, 'phone')):
                await client.post('/api/helm/login', json={'password': 'correct horse battery', 'device': device})
            await tablet.post('/api/helm/control/claim', json={}, headers=headers)
            refused = await phone.post('/api/helm/agent/grant', json={'enabled': True}, headers=headers)
            granted = await tablet.post('/api/helm/agent/grant', json={'enabled': True}, headers=headers)
            on = (await granted.json())['agent']['grant']
            taken_back = await phone.post('/api/helm/agent/grant', json={'enabled': False}, headers=headers)
            off = (await taken_back.json())['agent']['grant']
            return anonymous.status, refused.status, granted.status, on, taken_back.status, off

    try:
        anonymous, refused, granted, on, taken_back, off = asyncio.run(main())
    finally:
        helm.close()
    assert anonymous == 401 and refused == 403  # A login, then control, to let the agent start and enable.
    assert granted == 200 and on['enabled'] is True and on['device'] == 'tablet'
    assert taken_back == 200 and off['enabled'] is False and off['device'] == 'phone'  # A stop: any logged-in device.
    assert json.loads((tmp_path / 'operator' / 'agent-grant.json').read_text())['enabled'] is False


def test_the_agent_returns_an_arm_only_on_the_robot_and_with_the_grant(tmp_path):
    asked = []

    async def return_arm(arm):
        asked.append(arm)
        return {'arm': arm, 'returned': True}

    desk = AgentDesk(tmp_path / 'token', grant_path=tmp_path / 'grant.json')
    desk.bind(teleop=FakeTeleop(), hooks={'return_arm': return_arm}, simulation=False)

    async def run():
        refused = await desk.call('return_arm', {'arm': 'left'})
        wrong = await desk.call('return_arm', {'arm': 'head'})
        desk.grant.set(True, 'tablet')
        returned = await desk.call('return_arm', {'arm': 'left'})
        desk.simulation = True
        simulated = await desk.call('return_arm', {'arm': 'right'})
        return refused, wrong, returned, simulated

    refused, wrong, returned, simulated = asyncio.run(run())
    assert refused[1] and 'has not let the agent' in refused[0][0]['text']
    assert wrong[1] and 'left or right' in wrong[0][0]['text']
    assert not returned[1] and json.loads(returned[0][0]['text']) == {'arm': 'left', 'returned': True}
    assert simulated[1] and 'start at their reference' in simulated[0][0]['text']
    assert asked == ['left']


def test_a_refused_recording_says_why_and_a_stopped_session_is_no_agent_session(tmp_path):
    refused_view = {
        'phase': 'running',
        'state': 'TELEOP',
        'agent': {'following': True},
        'task': {
            'recording': {'active': False, 'state': 'idle'},
            'capture_ready': False,
            'error': 'Capture cameras are not fresh',
            'last_command': {
                'id': 3,
                'action': 'start_record',
                'state': 'failed',
                'error': 'Capture cameras are not fresh',
            },
        },
    }
    teleop, asked = FakeTeleop(dict(refused_view)), []

    async def record(action):
        asked.append(action)

    desk = AgentDesk(tmp_path / 'token')
    desk.bind(teleop=teleop, hooks={'record': record}, simulation=True)

    async def run():
        refused = await desk.call('record', {'action': 'start'})
        teleop.view.update(phase='stopped', state=None)  # The last view's agent block stays after a session ends.
        asked_before = len(teleop.sent)
        status = await desk.call('status', {})
        return refused, status, asked_before

    (refused, refused_failed), (status, status_failed), asked_before = asyncio.run(run())
    assert refused_failed and 'Recording did not start: Capture cameras are not fresh' in refused[0]['text']
    assert asked == ['start_record']
    view = json.loads(status[0]['text'])
    assert not status_failed and view['agent_session'] is False and 'start_session' in view['next']
    assert view['recording']['last_command']['error'] == 'Capture cameras are not fresh'
    assert teleop.sent == [{'op': 'setup'}] * asked_before  # Record warmed the planner first; then nothing more:
    # no setup is asked of a session that is not running.


def test_a_faulted_session_still_answers_status_with_its_fault_and_what_comes_next(tmp_path):
    fault = 'Receiver stopping: command_expired'
    teleop = FakeTeleop({'phase': 'running', 'state': 'FAULT', 'fault': fault, 'agent': {'following': False}})
    desk = AgentDesk(tmp_path / 'token')
    desk.bind(teleop=teleop, simulation=False)
    status, failed = asyncio.run(desk.call('status', {}))
    view = json.loads(status[0]['text'])
    assert not failed and view['session']['fault'] == fault and view['agent_session'] is False
    assert 'stop_session' in view['next'] and teleop.sent == []  # No planner setup asked of a faulted session.
    assert 'never lowers them on its own' in view['next'] and 'clear the table' in view['next']
    # Arms held after a fault: the fault has cleared to a hold, but Engage needs a new session, so it is no session
    # to drive either.
    teleop = FakeTeleop({'phase': 'running', 'state': 'HOLD', 'held_fault': fault, 'agent': {'following': False}})
    desk.bind(teleop=teleop, simulation=False)
    status, failed = asyncio.run(desk.call('status', {}))
    view = json.loads(status[0]['text'])
    assert not failed and view['session']['held_fault'] == fault and view['agent_session'] is False
    assert 'stop_session' in view['next'] and teleop.sent == []


def test_a_stopped_recording_takes_the_agents_outcome_into_the_sessions_log(tmp_path):
    episode = tmp_path / 'live-x' / 'episodes' / 'task_episode_1.hdf5'
    episode.parent.mkdir(parents=True)
    view = {
        'phase': 'running',
        'state': 'TELEOP',
        'agent': {'following': True},
        'recording_task': 'place the bird in the bin',
        'task': {
            'recording': {
                'active': False,
                'state': 'complete',
                'episode': 1,
                'frames': 120,
                'complete': True,
                'path': str(episode),
                'task': 'place the bird in the bin',
            },
            'last_command': {'id': 4, 'action': 'stop_record', 'state': 'complete', 'error': None},
        },
    }
    teleop = FakeTeleop(view)

    async def record(action):
        pass

    desk = AgentDesk(tmp_path / 'token')
    desk.bind(teleop=teleop, hooks={'record': record}, simulation=True)

    async def run():
        return (
            await desk.call('record', {'action': 'stop', 'outcome': 'failure', 'note': 'the bird slipped'}),
            await desk.call('record', {'action': 'stop', 'outcome': 'success'}),
            await desk.call('record', {'action': 'start', 'outcome': 'success'}),
            await desk.call('record', {'action': 'stop', 'outcome': 'maybe'}),
            await desk.call('record', {'action': 'stop'}),
        )

    failure, success, at_start, unknown, plain = asyncio.run(run())
    assert not failure[1] and json.loads(failure[0][0]['text'])['outcome']['written'] is True
    assert at_start[1] and unknown[1] and 'success or failure' in unknown[0][0]['text']
    assert not plain[1] and 'outcome' not in json.loads(plain[0][0]['text'])
    lines = [json.loads(line) for line in (tmp_path / 'live-x' / agent_module.OUTCOME_LOG).read_text().splitlines()]
    assert [(line['outcome'], line['note'], line['episode'], line['driver']) for line in lines] == [
        ('failure', 'the bird slipped', 'task_episode_1.hdf5', 'agent'),
        ('success', None, 'task_episode_1.hdf5', 'agent'),
    ]


def test_a_path_is_refused_before_anything_is_asked_when_no_agent_session_runs(desk):
    async def run():
        return await desk.call('follow_path', {'left': [[0.0] * 6]})

    content, failed = asyncio.run(run())
    assert failed and desk.teleop.sent == []
    assert 'follow_path' in agent_module.TOOL_NAMES


def test_agent_planner_reserves_headroom_inside_gripper_open_stop():
    report = [
        {'motor': f'left_arm_j{i}', 'cad_joint': f'left_arm_j{i}', 'scale': 1.0, 'offset': 0.0, 'usable': [-1.0, 1.0]}
        for i in range(1, 7)
    ] + [
        {
            'motor': 'left_gripper',
            'cad_joint': 'left_gripper_finger_a_slide',
            'scale': 0.0092,
            'offset': 0.0,
            'usable': [0.0, 5.22],
            'opens': 1,
        }
    ]
    planner = agent_module.AgentPlanner(
        {
            'names': [r['motor'] for r in report],
            'report': report,
            'speeds': {r['motor']: 1.0 for r in report},
            'model': '',
            'cad_limits': {},
            'joint_map': {},
        }
    )
    motor, pos_open = planner.gripper('left', 1.0)
    assert motor == 'left_gripper'
    assert pos_open == pytest.approx(5.22 * (1.0 - agent_module.GRIPPER_OPEN_RESERVE))
    assert pos_open < 5.14  # Safely inside the 5.1475 rad physical open stop.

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
    assert result['serverInfo']['name'] == 'minerva-helm' and 'person is beside her' in result['instructions']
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

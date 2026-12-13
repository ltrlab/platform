"""Helm's MCP endpoint over stdio: what an MCP client starts to reach the agent endpoint (helm.agent).

The client starts this process and speaks MCP on its stdin and stdout, one JSON-RPC message a line; it relays each
to Helm's /mcp on this computer with the agent token Helm wrote at its start. Run it where Helm runs. For Minerva, an
MCP client on the operator PC runs it over SSH with the robot's key, so nothing new listens on the network:

    ssh -i ~/.ssh/minerva_deploy ltr@minerva.local \\
        'cd ~/minerva/current && PYTHONPATH=src exec python3 -m robot_platform.helm.agent_bridge'

For Helm --sim on this PC, give its port and token file:

    python -m robot_platform.helm.agent_bridge --url http://127.0.0.1:8760/mcp --token-file runs/helm-agent-token

`call` runs one tool and prints its answer (pictures saved with --save), for scripts and checks:

    python -m robot_platform.helm.agent_bridge call status
    python -m robot_platform.helm.agent_bridge call move_hand '{"arm": "left", "dz": 0.03}'

Standard library only: it runs on the robot's own Python.
"""

import argparse
import base64
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROBOT_URL = 'http://127.0.0.1:8762/mcp'  # Helm on Minerva's loopback port (ops.helm_service LOOPBACK_PORT).
ROBOT_TOKEN = Path.home() / 'minerva' / 'helm-agent-token'  # ops.helm_service AGENT_TOKEN.
TIMEOUT_S = 120.0  # A waited move takes up to 30 s; starting a simulated session longer.


class Bridge:
    def __init__(self, url, token_file, *, timeout_s=TIMEOUT_S):
        self.url, self.token_file, self.timeout_s = url, Path(token_file), timeout_s
        self.session = None
        self.initialize = None  # The client's initialize, replayed if Helm restarted.

    def _token(self):
        try:
            return self.token_file.read_text(encoding='utf-8').strip()
        except OSError as exc:
            raise RuntimeError(f'No agent token at {self.token_file}: is Helm running with --agent-token?') from exc

    def _post(self, message):
        """(status, answer or None, session id) for one message."""
        body = json.dumps(message).encode()
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream',
            'Authorization': f'Bearer {self._token()}',
        }
        if self.session is not None and message.get('method') != 'initialize':
            headers['Mcp-Session-Id'] = self.session
        request = urllib.request.Request(self.url, data=body, headers=headers, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
                return response.status, (json.loads(raw) if raw else None), response.headers.get('Mcp-Session-Id')
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                answer = json.loads(raw) if raw else None
            except ValueError:
                answer = None
            return exc.code, answer, None

    def close(self):
        """End the MCP session (Helm would forget it after a while anyway)."""
        if self.session is None:
            return
        headers = {'Authorization': f'Bearer {self._token()}', 'Mcp-Session-Id': self.session}
        try:
            urllib.request.urlopen(urllib.request.Request(self.url, headers=headers, method='DELETE'), timeout=5)
        except (OSError, urllib.error.URLError):
            pass
        self.session = None

    def send(self, message):
        """Helm's answer to one client message, or None for a notification."""
        if message.get('method') == 'initialize':
            self.initialize = message
        status, answer, session = self._post(message)
        if message.get('method') == 'initialize' and session:
            self.session = session
        if status == 404 and self.initialize is not None and message.get('method') != 'initialize':
            # Helm restarted and forgot this MCP session: open a new one as the client did, then try again.
            status, _, session = self._post(dict(self.initialize, id='bridge-reinitialize'))
            if session:
                self.session = session
                self._post({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
                status, answer, _ = self._post(message)
        if 'id' not in message:
            return None
        if isinstance(answer, dict) and answer.get('jsonrpc') == '2.0':
            return answer
        error = (answer or {}).get('error') if isinstance(answer, dict) else None
        return {
            'jsonrpc': '2.0',
            'id': message.get('id'),
            'error': {'code': -32603, 'message': f'Helm answered {status}: {error or "no JSON-RPC answer"}'},
        }


def serve(bridge, stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            answer = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            try:
                answer = bridge.send(message)
            except Exception as exc:  # noqa: BLE001 - said to the client, and the bridge goes on
                answer = (
                    {
                        'jsonrpc': '2.0',
                        'id': message.get('id'),
                        'error': {'code': -32603, 'message': str(exc) or type(exc).__name__},
                    }
                    if isinstance(message, dict) and 'id' in message
                    else None
                )
        if answer is not None:
            stdout.write(json.dumps(answer) + '\n')
            stdout.flush()


def call(bridge, tool, arguments, save=None):
    """Run one tool; print its text and save its pictures. Returns 0, or 1 if the tool reported an error."""
    started = bridge.send(
        {
            'jsonrpc': '2.0',
            'id': 1,
            'method': 'initialize',
            'params': {
                'protocolVersion': '2025-06-18',
                'capabilities': {},
                'clientInfo': {'name': 'agent-bridge-call', 'version': '1'},
            },
        }
    )
    if 'error' in started:
        print(started['error']['message'], file=sys.stderr)
        return 2
    bridge.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
    answer = bridge.send(
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': tool, 'arguments': arguments}}
    )
    if 'error' in answer:
        print(answer['error']['message'], file=sys.stderr)
        return 2
    result = answer['result']
    for k, item in enumerate(result.get('content') or []):
        if item.get('type') == 'text':
            print(item['text'])
        elif item.get('type') == 'image':
            if save is None:
                print(f'[{item.get("mimeType")} picture: give --save DIR to keep it]')
                continue
            directory = Path(save)
            directory.mkdir(parents=True, exist_ok=True)
            name = f'{tool}-{arguments.get("role", "image")}-{time.strftime("%Y%m%dT%H%M%S")}-{k}.jpg'
            (directory / name).write_bytes(base64.b64decode(item['data']))
            print(f'saved {directory / name}')
    bridge.close()
    return 1 if result.get('isError') else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.helm.agent_bridge',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--url', default=ROBOT_URL, help=f"Helm's MCP endpoint on this computer (default {ROBOT_URL})")
    parser.add_argument('--token-file', type=Path, default=ROBOT_TOKEN, help=f'The agent token (default {ROBOT_TOKEN})')
    sub = parser.add_subparsers(dest='command')
    one = sub.add_parser('call', help='Run one tool and print its answer')
    one.add_argument('tool')
    one.add_argument('arguments', nargs='?', default='{}', help='The tool arguments as JSON')
    one.add_argument('--save', type=Path, help='Save pictures here')
    args = parser.parse_args(argv)
    if not args.url.startswith(('http://127.0.0.1:', 'http://localhost:', 'http://[::1]:')):
        parser.error('The agent endpoint is reached on this computer only (http://127.0.0.1:PORT/mcp)')
    bridge = Bridge(args.url, args.token_file)
    if args.command == 'call':
        try:
            arguments = json.loads(args.arguments)
        except ValueError:
            parser.error('arguments must be JSON')
        if not isinstance(arguments, dict):
            parser.error('arguments must be a JSON object')
        return call(bridge, args.tool, arguments, save=args.save)
    serve(bridge)
    return 0


if __name__ == '__main__':
    sys.exit(main())

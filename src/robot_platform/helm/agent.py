"""MCP desk and live session tools for Helm Agent mode (planner/grant in helm.agent_planner)."""

from .agent_planner import (
    SETTLED_RAD,
    SETTLE_S,
    ARMS,
    AgentError,
    AgentGrant,
    AgentPlanner,
    BODY_FROM_JOINT,
    CAMERA_LINGER_S,
    CAMERA_WAIT_S,
    CHECKED_SCOPES,
    CLEARANCE_M,
    DEEPER_M,
    FRAME,
    GRIPPER_OPEN_RESERVE,
    HAND_TOLERANCE_M,
    IDLE_STOP_S,
    INSTRUCTIONS,
    LOOPBACK,
    MAX_HAND_STEP_M,
    MAX_SESSIONS,
    MAX_STEP_RAD,
    NOTE_LENGTH,
    OUTCOMES,
    OUTCOME_LOG,
    PATH_STEP_RAD,
    PROTOCOL_VERSIONS,
    Path,
    SERVER_NAME,
    SESSION_IDLE_S,
    TOOLS,
    TOOL_NAMES,
    WAIT_MARGIN_S,
    WATCH_S,
    _DURATION,
    _JOINTS,
    _WAIT,
    _schema,
    asyncio,
    base64,
    hashlib,
    issue_token,
    json,
    math,
    os,
    secrets,
    time,
)


class AgentDesk:
    """The MCP endpoint's state: the token, the MCP sessions, the planner of the running agent session, and the
    camera subscription. `bind` gives it Helm's teleop session and its hooks (helm.server.create_app)."""

    def __init__(self, token_path, *, grant_path=None, clock=time.monotonic):
        self.token_path = Path(token_path)
        self.grant = AgentGrant(grant_path)
        self.started = False  # The running session is one the agent started (stopped if the agent goes quiet).
        self.heard = None  # When the agent last called (any authorized request).
        self.idle_stops = 0
        self._watch = None
        self.token = issue_token(self.token_path)
        self.clock = clock
        self.sessions = {}  # {MCP session id: {'client', 'created', 'seen', 'calls'}}
        self.teleop = self.camera_video = self.hooks = None
        self.simulation = False
        self._planner = None  # (setup digest, AgentPlanner)
        self._camera = None  # (subscription token, last use)
        self._linger = None
        self._planning = None  # The planner's own low-priority thread (_plan).
        self.last_call = None  # {'tool', 'at', 'ok'} for Helm's page.
        self.clients = {}  # {client name: last heard}: one-shot callers end their MCP session at once.

    def bind(self, *, teleop, camera_video=None, hooks=None, simulation=False):
        self.teleop, self.camera_video, self.hooks, self.simulation = teleop, camera_video, hooks or {}, simulation

    def snapshot(self):
        """For Helm's page: who is connected and what the agent did last."""
        now = self.clock()
        connected = [
            dict(client=client, seen_s=round(now - seen, 1))
            for client, seen in sorted(self.clients.items(), key=lambda item: -item[1])
            if now - seen < 300
        ]
        last = None if self.last_call is None else dict(self.last_call, ago_s=round(now - self.last_call['at'], 1))
        return {
            'connected': connected,
            'last_call': last,
            'grant': dict(self.grant.state),
            'simulation': self.simulation,
            'started': self.started,
            'idle_stop_s': IDLE_STOP_S,
            'idle_stops': self.idle_stops,
        }

    def may_start(self):
        """Why the agent may not start a session or enable the motors here, or None."""
        if self.simulation or self.grant.enabled:
            return None
        return (
            'The operator has not let the agent start sessions on the robot: in Helm, Teleop, input Agent, switch on '
            '"Let the agent start live sessions and enable the motors". Until then the operator starts the session and '
            'enables the motors (Idle I, then Enable E)'
        )

    async def watch(self, app=None):
        """Stop a session the agent started once the agent has called nothing for IDLE_STOP_S (aiohttp on_startup)."""
        self._watch = asyncio.get_running_loop().create_task(self._watching())

    async def unwatch(self, app=None):
        if self._watch is not None:
            self._watch.cancel()

    async def _watching(self):
        while True:
            await asyncio.sleep(WATCH_S)
            try:
                await self._check_idle()
            except Exception:  # noqa: BLE001 - the watch goes on; the next check tries again
                pass

    async def _check_idle(self):
        if not self.started or self.teleop is None:
            return
        view = await self._off(self._view)
        if view.get('phase') not in ('running', 'starting') or view.get('agent') is None:
            self.started = False  # Ended: by the agent, the operator or a fault.
            return
        if self.heard is not None and self.clock() - self.heard > IDLE_STOP_S:
            self.started = False
            self.idle_stops += 1
            self.last_call = {'tool': 'idle stop', 'at': self.clock(), 'ok': True}
            await self._off(self.teleop.stop)

    def close(self):
        token = self._camera[0] if self._camera else None
        self._camera = None
        if token is not None and self.camera_video is not None:
            self.camera_video.unsubscribe(token)

    # -- HTTP --------------------------------------------------------------------------

    def authorized(self, remote, authorization):
        if remote not in LOOPBACK:
            return False
        expected = f'Bearer {self.token}'
        return secrets.compare_digest((authorization or '').encode(), expected.encode())

    async def handle(self, request):
        """aiohttp handler for /mcp: POST one JSON-RPC message; DELETE ends the MCP session; GET has no stream."""
        from aiohttp import web

        if not self.authorized(request.remote, request.headers.get('Authorization')):
            return web.json_response({'error': 'The agent token is missing or wrong'}, status=401)
        self.heard = self.clock()
        if request.headers.get('Origin') is not None:
            return web.json_response({'error': 'Browsers may not use the agent endpoint'}, status=403)
        self._expire()
        if request.method == 'GET':
            return web.Response(status=405, headers={'Allow': 'POST, DELETE'})
        session_id = request.headers.get('Mcp-Session-Id')
        if request.method == 'DELETE':
            self.sessions.pop(session_id, None)
            return web.Response(status=204)
        try:
            message = json.loads(await request.text())
        except ValueError:
            return web.json_response(_error(None, -32700, 'Parse error'), status=400)
        if (
            not isinstance(message, dict)
            or message.get('jsonrpc') != '2.0'
            or not isinstance(message.get('method'), str)
        ):
            if isinstance(message, dict) and ('result' in message or 'error' in message):
                return web.Response(status=202)  # A response to nothing we asked: accepted, ignored.
            return web.json_response(_error(None, -32600, 'Invalid request'), status=400)
        method, ident = message['method'], message.get('id')
        if method == 'initialize':
            if len(self.sessions) >= MAX_SESSIONS:
                oldest = min(self.sessions, key=lambda k: self.sessions[k]['seen'])
                self.sessions.pop(oldest)
            session_id = secrets.token_hex(16)
            params = message.get('params') or {}
            client = (params.get('clientInfo') or {}).get('name') or 'agent'
            now = self.clock()
            self.sessions[session_id] = {'client': str(client)[:64], 'created': now, 'seen': now, 'calls': 0}
            self.clients[str(client)[:64]] = now
            if len(self.clients) > MAX_SESSIONS:
                self.clients.pop(min(self.clients, key=self.clients.get))
            asked = params.get('protocolVersion')
            result = {
                'protocolVersion': asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': SERVER_NAME, 'version': '1'},
                'instructions': INSTRUCTIONS,
            }
            return web.json_response(_result(ident, result), headers={'Mcp-Session-Id': session_id})
        if session_id not in self.sessions:
            return web.json_response(
                _error(ident, -32600, 'Unknown or expired MCP session: initialize again'), status=404
            )
        session = self.sessions[session_id]
        session['seen'] = self.clients[session['client']] = self.clock()
        if 'id' not in message:
            return web.Response(status=202)  # A notification (notifications/initialized, cancelled): nothing to say.
        if method == 'ping':
            return web.json_response(_result(ident, {}))
        if method == 'tools/list':
            return web.json_response(_result(ident, {'tools': TOOLS}))
        if method == 'tools/call':
            params = message.get('params') or {}
            name, arguments = params.get('name'), params.get('arguments') or {}
            if name not in TOOL_NAMES or not isinstance(arguments, dict):
                return web.json_response(_error(ident, -32602, f'Unknown tool {name!r}'))
            session['calls'] += 1
            content, failed = await self.call(name, arguments)
            return web.json_response(_result(ident, {'content': content, 'isError': failed}))
        return web.json_response(_error(ident, -32601, f'Method not found: {method}'))

    def _expire(self):
        now = self.clock()
        for key in [k for k, s in self.sessions.items() if now - s['seen'] > SESSION_IDLE_S]:
            self.sessions.pop(key)

    # -- tools -------------------------------------------------------------------------

    async def call(self, name, arguments):
        """([MCP content], is_error) for one tool call."""
        try:
            result = await getattr(self, f'tool_{name}')(**arguments)
        except TypeError as exc:
            content, failed = [_text({'error': f'Bad arguments for {name}: {exc}'})], True
        except (AgentError, ValueError, RuntimeError, OSError) as exc:
            content, failed = [_text({'error': str(exc) or type(exc).__name__})], True
        except Exception as exc:  # noqa: BLE001 - said to the agent as a tool error; Helm itself goes on
            content, failed = [_text({'error': f'{type(exc).__name__}: {exc}'})], True
        else:
            content = result if isinstance(result, list) else [_text(result)]
            failed = False
        self.last_call = {'tool': name, 'at': self.clock(), 'ok': not failed}
        return content, failed

    async def _plan(self, function):
        """Run planner work (kinematics, the collision model and its checks) on the agent's own thread, at a low CPU
        priority: on Minerva Helm shares its CPUs with the recording capture, which fails an episode whose head sample
        is 0.1 s late. The first episode an agent recorded failed so, as its first move loaded the collision model."""
        if self._planning is None:
            from concurrent.futures import ThreadPoolExecutor

            self._planning = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='helm-agent-plan', initializer=_yield_cpu
            )
        return await asyncio.get_running_loop().run_in_executor(self._planning, function)

    async def _off(self, function):
        return await asyncio.get_running_loop().run_in_executor(None, function)

    def _need_teleop(self):
        if self.teleop is None:
            raise AgentError('Helm was started without a teleop profile')
        return self.teleop

    def _view(self):
        return self._need_teleop().snapshot()

    def _agent_view(self, view=None):
        """The running agent session's view, or why there is none."""
        view = view if view is not None else self._view()
        if view.get('phase') not in ('running', 'starting'):
            raise AgentError(self._next_step(view))
        agent = view.get('agent')
        if agent is None:
            raise AgentError(
                'The running session is not an agent session: the operator stops it and starts one with the Agent input'
            )
        if agent.get('loading') or view.get('phase') != 'running':
            raise AgentError('The agent session is still starting')
        return agent

    def _next_step(self, view):
        if self.may_start() is None:
            return 'No session is running: call start_session, then power_on and engage'
        return (
            'No session is running: the operator starts an agent session in Helm (Teleop, input Agent, Live, Both) and '
            'enables the motors (Idle I, then Enable E); then engage'
        )

    async def _warm(self):
        """Build and warm the planner if the session lets it; a session that cannot is told so at its first move."""
        try:
            await self._setup_planner()
        except (AgentError, ValueError):
            pass

    async def _setup_planner(self):
        """The running session's planner, built and warmed (its model, kinematics and collision model loaded) the
        first time: the agent's status, engage or start of a recording does that before anything records."""
        setup = await self._off(lambda: self.teleop.agent({'op': 'setup'}))
        digest = hashlib.sha256(json.dumps(setup, sort_keys=True, default=str).encode()).hexdigest()
        if self._planner is None or self._planner[0] != digest:
            planner = AgentPlanner(setup)
            await self._plan(planner.warm)
            self._planner = (digest, planner)
        return self._planner[1]

    async def tool_status(self):
        view = await self._off(self._view)
        result = {
            'helm': 'simulation' if self.simulation else 'robot',
            'session': {
                key: view.get(key)
                for key in (
                    'phase',
                    'state',
                    'fault',
                    'held_fault',
                    'hold_reason',
                    'message',
                    'input_error',
                    'recording_fault',
                )
            },
            'frame': FRAME,
        }
        agent = view.get('agent')
        running = view.get('phase') == 'running'
        faulted = bool(view.get('fault') or view.get('held_fault'))
        # A faulted session is no session to drive: its status still answers (its fault and what comes next), without
        # the planner, whose setup a faulted session refuses (2026-12-14: status itself failed after a fault). Arms held
        # after a fault (held_fault) are one too: Engage needs a new session.
        result['agent_session'] = running and not faulted and agent is not None and not agent.get('loading')
        result['may_start_and_enable'] = self.may_start() is None
        if faulted and view.get('phase') in ('running', 'starting', 'fault'):
            result['next'] = (
                'The session faulted: Helm holds the arms where the receiver stopped them and never lowers them on its '
                'own (lowered, they come down onto the table). Ask the operator to clear the table from below the arms, '
                'then call stop_session (it lowers them to their reference first), and start a new session to go on'
            )
        elif view.get('phase') not in ('running', 'starting'):
            result['next'] = self._next_step(view)
        elif agent is None:
            result['next'] = (
                'The running session is not an agent session: the operator stops it and starts one with the Agent input'
            )
        elif view.get('state') in ('DISABLED', 'IDLE'):
            result['next'] = (
                'Call power_on, then engage'
                if self.may_start() is None
                else 'The operator enables the motors (Idle I, then Enable E); then engage'
            )
        elif view.get('state') == 'HOLD':
            result['next'] = 'Engage to drive the arms'
        result['recording'] = _recording(view)
        head = view.get('head') or {}
        joints = head.get('joints') or {}
        result['head'] = {
            'pan': joints.get('neck_z'),
            'tilt': joints.get('neck_y'),
            'following': head.get('source'),
            'fault': head.get('fault'),
        }
        tuning = view.get('tuning') or {}
        if tuning.get('enabled'):
            # Motor tuning (the direct profile on Minerva): a joint the operator's preset does not let follow holds
            # where it is, whatever it is told.
            held = [row.get('motor') for row in tuning.get('rows') or [] if row.get('follow') is False]
            result['joints_that_hold'] = held
            if held:
                result['note'] = (
                    "These joints hold where they are (the operator's motor tuning does not let them follow): "
                    + ', '.join(held)
                )
        if result['agent_session']:
            planner = await self._setup_planner()
            result['speeds_rad_s'] = sorted(set(round(v, 3) for v in planner.speeds.values()))
            measured, target = agent.get('measured') or {}, agent.get('target')
            arms = {}
            for arm in planner.arms:
                if any(m not in measured for m in planner.arms[arm]):
                    continue
                entry = {
                    'joints_rad': [round(q, 4) for q in planner.cad(arm, measured)],
                    'limits_rad': [[round(a, 3), round(b, 3)] for a, b in planner.limits(arm)],
                }
                if target is not None:
                    entry['target_rad'] = [round(q, 4) for q in planner.cad(arm, target)]
                opening = planner.opening(arm, measured)
                if opening is not None:
                    entry['gripper_opening'] = round(opening, 3)
                try:
                    position, rpy = await self._plan(lambda arm=arm: planner.hand(arm, measured))
                    entry['hand_xyz_m'] = [round(v, 4) for v in position]
                    entry['hand_rpy_rad'] = [round(v, 3) for v in rpy]
                except Exception as exc:  # noqa: BLE001 - the joints still help without the hand
                    entry['hand_error'] = str(exc) or type(exc).__name__
                arms[arm] = entry
            result['arms'] = arms
            result['move'] = agent.get('move')
            result['last_move'] = agent.get('finished')
            result['look'] = agent.get('look')
        return result

    async def tool_camera(self, role):
        if self.camera_video is None:
            raise AgentError('Helm has no live camera video here')
        if role not in getattr(self.camera_video, 'roles', {}):
            raise AgentError(f'No {role} camera here; there are {", ".join(sorted(self.camera_video.roles))}')
        if self._camera is None:
            self._camera = (await self._off(self.camera_video.subscribe), self.clock())
        self._camera = (self._camera[0], self.clock())
        self._schedule_linger()
        deadline = self.clock() + CAMERA_WAIT_S
        while True:
            status, frames = self.camera_video.snapshot()
            if role in frames:
                header, jpeg = frames[role]
                return [
                    {'type': 'image', 'data': base64.b64encode(jpeg).decode('ascii'), 'mimeType': 'image/jpeg'},
                    _text({'role': role, 'age_s': round(header['age_s'], 3), 'sequence': header['sequence']}),
                ]
            if self.clock() > deadline:
                error = (status.get('cameras') or {}).get(role, {}).get('error')
                raise AgentError(f'No fresh {role} frame: {error or "the camera is not sending"}')
            await asyncio.sleep(0.1)

    def _schedule_linger(self):
        loop = asyncio.get_running_loop()
        if self._linger is not None:
            self._linger.cancel()

        def release():
            if self._camera is not None and self.clock() - self._camera[1] >= CAMERA_LINGER_S - 1:
                token, self._camera = self._camera[0], None
                loop.run_in_executor(None, self.camera_video.unsubscribe, token)

        self._linger = loop.call_later(CAMERA_LINGER_S, release)

    async def _ask(self, request):
        self._agent_view()
        return await self._off(lambda: self.teleop.agent(request))

    async def tool_engage(self):
        await self._ask({'op': 'engage'})
        await self._warm()  # Now, before anything records.
        view = await self._settle(lambda v: v.get('state') == 'TELEOP', 10.0)
        return {'engaged': view.get('state') == 'TELEOP', 'state': view.get('state'), 'message': view.get('message')}

    async def tool_hold(self):
        await self._ask({'op': 'hold'})
        view = await self._settle(lambda v: v.get('state') == 'HOLD', 5.0)
        return {'state': view.get('state'), 'message': view.get('message')}

    async def tool_stop_move(self):
        return await self._ask({'op': 'stop'})

    async def tool_look(self, pan, tilt):
        return await self._ask({'op': 'look', 'yaw': pan, 'pitch': tilt})

    async def tool_return_to_reference(self):
        self._agent_view()
        await self._off(lambda: self.teleop.key('X'))
        return {'asked': 'return', 'note': 'The arms lower slowly to the reference; the operator enables them again'}

    async def tool_record(self, action, outcome=None, note=None):
        if action not in ('start', 'stop'):
            raise AgentError('record takes start or stop')
        if outcome is not None and (action != 'stop' or outcome not in OUTCOMES):
            raise AgentError('outcome is success or failure, given with stop')
        if note is not None and (action != 'stop' or not isinstance(note, str) or len(note) > NOTE_LENGTH):
            raise AgentError(f'note is text of at most {NOTE_LENGTH} characters, given with stop')
        self._agent_view()
        hook = (self.hooks or {}).get('record')
        if hook is None:
            raise AgentError('Recording is not available here')
        if action == 'start':
            await self._warm()  # Its first load is heavy: never in the middle of an episode.
        await hook(f'{action}_record')
        want = action == 'start'

        def settled(view):
            recording = (view.get('task') or {}).get('recording') or {}
            return bool(recording.get('active')) == want and recording.get('state') not in ('starting', 'stopping')

        view = await self._settle(settled, 10.0)
        recording = _recording(view)
        last = recording.get('last_command') or {}
        if last.get('state') == 'failed' or (want and not recording.get('active')):
            # The capture refused it (its readiness check: a fresh receiver sample, fresh cameras, the head's feed).
            raise AgentError(
                f'Recording did not {action}: '
                + (last.get('error') or recording.get('error') or 'the capture did not start within 10 s')
            )
        result = {'recording': recording}
        if action == 'stop' and (outcome is not None or note is not None):
            result['outcome'] = await self._off(lambda: _log_outcome(recording, outcome, note))
        return result

    async def tool_stop_session(self):
        await self._off(self._need_teleop().stop)
        return {'stopped': True}

    async def tool_start_session(self):
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        await self.hooks['start_session']()
        self.started = True
        view = await self._settle(
            lambda v: v.get('phase') != 'starting' and (v.get('agent') or {}).get('loading') is not True, 120.0
        )
        return {'phase': view.get('phase'), 'message': view.get('message'), 'fault': view.get('fault')}

    async def tool_return_arm(self, arm):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        if self.simulation:
            raise AgentError('The simulated arms start at their reference: there is nothing to return')
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        hook = (self.hooks or {}).get('return_arm')
        if hook is None:
            raise AgentError('Return to reference is not available here')
        return await hook(arm)

    async def tool_power_on(self):
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        self._agent_view()
        for key, state in (('I', 'IDLE'), ('E', 'HOLD')):
            await self._off(lambda key=key: self.teleop.key(key))
            view = await self._settle(lambda v, state=state: v.get('state') == state, 15.0)
            if view.get('state') != state:
                raise AgentError(f'{key} did not reach {state}: {view.get("message")}')
        return {'state': 'HOLD', 'next': 'engage'}

    async def _settle(self, done, timeout_s):
        deadline = self.clock() + timeout_s
        while True:
            view = await self._off(self._view)
            if done(view) or view.get('fault') or self.clock() > deadline:
                return view
            await asyncio.sleep(0.05)

    # Moves.

    async def tool_move_arms(
        self,
        pose=None,
        left=None,
        right=None,
        relative=False,
        left_gripper=None,
        right_gripper=None,
        duration_s=None,
        wait=True,
    ):
        agent = self._agent_view()
        planner = await self._setup_planner()
        target = self._following(agent)
        goal = {}
        if pose is not None:
            if left is not None or right is not None or relative:
                raise AgentError('A named pose moves both arms: give pose alone, or left/right')
            goal.update(planner.named(pose))
        for arm, joints in (('left', left), ('right', right)):
            if joints is None:
                continue
            if arm not in planner.arms:
                raise AgentError(f'This session has no {arm} arm')
            if not isinstance(joints, list) or len(joints) != 6 or not all(_finite(q) for q in joints):
                raise AgentError(f'{arm} is six finite joint angles')
            if relative:
                joints = [q + d for q, d in zip(planner.cad(arm, target), joints)]
            goal.update(planner.motors(arm, joints))
        for arm, opening in (('left', left_gripper), ('right', right_gripper)):
            if opening is None:
                continue
            if arm not in planner.grippers:
                raise AgentError(f'This session has no {arm} gripper')
            if not _finite(opening) or not 0 <= opening <= 1:
                raise AgentError('A gripper opening is 0 (closed) to 1 (open)')
            motor, position = planner.gripper(arm, opening)
            goal[motor] = position
        if not goal:
            raise AgentError('Nothing to move: give left, right, left_gripper or right_gripper')
        return await self._move(planner, target, goal, duration_s, wait, named=pose is not None)

    async def tool_follow_path(self, left=None, right=None, duration_s=None, wait=True):
        from robot_platform.teleop.agent_source import MAX_PATH_DURATION_S, MAX_PATH_POINTS, shortest_path_duration

        agent = self._agent_view()
        planner = await self._setup_planner()
        start = self._following(agent)
        given = {arm: path for arm, path in (('left', left), ('right', right)) if path is not None}
        if not given:
            raise AgentError('Nothing to follow: give left or right')
        if type(wait) is not bool:
            raise AgentError('wait is true or false')
        for arm, path in given.items():
            if arm not in planner.arms:
                raise AgentError(f'This session has no {arm} arm')
            if not isinstance(path, list) or not 1 <= len(path) <= MAX_PATH_POINTS:
                raise AgentError(f'{arm} is a list of 1 to {MAX_PATH_POINTS} waypoints')
            for joints in path:
                if not isinstance(joints, list) or len(joints) != 6 or not all(_finite(q) for q in joints):
                    raise AgentError(f'Each {arm} waypoint is six finite joint angles')
        if len({len(path) for path in given.values()}) != 1:
            raise AgentError('left and right have the same number of waypoints')
        points = []
        for index in range(len(next(iter(given.values())))):
            point = {}
            for arm, path in given.items():
                point.update(planner.motors(arm, path[index]))
            points.append(point)
        fastest = shortest_path_duration(start, points, planner.speeds)
        if duration_s is None:
            duration = fastest
        elif not _finite(duration_s) or duration_s < fastest - 1e-9:
            raise AgentError(f'This path takes at least {fastest:.2f} s at the agent speed')
        else:
            duration = float(duration_s)
        if duration > MAX_PATH_DURATION_S:
            raise AgentError(f'A path takes at most {MAX_PATH_DURATION_S:g} s: follow it in parts')
        checked = await self._plan(lambda: planner.check_path(start, points))
        answer = await self._ask({'op': 'path', 'points': points, 'duration_s': duration})
        result = {'move': answer['move'], 'points': len(points), 'duration_s': round(duration, 3), 'checked': checked}
        return await self._finish(planner, answer, points[-1], duration, wait, result)

    async def tool_grip(self, arm, opening, duration_s=None, wait=True):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        return await self.tool_move_arms(**{f'{arm}_gripper': opening}, duration_s=duration_s, wait=wait)

    async def tool_move_hand(self, arm, dx=0.0, dy=0.0, dz=0.0, duration_s=None, wait=True):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        delta = [dx, dy, dz]
        if not all(_finite(v) for v in delta):
            raise AgentError('dx, dy and dz are finite metres')
        if math.dist(delta, (0, 0, 0)) > MAX_HAND_STEP_M:
            raise AgentError(f'One move_hand moves the hand at most {MAX_HAND_STEP_M:g} m')
        agent = self._agent_view()
        planner = await self._setup_planner()
        target = self._following(agent)
        if arm not in planner.arms:
            raise AgentError(f'This session has no {arm} arm')
        joints = await self._plan(lambda: planner.reach(arm, target, delta))
        return await self._move(planner, target, planner.motors(arm, joints), duration_s, wait)

    def _following(self, agent):
        target = agent.get('target')
        if not agent.get('following') or target is None:
            raise AgentError('The arms are not engaged: engage first (from Hold)')
        if agent.get('move') is not None:
            # Each move is checked from where the arms are commanded: one at a time, from where the last one ended.
            raise AgentError('A move is in progress: wait for it to finish, or stop_move, then move again')
        return target

    async def _move(self, planner, start, goal, duration_s, wait, named=False):
        from robot_platform.teleop.agent_source import MAX_DURATION_S, shortest_duration

        if type(wait) is not bool:
            raise AgentError('wait is true or false')
        fastest = shortest_duration(start, goal, planner.speeds)
        if duration_s is None:
            duration = fastest
        elif not _finite(duration_s) or duration_s < fastest - 1e-9:
            raise AgentError(f'This move takes at least {fastest:.2f} s at the agent speed')
        else:
            duration = float(duration_s)
        if duration > MAX_DURATION_S:
            raise AgentError(f'A move takes at most {MAX_DURATION_S:g} s')
        checked = await self._plan(lambda: planner.check(start, goal, named=named))
        answer = await self._ask({'op': 'move', 'goal': goal, 'duration_s': duration})
        result = {'move': answer['move'], 'duration_s': round(duration, 3), 'checked': checked}
        return await self._finish(planner, answer, goal, duration, wait, result)

    async def _finish(self, planner, answer, goal, duration, wait, result):
        """Wait for move `answer` to reach `goal` and settle there (unless `wait` is False); `result` with how it
        ended."""
        if not wait:
            return result
        deadline = self.clock() + duration + WAIT_MARGIN_S
        while True:
            await asyncio.sleep(0.05)
            view = await self._off(self._view)
            agent = view.get('agent') or {}
            finished = agent.get('finished') or {}
            if finished.get('id') == answer['move'] or view.get('fault') or view.get('state') != 'TELEOP':
                break
            if self.clock() > deadline:
                result['note'] = 'Still moving when the wait ended'
                break
        reached = bool(finished.get('id') == answer['move'] and finished.get('reached'))
        grippers = {motor for motor, _, _ in planner.grippers.values()}
        joints = [name for name in goal if name not in grippers]

        def error(agent):
            measured = agent.get('measured') or {}
            if not joints or any(name not in measured for name in joints):
                return None
            return max(abs(measured[name] - goal[name]) for name in joints)

        # The arms trail their command: once it has arrived, give them a moment to settle on it.
        settle_until = self.clock() + SETTLE_S
        while reached and view.get('state') == 'TELEOP' and not view.get('fault') and self.clock() < settle_until:
            if (error(agent) or 0.0) <= SETTLED_RAD:
                break
            await asyncio.sleep(0.05)
            view = await self._off(self._view)
            agent = view.get('agent') or {}
        result.update(reached=reached, state=view.get('state'), fault=view.get('fault'))
        largest = error(agent)
        if largest is not None:
            result['largest_joint_error_rad'] = round(largest, 4)
        measured = agent.get('measured') or {}
        for arm, (motor, _, _) in planner.grippers.items():
            if motor in goal and motor in measured:
                result[f'{arm}_gripper_opening'] = round(planner.opening(arm, measured), 3)
        if result['state'] != 'TELEOP':
            result['message'] = view.get('message')
        return result


def _recording(view):
    """The capture's state for the agent: whether it records, and why not (its last command and error)."""
    task = view.get('task') or {}
    recording = task.get('recording') or {}
    out = {
        'available': view.get('task') is not None,
        'unavailable': view.get('task_unavailable'),
        # The task the next episode records, in the operator's words (data.task_text); `task` is this episode's.
        'named_task': view.get('recording_task'),
        **{key: recording.get(key) for key in ('active', 'state', 'episode', 'task', 'frames', 'complete', 'path')},
    }
    for key in ('capture_ready', 'failed', 'error', 'source_age_s'):
        if key in task:
            out[key] = task[key]
    if task.get('last_command') is not None:
        out['last_command'] = {k: task['last_command'].get(k) for k in ('action', 'state', 'error')}
    return out


def _log_outcome(recording, outcome, note):
    """Write how the agent says the episode just recorded went, as one line of OUTCOME_LOG in the session's evidence
    folder (the parent of the episode's episodes/ folder). Returns the line, or why it was not written."""
    path = recording.get('path')
    if not path:
        return {'written': False, 'reason': 'the recording names no episode file'}
    episode = Path(path)
    line = {
        'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'episode': episode.name,
        'driver': 'agent',
        'outcome': outcome,
        'note': note,
        'frames': recording.get('frames'),
        'complete': recording.get('complete'),
        'task': recording.get('task'),
    }
    try:
        with open(episode.parent.parent / OUTCOME_LOG, 'a', encoding='utf-8') as log:
            log.write(json.dumps(line, sort_keys=True) + '\n')
    except OSError as error:
        return {'written': False, 'reason': str(error)}
    return {'written': True, 'log': str(episode.parent.parent / OUTCOME_LOG), **line}


def _yield_cpu():
    """The planner thread's priority: the lowest, where the system lets a thread set its own (Linux)."""
    try:
        import threading

        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
    except (AttributeError, OSError):
        pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _compact(value, indent=0):
    """JSON with objects one key a line and lists of plain values on one line: short enough to read whole."""
    pad = ' ' * (indent + 1)
    if isinstance(value, dict) and value:
        rows = [f'{pad}{json.dumps(str(k))}: {_compact(v, indent + 1)}' for k, v in value.items()]
        return '{\n' + ',\n'.join(rows) + '\n' + ' ' * indent + '}'
    if isinstance(value, (list, tuple)) and any(isinstance(v, (dict, list, tuple)) for v in value):
        rows = [f'{pad}{_compact(v, indent + 1)}' for v in value]
        return '[\n' + ',\n'.join(rows) + '\n' + ' ' * indent + ']'
    return json.dumps(value, default=str)


def _text(value):
    return {'type': 'text', 'text': value if isinstance(value, str) else _compact(value)}


def _result(ident, result):
    return {'jsonrpc': '2.0', 'id': ident, 'result': result}


def _error(ident, code, message):
    return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': code, 'message': message}}

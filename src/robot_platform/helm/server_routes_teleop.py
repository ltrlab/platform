"""Motor, teleop, agent, settings, leaders, gripper-zero, and check-run handlers (extracted from helm.server)."""

"""Loopback-only Helm web app: the model viewer plus robot actions.

Actions need the per-process token served with the state, so another local page
cannot post them. With `live`, the stopped reader shows the arms (motors
disabled) whenever Minerva is online over the tether (helm.live_view); without
it the robot is never contacted until Connect is pressed. The reader and a
session that holds the motors are mutually exclusive: teleop, the servo sweep
(and returns and live joint sweeps) and Minerva Check take the motors from the
reader, which starts again once they end. The 3D view shows one source: the
session's arm as its receiver reads it, else the reader. The Leaders workspace
and a teleop session both need the leader USB ports, so they exclude each other.
Teleop, the servo sweep and Minerva Check exclude each other.
"""

import asyncio
import contextvars
import json
import math
from pathlib import Path
import secrets
import socket
import time
from .head_only import head_only
from .session import WIRED
from .webrtc_link import WebRTCLink

STATIC = Path(__file__).parent / 'static'
# Served before a login, so the login page has its sky, its logo and its type: these exact paths, nothing else under
# /helm. A test holds login.html and this list to each other.
LOGIN_FILES = frozenset(
    {
        '/helm/brand/ltr-white-bare.png',
        '/helm/brand/sign-in-sky.jpg',
        '/helm/fonts/atkinson-hyperlegible-mono.woff2',
        '/helm/fonts/atkinson-hyperlegible-next.woff2',
        '/helm/fonts/jersey-15.woff2',
        '/helm/sky.js',
    }
)
# Also before a login: the top of the login card, which says which robot this is (robot_plate).
ROBOT_PLATE = '/api/helm/robot'


def robot_plate(device, asset_id, ups_view, *, simulation=False):
    """Which robot this is and a few of its readings, for the top of the login card: anyone who reaches the page sees
    them. Its name, unit and host name (on its certificate already), its UPS battery and the Jetson's temperature
    and uptime (helm.ups's watch); never its address, a session, the operator's files or a serial."""
    view = ups_view or {}
    state = view.get('state') if view.get('status') == 'ok' else None
    battery = None
    if isinstance(state, dict) and state.get('sensor') == 'ok' and type(state.get('percent')) in (int, float):
        battery = {key: state.get(key) for key in ('percent', 'source', 'charge', 'level', 'minutes_left')}
        battery['shutting_down'] = bool(state.get('shutdown'))
    host = view.get('host') or {}
    temperatures = [value for value in (host.get('temperatures_c') or {}).values() if type(value) in (int, float)]
    jetson = None
    if temperatures or type(host.get('uptime_s')) in (int, float):
        jetson = {
            'temperature_c': max(temperatures) if temperatures else None,
            'uptime_s': host.get('uptime_s') if type(host.get('uptime_s')) in (int, float) else None,
        }
    name = str(device.get('robot') or 'robot')
    return {
        'robot': name[:1].upper() + name[1:],
        'unit': asset_id,
        'host': device.get('hostname'),
        'mode': 'simulation' if simulation else 'robot',
        # The UPS watch's status (helm.ups): ok, missing, stale (the robot heard), starting or unreachable.
        'reading': view.get('status') if ups_view is not None else None,
        'battery': battery,
        'jetson': jetson,
    }


RESTART_DELAY_S = 1.5  # Joint zero's Verify answers the page before Helm stops to load the new reference.


def task_phase(progress):
    """Operator text from recorded scene facts; never invent a successful outcome."""
    if progress.get('training_eligible') is False or progress.get('forbidden_contacts'):
        return 'Invalid scene contact; episode is ineligible.'
    if progress.get('dropped'):
        return 'Cube dropped outside the bucket; reset before retrying.'
    picked_up = progress.get('first_gripper') in ('left', 'right')
    if progress.get('bucket_settled'):
        if progress.get('success') and picked_up and progress.get('handoff'):
            return 'Task complete: pickup, handoff and bucket placement.'
        return 'Cube settled in the bucket; the complete pickup and handoff sequence is not confirmed.'
    if progress.get('handoff'):
        return 'Handoff complete; place the cube in the bucket.'
    if picked_up:
        giver = progress['first_gripper']
        receiver = 'right' if giver == 'left' else 'left'
        return f'{giver.capitalize()} gripper picked up the cube; hand it to the {receiver} gripper.'
    if 'cube_position' in progress:
        return 'Cube on the table; pick it up with either gripper.'
    return None


def camera_preflight(cameras, roles=('left_wrist', 'right_wrist', 'head')):
    """Count observed required streams; service or device presence alone is not readiness."""
    names = tuple(roles)
    fresh = [name for name in names if (cameras.get(name) or {}).get('fresh') is True]
    missing = [name for name in names if name not in fresh]
    result = f'{len(fresh)}/{len(names)} cameras fresh'
    if missing:
        result += '; missing or stale: ' + ', '.join(missing)
    return result


def task_visual_label(capabilities):
    """Describe the worker's actual appearance provenance, not a requested CLI mode."""
    mode = capabilities.get('visual_mode')
    if mode == 'collision_proxy':
        return 'Camera appearance: collision proxy geometry, not full CAD visuals.'
    if mode == 'cad':
        return 'Camera appearance: full CAD visuals.'
    return 'Camera appearance is not reported yet.'


# The logged-in session of the request being handled (helm.access), for the state it answers with.
from .server import CURRENT_SESSION

# The paired device (helm.pairing) the request being handled came from, or None for a person's login.
from .server import CURRENT_PAIRED

# The remote headset's WebRTC offer needs a login, not control, as its socket does: the session the device in control
# engages decides whether the head moves.
PAIR = '/api/helm/pair'  # A one-time code for a token (helm.pairing): open, the code its own check.
LOOPBACK_ADDRESSES = ('127.0.0.1', '::1')
OPEN_POSTS = ('/api/helm/logout', '/api/helm/control/claim', '/api/helm/control/release', '/api/helm/xr/remote')

# A camera viewer on a slow link (a tablet on Minerva's Wi-Fi) gets fewer, fresh frames, not a closed stream or old
# ones. About one frame waits in the connection's send buffer (VIDEO_BACKLOG) and newer ones are skipped beyond it;
# the socket's own kernel buffer is capped (VIDEO_SOCKET_BUFFER; Linux doubles it), so no second of video queues on
# the link ahead of the page's state requests. The buffer's high-water mark stays far above the backlog, so asyncio
# never pauses the stream: Python 3.10's TLS layer resumes a paused one wrongly.
VIDEO_BACKLOG = 64 * 1024
VIDEO_SOCKET_BUFFER = 32 * 1024
VIDEO_HIGH_WATER = 4 * 1024 * 1024
VIDEO_SLOW_S = 2.0  # The stream reports a slow link for this long after it last skipped a frame.


def video_backlog(transport):
    """Bytes a camera viewer's connection has yet to send."""
    return transport.get_write_buffer_size() if transport is not None and not transport.is_closing() else 0


def build_teleop_handlers(ctx):
    access = ctx['access']
    agent = ctx['agent']
    arm_return = ctx['arm_return']
    body = ctx['body']
    grippers = ctx['grippers']
    need_teleop = ctx['need_teleop']
    need_tune = ctx['need_tune']
    camera_change = ctx['camera_change']
    camera_video = ctx['camera_video']
    cameras = ctx['cameras']
    check = ctx['check']
    episodes = ctx['episodes']
    head_alone = ctx['head_alone']
    head_setup = ctx['head_setup']
    joint_zero = ctx['joint_zero']
    leaders = ctx['leaders']
    link = ctx['link']
    live_view = ctx['live_view']
    need_episodes = ctx['need_episodes']
    not_checking = ctx['not_checking']
    off_loop = ctx['off_loop']
    owner = ctx['owner']
    power_ok = ctx['power_ok']
    session = ctx['session']
    simulation_only = ctx['simulation_only']
    state_response = ctx['state_response']
    take_motors = ctx['take_motors']
    teleop = ctx['teleop']
    tune = ctx['tune']
    web = ctx['web']
    zero_settled = ctx['zero_settled']

    async def connect(request):
        await body(request)
        if teleop is not None and teleop.active and not head_alone():
            raise ValueError('Stop the teleop session before connecting to the motors')
        not_checking()
        live_view.set_enabled(True)
        if not simulation_only:
            live_view.start()
        if not link.running:
            link.connect()
        if head_setup is not None and not head_setup.reading and owner() is None:
            try:
                await off_loop(head_setup.start)
            except (OSError, ValueError, RuntimeError):
                pass
        return state_response()

    async def disconnect(request):
        await body(request)
        live_view.set_enabled(False)  # The live view stays off until Connect.
        await off_loop(link.disconnect)
        if head_setup is not None:
            await off_loop(head_setup.stop)
        return state_response()

    async def limits(request):
        payload = await body(request)
        if set(payload) != {'action', 'motor'}:
            raise ValueError('Expected action and motor')
        session.limits(payload['action'], payload['motor'])
        return state_response()

    async def save(request):
        await body(request)
        result = await off_loop(session.save_limits)
        if teleop is not None:
            await off_loop(teleop.reload_tuning)
        response = state_response()
        response.headers['X-Helm-Saved'] = result['path']
        return response

    async def direction(request):
        payload = await body(request)
        if set(payload) != {'action', 'joint'}:
            raise ValueError('Expected action and joint')
        session.direction(payload['action'], payload['joint'])
        return state_response()

    async def teleop_start(request):
        """Start a teleop session; with `replay` ({episode, speed}), a recorded episode drives the arms in place of
        the leaders (live replay), and Replay's library must know it as complete; with `policy` ({policy}), a policy
        does (policy mode); with `headset` true, the operator's controllers do (the Headset input)."""
        payload = await body(request)
        need_teleop()
        replay, policy, headset_input = payload.get('replay'), payload.get('policy'), payload.get('headset', False)
        agent_input = payload.get('agent', False)
        if type(headset_input) is not bool or type(agent_input) is not bool:
            raise ValueError('headset and agent are true or false')
        if sum((replay is not None, policy is not None, headset_input, agent_input)) > 1:
            raise ValueError(
                'A session replays an episode, runs a policy, or follows the headset or an agent: one of them'
            )
        if agent_input and agent is None:
            raise ValueError('Helm was started without the agent endpoint (--agent-token)')
        if replay is not None:
            from robot_platform.teleop.episode_source import validate_request
            from .episodes import EpisodeError

            need_episodes()
            name = validate_request(replay)['episode']
            try:
                summary = (await off_loop(lambda: episodes.episode(name)))['summary']
            except EpisodeError as exc:  # The robot is unreachable, or (EpisodeBusy) a recording runs.
                raise ValueError(f'The episode could not be read: {exc}') from None
            if not summary.get('complete'):
                raise ValueError('Only a complete episode can be replayed on the arms')
        power_ok()
        if leaders is not None and leaders.running:
            raise ValueError('Disconnect the leaders in the Leaders tab before starting teleop')
        not_checking()
        if simulation_only and (
            getattr(teleop, 'simulation', None) is None or teleop.target != 'pc' or teleop.receiver['mode'] != 'virtual'
        ):
            raise ValueError('Simulation mode needs the virtual receiver on this PC')
        if getattr(cameras, 'write_fault', None):
            raise ValueError(cameras.write_fault)
        if camera_change.locked():
            raise ValueError('A camera change is running; wait for readback before starting teleop')
        if (getattr(teleop, 'receiver', None) or {}).get('mode') == 'live' and not head_alone():
            zero_settled()
        async with camera_change:
            await take_motors(arms=not head_alone())
            teleop.start(
                confirm=payload.get('confirm') is True,
                **({'replay': replay} if replay is not None else {}),
                **({'policy': policy} if policy is not None else {}),
                **({'headset': True} if headset_input else {}),
                **({'agent': True} if agent_input else {}),
            )
        return state_response()

    async def agent_record(action):
        """The agent's Record (helm.agent): the checks the page's Record passes."""
        need_teleop()
        if action == 'start_record':
            power_ok()
            if getattr(cameras, 'write_fault', None):
                raise ValueError(cameras.write_fault)
        await off_loop(lambda: teleop.task_action(action))

    async def agent_start_session():
        """An agent session started by the agent, with the checks the page's Start passes: in simulation after the task
        scene; on the robot Live on both arms, only with the operator's grant (helm.agent.AgentGrant), which stands for
        the live confirmation (the foot switch in reach; the arms hanging in their reference pose, which the start checks
        again before any motor is powered)."""
        need_teleop()
        reason = agent.may_start()
        if reason:
            raise ValueError(reason)
        if teleop.active:
            raise ValueError('A session is already running: stop it first')
        if simulation_only and not teleop.task_configured:
            await off_loop(lambda: teleop.task_action('setup'))
        power_ok()
        if leaders is not None and leaders.running:
            raise ValueError('Disconnect the leaders in the Leaders tab before starting a session')
        not_checking()
        if simulation_only:
            if (
                getattr(teleop, 'simulation', None) is None
                or teleop.target != 'pc'
                or teleop.receiver['mode'] != 'virtual'
            ):
                raise ValueError('Simulation mode needs the virtual receiver on this PC')
        else:
            if getattr(cameras, 'write_fault', None):
                raise ValueError(cameras.write_fault)
            if camera_change.locked():
                raise ValueError('A camera change is running; wait for readback before starting')
            if teleop.receiver != {'mode': 'live', 'arm': 'both'}:
                teleop.set_receiver('live', 'both')
            zero_settled()
        async with camera_change:
            await take_motors(arms=True)
            teleop.start(agent=True, confirm=not simulation_only)

    async def agent_return_arm(arm):
        """The agent's Return to reference (helm.arm_return), with the operator's grant: it connects to read the arm,
        offers and confirms the return from those readings (the grant stands for the operator's look at the arm; the
        readings must be fresh and inside the swept range), and waits for the arm to arrive and be disabled."""
        if simulation_only:
            raise ValueError('The simulated arms start at their reference: there is nothing to return')
        reason = agent.may_start()
        if reason:
            raise ValueError(reason)
        need_tune()
        if teleop is not None and teleop.active:
            raise ValueError('Stop the session first (stop_session): an arm returns with no session running')
        not_checking()
        if tune.active:
            raise ValueError('A sweep or a return is already running')
        return await return_one(arm)

    async def read_arm(arm):
        """`arm`'s return offer (helm.arm_return) from fresh readings. Helm connects the stopped reader itself where
        it is down (as Connect does: it reads the arm, motors off) and waits for its first reading."""
        from . import arm_return as returns

        loop = asyncio.get_running_loop()
        if not link.running:
            live_view.set_enabled(True)
            link.connect()
        deadline = loop.time() + returns.READ_WAIT_S
        while True:
            try:
                return arm_return.show(arm)
            except returns.NotRead:
                if loop.time() > deadline:
                    raise
                await asyncio.sleep(0.3)

    async def return_one(arm, started=None):
        """Read `arm`, return it to its reference from that reading and wait until it is there and disabled.
        `started(offer)` is told once it moves."""
        loop = asyncio.get_running_loop()
        offer = await read_arm(arm)
        moving = [joint for joint in offer['joints'] if joint['moves']]
        off = {joint['label']: round(joint['offset'], 3) for joint in moving}
        if not moving:
            arm_return.offer = None
            return {'arm': arm, 'returned': False, 'note': 'Already at its reference'}
        offer = arm_return.confirm(arm)
        zero_settled()
        power_ok()
        await take_motors()
        arm_return.start(offer)
        if started is not None:
            started(offer)
        deadline = loop.time() + offer['seconds'] + 60.0
        await asyncio.sleep(1.0)
        while tune.active and loop.time() < deadline:
            await asyncio.sleep(0.5)
        view = tune.snapshot()
        return {
            'arm': arm,
            'off_reference_rad': off,
            'returned': not tune.active and not view.get('fault'),
            'phase': view.get('phase'),
            'message': view.get('message'),
            'fault': view.get('fault'),
        }

    return_all_task = []  # The running Return to zero, so it is not collected while it runs.

    async def run_return_all():
        """Return to zero: the left arm, then the right, each read and returned (return_one); then both read again."""
        run = arm_return.run
        try:
            for arm in ('left', 'right'):
                run.update(arm=arm, message=f'Reading the {arm} arm.')

                def moving(offer, arm=arm):
                    run['message'] = f'Returning the {arm} arm: about {math.ceil(offer["seconds"])} s.'

                result = await return_one(arm, moving)
                if result.get('note'):
                    run['arms'][arm] = 'already at zero'
                elif result['returned']:
                    run['arms'][arm] = 'returned'
                else:
                    raise ValueError(
                        f'The {arm} arm did not finish returning: {result.get("fault") or result.get("message")}'
                    )
            # Read both again: an arm stopped on its way (Stop, the foot switch) is said to be where it is.
            for arm in ('left', 'right'):
                run.update(arm=arm, message=f'Checking the {arm} arm.')
                offer = await read_arm(arm)
                off = [joint['label'] for joint in offer['joints'] if joint['moves']]
                if off:
                    raise ValueError(
                        f'The {arm} arm is still off its zero pose ({", ".join(off)}): press Return to zero again'
                    )
            run.update(phase='done', arm=None, message='Both arms are at their zero pose, disabled.')
        except Exception as exc:
            run.update(phase='failed', message=str(exc))
        finally:
            arm_return.offer = None
            return_all_task.clear()

    async def arms_return_all(request):
        """Return to zero (helm.arm_return): one confirmed press returns both arms to their reference, the left and
        then the right, and disables them. Helm connects to read them itself. Its progress is state.arm_return.run."""
        payload = await body(request)
        need_tune()
        if payload != {'confirm': True}:
            raise ValueError('Expected confirm: true')
        if teleop is not None and teleop.active:
            raise ValueError('Stop the session first: the arms return with no session running')
        not_checking()
        if return_all_task:
            raise ValueError('The arms are already returning')
        zero_settled()
        power_ok()
        arm_return.run = {'phase': 'running', 'arm': None, 'message': 'Connecting to read the arms.', 'arms': {}}
        return_all_task.append(asyncio.create_task(run_return_all()))
        return state_response()

    async def agent_grant(request):
        """Let the agent start live sessions and enable the motors itself, or stop letting it ({'enabled': bool}).
        Switching it on needs the device in control; switching it off is a stop, open to any logged-in device."""
        payload = await body(request)
        if agent is None:
            raise ValueError('Helm was started without the agent endpoint (--agent-token)')
        if set(payload) != {'enabled'}:
            raise ValueError('Expected enabled')
        device = None
        if access is not None:
            from .access import COOKIE

            device = (access.session(request.cookies.get(COOKIE)) or {}).get('device')
        agent.grant.set(payload['enabled'], device)
        return state_response()

    if agent is not None:
        agent.bind(
            teleop=teleop,
            camera_video=camera_video,
            hooks={'record': agent_record, 'start_session': agent_start_session, 'return_arm': agent_return_arm},
            simulation=simulation_only,
        )

    async def task_action(request):
        payload = await body(request)
        need_teleop()
        if set(payload) != {'action'} or payload['action'] not in ('setup', 'reset', 'start_record', 'stop_record'):
            raise ValueError('Expected task action: setup, reset, start_record or stop_record')
        if payload['action'] == 'start_record':
            power_ok()
            if getattr(cameras, 'write_fault', None):
                raise ValueError(cameras.write_fault)
        await off_loop(lambda: teleop.task_action(payload['action']))
        return state_response()

    async def teleop_stop(request):
        await body(request)
        need_teleop()
        await off_loop(teleop.stop)
        return state_response()

    async def teleop_key(request):
        payload = await body(request)
        need_teleop()
        if set(payload) != {'key'}:
            raise ValueError('Expected key')
        teleop.key(payload['key'])
        return state_response()

    async def teleop_pedal(request):
        payload = await body(request)
        need_teleop()
        if payload.get('pedal') == 'a' and getattr(cameras, 'write_fault', None):
            raise ValueError(cameras.write_fault)
        await off_loop(lambda: teleop.pedal(payload))
        return state_response()

    async def teleop_policy_task(request):
        payload = await body(request)
        need_teleop()
        if set(payload) != {'task'}:
            raise ValueError('Expected task')
        await off_loop(lambda: teleop.set_policy_task(payload['task']))
        return state_response()

    async def teleop_grip_feedback(request):
        payload = await body(request)
        need_teleop()
        await off_loop(lambda: teleop.grip_feedback(payload))
        return state_response()

    async def task_name(request):
        # The task each episode records, in the operator's words (data.task_text): nothing moves.
        payload = await body(request)
        need_teleop()
        await off_loop(lambda: teleop.recording_task_change(payload))
        return state_response()

    async def teleop_steady(request):
        payload = await body(request)
        need_teleop()
        await off_loop(lambda: teleop.steady(payload))
        return state_response()

    async def teleop_replay(request):
        """Replay's controls on a running replay: play, pause, seek, speed, another episode (which Replay's library
        must know as complete, as for a start) or the loop (TeleopCore.replay_control)."""
        payload = await body(request)
        need_teleop()
        if payload.get('action') == 'episode':
            from robot_platform.teleop.episode_source import check_episode
            from .episodes import EpisodeError

            need_episodes()
            name = check_episode(payload.get('episode'))
            try:
                summary = (await off_loop(lambda: episodes.episode(name)))['summary']
            except EpisodeError as exc:
                raise ValueError(f'The episode could not be read: {exc}') from None
            if not summary.get('complete'):
                raise ValueError('Only a complete episode can be replayed on the arms')
        await off_loop(lambda: teleop.replay(payload))
        return state_response()

    async def teleop_route(request):
        payload = await body(request)
        need_teleop()
        if set(payload) != {'action', 'motor'}:
            raise ValueError('Expected action and motor')
        await off_loop(lambda: teleop.route(payload['action'], payload['motor']))
        return state_response()

    async def teleop_manual_tuning(request):
        payload = await body(request)
        need_teleop()
        not_checking()
        await off_loop(lambda: teleop.manual_tuning(request.match_info['action'], payload))
        return state_response()

    async def settings_get(_request):
        """The Settings workspace's catalog: read-only, like the state."""
        need_teleop()
        return web.json_response(await off_loop(teleop.settings_snapshot), headers={'Cache-Control': 'no-store'})

    async def settings_action(request):
        """Apply edits to, or reset, the settings for the next teleop session; nothing reaches the motors."""
        payload = await body(request)
        need_teleop()
        action = request.match_info['action']
        if action not in ('apply', 'reset'):
            raise ValueError('Use apply or reset')
        result = await off_loop(lambda: teleop.settings_update(action, payload))
        return web.json_response(result, headers={'Cache-Control': 'no-store'})

    def need_leaders():
        if leaders is None:
            raise ValueError('Helm was started without a teleop profile')

    async def leaders_connect(request):
        await body(request)
        need_leaders()
        if teleop is not None and teleop.active:
            raise ValueError('Stop the teleop session before connecting the leaders here')
        not_checking()
        leaders.connect()
        return state_response()

    async def leaders_disconnect(request):
        await body(request)
        need_leaders()
        await off_loop(leaders.disconnect)
        return state_response()

    async def leaders_range(request):
        payload = await body(request)
        need_leaders()
        if set(payload) != {'action', 'key'}:
            raise ValueError('Expected action and key')
        leaders.act(payload['action'], payload['key'])
        return state_response()

    async def leaders_reference(request):
        await body(request)
        need_leaders()
        leaders.capture_reference()
        return state_response()

    async def leaders_save(request):
        await body(request)
        need_leaders()
        result = await off_loop(leaders.save)
        response = state_response()
        response.headers['X-Helm-Saved'] = result['path']
        return response

    async def teleop_target(request):
        payload = await body(request)
        need_teleop()
        if set(payload) != {'target'}:
            raise ValueError('Expected target')
        teleop.set_target(payload['target'])
        return state_response()

    async def teleop_receiver(request):
        payload = await body(request)
        need_teleop()
        if not set(payload) <= {'mode', 'arm', 'collision'} or 'mode' not in payload:
            raise ValueError('Expected mode and, for live, arm')
        teleop.set_receiver(payload['mode'], payload.get('arm'), payload.get('collision'))
        return state_response()

    async def connection(request):
        payload = await body(request)
        if set(payload) != {'connection'}:
            raise ValueError('Expected connection')
        not_checking()
        if teleop is not None:
            if teleop.active:
                raise ValueError('Stop the teleop session before changing the connection')
            if payload['connection'] not in WIRED and teleop.receiver['mode'] == 'live':
                raise ValueError('Live teleop runs over the wired tether; choose the virtual receiver first')
        await take_motors()  # The reader reconnects over the new connection (on its own over the tether).
        session.set_connection(payload['connection'])
        return state_response()

    async def teleop_zero(request):
        await body(request)
        need_teleop()
        await off_loop(teleop.set_zero)
        return state_response()

    async def teleop_head_restart(request):
        """Restart head: re-arm a faulted head where its receiver holds it, while the arms hold."""
        await body(request)
        need_teleop()
        await off_loop(teleop.restart_head)
        return state_response()

    async def gripper_zero_run(request):
        """Zero one gripper at its fully closed jaws, after the operator's confirmation (helm.gripper_zero)."""
        payload = await body(request)
        if not set(payload) <= {'motor', 'confirm'}:
            raise ValueError('Expected motor and confirm')
        if teleop is not None and teleop.active:
            raise ValueError('Stop the teleop session before zeroing a gripper')
        not_checking()
        if getattr(session, 'connection', 'tether') not in WIRED:
            raise ValueError('Gripper zero runs over the wired tether; choose Tether first')
        motor, confirm = payload.get('motor'), payload.get('confirm') is True
        if not confirm:
            raise ValueError('Close the gripper fully by hand, then confirm the zero')
        power_ok()
        await take_motors()  # The live reader steps aside; the zero takes the motors.
        await off_loop(lambda: grippers.zero(motor, confirm=confirm))
        return state_response()

    async def check_run(request):
        await body(request)
        if grippers is not None and grippers.running:
            raise ValueError('A gripper zero is running; wait for it to finish')
        if joint_zero is not None and joint_zero.running:
            raise ValueError('A joint zero is running; wait for it to finish')
        if check is None:
            raise ValueError('Helm was started without Minerva Check')
        if teleop is not None and teleop.active:
            raise ValueError('Stop the teleop session before running Minerva Check')
        if tune is not None and tune.active:
            raise ValueError('Stop the servo sweep before running Minerva Check')
        power_ok()
        await take_motors()  # Minerva Check reads the motors itself.
        check.start()
        return state_response()

    return {
        'agent_grant': agent_grant,
        'arms_return_all': arms_return_all,
        'check_run': check_run,
        'connect': connect,
        'connection': connection,
        'direction': direction,
        'disconnect': disconnect,
        'gripper_zero_run': gripper_zero_run,
        'leaders_connect': leaders_connect,
        'leaders_disconnect': leaders_disconnect,
        'leaders_range': leaders_range,
        'leaders_reference': leaders_reference,
        'leaders_save': leaders_save,
        'limits': limits,
        'save': save,
        'settings_action': settings_action,
        'settings_get': settings_get,
        'task_action': task_action,
        'task_name': task_name,
        'teleop_grip_feedback': teleop_grip_feedback,
        'teleop_head_restart': teleop_head_restart,
        'teleop_key': teleop_key,
        'teleop_manual_tuning': teleop_manual_tuning,
        'teleop_pedal': teleop_pedal,
        'teleop_policy_task': teleop_policy_task,
        'teleop_receiver': teleop_receiver,
        'teleop_replay': teleop_replay,
        'teleop_route': teleop_route,
        'teleop_start': teleop_start,
        'teleop_steady': teleop_steady,
        'teleop_stop': teleop_stop,
        'teleop_target': teleop_target,
        'teleop_zero': teleop_zero,
    }

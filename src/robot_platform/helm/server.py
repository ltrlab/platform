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
CURRENT_SESSION = contextvars.ContextVar('helm_session', default=None)
# The paired device (helm.pairing) the request being handled came from, or None for a person's login.
CURRENT_PAIRED = contextvars.ContextVar('helm_paired', default=None)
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


def create_app(
    session,
    link,
    *,
    teleop=None,
    leaders=None,
    check=None,
    tune=None,
    token=None,
    live=False,
    gripper_zero=None,
    simulation_only=False,
    cameras=None,
    camera_video=None,
    sim_view=None,
    episodes=None,
    ups=None,
    access=None,
    bridge=None,
    mesh_store=None,
    operator_files=None,
    calibration=None,
    network=None,
    display=None,
    head_setup=None,
    head_alignment=None,
    maps=None,
    twin=None,
    joint_zero=None,
    restart=None,
    agent=None,
):
    """`live`: keep the stopped reader running whenever Minerva is online and nothing else holds the motors
    (helm.live_view); sessions then take the motors from it instead of asking for Disconnect first.
    `episodes`: the recorded-episode library behind Replay (helm.episodes), told to read nothing while a
    recording runs. `ups`: the robot's UPS state (helm.ups.UpsWatch); while it announces a low-battery shutdown,
    nothing that moves the arms starts, and a running session and sweep are stopped (the arms lowered first).
    `access` (helm.access.Access): Helm serves other devices (on Minerva, beyond loopback): a login, one device in
    control, stopping always allowed. `bridge` (helm.bridge.BridgeHub): the GELLO bridge's state for the page.
    `mesh_store`: the 3D view's meshes, converted on the build PC (viewer.server.ModelStore). `operator_files`:
    where Helm on Minerva saves the operator's files and what its start changed there (helm.operator_files).
    `calibration` (helm.calibration.CameraCalibration): wrist camera stills during a live session, and their solve.
    `network` (helm.network.NetworkView): Minerva's network for the header and Settings, and its access point switch.
    `display` (helm.display_model.DisplayModel): the model the 3D view draws (the head model), when not the active
    one; every guide is drawn on it, the neck at the head's measured angles while a session drives it.
    `head_setup` (helm.head_setup.HeadSetup): the head's setup on Helm on Minerva (Limits tab, Head): its reader,
    reference, directions and limits. `head_alignment` (helm.head_alignment.HeadAlignment): head camera stills of the
    table's tags during a live session, their solve, and the measured mount saved for the head's pose feed.
    `maps` (helm.maps.MapLibrary): head scene captures for splat maps, and the trained maps the headset draws.
    `twin` (helm.twin.TwinCorrection): the digital twin's correction of the measured joints' zeros, for drawing only:
    the 3D view and the headset's model draw through it. `joint_zero` (helm.joint_zero.JointZero): arm joints' motor
    zeros at the zero pose (Limits tab, Joint zero); while one waits for its power cycle nothing that moves the arms
    starts. `restart()`: stop Helm so its service starts it again, as Joint zero's Verify needs to load the arms' new
    reference; None: the page says to restart it. `agent` (helm.agent.AgentDesk): the MCP endpoint (/mcp) through which
    an AI agent reads Minerva and drives an agent session; its own token, never the login."""
    from aiohttp import web
    from robot_platform.viewer.server import create_app as viewer_app, page_files
    from .live_view import LiveView
    from .telemetry import select_telemetry

    token = token or secrets.token_urlsafe(24)
    from .ups import ups_profile

    power_profile = ups_profile()  # Read once: the release's files do not change under a running Helm.
    # The login card's host name: the robot's name on the network now (ops.ssh.network_names), which the device file,
    # whose bytes bind the calibration, does not carry once a unit is renamed.
    try:
        from robot_platform.ops.ssh import network_names

        names = network_names(session.profile_path)
        plate_device = dict(session.device, hostname=names[0]) if names else session.device
    except (OSError, ValueError, KeyError, AttributeError):
        plate_device = session.device
    camera_change = asyncio.Lock()
    video_sockets = set()
    from .arm_return import ArmReturn

    arm_return = ArmReturn(session, tune) if tune is not None else None  # Return to reference (helm.arm_return).
    from .xr import Headset

    headset = Headset()  # The operator's headset steering the head (helm.xr).
    xr_steered = {'count': 0}
    # Settings → Headset's preview: the 3D view's head follows the headset while no session drives the head.
    xr_preview = {'on': False}
    if simulation_only and live:
        raise ValueError('Simulation-only Helm cannot start the physical live reader')
    if simulation_only:
        grippers = None
    else:
        from .gripper_zero import GripperZero

        grippers = gripper_zero or GripperZero(lambda: getattr(session, 'address', None) or session.device['address'])

    def head_alone():
        """Whether the teleop session drives the head alone (helm.head_only), leaving the arms to the reader."""
        return teleop is not None and head_only(getattr(teleop, 'receiver', None))

    def owner(arms=False):
        """What holds the motors, other than the reader; with `arms`, the arms' motors only."""
        if teleop is not None and teleop.active and not (arms and head_alone()):
            return 'teleop'
        if tune is not None and tune.active:
            return {'verify': 'the live joint sweep', 'return': 'the return'}.get(tune.mode, 'the servo sweep')
        if check is not None and check.running:
            return 'Minerva Check'
        if grippers is not None and grippers.running:
            return 'the gripper zero'
        if joint_zero is not None and joint_zero.running:
            return 'the joint zero'
        return None

    live_view = LiveView(session, link, lambda: owner(arms=True), head_setup=head_setup, head_owner=owner)
    live_view.enabled = live

    async def take_motors(arms=True):
        """The reader steps aside for a session that needs the motors (it starts again once they're free); the
        head's setup stops reading, so a session's head receiver has its serial port. A session of the head alone
        (`arms` False) leaves the arms' reader running."""
        if head_setup is not None:
            await off_loop(live_view.yield_head)
        if arms and not simulation_only:
            await off_loop(live_view.yield_motors)

    def guide():
        for source in (teleop, tune):
            pose = source.guide() if source is not None else None
            if pose is not None:
                return pose
        return session.guide()

    def shown():
        """What the 3D view draws: the guide, on the display model when Helm has one: the neck at the head's
        measured angles while a session drives it or its setup reads it, else (with the headset preview on) where
        the headset looks. The digital twin's correction (helm.twin) turns the measured joints by their zeros."""
        drawn, neck = posed()
        return twin.draw(drawn, neck=neck) if twin is not None else drawn

    def posed():
        """The 3D view's pose, and whether its neck's angles are measured (by a live session or the head's setup)."""
        pose = guide()
        if display is None:
            return pose, False
        head = getattr(teleop, 'head_joints', None)
        joints = head() if head is not None else None
        if joints is None and head_setup is not None:
            read = head_setup.joints()
            if read is not None:  # Each reading a pose of its own, as each headset pose is.
                return display.preview(
                    pose, read, head_setup.sequence, source='head-setup', note='read by its setup, the servos limp'
                ), True
        if joints is None and xr_preview['on']:
            return display.preview(pose, headset.angles(), headset.poses), False
        live = (getattr(teleop, 'receiver', None) or {}).get('mode') == 'live'
        return display.guide(pose, joints), joints is not None and live

    drawn = display.profile if display is not None else session.model.profile
    app = viewer_app(
        [drawn],
        drawn.id,
        guide=shown,
        index_html=STATIC / 'index.html',
        local_only=access is None,
        mesh_store=mesh_store,
    )
    pairing = None
    if access is not None:
        from .access import COOKIE, stop_request
        from .pairing import Pairing, bearer, default_path

        # Computers that reach Helm on their own (the Kitchen): a one-time code, then a token each (helm.pairing).
        pairing = Pairing(default_path(access.path))

        @web.middleware
        async def gate(request, handler):
            """Logged-in devices only, or paired ones; changes only from the device in control, except stopping."""
            path = request.path
            if path == '/mcp' and agent is not None:
                return await handler(request)  # The agent's own token and loopback (helm.agent), not a login.
            if path in ('/login', '/api/helm/login', PAIR) or (
                request.method == 'GET' and path in LOGIN_FILES | {ROBOT_PLATE}
            ):
                return await handler(request)
            access.drop_unpaired(pairing.device_ids())  # Unpaired since its last request: it has no session left.
            CURRENT_PAIRED.set(None)
            paired_token = bearer(request.headers)
            if paired_token is not None:
                device = pairing.device(paired_token)
                if device is None:
                    return web.json_response(
                        {
                            'error': 'This device is not paired with Helm, or was unpaired: pair it with a new code',
                            'paired': False,
                        },
                        status=401,
                    )
                CURRENT_PAIRED.set(device)
                if device['scope'] != 'operate':
                    if request.method not in ('GET', 'HEAD'):
                        return web.json_response(
                            {'error': f'{device["name"]} is paired to watch: it changes nothing', 'view_only': True},
                            status=403,
                        )
                    CURRENT_SESSION.set(None)
                    return await handler(request)
                session_token = access.paired_session(device, address=request.remote)
            else:
                session_token = request.cookies.get(COOKIE)
                if access.session(session_token) is None:
                    if request.method == 'GET' and not path.startswith('/api/'):
                        remote = '?remote' if 'remote' in request.query else ''  # Back to the page as it was opened.
                        raise web.HTTPFound(f'/login?next=/xr{remote}' if path == '/xr' else '/login')
                    return web.json_response({'error': 'Log in to Helm first', 'login': True}, status=401)
            CURRENT_SESSION.set(session_token)
            if request.method == 'POST' and path not in OPEN_POSTS and not access.in_control(session_token):
                payload = None
                try:
                    payload = await request.json()
                except Exception:  # noqa: BLE001 - not JSON: not a stop either
                    pass
                if not stop_request(path, payload):
                    holder = access.view(session_token)['holder']
                    who = f'{holder["device"]} has control' if holder else 'No device has control'
                    return web.json_response(
                        {'error': f'View only: {who}. Take control first.', 'view_only': True}, status=403
                    )
            return await handler(request)

        app.middlewares.append(gate)

    def authorized(request):
        if not secrets.compare_digest(request.headers.get('X-Helm-Token', ''), token):
            raise web.HTTPForbidden(text='Missing or invalid Helm session token')

    async def body(request):
        authorized(request)
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError('Expected a JSON object')
        if simulation_only:
            allowed = {
                '/api/helm/teleop/start',
                '/api/helm/teleop/stop',
                '/api/helm/teleop/key',
                '/api/helm/teleop/pedal',
                '/api/helm/teleop/route',
                '/api/helm/teleop/zero',
                '/api/helm/teleop/head/restart',
                '/api/helm/teleop/target',
                '/api/helm/teleop/receiver',
                '/api/helm/settings/apply',
                '/api/helm/settings/reset',
                '/api/helm/leaders/connect',
                '/api/helm/leaders/disconnect',
                '/api/helm/leaders/range',
                '/api/helm/leaders/reference',
                '/api/helm/leaders/save',
                '/api/helm/teleop/tuning/apply',
                '/api/helm/teleop/tuning/save',
                '/api/helm/teleop/tuning/restore',
                '/api/helm/task',
                '/api/helm/task/name',
                '/api/helm/teleop/policy_task',
                '/api/helm/teleop/grip_feedback',
                '/api/helm/teleop/steady',
                '/api/helm/teleop/replay',
                '/api/helm/xr/zero',
                '/api/helm/xr/preview',
                '/api/helm/sim/view',
                '/api/helm/teleop/head/look',
                # Who holds Helm (with --access, a headset or a tablet logs in and takes control): no robot in it.
                '/api/helm/control/claim',
                '/api/helm/control/release',
                '/api/helm/logout',
            }
            # Replay's Keep or Discard: a line beside the episode on this PC (helm.episode_worker), no robot in it.
            review = request.path.startswith('/api/helm/episodes/') and request.path.endswith('/review')
            if request.path not in allowed and not review:
                raise ValueError('Simulation mode cannot operate or calibrate the physical robot')
            if request.path.endswith('/teleop/target') and payload.get('target') != 'pc':
                raise ValueError('Simulation mode runs on this PC only')
            if request.path.endswith('/teleop/receiver') and payload.get('mode') != 'virtual':
                raise ValueError('Simulation mode cannot select a physical receiver')
        return payload

    def state_response():
        state = session.snapshot()
        state['link'] = {'running': link.running}
        state['live_view'] = live_view.snapshot()
        state['teleop'] = teleop.snapshot() if teleop is not None else None
        state['leaders'] = leaders.snapshot() if leaders is not None else None
        state['check'] = check.snapshot() if check is not None else None
        state['tune'] = tune.snapshot() if tune is not None else None
        state['gripper_zero'] = grippers.snapshot() if grippers is not None else None
        state['ups'] = ups.snapshot() if ups is not None else None
        # Settings → Power: the pack as this release describes it, and whether software can cut the arms' power.
        state['power'] = {
            'ups_profile': power_profile if ups is not None else None,
            'arms_cutoff': session.device.get('programmatic_power_cutoff'),
        }
        state['calibration'] = calibration.snapshot() if calibration is not None else None
        state['head_alignment'] = head_alignment.snapshot() if head_alignment is not None else None
        state['maps'] = maps.snapshot() if maps is not None else None
        state['twin'] = twin.snapshot() if twin is not None else None
        state['joint_zero'] = (
            dict(joint_zero.snapshot(), restarts=restart is not None) if joint_zero is not None else None
        )
        state['mode'] = 'simulation' if simulation_only else 'robot'
        state['agent'] = agent.snapshot() if agent is not None else None
        state['arm_return'] = arm_return.snapshot() if arm_return is not None else None
        task = (state['teleop'] or {}).get('task')
        if simulation_only and task is not None:
            task['display_phase'] = task_phase(task.get('task') or {})
            task['display_visual'] = task_visual_label(task.get('capabilities') or {})
        elif task is not None:
            task['camera_summary'] = camera_preflight(
                task.get('cameras') or {}, task.get('camera_roles') or ('left_wrist', 'right_wrist', 'head')
            )
        # The model's joint telemetry from the one source the 3D view shows: a running session, else the reader.
        state['telemetry'] = select_telemetry(state)
        if display is not None:  # For the model the 3D view draws, as its guide is.
            state['telemetry'] = display.telemetry(state['telemetry'])
        state['action_token'] = token
        state['access'] = access.view(CURRENT_SESSION.get()) if access is not None else {'enabled': False}
        state['pairing'] = pairing.snapshot() if pairing is not None else None
        state['bridge'] = bridge.snapshot() if bridge is not None else None
        state['network'] = None
        if network is not None:  # With the headset's links on the network and the access point.
            state['network'] = network.snapshot()
            state['network']['links'] = network.links(state['network'])
        state['xr'] = dict(headset.status(), preview=xr_preview['on'], preview_available=display is not None)
        state['head_setup'] = head_setup.snapshot() if head_setup is not None else None
        state['operator_files'] = operator_files
        return web.json_response(state, headers={'Cache-Control': 'no-store'})

    async def off_loop(function):
        return await asyncio.get_running_loop().run_in_executor(None, function)

    def need_teleop():
        if teleop is None:
            raise ValueError('Helm was started without a teleop profile')

    def need_tune():
        if tune is None:
            raise ValueError('Helm was started without a servo-sweep profile')

    def power_ok():
        """Nothing that moves the arms starts while Minerva's UPS is shutting the Jetson down."""
        reason = ups.refusal() if ups is not None else None
        if reason:
            raise ValueError(reason)

    def ups_shutdown(_record):
        """Minerva's UPS is about to power the Jetson off: end what holds the arms through their own stop paths
        (the loop lowers an enabled arm before the receiver closes); a recording first, so its episode is kept."""
        if teleop is not None and teleop.active:
            recording = (teleop.snapshot().get('task') or {}).get('recording') or {}
            if recording.get('active') or recording.get('state') in ('starting', 'recording'):
                try:
                    teleop.task_action('stop_record')
                except Exception:
                    pass  # Stopping the session still ends the recording.
            teleop.stop()
        if tune is not None and tune.active:
            tune.stop()

    if ups is not None and ups.on_shutdown is None:
        ups.on_shutdown = ups_shutdown

    def zero_settled():
        """Nothing that moves the arms starts while a joint zero waits for its power cycle (helm.joint_zero), or
        while Helm restarts to load the reference Verify recorded."""
        reason = joint_zero.blocking() if joint_zero is not None else None
        if reason:
            raise ValueError(reason)

    def not_checking():
        if grippers is not None and grippers.running:
            raise ValueError('A gripper zero is running; wait for it to finish')
        if joint_zero is not None and joint_zero.running:
            raise ValueError('A joint zero is running; wait for it to finish')
        if check is not None and check.running:
            raise ValueError('Minerva Check is running; wait for it to finish')
        if tune is not None and tune.active:
            raise ValueError('The servo sweep is running; finish or stop it first')

    from .server_routes_device import build_device_handlers
    from .server_routes_teleop import build_teleop_handlers

    _ctx = {
        'pairing': pairing,
        'video_sockets': video_sockets,
        'ups': ups,
        'sim_view': sim_view,
        'plate_device': plate_device,
        'need_tune': need_tune,
        'need_teleop': need_teleop,
        'grippers': grippers,
        'access': access,
        'agent': agent,
        'arm_return': arm_return,
        'body': body,
        'calibration': calibration,
        'camera_change': camera_change,
        'camera_video': camera_video,
        'cameras': cameras,
        'check': check,
        'display': display,
        'episodes': episodes,
        'head_alignment': head_alignment,
        'head_alone': head_alone,
        'head_setup': head_setup,
        'headset': headset,
        'joint_zero': joint_zero,
        'leaders': leaders,
        'link': link,
        'live_view': live_view,
        'maps': maps,
        'network': network,
        'not_checking': not_checking,
        'off_loop': off_loop,
        'owner': owner,
        'power_ok': power_ok,
        'restart': restart,
        'session': session,
        'simulation_only': simulation_only,
        'state_response': state_response,
        'take_motors': take_motors,
        'teleop': teleop,
        'token': token,
        'tune': tune,
        'twin': twin,
        'web': web,
        'xr_preview': xr_preview,
        'xr_steered': xr_steered,
        'zero_settled': zero_settled,
    }
    from .server_routes_media import build_media_handlers

    _media_h = build_media_handlers(_ctx)
    _ctx.update(_media_h)
    camera_apply_reason = _media_h['camera_apply_reason']
    camera_frame = _media_h['camera_frame']
    camera_get = _media_h['camera_get']
    camera_live = _media_h['camera_live']
    camera_set = _media_h['camera_set']
    control_claim = _media_h['control_claim']
    control_release = _media_h['control_release']
    episode_frame = _media_h['episode_frame']
    episode_get = _media_h['episode_get']
    episode_name = _media_h['episode_name']
    episode_review = _media_h['episode_review']
    episodes_list = _media_h['episodes_list']
    login = _media_h['login']
    login_page = _media_h['login_page']
    logout = _media_h['logout']
    model_mapping = _media_h['model_mapping']
    need_cameras = _media_h['need_cameras']
    need_episodes = _media_h['need_episodes']
    pair = _media_h['pair']
    pairing_code = _media_h['pairing_code']
    pairing_unpair = _media_h['pairing_unpair']
    person_only = _media_h['person_only']
    plate = _media_h['plate']
    policies_list = _media_h['policies_list']
    replay_busy = _media_h['replay_busy']
    sim_view_request = _media_h['sim_view_request']
    state = _media_h['state']
    teleop_head_look = _media_h['teleop_head_look']
    _teleop_h = build_teleop_handlers(_ctx)
    _ctx.update(_teleop_h)
    _device_h = build_device_handlers(_ctx)
    agent_grant = _teleop_h['agent_grant']
    arms_return_all = _teleop_h['arms_return_all']
    check_run = _teleop_h['check_run']
    connect = _teleop_h['connect']
    connection = _teleop_h['connection']
    direction = _teleop_h['direction']
    disconnect = _teleop_h['disconnect']
    gripper_zero_run = _teleop_h['gripper_zero_run']
    leaders_connect = _teleop_h['leaders_connect']
    leaders_disconnect = _teleop_h['leaders_disconnect']
    leaders_range = _teleop_h['leaders_range']
    leaders_reference = _teleop_h['leaders_reference']
    leaders_save = _teleop_h['leaders_save']
    limits = _teleop_h['limits']
    save = _teleop_h['save']
    settings_action = _teleop_h['settings_action']
    settings_get = _teleop_h['settings_get']
    task_action = _teleop_h['task_action']
    task_name = _teleop_h['task_name']
    teleop_grip_feedback = _teleop_h['teleop_grip_feedback']
    teleop_head_restart = _teleop_h['teleop_head_restart']
    teleop_key = _teleop_h['teleop_key']
    teleop_manual_tuning = _teleop_h['teleop_manual_tuning']
    teleop_pedal = _teleop_h['teleop_pedal']
    teleop_policy_task = _teleop_h['teleop_policy_task']
    teleop_receiver = _teleop_h['teleop_receiver']
    teleop_replay = _teleop_h['teleop_replay']
    teleop_route = _teleop_h['teleop_route']
    teleop_start = _teleop_h['teleop_start']
    teleop_steady = _teleop_h['teleop_steady']
    teleop_stop = _teleop_h['teleop_stop']
    teleop_target = _teleop_h['teleop_target']
    teleop_zero = _teleop_h['teleop_zero']
    calibration_action = _device_h['calibration_action']
    calibration_thumbnail = _device_h['calibration_thumbnail']
    check_live = _device_h['check_live']
    head_alignment_action = _device_h['head_alignment_action']
    head_alignment_thumbnail = _device_h['head_alignment_thumbnail']
    head_clearance_save = _device_h['head_clearance_save']
    head_corner = _device_h['head_corner']
    head_direction = _device_h['head_direction']
    head_limits = _device_h['head_limits']
    head_limits_save = _device_h['head_limits_save']
    head_read = _device_h['head_read']
    head_reference = _device_h['head_reference']
    joint_zero_action = _device_h['joint_zero_action']
    map_capture = _device_h['map_capture']
    map_splat = _device_h['map_splat']
    maps_listing = _device_h['maps_listing']
    network_ap = _device_h['network_ap']
    remote_link = _device_h['remote_link']
    tune_configure = _device_h['tune_configure']
    tune_key = _device_h['tune_key']
    tune_save = _device_h['tune_save']
    tune_start = _device_h['tune_start']
    tune_stop = _device_h['tune_stop']
    twin_action = _device_h['twin_action']
    xr_page = _device_h['xr_page']
    xr_preview_switch = _device_h['xr_preview_switch']
    xr_remote = _device_h['xr_remote']
    xr_socket = _device_h['xr_socket']
    xr_wrists = _device_h['xr_wrists']
    xr_zero = _device_h['xr_zero']

    async def startup(_app):
        if live:
            live_view.start()
        if ups is not None:
            ups.start()

    async def shutdown(_app):
        # Preserve guarded motor shutdown priority; preview clients never delay it.
        live_view.close()
        if ups is not None:
            await off_loop(ups.close)
        if tune is not None:
            await off_loop(tune.stop)
        if teleop is not None:
            await off_loop(teleop.stop)
        if leaders is not None:
            await off_loop(leaders.disconnect)
        if head_setup is not None:
            await off_loop(head_setup.stop)
        if not simulation_only:
            await off_loop(link.disconnect)
        await asyncio.gather(
            *(asyncio.wait_for(ws.close(code=1001, message=b'Helm shutting down'), 1.0) for ws in list(video_sockets)),
            return_exceptions=True,
        )
        await remote_link.close()
        if camera_video is not None:
            await off_loop(camera_video.close)
        if episodes is not None:
            await off_loop(episodes.close)
        if head_setup is not None:
            await off_loop(head_setup.close)

    app.on_startup.append(startup)
    app.on_shutdown.append(shutdown)
    app.router.add_get('/api/helm/cameras/live', camera_live)
    app.router.add_post('/api/helm/sim/view', sim_view_request)
    app.router.add_get('/xr', xr_page)
    app.router.add_post('/api/helm/network/ap', network_ap)
    app.router.add_get('/api/helm/xr', xr_socket)
    app.router.add_post('/api/helm/xr/remote', xr_remote)
    app.router.add_post('/api/helm/xr/zero', xr_zero)
    app.router.add_get('/api/helm/xr/wrists', xr_wrists)
    app.router.add_post('/api/helm/xr/preview', xr_preview_switch)
    app.router.add_post('/api/helm/head/read', head_read)
    app.router.add_post('/api/helm/head/reference', head_reference)
    app.router.add_post('/api/helm/head/direction', head_direction)
    app.router.add_post('/api/helm/head/limits', head_limits)
    app.router.add_post('/api/helm/head/limits/save', head_limits_save)
    app.router.add_post('/api/helm/head/corner', head_corner)
    app.router.add_post('/api/helm/head/clearance/save', head_clearance_save)
    app.router.add_get('/api/helm/cameras', camera_get)
    app.router.add_post('/api/helm/cameras/{role}', camera_set)
    app.router.add_get('/api/helm/cameras/{role}/frame', camera_frame)
    app.router.add_get('/api/helm/state', state)
    if agent is not None:
        app.router.add_route('*', '/mcp', agent.handle)
        app.router.add_post('/api/helm/agent/grant', agent_grant)
        app.on_startup.append(agent.watch)
        app.on_cleanup.append(agent.unwatch)
    app.router.add_get(ROBOT_PLATE, plate)
    if access is not None:
        app.router.add_get('/login', login_page)
        app.router.add_post('/api/helm/login', login)
        app.router.add_post('/api/helm/logout', logout)
        app.router.add_post('/api/helm/control/claim', control_claim)
        app.router.add_post('/api/helm/control/release', control_release)
        app.router.add_post(PAIR, pair)
        app.router.add_post('/api/helm/pairing/code', pairing_code)
        app.router.add_post('/api/helm/pairing/unpair', pairing_unpair)
    app.router.add_post('/api/helm/connect', connect)
    app.router.add_post('/api/helm/disconnect', disconnect)
    app.router.add_post('/api/helm/connection', connection)
    app.router.add_post('/api/helm/limits', limits)
    app.router.add_post('/api/helm/limits/save', save)
    app.router.add_post('/api/helm/direction', direction)
    app.router.add_post('/api/helm/task', task_action)
    app.router.add_post('/api/helm/task/name', task_name)
    app.router.add_post('/api/helm/teleop/start', teleop_start)
    app.router.add_post('/api/helm/teleop/stop', teleop_stop)
    app.router.add_post('/api/helm/teleop/key', teleop_key)
    app.router.add_post('/api/helm/teleop/pedal', teleop_pedal)
    app.router.add_post('/api/helm/teleop/policy_task', teleop_policy_task)
    app.router.add_post('/api/helm/teleop/grip_feedback', teleop_grip_feedback)
    app.router.add_post('/api/helm/teleop/steady', teleop_steady)
    app.router.add_post('/api/helm/teleop/replay', teleop_replay)
    app.router.add_post('/api/helm/teleop/route', teleop_route)
    app.router.add_post('/api/helm/teleop/tuning/{action}', teleop_manual_tuning)
    app.router.add_get('/api/helm/settings', settings_get)
    app.router.add_post('/api/helm/settings/{action}', settings_action)
    app.router.add_post('/api/helm/teleop/zero', teleop_zero)
    app.router.add_post('/api/helm/teleop/head/restart', teleop_head_restart)
    app.router.add_post('/api/helm/teleop/head/look', teleop_head_look)
    app.router.add_post('/api/helm/teleop/target', teleop_target)
    app.router.add_post('/api/helm/teleop/receiver', teleop_receiver)
    app.router.add_post('/api/helm/leaders/connect', leaders_connect)
    app.router.add_post('/api/helm/leaders/disconnect', leaders_disconnect)
    app.router.add_post('/api/helm/leaders/range', leaders_range)
    app.router.add_post('/api/helm/leaders/reference', leaders_reference)
    app.router.add_post('/api/helm/leaders/save', leaders_save)
    app.router.add_post('/api/helm/check/run', check_run)
    app.router.add_post('/api/helm/check/live', check_live)
    app.router.add_post('/api/helm/grippers/zero', gripper_zero_run)
    app.router.add_post('/api/helm/joint-zero/{action}', joint_zero_action)
    app.router.add_get('/api/helm/calibration/thumbnail', calibration_thumbnail)
    app.router.add_post('/api/helm/calibration/{action}', calibration_action)
    app.router.add_get('/api/helm/head-alignment/thumbnail', head_alignment_thumbnail)
    app.router.add_post('/api/helm/head-alignment/{action}', head_alignment_action)
    app.router.add_post('/api/helm/twin/{action}', twin_action)
    app.router.add_get('/api/helm/maps', maps_listing)
    app.router.add_get('/api/helm/maps/{name}/map.splat', map_splat)
    app.router.add_post('/api/helm/maps/capture', map_capture)
    app.router.add_post('/api/helm/tune/configure', tune_configure)
    app.router.add_post('/api/helm/tune/start', tune_start)
    app.router.add_post('/api/helm/arms/return-all', arms_return_all)
    app.router.add_post('/api/helm/tune/key', tune_key)
    app.router.add_post('/api/helm/tune/stop', tune_stop)
    app.router.add_post('/api/helm/tune/save', tune_save)
    app.router.add_get('/api/helm/episodes', episodes_list)
    app.router.add_get('/api/helm/policies', policies_list)
    app.router.add_get('/api/helm/episodes/{session}/{episode}', episode_get)
    app.router.add_get('/api/helm/episodes/{session}/{episode}/frame/{index}/{role}', episode_frame)
    app.router.add_post('/api/helm/episodes/{session}/{episode}/review', episode_review)
    app.router.add_get('/helm/{name:.*}', page_files(STATIC))
    return app

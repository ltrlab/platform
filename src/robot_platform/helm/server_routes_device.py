"""Calibration, head-alignment, joint-zero, twin, maps, XR, head-setup, and tune handlers (extracted from helm.server)."""

import sys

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


def _server_mod():
    return sys.modules['robot_platform.helm.server']


def build_device_handlers(ctx):
    access = ctx['access']
    body = ctx['body']
    grippers = ctx['grippers']
    need_teleop = ctx['need_teleop']
    need_tune = ctx['need_tune']
    calibration = ctx['calibration']
    camera_video = ctx['camera_video']
    cameras = ctx['cameras']
    check = ctx['check']
    connection = ctx['connection']
    display = ctx['display']
    head_alignment = ctx['head_alignment']
    head_alone = ctx['head_alone']
    head_setup = ctx['head_setup']
    headset = ctx['headset']
    joint_zero = ctx['joint_zero']
    live_view = ctx['live_view']
    maps = ctx['maps']
    network = ctx['network']
    not_checking = ctx['not_checking']
    off_loop = ctx['off_loop']
    owner = ctx['owner']
    power_ok = ctx['power_ok']
    restart = ctx['restart']
    session = ctx['session']
    state_response = ctx['state_response']
    take_motors = ctx['take_motors']
    teleop = ctx['teleop']
    token = ctx['token']
    tune = ctx['tune']
    twin = ctx['twin']
    web = ctx['web']
    xr_preview = ctx['xr_preview']
    xr_steered = ctx['xr_steered']
    zero_settled = ctx['zero_settled']

    def need_calibration():
        if calibration is None:
            raise ValueError('Camera calibration runs with Helm on Minerva and a teleop profile')

    async def calibration_thumbnail(_request):
        """The last still's small JPEG, its tags outlined; the page asks once per still."""
        need_calibration()
        jpeg = calibration.thumbnail()
        if jpeg is None:
            raise web.HTTPNotFound(text='No still yet')
        return web.Response(body=jpeg, content_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    async def calibration_action(request):
        """Capture a still, undo the last, start a new run, or solve (helm.calibration); none moves a motor."""
        payload = await body(request)
        need_calibration()
        action = request.match_info['action']
        if action in ('capture', 'undo'):
            if set(payload) != {'role'}:
                raise ValueError('Expected role')
            role = payload['role']
            await off_loop(lambda: calibration.capture(role) if action == 'capture' else calibration.undo(role))
        elif action in ('new', 'solve'):
            if payload:
                raise ValueError('Expected no fields')
            await off_loop(calibration.new_run if action == 'new' else calibration.solve)
        else:
            raise web.HTTPNotFound()
        return state_response()

    def need_head_alignment():
        if head_alignment is None:
            raise ValueError('Head camera alignment runs with Helm on Minerva and a teleop profile')

    async def head_alignment_thumbnail(_request):
        """The last head still's small JPEG, its tags outlined."""
        need_head_alignment()
        jpeg = head_alignment.thumbnail()
        if jpeg is None:
            raise web.HTTPNotFound(text='No still yet')
        return web.Response(body=jpeg, content_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    async def head_alignment_action(request):
        """Capture a head still, undo the last, start a new run, solve, or save the solve as the head's camera file
        (helm.head_alignment); none moves a motor."""
        payload = await body(request)
        need_head_alignment()
        actions = {
            'capture': head_alignment.capture,
            'undo': head_alignment.undo,
            'new': head_alignment.new_run,
            'solve': head_alignment.solve,
            'save': head_alignment.save,
        }
        action = actions.get(request.match_info['action'])
        if action is None:
            raise web.HTTPNotFound()
        if payload:
            raise ValueError('Expected no fields')
        await off_loop(action)
        return state_response()

    async def joint_zero_action(request):
        """Joint zero (helm.joint_zero): `zero` sets the chosen arm joints' motor zeros where the arm is, after the
        operator's confirmation that it is at the zero pose; `verify`, after the motors' power cycle, reads them and
        records the arms' new reference, then Helm restarts to load it. Both read the motors stopped: the live reader
        steps aside, nothing is enabled."""
        payload = await body(request)
        action = request.match_info['action']
        if action not in ('zero', 'verify'):
            raise web.HTTPNotFound()
        if joint_zero is None:
            raise ValueError("Joint zero runs with Helm on Minerva, which keeps the arms' reference with its files")
        if not set(payload) <= ({'motors', 'confirm'} if action == 'zero' else {'confirm'}):
            raise ValueError('Expected motors and confirm' if action == 'zero' else 'Expected confirm')
        if teleop is not None and teleop.active and not head_alone():
            raise ValueError('Stop the teleop session first: the joint zero reads the arms itself')
        not_checking()
        if getattr(session, 'connection', 'tether') not in WIRED:
            raise ValueError('Joint zero runs over the wired tether; choose Tether first')
        confirm = payload.get('confirm') is True
        if action == 'zero':
            motors = payload.get('motors')
            if not confirm:
                raise ValueError('Hold the arm at the zero pose (every joint at 0 in the 3D view), then confirm')
            power_ok()
            await take_motors()  # The live reader steps aside; the zero takes the motors.
            await off_loop(lambda: joint_zero.zero(motors, confirm=True))
        else:
            if not confirm:
                raise ValueError("Switch the motors' power off and on, leave the arm at the zero pose, then confirm")
            await take_motors()
            report = await off_loop(lambda: joint_zero.verify(confirm=True))
            if report.get('restart') and restart is not None:
                # The page gets its answer first; the service starts Helm again with the new reference.
                asyncio.get_running_loop().call_later(_server_mod().RESTART_DELAY_S, restart)
        return state_response()

    async def twin_action(request):
        """Apply the digital twin's correction (helm.twin) or remove it; drawing only, so neither moves a motor or
        changes a zero."""
        payload = await body(request)
        if twin is None:
            raise ValueError("The digital twin's correction runs with Helm on Minerva and a teleop profile")
        action = {'apply': twin.apply, 'clear': twin.clear}.get(request.match_info['action'])
        if action is None:
            raise web.HTTPNotFound()
        if payload:
            raise ValueError('Expected no fields')
        await off_loop(action)
        return state_response()

    def need_maps():
        if maps is None:
            raise ValueError('Splat maps run with Helm on Minerva and a teleop profile')

    async def maps_listing(_request):
        """The trained maps (newest first) and Minerva's pose in each world, as the headset reads them."""
        need_maps()
        return web.json_response(await off_loop(maps.listing), headers={'Cache-Control': 'no-store'})

    async def map_splat(request):
        """A trained map's compact Gaussians (xr_splat.js draws them)."""
        need_maps()
        try:
            path = maps.splat(request.match_info['name'])
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc))
        return web.FileResponse(path, headers={'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store'})

    async def map_capture(request):
        """A head scene capture for a map, recorded on the robot as the operator looks around (helm.maps); it moves
        no motor."""
        payload = await body(request)
        need_maps()
        if set(payload) != {'seconds'}:
            raise ValueError('Expected seconds')
        await off_loop(lambda: maps.capture(payload['seconds']))
        return state_response()

    async def network_ap(request):
        """Minerva's access point on or off (helm.network, robot_platform.ops.network). Not while something holds the
        motors: the access point takes Minerva's Wi-Fi, which a session's leader link or viewer may be using."""
        payload = await body(request)
        if network is None:
            raise ValueError("Minerva's network is switched from Helm on Minerva")
        if set(payload) != {'on'} or type(payload['on']) is not bool:
            raise ValueError('Expected on: true or false')
        busy = owner()
        if busy is not None:
            raise ValueError(f"Stop {busy} first: switching the access point moves Minerva's Wi-Fi")
        await off_loop(lambda: network.set_ap(payload['on']))
        return state_response()

    async def xr_page(_request):
        return web.FileResponse(STATIC / 'xr.html', headers={'Cache-Control': 'no-store'})

    def xr_steer(connection, data):
        """A pose from the headset's socket or its WebRTC channel, on `connection`: to the running session's head and
        arms, and now and then what the head does with it, for the page (None otherwise)."""
        pose = headset.receive(connection, data)
        if pose is None:
            return None
        running = teleop is not None and teleop.head_pose(*pose)
        # The controllers that came with it, as Helm checked them, to a headset session's grab and drag.
        hands = {
            hand: {key: value for key, value in headset.hands[hand].items() if key != 'at'}
            for hand in (data.get('hands') or {})
            if hand in headset.hands
        }
        if hands and teleop is not None and hasattr(teleop, 'hands'):
            teleop.hands(hands, headset.epoch, headset.zero_yaw)
        xr_steered['count'] += 1
        if xr_steered['count'] % 15 != 1:  # Now and then: what the head does with it.
            return None
        head = ((teleop.snapshot() if teleop is not None else None) or {}).get('head') or {}
        return {
            'type': 'status',
            'steering': bool(running),
            'head': head.get('state'),
            'source': head.get('source'),
            'head_fault': head.get('fault'),
            **headset.status(),
        }

    def xr_channel_pose(text, owner):
        """A message on a remote headset's pose channel. It steers only for the login that opened the link, on that
        login's socket; a message that is not a good pose is dropped, as the channel has no way to say so."""
        import json as _json

        if not headset.connection or headset.owner != owner:
            return
        try:
            data = _json.loads(text)
            reply = xr_steer(headset.connection, data) if isinstance(data, dict) else None
        except (ValueError, TypeError):
            return
        if reply is not None:
            remote_link.status(reply)

    remote_link = _server_mod().WebRTCLink(camera_video, xr_channel_pose)

    async def xr_remote(request):
        """A remote headset's WebRTC offer (helm.webrtc_link): its answer. The same login and token as its socket."""
        payload = await body(request)
        sdp, kind = payload.get('sdp'), payload.get('type')
        if not isinstance(sdp, str) or kind != 'offer' or len(sdp) > 128 * 1024:
            raise ValueError('A WebRTC offer is its sdp and type')
        owner = CURRENT_SESSION.get() if access is not None else None
        if headset.connection and headset.owner != owner:  # As the socket: it would end that headset's picture.
            raise ValueError(
                f'{headset.device or "Another headset"} is steering the head: stop head tracking there first'
            )
        return web.json_response(await remote_link.offer(sdp, kind, owner))

    async def xr_socket(request):
        """The headset's poses (helm.xr): each, as yaw and pitch from the zero, to the running teleop session's head.
        A logged-in device's page with Helm's action token, not control: the session the device in control engages
        decides whether the head moves. One device's headset at a time (helm.xr.Headset)."""
        import json as _json

        if request.headers.get('Origin') not in (None, f'{request.scheme}://{request.host}'):
            raise web.HTTPForbidden(text='Cross-origin headset stream rejected')
        if not secrets.compare_digest(request.query.get('token', ''), token):
            raise web.HTTPForbidden(text='Missing or invalid Helm session token')
        owner = CURRENT_SESSION.get() if access is not None else None
        device = (access.view(owner)['device'] if access is not None else None) or 'The headset'
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=1024, compress=False)
        await ws.prepare(request)
        try:
            connection = headset.connect(owner, device)
        except ValueError as exc:
            await ws.send_json({'type': 'error', 'error': str(exc), 'busy': True})
            await ws.close()
            return ws
        try:
            async for message in ws:
                if message.type != web.WSMsgType.TEXT:
                    continue
                try:
                    data = _json.loads(message.data)
                    kind = data.get('type') if isinstance(data, dict) else None
                    if kind in ('zero', 'start'):
                        (headset.zero if kind == 'zero' else headset.start)(connection)
                        await ws.send_json(
                            {
                                'type': 'status',
                                'zeroed': kind == 'zero',
                                'restarted': kind == 'start',
                                **headset.status(),
                            }
                        )
                        continue
                    reply = xr_steer(connection, data)
                except ValueError as exc:
                    await ws.send_json({'type': 'error', 'error': str(exc)})
                    continue
                if reply is not None:
                    await ws.send_json(reply)
        finally:
            headset.disconnect(connection)
        return ws

    async def xr_zero(request):
        await body(request)
        headset.zero()
        return state_response()

    async def xr_wrists(_request):
        """The wrist cameras' mounts on the model's links, for the headset's wrist pictures (helm.xr.wrist_mounts):
        the newest wrist calibration's, else the nominal mount."""
        from .xr import wrist_mounts

        if calibration is not None:
            cameras, root = calibration.config['cameras'], calibration.root
        else:
            from robot_platform.vision.rig import load_rig

            cameras, root = load_rig()['cameras'], None
        mounts = await off_loop(lambda: wrist_mounts(cameras, root))
        return web.json_response({'mounts': mounts}, headers={'Cache-Control': 'no-store'})

    def need_head_setup():
        if head_setup is None:
            raise ValueError('The head is set up in Helm on Minerva, beside its servo board')

    async def head_read(request):
        """Read the head (its servos limp), or stop. Not while a session holds the motors."""
        payload = await body(request)
        if set(payload) != {'on'} or not isinstance(payload['on'], bool):
            raise ValueError('Expected {"on": true} or {"on": false}')
        need_head_setup()
        if payload['on']:
            held = owner()
            if held:
                raise ValueError(f'The head is read once {held} has ended')
            live_view.set_head_enabled(True)
            await off_loop(head_setup.start)
        else:
            live_view.set_head_enabled(False)
            await off_loop(head_setup.stop)
        return state_response()

    async def head_reference(request):
        await body(request)
        need_head_setup()
        await off_loop(head_setup.set_reference)
        return state_response()

    async def head_direction(request):
        payload = await body(request)
        if set(payload) != {'action', 'joint'}:
            raise ValueError('Expected action and joint')
        need_head_setup()
        await off_loop(lambda: head_setup.direction(payload['action'], payload['joint']))
        return state_response()

    async def head_limits(request):
        payload = await body(request)
        if set(payload) != {'action', 'motor'}:
            raise ValueError('Expected action and motor')
        need_head_setup()
        await off_loop(lambda: head_setup.limit(payload['action'], payload['motor']))
        return state_response()

    async def head_limits_save(request):
        await body(request)
        need_head_setup()
        result = await off_loop(head_setup.save_limits)
        response = state_response()
        response.headers['X-Helm-Saved'] = result['path']
        return response

    async def head_corner(request):
        """A shoulder corner: `record` the head's pose now (turned and tilted down until just clear), or `clear` them."""
        payload = await body(request)
        if set(payload) != {'action'}:
            raise ValueError('Expected action: record or clear')
        need_head_setup()
        await off_loop(lambda: head_setup.corner(payload['action']))
        return state_response()

    async def head_clearance_save(request):
        await body(request)
        need_head_setup()
        result = await off_loop(head_setup.save_clearance)
        response = state_response()
        response.headers['X-Helm-Saved'] = result['path']
        return response

    async def xr_preview_switch(request):
        """Settings → Headset: the 3D view's head follows the headset, or not. Display only."""
        payload = await body(request)
        if set(payload) != {'on'} or not isinstance(payload['on'], bool):
            raise ValueError('Expected {"on": true} or {"on": false}')
        if payload['on'] and display is None:
            raise ValueError('The 3D view has no head model to preview')
        xr_preview['on'] = payload['on']
        return state_response()

    def need_tune():
        if tune is None:
            raise ValueError('Helm was started without a teleop profile')

    async def tune_configure(request):
        payload = await body(request)
        need_tune()
        if not set(payload) <= {'arm', 'joints', 'mode', 'target', 'absent'} or 'arm' not in payload:
            raise ValueError('Expected arm, and optionally joints, mode, target and absent (an unplugged gripper)')
        tune.configure(
            arm=payload['arm'],
            joints=payload.get('joints'),
            mode=payload.get('mode', 'live'),
            target=payload.get('target'),
            verify=False,
            absent=payload.get('absent'),
        )
        return state_response()

    async def tune_start(request):
        payload = await body(request)
        need_tune()
        if grippers is not None and grippers.running:
            raise ValueError('A gripper zero is running; wait for it to finish')
        if joint_zero is not None and joint_zero.running:
            raise ValueError('A joint zero is running; wait for it to finish')
        if teleop is not None and teleop.active:
            raise ValueError('Stop the teleop session before the servo sweep')
        if check is not None and check.running:
            raise ValueError('Minerva Check is running; wait for it to finish')
        receiver = getattr(tune, 'receiver', None) or {}
        if receiver.get('mode') == 'live' and receiver.get('arm') != 'head':
            zero_settled()
        power_ok()
        await take_motors()
        tune.start(confirm=payload.get('confirm') is True)
        return state_response()

    async def tune_key(request):
        payload = await body(request)
        need_tune()
        if set(payload) != {'key'}:
            raise ValueError('Expected key')
        tune.key(payload['key'])
        return state_response()

    async def tune_stop(request):
        await body(request)
        need_tune()
        await off_loop(tune.stop)
        return state_response()

    async def tune_save(request):
        payload = await body(request)
        need_tune()
        if set(payload) != {'motors'} or not isinstance(payload['motors'], list):
            raise ValueError('Expected motors')
        await off_loop(lambda: tune.save(payload['motors']))
        return state_response()

    async def check_live(request):
        payload = await body(request)
        need_tune()
        if check is None:
            raise ValueError('Helm was started without Minerva Check')
        if not set(payload) <= {'arm', 'confirm'} or payload.get('arm') not in ('left', 'right'):
            raise ValueError('Expected arm (left or right)')
        if teleop is not None and teleop.active:
            raise ValueError('Stop the teleop session before the live joint sweep')
        check.live_ready(payload['arm'])
        zero_settled()
        power_ok()
        await take_motors()
        tune.configure(arm=payload['arm'], mode='live', verify=True)
        tune.start(confirm=payload.get('confirm') is True)
        return state_response()

    return {
        'calibration_action': calibration_action,
        'calibration_thumbnail': calibration_thumbnail,
        'check_live': check_live,
        'head_alignment_action': head_alignment_action,
        'head_alignment_thumbnail': head_alignment_thumbnail,
        'head_clearance_save': head_clearance_save,
        'head_corner': head_corner,
        'head_direction': head_direction,
        'head_limits': head_limits,
        'head_limits_save': head_limits_save,
        'head_read': head_read,
        'head_reference': head_reference,
        'joint_zero_action': joint_zero_action,
        'map_capture': map_capture,
        'map_splat': map_splat,
        'maps_listing': maps_listing,
        'network_ap': network_ap,
        'remote_link': remote_link,
        'tune_configure': tune_configure,
        'tune_key': tune_key,
        'tune_save': tune_save,
        'tune_start': tune_start,
        'tune_stop': tune_stop,
        'twin_action': twin_action,
        'xr_page': xr_page,
        'xr_preview_switch': xr_preview_switch,
        'xr_remote': xr_remote,
        'xr_socket': xr_socket,
        'xr_wrists': xr_wrists,
        'xr_zero': xr_zero,
    }

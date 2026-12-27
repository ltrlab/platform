"""Access/auth, episodes, policies, camera, and live-video handlers (extracted from helm.server)."""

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


def build_media_handlers(ctx):
    pairing = ctx['pairing']
    access = ctx['access']
    body = ctx['body']
    camera_change = ctx['camera_change']
    camera_video = ctx['camera_video']
    cameras = ctx['cameras']
    episodes = ctx['episodes']
    need_teleop = ctx['need_teleop']
    off_loop = ctx['off_loop']
    plate_device = ctx['plate_device']
    session = ctx['session']
    sim_view = ctx['sim_view']
    simulation_only = ctx['simulation_only']
    state_response = ctx['state_response']
    teleop = ctx['teleop']
    token = ctx['token']
    ups = ctx['ups']
    video_sockets = ctx['video_sockets']
    web = ctx['web']

    async def state(_request):
        return state_response()

    async def login_page(_request):
        return web.FileResponse(STATIC / 'login.html', headers={'Cache-Control': 'no-store'})

    async def plate(_request):
        """Before a login too (robot_plate): read from memory, so asking often costs the robot nothing."""
        card = robot_plate(
            plate_device,
            session.asset_id,
            ups.snapshot() if ups is not None else None,
            simulation=simulation_only,
        )
        return web.json_response(card, headers={'Cache-Control': 'no-store'})

    async def login(request):
        """A password and a device name for a session cookie (helm.access)."""
        if access is None:
            raise ValueError('This Helm needs no login')
        payload = await request.json()
        if not isinstance(payload, dict) or set(payload) - {'password', 'device'}:
            raise ValueError('Expected password and device')
        try:
            session_token = await off_loop(
                lambda: access.login(payload.get('password', ''), device=payload.get('device'), address=request.remote)
            )
        except PermissionError as exc:
            return web.json_response({'error': str(exc)}, status=429)
        except ValueError as exc:
            return web.json_response({'error': str(exc)}, status=401)
        from .access import COOKIE, SESSION_S

        response = web.json_response({'ok': True})
        response.set_cookie(
            COOKIE,
            session_token,
            httponly=True,
            samesite='Strict',
            secure=request.secure,
            max_age=int(SESSION_S),
            path='/',
        )
        return response

    async def logout(request):
        await body(request)
        from .access import COOKIE

        access.logout(CURRENT_SESSION.get())
        response = web.json_response({'ok': True})
        response.del_cookie(COOKIE, path='/')
        return response

    async def pair(request):
        """A computer trades a one-time code for a token of its own (helm.pairing). Before any login: the code is the
        check. Over HTTPS only, or on loopback, so the token is never sent in the clear."""
        from .pairing import PairingError

        if not request.secure and request.remote not in LOOPBACK_ADDRESSES:
            return web.json_response({'error': 'Pair with Helm over HTTPS only'}, status=403)
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 - not JSON
            payload = None
        if not isinstance(payload, dict) or not isinstance(payload.get('code'), str) or len(payload['code']) > 64:
            raise ValueError('Pairing is {"code": "XXXX-XXXX", "device": "what this computer is"}')
        try:
            paired_token, device = await off_loop(
                lambda: pairing.pair(payload['code'], device=payload.get('device'), address=request.remote)
            )
        except PairingError as exc:
            return web.json_response({'error': str(exc)}, status=403)
        print(f'Helm: paired {device["name"]} ({device["scope"]}) from {request.remote}', flush=True)
        return web.json_response({'token': paired_token, 'device': device})

    def person_only(what):
        if CURRENT_PAIRED.get() is not None:
            raise web.HTTPForbidden(
                text=json.dumps({'error': f'Only a person logged in to Helm {what}'}), content_type='application/json'
            )

    async def pairing_code(request):
        """A one-time code to pair a computer (helm.pairing), shown once to the person who made it."""
        payload = await body(request)
        person_only('makes a pairing code')
        made_by = access.view(CURRENT_SESSION.get())['device'] or 'a person'
        code, expires_at = await off_loop(
            lambda: pairing.make_code(payload.get('name'), payload.get('scope', 'watch'), made_by=made_by)
        )
        return web.json_response(
            {
                'code': code,
                'expires_in_s': round(expires_at - time.time()),
                'pairing': pairing.snapshot(),
            }
        )

    async def pairing_unpair(request):
        """Unpair a computer: its token stops working at once. Any logged-in device may, as with stopping."""
        payload = await body(request)
        person_only('unpairs a device')
        device = str(payload.get('id') or '')
        if not await off_loop(lambda: pairing.unpair(device)):
            raise ValueError(f'No paired device {device}')
        access.drop_unpaired(pairing.device_ids())
        print(f'Helm: unpaired {device}', flush=True)
        return state_response()

    async def control_claim(request):
        """This device takes control of Helm (from whichever had it)."""
        await body(request)
        access.claim(CURRENT_SESSION.get())
        return state_response()

    async def control_release(request):
        await body(request)
        access.release(CURRENT_SESSION.get())
        return state_response()

    def camera_apply_reason():
        if simulation_only:
            return 'Simulation mode cannot access physical cameras'
        if cameras is None:
            return 'Camera settings are not configured'
        if getattr(cameras, 'write_fault', None):
            return cameras.write_fault
        if camera_change.locked():
            return 'A camera change is running; wait for readback'
        if teleop is not None:
            task = teleop.snapshot().get('task') or {}
            recording = task.get('recording') or {}
            if (
                teleop.active
                or recording.get('active')
                or recording.get('state') in ('starting', 'recording', 'stopping', 'finishing')
            ):
                return 'Stop the teleop session and capture before changing camera settings'
        return None

    def need_cameras():
        if simulation_only:
            raise ValueError('Simulation mode cannot access physical cameras')
        if cameras is None:
            raise ValueError('Camera settings are not configured')

    replay_busy_at = [-1.0, None]

    def replay_busy():
        """Why Replay may not read now: a recording runs on the same robot CPUs and disk. Cached briefly, since
        every uncached frame asks."""
        now = time.monotonic()
        if now - replay_busy_at[0] > 0.25:
            reason = None
            if teleop is not None:
                recording = (teleop.snapshot().get('task') or {}).get('recording') or {}
                if recording.get('active') or recording.get('state') in (
                    'starting',
                    'recording',
                    'stopping',
                    'finishing',
                ):
                    reason = 'Replay waits while a recording is running'
            replay_busy_at[:] = [now, reason]
        return replay_busy_at[1]

    if episodes is not None:
        episodes.busy = replay_busy

    def need_episodes():
        if episodes is None:
            raise ValueError('Replay is not configured in this Helm')

    def episode_name(request):
        return f'{request.match_info["session"]}/{request.match_info["episode"]}'

    async def episodes_list(_request):
        need_episodes()
        return web.json_response(await off_loop(episodes.listing), headers={'Cache-Control': 'no-store'})

    def model_mapping():
        """Motor -> URDF joint, scale, offset and unit: how a recorded position poses the 3D model, as the stopped
        reader's telemetry maps it (helm.telemetry.stopped_packet), and the head's servos as its setup maps them
        (neck.head.model_mapping): without them Replay left the neck still while the recording turned it."""
        from contextlib import nullcontext

        mapping, transmissions = getattr(session, 'mapping', None) or {}, getattr(session, 'transmissions', None) or []
        with getattr(session, 'lock', None) or nullcontext():
            rows = {
                row['motor']: dict(joint=joint, scale=row['sign'], offset=row['offset_rad'], unit='rad')
                for joint, row in mapping.items()
            }
            for entry in transmissions:
                scale = entry['metres_per_motor_rad']
                rows[entry['motor']] = dict(
                    joint=entry['joint'],
                    scale=scale,
                    unit='m',
                    offset=entry['joint_reference_m'] - scale * entry['motor_reference_rad'],
                )
        reference = teleop.head_reference() if hasattr(teleop, 'head_reference') else None
        if reference is not None:
            from robot_platform.neck.head import model_mapping as head_mapping

            try:
                rows.update(head_mapping(reference))
            except (KeyError, TypeError, ValueError):
                pass  # A reference that cannot map leaves the neck at rest, as before.
        return rows

    async def episode_get(request):
        from .episodes import EpisodeBusy

        need_episodes()
        name = episode_name(request)
        try:
            data = await off_loop(lambda: episodes.episode(name))
        except EpisodeBusy as exc:
            return web.json_response({'error': str(exc), 'busy': True}, status=409)
        return web.json_response(dict(data, model_mapping=model_mapping()), headers={'Cache-Control': 'no-store'})

    async def policies_list(_request):
        """Policy mode's choices: the exported policies on the robot, read by Replay's worker."""
        need_episodes()
        return web.json_response(await off_loop(episodes.policies), headers={'Cache-Control': 'no-store'})

    async def episode_review(request):
        """Keep or Discard an episode for training, with an optional note; refused while a recording runs."""
        from .episodes import EpisodeBusy

        payload = await body(request)
        need_episodes()
        if not set(payload) <= {'verdict', 'note'} or 'verdict' not in payload:
            raise ValueError('Expected verdict (keep, discard or null) and optionally a note')
        name = episode_name(request)
        try:
            record = await off_loop(lambda: episodes.review(name, payload['verdict'], payload.get('note', '')))
        except EpisodeBusy as exc:
            return web.json_response({'error': str(exc), 'busy': True}, status=409)
        return web.json_response({'review': record}, headers={'Cache-Control': 'no-store'})

    async def episode_frame(request):
        from .episodes import EpisodeBusy

        need_episodes()
        name, role = episode_name(request), request.match_info['role']
        try:
            index = int(request.match_info['index'])
        except ValueError:
            raise ValueError('A frame index is a whole number') from None
        try:
            jpeg = await off_loop(lambda: episodes.frame(name, index, role))
        except EpisodeBusy as exc:
            return web.json_response({'error': str(exc), 'busy': True}, status=409)
        # A complete episode never changes: the browser may keep its frames; a partial one might still grow.
        cache = 'private, max-age=86400, immutable' if episodes.complete(name) else 'no-store'
        return web.Response(body=jpeg, content_type='image/jpeg', headers={'Cache-Control': cache})

    async def camera_get(_request):
        need_cameras()
        result = await off_loop(cameras.snapshot)
        reason = camera_apply_reason()
        return web.json_response(
            dict(result, can_apply=reason is None, reason=reason), headers={'Cache-Control': 'no-store'}
        )

    async def camera_set(request):
        payload = await body(request)
        need_cameras()
        if set(payload) != {'name', 'value'}:
            raise ValueError('Expected camera control name and value')
        reason = camera_apply_reason()
        if reason:
            raise ValueError(reason)
        # The lock is acquired before yielding. Session start shares this fence,
        # including its stopped-reader handoff, so it cannot race a remote write.
        async with camera_change:
            pending = asyncio.create_task(
                off_loop(lambda: cameras.set(request.match_info['role'], payload['name'], payload['value']))
            )
            try:
                result = await asyncio.shield(pending)
            except asyncio.CancelledError:
                # A disconnected HTTP client cannot release the start fence while
                # its finite camera operation might still change exposure.
                await pending
                raise
        return web.json_response(result, headers={'Cache-Control': 'no-store'})

    async def camera_frame(request):
        need_cameras()
        jpeg = await off_loop(lambda: cameras.frame(request.match_info['role']))
        return web.Response(body=jpeg, content_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    async def sim_view_request(request):
        """Aim the simulation's overview (simulation.live_cameras.ViewControl) where the page's view points it, held to
        what it draws; each request keeps it drawn a few seconds. Simulation only."""
        payload = await body(request)
        if sim_view is None:
            raise ValueError('The overview is only in simulation')
        return web.json_response({'view': sim_view(payload)}, headers={'Cache-Control': 'no-store'})

    async def teleop_head_look(request):
        """Aim the running session's head for when no headset steers it (helm.head_teleop.HeadTeleop.aim)."""
        payload = await body(request)
        need_teleop()
        return web.json_response(
            {'look': await off_loop(lambda: teleop.head_look(payload))}, headers={'Cache-Control': 'no-store'}
        )

    async def camera_live(request):
        # In simulation `camera_video` relays the simulated cameras (helm.cli: camera_video.local_relay on the task
        # scene's loopback endpoints); it is never a physical camera.
        if camera_video is None:
            raise ValueError('Live camera video is not configured')
        # WebSocket handshakes are GET: the ordinary POST origin guard does not apply.
        if request.headers.get('Origin') not in (None, f'{request.scheme}://{request.host}'):
            raise web.HTTPForbidden(text='Cross-origin camera stream rejected')
        if not secrets.compare_digest(request.query.get('token', ''), token):
            raise web.HTTPForbidden(text='Missing or invalid Helm session token')
        from .camera_video import browser_packet

        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=4096, compress=False)
        await ws.prepare(request)
        transport = request.transport
        if transport is not None:
            transport.set_write_buffer_limits(high=VIDEO_HIGH_WATER)
            raw = transport.get_extra_info('socket')
            if raw is not None:
                raw.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, VIDEO_SOCKET_BUFFER)
        video_sockets.add(ws)
        # A viewer may want some cameras only (?roles=head: the headset's screen), not every camera's frames; the
        # headset's 3D picture asks for the head camera's frames with their depth (?roles=head_depth).
        wanted = {role for role in request.query.get('roles', '').split(',') if role}
        from .camera_video import DEPTH_ROLE, OVERVIEW_ROLE

        acquiring = asyncio.create_task(off_loop(lambda: camera_video.subscribe(depth=DEPTH_ROLE in wanted)))
        try:
            viewer = await asyncio.shield(acquiring)
        except asyncio.CancelledError:
            viewer = await acquiring
            await off_loop(lambda: camera_video.unsubscribe(viewer))
            video_sockets.discard(ws)
            raise
        viewer_heartbeat = {'sequence': None, 'at': asyncio.get_running_loop().time()}

        async def close_video(code=1000, message=b''):
            try:
                await asyncio.wait_for(ws.close(code=code, message=message), 1.0)
            except asyncio.TimeoutError:
                if request.transport is not None:
                    request.transport.close()

        async def publish():
            sent, status_at, skipped_at = {}, 0.0, None
            try:
                while not ws.closed:
                    status, frames = camera_video.snapshot()
                    now = asyncio.get_running_loop().time()
                    if now - viewer_heartbeat['at'] > 3.0:
                        await close_video(code=1008, message=b'Viewer heartbeat expired')
                        return
                    status['viewer_heartbeat'] = viewer_heartbeat['sequence']
                    status['link'] = 'slow' if skipped_at is not None and now - skipped_at < VIDEO_SLOW_S else 'ok'
                    if now - status_at >= 0.25:
                        await asyncio.wait_for(ws.send_json(status), 0.5)
                        status_at = now
                    for role, (header, jpeg) in frames.items():
                        if viewer_heartbeat['sequence'] is None or (wanted and role not in wanted):
                            continue
                        if role in (DEPTH_ROLE, OVERVIEW_ROLE) and role not in wanted:
                            continue  # The head's depth and the overview go only to a viewer that asks by name.
                        if header['sequence'] == sent.get(role):
                            continue
                        if _server_mod().video_backlog(transport) > VIDEO_BACKLOG:
                            skipped_at = now  # The link is behind: newer frames go next tick, or later.
                            break
                        # Recheck per role after any previous blocked socket send.
                        _current_status, current_frames = camera_video.snapshot()
                        current = current_frames.get(role)
                        if current is None:
                            continue
                        header, jpeg = current
                        header = dict(header, viewer_heartbeat=viewer_heartbeat['sequence'])
                        await asyncio.wait_for(ws.send_bytes(browser_packet(header, jpeg)), 0.5)
                        sent[role] = header['sequence']
                    await asyncio.sleep(0.1)
            except (ConnectionError, RuntimeError, asyncio.TimeoutError):
                await close_video()

        publisher = asyncio.create_task(publish())
        try:
            async for message in ws:
                if message.type == web.WSMsgType.TEXT:
                    try:
                        value = message.json()
                        sequence = value.get('sequence')
                        if (
                            set(value) != {'type', 'sequence'}
                            or value['type'] != 'heartbeat'
                            or type(sequence) is not int
                            or not 0 <= sequence <= 2**53 - 1
                        ):
                            raise ValueError('Invalid viewer heartbeat')
                        if viewer_heartbeat['sequence'] is not None and sequence <= viewer_heartbeat['sequence']:
                            raise ValueError('Viewer heartbeat did not advance')
                        viewer_heartbeat.update(sequence=sequence, at=asyncio.get_running_loop().time())
                    except (ValueError, TypeError, AttributeError):
                        await close_video(code=1008, message=b'Invalid read-only viewer heartbeat')
                elif message.type == web.WSMsgType.BINARY:
                    await close_video(code=1008, message=b'Camera stream is read-only')
        finally:

            async def release_viewer():
                publisher.cancel()
                await asyncio.gather(publisher, return_exceptions=True)
                video_sockets.discard(ws)
                await off_loop(lambda: camera_video.unsubscribe(viewer))

            # aiohttp can cancel a disconnected request during its first cleanup
            # await. The subscriber release must still finish in that case.
            releasing = asyncio.create_task(release_viewer())
            try:
                await asyncio.shield(releasing)
            except asyncio.CancelledError:
                await releasing
                raise
        return ws

    return {
        'camera_apply_reason': camera_apply_reason,
        'camera_frame': camera_frame,
        'camera_get': camera_get,
        'camera_live': camera_live,
        'camera_set': camera_set,
        'control_claim': control_claim,
        'control_release': control_release,
        'episode_frame': episode_frame,
        'episode_get': episode_get,
        'episode_name': episode_name,
        'episode_review': episode_review,
        'episodes_list': episodes_list,
        'login': login,
        'login_page': login_page,
        'logout': logout,
        'model_mapping': model_mapping,
        'need_cameras': need_cameras,
        'need_episodes': need_episodes,
        'pair': pair,
        'pairing_code': pairing_code,
        'pairing_unpair': pairing_unpair,
        'person_only': person_only,
        'plate': plate,
        'policies_list': policies_list,
        'replay_busy': replay_busy,
        'sim_view_request': sim_view_request,
        'state': state,
        'teleop_head_look': teleop_head_look,
    }

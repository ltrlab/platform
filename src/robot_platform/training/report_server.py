"""The training PC's report over HTTP (docs/data/PIPELINE_REPORT.md): what it shows and, if asked to, what it starts.

It listens on this computer alone unless told otherwise, and then only with a token. Another program asks it, never
a web page: a request that says which page it came from is refused, so no site open in this computer's browser can
read it or start anything. Nothing it can start reaches a robot.
"""

import asyncio
import hmac
import json
import os
import re
import secrets

from aiohttp import web

from . import jobs
from .report import Report
from .store import NAME, StoreError, iso

PORT = 8796
LOOPBACK = ('127.0.0.1', 'localhost', '::1')
TOKEN_FILE = 'report-token'  # In the data folder: the token other computers ask with, made the first time.
TRIES = ('success', 'dropped_cube', 'hit_something', 'timeout', 'stopped')
REPORT = web.AppKey('report', Report)
MAKING = web.AppKey('making', dict)
ONE = web.AppKey('one', asyncio.Lock)  # One video is made at a time.
MAX_BODY = 64 * 1024


def answer(value, status=200):
    return web.json_response(value, status=status, headers={'Cache-Control': 'no-store'})


def wrong(words, status=400):
    return answer({'error': words}, status)


def guard(host, port, token):
    """Every request's checks: who may ask."""
    loopback = host in LOOPBACK
    names = {f'{name}:{port}' for name in ('127.0.0.1', 'localhost', '[::1]')}

    @web.middleware
    async def check(request, handler):
        if 'Origin' in request.headers or request.headers.get('Sec-Fetch-Site') not in (None, 'none'):
            return wrong('This answers programs, not web pages', 403)
        if loopback and request.headers.get('Host') not in names:
            return wrong('This answers on this computer only', 403)
        if token is not None:
            given = request.headers.get('Authorization', '')
            if not hmac.compare_digest(given.encode(), f'Bearer {token}'.encode()):
                return wrong('The token is missing or wrong', 401)
        try:
            return await handler(request)
        except jobs.Busy as exc:
            return wrong(str(exc), 409)
        except StoreError as exc:
            return wrong(str(exc), 404 if 'There is no' in str(exc) else 400)

    return check


def project_of(request):
    name = request.match_info['project']
    if not NAME.match(name):
        raise StoreError('There is no such project')
    return request.app[REPORT].store.project(name)


async def off_loop(function, *args):
    return await asyncio.get_running_loop().run_in_executor(None, function, *args)


async def body(request):
    if request.content_length is not None and request.content_length > MAX_BODY:
        raise StoreError('That is too much to send')
    try:
        value = await request.json()
    except (ValueError, UnicodeDecodeError):
        raise StoreError('Send JSON') from None
    if not isinstance(value, dict):
        raise StoreError('Send named values')
    return value


def may_start(request):
    if not request.app[REPORT].allow_start:
        raise web.HTTPForbidden(
            text=json.dumps({'error': 'This computer only shows its work: start it there'}),
            content_type='application/json',
        )


# -- showing ---------------------------------------------------------------------------------------------------------


async def status(request):
    return answer(await off_loop(request.app[REPORT].status))


async def project(request):
    found = project_of(request)
    return answer(await off_loop(request.app[REPORT].project, found['name']))


async def made(request, path, make):
    """A file made for looking at: served once it is there, 202 while it is being made (one at a time)."""
    making = request.app[MAKING]
    if path.is_file():
        return web.FileResponse(path, headers={'Cache-Control': 'private, max-age=3600'})
    task = making.get(path)
    if task is not None and task.done():
        making.pop(path)
        if task.exception() is not None:
            return wrong(f'The pictures could not be read: {task.exception()}', 500)
        task = None
    if task is None:

        async def once():
            async with request.app[ONE]:
                if not path.is_file():
                    await off_loop(make, path)

        making[path] = asyncio.ensure_future(once())
    try:
        await asyncio.wait_for(asyncio.shield(making[path]), 1.5)  # Most stills and some videos: worth the wait.
    except asyncio.TimeoutError:
        return answer({'state': 'preparing'}, 202)
    except Exception as exc:  # noqa: BLE001 - whatever is wrong with the file is said.
        making.pop(path, None)
        return wrong(f'The pictures could not be read: {exc}', 500)
    making.pop(path, None)
    return web.FileResponse(path, headers={'Cache-Control': 'private, max-age=3600'})


async def demonstration_media(request):
    from robot_platform.data.episode_video import episode_still, episode_video

    report, found = request.app[REPORT], project_of(request)
    source = report.episode(found['name'], request.match_info['id'])
    kind, suffix = (episode_video, '.mp4') if request.match_info['media'] == 'video' else (episode_still, '.jpg')
    path = report.store.data / 'cache' / found['name'] / (source.stem + suffix)
    return await made(request, path, lambda out: kind(source, out))


async def try_media(request):
    report, found = request.app[REPORT], project_of(request)
    path = report.try_video(found['name'], request.match_info['score'], request.match_info['n'])
    if request.match_info['media'] == 'poster':
        path = path.with_suffix('.jpg')
        if not path.is_file():
            return wrong('There is no picture of that try', 404)
    return web.FileResponse(path, headers={'Cache-Control': 'private, max-age=3600'})


# -- starting --------------------------------------------------------------------------------------------------------


async def start_job(request):
    may_start(request)
    asked = await body(request)
    store = request.app[REPORT].store
    name = asked.get('project')
    if not isinstance(name, str) or not NAME.match(name):
        raise StoreError('Say which project')
    job = await off_loop(jobs.start, store, name, asked.get('step'), asked.get('options') or {})
    return answer(job, 201)


async def stop_job(request):
    may_start(request)
    identity = request.match_info['id']
    if not re.match(r'^[A-Za-z0-9-]{1,120}$', identity):
        raise StoreError('There is no such job')
    return answer(await off_loop(jobs.stop, request.app[REPORT].store, identity))


async def new_project(request):
    may_start(request)
    asked = await body(request)
    report = request.app[REPORT]
    made_ = report.store.create(
        str(asked.get('name')),
        title=asked.get('title'),
        source=asked.get('source', 'simulation'),
        wanted=asked.get('wanted'),
        learn_from=asked.get('learn_from'),
    )
    return answer(await off_loop(report.brief, made_), 201)


async def review(request):
    may_start(request)
    asked, report, found = await body(request), request.app[REPORT], project_of(request)
    verdict, note = asked.get('verdict'), asked.get('note') or ''
    if verdict not in ('keep', 'discard', None) or not isinstance(note, str) or len(note) > 500:
        raise StoreError('A demonstration is marked keep or discard, with a note of at most 500 characters')
    path = report.episode(found['name'], request.match_info['id'])

    def mark():
        from robot_platform.helm.episode_worker import Episodes

        Episodes(report.store.recordings(found['name'])).review(f'{path.parent.parent.name}/{path.stem}', verdict, note)
        return next(item for item in report.demonstrations(found['name']) if item['id'] == path.stem)

    try:
        return answer(await off_loop(mark))
    except ValueError as exc:
        raise StoreError(str(exc)) from None


async def one_try(request):
    may_start(request)
    asked, report, found = await body(request), request.app[REPORT], project_of(request)
    return answer(await off_loop(note_try, report, found, asked), 201)


def note_try(report, project_, asked):
    """Write down one try on the real arms, as a person saw it; the score it went into."""
    if project_['source'] != 'robot':
        raise StoreError('Tries on the real arms belong to a project that learns from the robot')
    outcome, seconds, note = asked.get('outcome'), asked.get('seconds'), asked.get('note') or ''
    if outcome not in TRIES:
        raise StoreError(f'How it went is one of: {", ".join(TRIES)}')
    if seconds is not None and (type(seconds) not in (int, float) or not 0 <= seconds <= 3600):
        raise StoreError('How long it took is in seconds')
    if not isinstance(note, str) or len(note) > 500:
        raise StoreError('A note is at most 500 characters')
    policies = report.policies(project_['name'])
    policy = asked.get('policy') or (policies[0]['id'] if policies else None)
    if policy is None:
        raise StoreError('There is no packaged policy yet')
    worked = outcome == 'success'
    row = {
        'at': iso(),
        'policy': str(policy)[:100],
        'outcome': outcome,
        'pickup': worked or bool(asked.get('pickup')),
        'handoff': worked or bool(asked.get('handoff')),
        'seconds': seconds,
        'note': note.strip(),
    }
    path = report.store.data / 'tries' / f'{project_["name"]}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row) + '\n')
    return next(
        score
        for score in report.scores(project_['name'])
        if score['policy'] == row['policy'] and score['source'] == 'robot'
    )


def token_for(store, host, *, environ=None, say=print):
    """The token other computers ask with: MINERVA_REPORT_TOKEN if it is set; else, for an address other computers
    reach, the one kept in the data folder (`report-token`, readable by this user only), made there the first time. On
    this computer alone, none unless MINERVA_REPORT_TOKEN gives one."""
    given = (os.environ if environ is None else environ).get('MINERVA_REPORT_TOKEN') or None
    if given or host in LOOPBACK:
        return given
    path = store.data / TOKEN_FILE
    try:
        kept = path.read_text(encoding='utf-8').strip()
    except FileNotFoundError:
        kept = ''
    if kept:
        return kept
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as handle:
        handle.write(token + '\n')
    say(
        f'A token for other computers is kept in {path}. Give it to The Kitchen once, on its computer: '
        '`kitchen training token NAME`, with the token on stdin.'
    )
    return token


def application(report, *, host='127.0.0.1', port=PORT, token=None):
    if host not in LOOPBACK and not token:
        raise StoreError('Other computers may ask only with a token: set MINERVA_REPORT_TOKEN')
    if token is not None and len(token) < 16:
        raise StoreError('A token is at least 16 characters')
    app = web.Application(middlewares=[guard(host, port, token)], client_max_size=MAX_BODY)
    app[REPORT], app[MAKING], app[ONE] = report, {}, asyncio.Lock()
    one = '/v1/projects/{project}'
    app.add_routes(
        [
            web.get('/v1/status', status),
            web.get(one, project),
            web.get(one + '/demonstrations/{id}/{media:video|poster}', demonstration_media),
            web.get(one + '/scores/{score}/tries/{n}/{media:video|poster}', try_media),
            web.post('/v1/jobs', start_job),
            web.post('/v1/jobs/{id}/stop', stop_job),
            web.post('/v1/projects', new_project),
            web.post(one + '/demonstrations/{id}/review', review),
            web.post(one + '/tries', one_try),
        ]
    )
    return app


def serve(store, *, host='127.0.0.1', port=PORT, token=None, allow_start=False, title='Training PC'):
    report = Report(store, title=title, allow_start=allow_start)
    app = application(report, host=host, port=port, token=token)
    print(
        f'The training PC answers at http://{host}:{port}' + ('' if allow_start else ' (it shows, and starts nothing)'),
        flush=True,
    )
    web.run_app(app, host=host, port=port, print=None)

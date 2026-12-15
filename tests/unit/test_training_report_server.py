"""The training PC's report over HTTP (docs/data/PIPELINE_REPORT.md): who may ask, what they see and what they start."""

import asyncio
import json
import time

import pytest

from robot_platform.training import jobs, report_server
from robot_platform.training.report import Report
from robot_platform.training.store import Store, StoreError

TOKEN = 'a-token-of-some-length'


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / 'training', policies=tmp_path / 'policies')


def asking(store, talk, *, allow_start=False, token=None, host='127.0.0.1'):
    """Run `talk(client)` against the server."""
    from aiohttp.test_utils import TestClient, TestServer

    async def run():
        server = TestServer(web_app(store, allow_start, token, host, port := unused()), port=port)
        async with TestClient(server) as client:
            return await talk(client)

    return asyncio.run(run())


def unused():
    from aiohttp.test_utils import unused_port

    return unused_port()


def web_app(store, allow_start, token, host, port):
    report = Report(store, allow_start=allow_start)
    report._gpu, report._helm = (lambda: None), (lambda: None)
    return report_server.application(report, host=host, port=port, token=token)


async def said(response):
    return response.status, await response.json()


def test_it_shows_what_is_there_and_names_what_is_not(store):
    store.create('handoff')

    async def talk(client):
        status, found = await said(await client.get('/v1/status'))
        assert status == 200 and found['schema'] == 'minerva_pipeline/1' and found['job'] is None
        assert [p['name'] for p in found['projects']] == ['handoff'] and found['starts']['allowed'] is False
        status, project = await said(await client.get('/v1/projects/handoff'))
        assert status == 200 and project['demonstrations']['items'] == [] and project['dataset'] is None
        for path in ('/v1/projects/other', '/v1/projects/handoff/demonstrations/x/video'):
            status, words = await said(await client.get(path))
            assert status == 404 and 'There is no' in words['error']
        for path in ('/v1/projects/..%2Fup', '/v1/projects/handoff/scores/..%2Fx/tries/1/video'):
            assert (await client.get(path)).status in (400, 404)

    asking(store, talk)


def test_no_web_page_may_ask_and_nor_may_another_name_for_this_computer(store):
    """A site open in this computer's browser could otherwise read it, or start work on it."""

    async def talk(client):
        for headers in (
            {'Origin': 'https://example.com'},
            {'Origin': 'null'},
            {'Sec-Fetch-Site': 'cross-site'},
            {'Host': 'rebound.example.com'},
        ):
            status, words = await said(await client.get('/v1/status', headers=headers))
            assert status == 403 and words['error']
            assert (await client.post('/v1/jobs', json={}, headers=headers)).status == 403

    asking(store, talk, allow_start=True)


def test_other_computers_need_the_token(store):
    with pytest.raises(StoreError, match='only with a token'):
        web_app(store, False, None, '0.0.0.0', 8796)
    with pytest.raises(StoreError, match='at least 16'):
        web_app(store, False, 'short', '0.0.0.0', 8796)

    async def talk(client):
        assert (await client.get('/v1/status')).status == 401
        assert (await client.get('/v1/status', headers={'Authorization': 'Bearer wrong'})).status == 401
        assert (await client.get('/v1/status', headers={'Authorization': f'Bearer {TOKEN}'})).status == 200

    asking(store, talk, token=TOKEN, host='0.0.0.0')


def test_the_token_for_other_computers_is_kept_in_the_data_folder_and_made_once(store):
    told = []
    assert report_server.token_for(store, '127.0.0.1', environ={}, say=told.append) is None  # This computer alone.
    made = report_server.token_for(store, '192.0.2.7', environ={}, say=told.append)
    kept = store.data / 'report-token'
    assert len(made) >= 32 and kept.read_text(encoding='utf-8').strip() == made
    assert len(told) == 1 and str(kept) in told[0] and made not in told[0]  # Where it is, never the token itself.
    assert report_server.token_for(store, '192.0.2.7', environ={}, say=told.append) == made and len(told) == 1
    assert report_server.token_for(store, '127.0.0.1', environ={}, say=told.append) is None
    assert report_server.token_for(store, '192.0.2.7', environ={'MINERVA_REPORT_TOKEN': TOKEN}) == TOKEN
    assert report_server.token_for(store, '127.0.0.1', environ={'MINERVA_REPORT_TOKEN': TOKEN}) == TOKEN


def test_it_starts_nothing_unless_it_was_told_it_may(store, monkeypatch):
    store.create('handoff')
    started = []
    monkeypatch.setattr(jobs, 'start', lambda *asked: started.append(asked) or {'id': 'one'})

    async def talk(client):
        for path, body in (
            ('/v1/jobs', {'project': 'handoff', 'step': 'train'}),
            ('/v1/jobs/one/stop', {}),
            ('/v1/projects', {'name': 'other'}),
            ('/v1/projects/handoff/demonstrations/x/review', {'verdict': 'keep'}),
            ('/v1/projects/handoff/tries', {'outcome': 'success'}),
        ):
            status, words = await said(await client.post(path, json=body))
            assert status == 403 and 'start it there' in words['error']

    asking(store, talk)
    assert not started and [p['name'] for p in store.projects()] == ['handoff']


def test_it_starts_work_one_job_at_a_time_and_says_why_it_will_not(store, monkeypatch):
    store.create('handoff')
    started = []

    def start(_store, project, step, options):
        if started:
            raise jobs.Busy('Training handoff is still running: wait for it, or stop it')
        jobs.check_options(step, options)
        started.append((project, step, options))
        return {'id': 'one', 'state': 'waiting'}

    monkeypatch.setattr(jobs, 'start', start)

    async def talk(client):
        for body, code in (
            ({'project': 'handoff', 'step': 'train', 'options': {'steps': -1}}, 400),
            ({'project': '../up', 'step': 'train'}, 400),
            ({'project': 'handoff', 'step': 'train', 'options': {'steps': 500}}, 201),
            ({'project': 'handoff', 'step': 'train'}, 409),
        ):
            status, words = await said(await client.post('/v1/jobs', json=body))
            assert status == code and ('error' in words) == (code != 201)
        assert (await client.post('/v1/jobs', data='not json')).status == 400
        status, made = await said(await client.post('/v1/projects', json={'name': 'other', 'wanted': 20}))
        assert status == 201 and made['name'] == 'other' and made['steps'][0]['detail'] == 'About 20 wanted'
        assert (await client.post('/v1/projects', json={'name': 'other'})).status == 400

    asking(store, talk, allow_start=True)
    assert started == [('handoff', 'train', {'steps': 500})]


def test_a_demonstration_is_kept_or_discarded_from_there(store):
    from tests.unit.test_training_pipeline import record

    project = store.create('handoff')
    path = record(store, 'handoff')

    async def talk(client):
        place = f'/v1/projects/handoff/demonstrations/{path.stem}/review'
        status, found = await said(await client.post(place, json={'verdict': 'discard', 'note': 'dropped it'}))
        assert status == 200 and found['review'] == 'discard' and store.usable(project) == []
        assert (await client.post(place, json={'verdict': 'perhaps'})).status == 400
        status, found = await said(await client.post(place, json={'verdict': 'keep'}))
        assert status == 200 and found['review'] == 'keep' and store.usable(project) == [path]

    asking(store, talk, allow_start=True)


def test_tries_on_the_real_arms_are_written_down_by_policy(store):
    from tests.unit.test_training_pipeline import packaged, record

    store.create('sim')
    project = store.create('real', source='robot')
    record(store, 'real', 'live-20261210T120000Z', metadata={'data_source': 'real'}, authority='human')
    (store.data / 'trainings/real').mkdir(parents=True)

    async def talk(client):
        place = '/v1/projects/real/tries'
        status, words = await said(await client.post(place, json={'outcome': 'success'}))
        assert status == 400 and 'no packaged policy' in words['error'] or status == 404
        packaged(store, 'real', 100)
        for outcome, extra in (('success', {'seconds': 40}), ('dropped_cube', {'pickup': True}), ('timeout', {})):
            status, score = await said(await client.post(place, json=dict(extra, outcome=outcome)))
            assert status == 201 and score['source'] == 'robot'
        assert score['success']['count'] == 1 and score['success']['of'] == 3
        assert [stage['count'] for stage in score['stages']] == [2, 1, 1] and score['policy'] == 'real@100'
        assert (await client.post(place, json={'outcome': 'exploded'})).status == 400
        assert (await client.post('/v1/projects/sim/tries', json={'outcome': 'success'})).status == 400
        _, found = await said(await client.get('/v1/projects/real'))
        assert found['scores'][0]['id'] == 'robot-real-100' and found['steps'][-1]['value'] == '1 of 3 worked'

    asking(store, talk, allow_start=True)
    assert project['source'] == 'robot'


def test_a_video_is_made_once_asked_for_and_served_in_pieces(store, monkeypatch):
    """A browser asks for a video in ranges; one not made yet is being prepared, not missing."""
    from robot_platform.data import episode_video
    from tests.unit.test_training_pipeline import record

    store.create('handoff')
    path, made = record(store, 'handoff'), []

    def slowly(source, out):
        made.append(source)
        time.sleep(2.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(bytes(range(100)))

    monkeypatch.setattr(episode_video, 'episode_video', slowly)

    async def talk(client):
        place = f'/v1/projects/handoff/demonstrations/{path.stem}/video'
        status, found = await said(await client.get(place))
        assert status == 202 and found == {'state': 'preparing'}
        deadline = time.monotonic() + 10
        while True:
            response = await client.get(place, headers={'Range': 'bytes=10-19'})
            if response.status != 202 or time.monotonic() > deadline:
                break
            await asyncio.sleep(0.2)
        assert response.status == 206 and await response.read() == bytes(range(10, 20))
        assert response.headers['Content-Type'] == 'video/mp4' and made == [path]

        def broken(source, out):
            raise ValueError('no pictures to show')

        monkeypatch.setattr(episode_video, 'episode_still', broken)
        status, words = await said(await client.get(place.replace('/video', '/poster')))
        assert status == 500 and 'no pictures' in words['error']

    asking(store, talk)


def test_everything_it_answers_is_plain_json(store):
    from tests.unit.test_training_pipeline import made_dataset, record, score

    project = store.create('handoff')
    record(store, 'handoff')
    made_dataset(store, project)
    score(store, 'handoff', '20261212T150000Z', 'handoff@300')

    async def talk(client):
        response = await client.get('/v1/projects/handoff')
        found = json.loads(await response.text(), parse_constant=lambda name: pytest.fail(name))
        assert response.headers['Cache-Control'] == 'no-store'
        for field in ('demonstrations', 'dataset', 'training', 'policies', 'scores', 'checks', 'jobs', 'steps', 'next'):
            assert field in found

    asking(store, talk)

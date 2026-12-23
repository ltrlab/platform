"""Actual MuJoCo contacts, not mocked grasp outcomes. No leaders or receiver involved."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_platform.simulation.task_scene import BUCKET_CENTER, CUBE_HALF, CUBE_START, TABLE_TOP, MinervaTaskScene

FIXTURE = json.loads((Path(__file__).parents[1] / 'fixtures/minerva_task_contact_path.json').read_text())
NAMES = FIXTURE['joint_names']


def fixture_map():
    mapping = {n: dict(actuator=n, scale=1.0, offset=0.0) for n in NAMES if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = dict(actuator=f'{side}_gripper', scale=0.01, offset=0.0)
    return mapping


@pytest.fixture(scope='module')
def scene():
    scene = MinervaTaskScene(fixture_map(), NAMES, width=160, height=120)
    yield scene
    scene.close()


def test_scene_has_one_free_object_and_truthful_contact_manifest(scene):
    scene._q = np.zeros(14)
    state = scene.reset()
    assert scene.model.nq == 7 and scene.model.nv == 6
    assert scene.model.neq == 0  # No object attachment or grasp equality.
    assert np.allclose(state['cube_position'], CUBE_START)
    assert not state['success'] and not state['sim2real_validated']
    assert not scene.capabilities['attachment_assistance']
    assert not scene.capabilities['coupled_robot_dynamics']
    assert 'terminal' in scene.capabilities['finger_collision']
    # Each finger collides as convex pieces of its CAD surface; its terminal pad box only marks the grasp frame.
    collision = scene.capabilities['collision_geometries']
    assert len({n.split('/finger/')[0] for n in collision if '/finger/' in n}) == 4
    assert not [n for n in collision if n.endswith('terminal_pad')]
    assert scene.model.ncam == 3
    before = state['run_id']
    for _ in range(10):
        state = scene.update(np.zeros(14), 0.05)
    assert state['cube_position'][2] == pytest.approx(TABLE_TOP + CUBE_HALF, abs=0.0001)
    assert 'task/table' in state['cube_contacts']
    assert state['first_gripper'] is None
    assert scene.reset()['run_id'] != before


def test_the_cube_can_be_told_where_to_start_and_stays_told(scene, monkeypatch):
    monkeypatch.setattr(scene, '_cube_start', None)  # Restored for the tests after.
    scene._q = np.zeros(14)
    place = {'position': (0.3, -0.3, TABLE_TOP + CUBE_HALF), 'quaternion': (np.cos(0.2), 0.0, 0.0, np.sin(0.2))}
    for state in (scene.reset(cube=place), scene.update(np.zeros(14), 0.05), scene.reset()):
        assert state['cube_position'] == pytest.approx(place['position'], abs=1e-3)
        assert state['cube_quaternion'] == pytest.approx(place['quaternion'], abs=1e-3)
    with pytest.raises(ValueError, match='length 1'):
        scene.reset(cube=dict(place, quaternion=(1.0, 1.0, 0.0, 0.0)))
    assert scene.reset()['cube_position'] == pytest.approx(place['position'], abs=1e-3)


def test_real_contact_pickup_handoff_and_bucket_outcome(scene):
    waypoints = FIXTURE['waypoints']
    q = np.array(waypoints[0]['q'])
    scene._q = q.copy()
    scene.reset()  # Fixture starts prepositioned; does not claim a collision-free approach from hang.
    for point in waypoints[1:]:
        target = np.array(point['q'])
        for k in range(point['steps']):
            state = scene.update(q + (target - q) * (k + 1) / point['steps'], FIXTURE['step_s'])
        q = target
    # Contact still finds every stage of the replay ...
    kinds = [e['kind'] for e in state['events']]
    assert state['first_gripper'] == 'left' and state['handoff']
    assert state['bucket_settled'] and not state['dropped']
    assert [k for k in kinds if not k.startswith('forbidden')] == ['reset', 'pickup', 'handoff', 'bucket_settled']
    assert 'task/bucket/bottom' in state['cube_contacts']
    assert not state['sim2real_validated']
    # ... but the fixture predates the arm-to-arm audit, and its handoff passes the two arms through each other
    # (wrists, forearms and fingers, from 2.9 s): the scene revokes its success and its eligibility.
    assert not state['success'] and not state['training_eligible'] and state['forbidden_contacts']
    assert {k for k in kinds if k.startswith('forbidden')} == {'forbidden_robot_robot_penetration'}


def test_bucket_contact_alone_does_not_count_as_handoff_success(scene):
    scene._q = np.zeros(14)
    scene.reset()
    # Initial-condition fixture only: no robot grasp occurred.
    scene.data.qpos[scene.cube_qadr : scene.cube_qadr + 3] = [*BUCKET_CENTER, TABLE_TOP + 0.15]
    mujoco.mj_forward(scene.model, scene.data)
    for _ in range(20):
        state = scene.update(np.zeros(14), 0.05)
    assert state['bucket_settled']
    assert state['first_gripper'] is None and not state['handoff'] and not state['success']


def test_robot_table_penetration_is_reported_and_ineligible(scene):
    q = np.array(FIXTURE['waypoints'][0]['q'])
    q[1] -= 0.12
    scene._q = q.copy()
    scene.reset()
    state = scene.update(q, 0.05)
    assert state['forbidden_contacts'] and not state['training_eligible']
    assert any(e['kind'] == 'forbidden_robot_environment_penetration' for e in state['events'])


def test_scene_refuses_unsupported_mujoco_before_contact_fallback(monkeypatch):
    monkeypatch.setattr(mujoco, '__version__', '3.3.0')
    with pytest.raises(RuntimeError, match='requires? MuJoCo >=3.15'):
        MinervaTaskScene(fixture_map(), NAMES)


def test_transient_penetration_is_audited_and_revokes_latched_success(scene, monkeypatch):
    q = np.array(FIXTURE['waypoints'][0]['q'])
    scene._q = q.copy()
    scene.reset()
    scene.success = True  # Previously completed task; a later invalid contact must revoke it.
    original = mujoco.mj_geomDistance
    # This fixture injects a substep-only narrow-phase failure. Make broadphase
    # bounds conservatively huge so it does not cull the deliberately fake contact.
    previous_bounds = scene.model.geom_aabb[scene._environment_ids].copy()
    scene.model.geom_aabb[scene._environment_ids, 3:] = 10.0

    def transient(model, data, *args):
        if 0.009 <= data.time <= 0.011:
            return -0.003
        return original(model, data, *args)

    monkeypatch.setattr(mujoco, 'mj_geomDistance', transient)
    target = q.copy()
    target[0] += 0.001
    try:
        state = scene.update(target, 0.025)
    finally:
        scene.model.geom_aabb[scene._environment_ids] = previous_bounds
    invalid = [e for e in state['events'] if e['kind'] == 'forbidden_robot_environment_penetration']
    assert invalid and invalid[0]['scene_time'] < 0.025
    assert not state['training_eligible'] and not state['success']


def test_source_intervals_preserve_elapsed_time_and_reject_stalls():
    from robot_platform.simulation.task_scene import SourceTimeline

    clock = SourceTimeline()
    assert clock.advance(100.0) == (0.0, 0.0)
    durations = [clock.advance(t)[0] for t in (100.0333, 100.1267, 100.2)]
    assert sum(durations) == pytest.approx(0.2, abs=0.00025)
    assert durations[1] == pytest.approx(0.093)
    with pytest.raises(ValueError, match='outside'):
        clock.advance(100.5)


@pytest.mark.parametrize('late_invalid', [False, True])
def test_view_callback_does_not_wait_on_renderer_and_stale_readiness_expires(tmp_path, monkeypatch, late_invalid):
    import threading
    import time
    from types import SimpleNamespace
    from robot_platform.simulation import task_scene
    from robot_platform.simulation.minerva_sim import SCENE

    entered, release, invalid = threading.Event(), threading.Event(), threading.Event()

    class BlockedScene:
        def __init__(self, *args, **kwargs):
            self.names = NAMES
            self.capabilities = {}
            self.run_id = 'blocked-fixture'
            self.data = SimpleNamespace(time=0.0)
            self.model = object()
            self._q = np.zeros(14)
            self.rendered = False
            self.mj = SimpleNamespace(
                mj_forward=lambda *args: None,
                MjData=lambda m: SimpleNamespace(time=0.0),
                mj_copyData=lambda dest, m, src: setattr(dest, 'time', src.time),
            )

        def _pose(self, q):
            pass

        def snapshot(self):
            return {
                'scene_time': self.data.time,
                'training_eligible': not invalid.is_set(),
                'forbidden_contacts': [['robot', 'table']] if invalid.is_set() else [],
            }

        def update(self, q, dt):
            self._q = np.array(q)
            self.data.time += dt

        def render(self, camera_roles, **kwargs):
            if self.rendered:
                entered.set()
                assert release.wait(3)
            self.rendered = True
            return {n: np.zeros((8, 8, 3), np.uint8) for n in camera_roles}, {n: self.data.time for n in camera_roles}

        def close(self):
            pass

    class FixtureRenderer:
        def __init__(self, scene, roles, **kwargs):
            self.scene, self.roles = scene, roles
            self.ready = threading.Event()
            self.ready.set()
            self.error = None
            self.packet = None
            self.thread = None
            scene.render(roles)

        def submit(self, packet):
            def render():
                images, stamps = self.scene.render(self.roles)
                packet.update(images=images, camera_times=stamps)
                self.packet = packet

            self.thread = threading.Thread(target=render)
            self.thread.start()

        def result(self):
            packet, self.packet = self.packet, None
            return packet

        def close(self):
            if self.thread:
                self.thread.join(3)

    monkeypatch.setattr(task_scene, '_SceneRenderer', FixtureRenderer)
    monkeypatch.setattr(task_scene, 'MinervaTaskScene', BlockedScene)
    view = task_scene._ThreadTaskSceneView(
        SCENE, {}, NAMES, directory=tmp_path, viewer=False, rate_hz=100.0, record_hz=20.0
    )

    def until(predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        pytest.fail('view did not reach expected state')

    try:
        view.show(np.zeros(14), np.zeros(14), 100.0)
        until(lambda: view.health()['capture_ready'])
        view.command('start_record')
        assert entered.wait(2)
        returned = threading.Event()

        def callback():
            view.show(np.ones(14), np.ones(14), 100.05)
            assert view.health()['available']
            returned.set()

        thread = threading.Thread(target=callback)
        thread.start()
        assert returned.wait(0.2), 'renderer held the control mailbox lock'
        thread.join()
        if late_invalid:
            # The pending camera snapshot predates this invalid physical outcome.
            # An explicit stop must not publish that old frame as a valid episode.
            invalid.set()
            view.command('stop_record')
            release.set()
            until(lambda: 'task became invalid' in (view.health()['error'] or ''))
        else:
            until(lambda: not view.health()['capture_ready'])
    finally:
        release.set()
        view.close()
    assert not list(tmp_path.glob('task_episode_*.hdf5')) or all(
        'partial' in p.name for p in tmp_path.glob('task_episode_*.hdf5')
    )


@pytest.mark.parametrize('recording', [False, True])
def test_a_watched_scene_takes_up_again_after_a_stall_and_a_recording_never_does(tmp_path, monkeypatch, recording):
    """helm --sim's scene quit for good whenever its source ran more than 250 ms ahead of it, as any slow stretch
    made it. Nobody recording, it now catches up and goes on; a recording still fails on the gap, as before."""
    import time
    from types import SimpleNamespace
    from robot_platform.simulation import task_scene
    from robot_platform.simulation.minerva_sim import SCENE

    class Scene:
        def __init__(self, *args, **kwargs):
            self.names, self.capabilities, self.run_id, self.neck = NAMES, {}, 'lapse-fixture', None
            self.data, self.model, self._q = SimpleNamespace(time=0.0), object(), np.zeros(14)
            self.mj = SimpleNamespace(mj_forward=lambda *args: None)

        def _pose(self, q):
            pass

        def snapshot(self):
            return {'scene_time': self.data.time, 'training_eligible': True, 'forbidden_contacts': []}

        def update(self, q, dt):
            self._q, self.data.time = np.array(q), self.data.time + dt

        def close(self):
            pass

    class Renderer:
        def __init__(self, scene, roles, **kwargs):
            import threading

            self.ready, self.error = threading.Event(), None
            self.ready.set()

        submit = lambda self, packet: None  # noqa: E731
        result = lambda self: None  # noqa: E731
        close = lambda self: None  # noqa: E731

    monkeypatch.setattr(task_scene, '_SceneRenderer', Renderer)
    monkeypatch.setattr(task_scene, 'MinervaTaskScene', Scene)
    view = task_scene._ThreadTaskSceneView(
        SCENE, {}, NAMES, directory=tmp_path, viewer=False, rate_hz=100.0, record_hz=20.0
    )

    def until(predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert predicate(), view.snapshot()

    try:
        view.show(np.zeros(14), np.zeros(14), 100.0)
        until(lambda: view.health()['capture_ready'])
        view.show(np.ones(14), np.ones(14), 100.05)  # No lapse: the scene goes with its source.
        until(lambda: view.snapshot()['task']['scene_time'] == pytest.approx(0.05, abs=0.001))
        if recording:
            view.command('start_record')
            until(lambda: (view.snapshot()['last_command'] or {}).get('state') == 'complete')
        view.show(np.ones(14), np.ones(14), 100.45)
        if recording:
            until(lambda: 'source interval 0.400000s outside' in (view.health()['error'] or ''))
            assert not view.health()['available']
        else:
            until(lambda: view.snapshot()['timing'].get('lapses') == 1)
            view.show(np.ones(14), np.ones(14), 100.5)
            until(lambda: view.snapshot()['task']['scene_time'] == pytest.approx(0.2, abs=0.001))
            assert view.health()['available'] and not view.health()['error']
    finally:
        view.close()


def test_proxy_visuals_keep_identical_contacts_and_remove_unused_gpu_meshes(scene):
    cad = MinervaTaskScene(fixture_map(), NAMES, visual_mode='cad', width=160, height=120)
    try:
        assert cad.capabilities['contact_geometry_sha256'] == scene.capabilities['contact_geometry_sha256']
        assert cad.capabilities['collision_geometries'] == scene.capabilities['collision_geometries']
        assert scene.capabilities['mesh_faces'] < cad.capabilities['mesh_faces']
        assert scene.capabilities['visual_mode'] == 'collision_proxy'
        assert cad.capabilities['visual_mode'] == 'cad'
    finally:
        cad.close()


def test_transient_invalid_receiver_command_latches_before_latest_sample_can_replace_it():
    import threading
    from robot_platform.simulation.task_scene_process import TaskSceneView

    view = object.__new__(TaskSceneView)
    view._lock = threading.Lock()
    view._wake = threading.Event()
    view._failure = None
    view._closing = False
    view._record_intent = True
    view._state = {'last_command': {'action': 'start_record', 'state': 'pending'}, 'recording': {'active': False}}
    view.show(np.zeros(14), np.zeros(14), 100.0, command_valid=False)
    reason = view._failure
    assert 'valid armed commands' in reason
    view.show(np.zeros(14), np.zeros(14), 100.01, command_valid=True)
    assert view._failure == reason


def test_rotated_world_aabb_contains_every_transformed_local_corner():
    from types import SimpleNamespace
    from robot_platform.simulation.task_scene import _world_aabbs

    angle = 0.73
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    local = np.array([[0.2, -0.3, 0.4, 0.11, 0.22, 0.33]])
    model = SimpleNamespace(geom_aabb=local)
    data = SimpleNamespace(geom_xmat=rotation.reshape(1, 9), geom_xpos=np.array([[1.0, 2.0, 3.0]]))
    center, half = _world_aabbs(model, data, [0])
    import itertools

    for signs in itertools.product((-1, 1), repeat=3):
        point = data.geom_xpos[0] + rotation @ (local[0, :3] + np.array(signs) * local[0, 3:])
        assert np.all(np.abs(point - center[0]) <= half[0] + 1e-12)


def test_aabb_broadphase_never_culls_actual_penetration_at_fixture_poses(scene):
    from robot_platform.simulation.task_scene import _world_aabbs

    poses = [np.array(point['q']) for point in FIXTURE['waypoints']]
    invalid = poses[0].copy()
    invalid[1] -= 0.12
    poses.append(invalid)
    found = 0
    for q in poses:
        scene._pose(q)
        mujoco.mj_forward(scene.model, scene.data)
        centers, halves = _world_aabbs(scene.model, scene.data, scene._collision_ids)
        env_centers, env_halves = _world_aabbs(scene.model, scene.data, scene._environment_ids)
        overlap = np.all(
            np.abs(centers[:, None] - env_centers[None, :]) <= halves[:, None] + env_halves[None, :] + 1e-12, axis=2
        )
        for r, robot in enumerate(scene._collision_ids):
            for e, environment in enumerate(scene._environment_ids):
                if mujoco.mj_geomDistance(scene.model, scene.data, robot, environment, 0.002, None) < -0.002:
                    assert overlap[r, e]
                    found += 1
    assert found > 0


def test_body_bounds_cull_no_pair_the_geom_bounds_keep(scene):
    # The audit and the demonstrator's clearance cull body against body first. At the fixture's poses (its handoff
    # passes the arms through each other) and one in the table, they keep exactly the pairs that geom bounds alone
    # keep: at the audit's margin and the demonstrator's, with every geom moved or every other one.
    from robot_platform.simulation.task_scene import _world_aabbs

    ids, environment = scene._collision_ids, scene._environment_ids
    left, right = scene._arm_rows['left'], scene._arm_rows['right']
    poses = [np.array(point['q']) for point in FIXTURE['waypoints']]
    invalid = poses[0].copy()
    invalid[1] -= 0.12
    poses.append(invalid)
    found = {'forbidden_robot_environment_penetration': 0, 'forbidden_robot_robot_penetration': 0}
    for q in poses:
        scene._pose(q)
        mujoco.mj_forward(scene.model, scene.data)
        centers, halves = _world_aabbs(scene.model, scene.data, ids)
        env_centers, env_halves = _world_aabbs(scene.model, scene.data, environment)
        for margin in (1e-12, 0.05):
            for moved in (None, np.arange(len(ids)) % 2 == 0):
                every = np.ones(len(ids), dtype=bool) if moved is None else moved
                overlap = (
                    np.all(
                        np.abs(centers[:, None] - env_centers[None]) <= halves[:, None] + env_halves[None] + margin,
                        axis=2,
                    )
                    & every[:, None]
                )
                expected = [
                    (ids[r], environment[e], 'forbidden_robot_environment_penetration') for r, e in np.argwhere(overlap)
                ]
                overlap = np.all(
                    np.abs(centers[left][:, None] - centers[right][None])
                    <= halves[left][:, None] + halves[right][None] + margin,
                    axis=2,
                )
                overlap &= every[left][:, None] | every[right][None]
                expected += [
                    (ids[left[i]], ids[right[j]], 'forbidden_robot_robot_penetration') for i, j in np.argwhere(overlap)
                ]
                assert scene._overlapping(margin, moved) == expected
                for *_, kind in expected:
                    found[kind] += 1
    assert all(found.values())


def test_renderer_deadline_is_independent_of_status_heartbeat():
    import queue, time
    from robot_platform.simulation.task_render_process import SceneRenderer

    renderer = object.__new__(SceneRenderer)
    renderer.error = None
    renderer._results = queue.Queue(maxsize=1)
    renderer._submitted_at = time.monotonic() - 0.251
    with pytest.raises(RuntimeError, match='250 ms'):
        renderer.result()


@pytest.mark.parametrize('completed_late', [False, True])
def test_renderer_validates_completion_deadline_even_if_result_is_already_ready(completed_late):
    import queue, time
    from robot_platform.simulation.task_render_process import SceneRenderer

    renderer = object.__new__(SceneRenderer)
    renderer.error = None
    renderer._results = queue.Queue(maxsize=1)
    renderer._submitted_at = time.monotonic() - 1.0
    packet = {'camera_times': {}}  # A recorded frame's.
    renderer._results.put((packet, renderer._submitted_at + (0.3 if completed_late else 0.2)))
    if completed_late:
        with pytest.raises(RuntimeError, match='250 ms'):
            renderer.result()
    else:
        assert renderer.result() == packet  # Timely completion, late polling is allowed.


def test_a_late_preview_is_only_late_and_a_recorded_frame_still_has_its_deadline():
    """The window's and the live pictures' previews are never recorded: one held up past the capture deadline (a busy
    machine) must not end the scene, as it did. A hung renderer still does, and a recorded frame's deadline stands."""
    import queue, time
    from types import SimpleNamespace
    from robot_platform.simulation.task_render_process import CAPTURE_DEADLINE_S, RENDERER_HUNG_S, SceneRenderer

    assert CAPTURE_DEADLINE_S == 0.25
    renderer = object.__new__(SceneRenderer)
    renderer.error, renderer._results, renderer._requests = None, queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    renderer.scene = SimpleNamespace(
        model=None,
        data=None,
        mj=SimpleNamespace(
            mjtState=SimpleNamespace(mjSTATE_INTEGRATION=0),
            mj_stateSize=lambda model, spec: 1,
            mj_getState=lambda model, data, state, spec: state.fill(0.0),
        ),
    )
    renderer.submit(None)
    renderer._submitted_at = time.monotonic() - 1.0
    assert renderer.result() is None  # Late, and waited for.
    renderer._results.put(({'preview': True}, time.monotonic()))
    assert renderer.result() == {'preview': True}
    renderer._requests.get_nowait()
    renderer.submit(None)
    renderer._submitted_at = time.monotonic() - RENDERER_HUNG_S - 0.1
    with pytest.raises(RuntimeError, match='has not answered'):
        renderer.result()
    renderer._requests.get_nowait()
    renderer.submit({'q': ()})  # A recorded frame.
    renderer._submitted_at = time.monotonic() - 0.251
    with pytest.raises(RuntimeError, match='250 ms capture deadline'):
        renderer.result()


def test_a_window_being_dragged_or_closed_never_holds_up_the_renderer(monkeypatch):
    """While a window is dragged Windows keeps its event loop, and the viewer's lock, inside the drag: showing the
    window a new state must not wait for it, or every picture and recording does (it ended the scene)."""
    import threading, time
    from mujoco import viewer
    from robot_platform.simulation.task_render_process import _Window

    dragged, drawn, running = threading.Lock(), [], [True]

    class Handle:
        opt = type('Opt', (), {'geomgroup': np.zeros(6)})()
        user_scn = type('Scene', (), {'flags': np.zeros(10)})()

        def lock(self):
            return dragged

        def sync(self):
            drawn.append(float(data[0].time))

        def is_running(self):
            return running[0]

        def close(self):
            running[0] = False

    data = []
    monkeypatch.setattr(viewer, 'launch_passive', lambda model, d, **kwargs: data.append(d) or Handle())
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24)
    try:
        window = _Window(scene)
        assert data[0] is not scene.data  # Its own copy: the renderer never shares the state a window draws.
        spec = scene.mj.mjtState.mjSTATE_INTEGRATION

        def state(at):
            scene.data.time = at
            values = np.empty(scene.mj.mj_stateSize(scene.model, spec))
            scene.mj.mj_getState(scene.model, scene.data, values, spec)
            return values

        def until(predicate):
            deadline = time.monotonic() + 3
            while not predicate() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert predicate()

        window.show(state(1.0))
        until(lambda: drawn and drawn[-1] == 1.0)
        with dragged:  # The title bar held.
            started = time.monotonic()
            for k in range(50):
                window.show(state(2.0 + k))
            assert time.monotonic() - started < 0.2 and drawn[-1] == 1.0
        until(lambda: drawn[-1] == 51.0)  # Let go: the newest state, the ones between dropped.
        running[0] = False  # The operator closes it: showing it more is harmless.
        until(lambda: not window._thread.is_alive())
        window.show(state(99.0))
        window.close()
    finally:
        scene.close()


def test_a_place_workcell_needs_a_pickup_and_the_bucket_and_no_handoff():
    """workcell.TASKS: 'place' is one gripper's pick, then the bucket. The handoff scene still needs its handoff."""
    from dataclasses import replace

    from robot_platform.simulation.workcell import SYNTHETIC

    outcomes = {}
    for task in ('handoff', 'place'):
        scene = MinervaTaskScene(fixture_map(), NAMES, width=160, height=120, workcell=replace(SYNTHETIC, task=task))
        try:
            scene._q = np.zeros(14)
            scene.reset()
            # Initial-condition fixture only: the pickup is declared, not grasped, and the cube starts over the bucket.
            scene.first_gripper = 'left'
            scene.data.qpos[scene.cube_qadr : scene.cube_qadr + 3] = [*BUCKET_CENTER, TABLE_TOP + 0.15]
            mujoco.mj_forward(scene.model, scene.data)
            for _ in range(20):
                state = scene.update(np.zeros(14), 0.05)
            assert state['bucket_settled'] and not state['handoff']
            outcomes[task] = state['success']
        finally:
            scene.close()
    assert outcomes == {'handoff': False, 'place': True}


def test_a_workcell_round_table_wrist_cameras_and_joint_zero_corrections_reach_the_scene():
    from dataclasses import replace

    from robot_platform.simulation.workcell import SYNTHETIC

    joint = next(name for name, row in fixture_map().items() if row['actuator'] in NAMES and 'arm' in name)
    side = joint.split('_')[0]
    camera = {
        'pos': (0.0, 0.07, 0.003),
        'xyaxes': (1.0, 0.0, 0.0, 0.0, 0.16, 0.99),
        'fovy': 48.3,
        'intrinsics': {'resolution': (640.0, 480.0), 'focalpixel': (535.0, 535.0), 'principalpixel': (1.0, -5.0)},
    }
    cell = replace(
        SYNTHETIC,
        table_shape='round',
        table_size=(0.9, 0.9),
        table_legs=(SYNTHETIC.table_center,),
        wrist_cameras={side: camera},
        joint_zero_offsets={joint: 0.05},
    )
    plain = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24)
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24, workcell=cell)
    try:
        table = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, 'task/table')
        assert scene.model.geom_type[table] == mujoco.mjtGeom.mjGEOM_CYLINDER
        assert scene.model.geom_size[table][0] == pytest.approx(0.45)
        cam = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, f'{side}_wrist')
        assert scene.model.cam_pos[cam] == pytest.approx(camera['pos'])
        assert scene.capabilities['joint_zero_offsets_rad'] == {joint: 0.05}
        # The corrected joint stands 0.05 rad from where the uncorrected scene puts it at the same reported angles.
        q = np.zeros(len(NAMES))
        scene._pose(q)
        plain._pose(q)
        address = scene.fk_model.jnt_qposadr[mujoco.mj_name2id(scene.fk_model, mujoco.mjtObj.mjOBJ_JOINT, joint)]
        assert scene.fk_data.qpos[address] - plain.fk_data.qpos[address] == pytest.approx(0.05)
    finally:
        scene.close()
        plain.close()


def test_a_workcell_head_camera_measured_at_neck_angles_keeps_its_mount_on_the_simulated_neck():
    from dataclasses import replace

    from robot_platform.simulation.neck import neck_spec
    from robot_platform.simulation.workcell import SYNTHETIC

    head = dict(SYNTHETIC.head_camera, pos=(0.05, -0.13, 1.16), xyaxes=(1.0, 0.0, 0.0, 0.0, 0.76, -0.65))
    spec = neck_spec(Path(__file__).parents[2] / 'config/devices/minerva-head.json')
    at = {'neck_z': 0.02, 'neck_y': -0.744}
    cell = replace(SYNTHETIC, head_camera=dict(head, neck_angles=(at['neck_z'], at['neck_y'])))
    scene = MinervaTaskScene(fixture_map(), NAMES, width=32, height=24, workcell=cell, neck=spec)
    try:
        mocap = scene.model.body_mocapid[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, 'neck/head_camera')]
        # At the angles it was measured at, the camera stands where the workcell has it, not at the CAD mount ...
        scene.set_head(at)
        assert scene.data.mocap_pos[mocap] == pytest.approx(head['pos'], abs=1e-9)
        assert np.linalg.norm(scene.neck.camera_frame(at)[:3, 3] - np.array(head['pos'])) > 0.005
        # ... and it turns with the neck from there.
        scene.set_head({'neck_z': 0.4, 'neck_y': -0.5})
        assert np.linalg.norm(scene.data.mocap_pos[mocap] - np.array(head['pos'])) > 0.01
    finally:
        scene.close()

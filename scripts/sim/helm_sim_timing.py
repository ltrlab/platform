"""Wall-clock timing of `helm --sim`'s task scene: scripted leaders drive both simulated arms through the real
receiver in real time while the subprocess scene records, built the way Helm builds it (TeleopCore with the
simulation's task scene, the measured workcell and the actuator file).

    .venv-dev/Scripts/python.exe scripts/sim/helm_sim_timing.py --out build/sim-timing/<name> [--seconds 30]
        [--no-viewer] [--teleop config/devices/minerva-teleop-direct.json] [--visual-mode collision_proxy]
        [--watch [--headset]]

The production order: the scene and its renderer warm up while the arms are DISABLED, then I, E and T engage both
arms, small waveforms move all 14 leader channels, and one recording runs for --seconds. `report.json` in --out
holds the loop's tick durations, each scene iteration's physics interval (the scene integrates up to the newest
paired source sample once per iteration, so its iteration period is the record rate's ceiling), and the episode's
achieved rate and largest frame gap.

A local timing record for the machine and load it ran on: not a gate test, not a real-time qualification, and it
says nothing about the robot. Nothing here opens USB, CAN or SSH.
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEVICES = ROOT / 'config/devices'


def _fixtures():
    """The contract tests' scripted leaders and leader ranges (tests/contract/test_helm_sim.py)."""
    spec = importlib.util.spec_from_file_location('helm_sim_fixtures', ROOT / 'tests/contract/test_helm_sim.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]  # noqa: E731
    return {
        'count': len(ordered),
        'median': statistics.median(ordered),
        'p95': pick(0.95),
        'max': ordered[-1],
    }


def _episode(path):
    import h5py
    import numpy as np

    with h5py.File(path, 'r') as f:
        scene = np.asarray(f['timestamps/scene'][:], dtype=float)
        telem = np.asarray(f['timestamps/telem'][:], dtype=float)
        roles = sorted(f['observations/images'])
        shapes = {role: list(f[f'observations/images/{role}'].shape[1:]) for role in roles}
        complete = bool(f.attrs['complete'])
    gaps = np.diff(scene) if len(scene) > 1 else np.array([])
    span = float(scene[-1] - scene[0]) if len(scene) > 1 else 0.0
    return {
        'path': str(path),
        'complete': complete,
        'frames': int(len(scene)),
        'roles': roles,
        'image_shapes': shapes,
        'scene_span_s': span,
        'achieved_hz': (len(scene) - 1) / span if span > 0 else None,
        'max_frame_gap_s': float(gaps.max()) if len(gaps) else None,
        'median_frame_gap_s': float(np.median(gaps)) if len(gaps) else None,
        'source_span_s': float(telem[-1] - telem[0]) if len(telem) > 1 else 0.0,
    }


def virtual_head(calibration, asset_id):
    """The head a virtual Helm session gets (helm.teleop.TeleopSession._head_bundle): its saved files where this PC
    has them, else its nominal reference and limits. Helm --sim's neck follows it."""
    from robot_platform.control.servo_calibration import load_servo, servo_path
    from robot_platform.neck import head

    paths = head.files(servo_path(calibration, asset_id, None).parent, asset_id)
    reference = head.load_document(paths['reference']) or head.virtual_reference(head.load_profile(ROOT / head.PROFILE))
    return {
        'teleop_profile': str(ROOT / head.PROFILE),
        'head_reference': reference,
        'limits': head.load_document(paths['limits']) or head.virtual_limits(reference),
        'servo': load_servo(paths['servo']),
        'camera': head.load_document(paths['camera']),
        'twin': None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', required=True, type=Path, help='a new folder for the report and the run')
    parser.add_argument('--seconds', type=float, default=30.0, help='recording length (default 30)')
    # The direct profile: the production loop (100 Hz, collision checking off) without the tuning profile's operator
    # preset, which only Helm's runs folder holds.
    parser.add_argument('--teleop', type=Path, default=DEVICES / 'minerva-teleop-direct.json')
    parser.add_argument('--no-viewer', action='store_true', help='leave the MuJoCo window closed')
    parser.add_argument('--visual-mode', default='collision_proxy', choices=('collision_proxy', 'cad'))
    parser.add_argument('--amplitude', type=float, default=0.05, help='leader waveform amplitude, rad (default 0.05)')
    parser.add_argument(
        '--watch',
        action='store_true',
        help="watch the simulated cameras throughout through Helm's local camera relay, as Helm's camera view does",
    )
    parser.add_argument(
        '--headset',
        action='store_true',
        help="with --watch: watch as a headset does, asking for the head camera's depth too (its 3D picture), and look around",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f'{args.out} exists; give a new folder')
    args.out.mkdir(parents=True)

    from robot_platform.control.joint_calibration import load_plan
    from robot_platform.control.scheduling import prefer_responsive
    from robot_platform.control.servo_calibration import load_servo
    from robot_platform.helm.teleop import TeleopCore
    from robot_platform.simulation.minerva_sim import actuators_path
    from robot_platform.simulation.workcell import workcell_path
    import mujoco

    fixtures = _fixtures()
    calibration = DEVICES / 'minerva-joint-calibration.json'
    plan, _, device, _reference, _, _, bindings = load_plan(calibration)
    # The documented test directions, as the receiver capture contract uses them; timing does not depend on them.
    directions = {
        step['joint']: dict(
            motor=step['motor'],
            offset_rad=0.0,
            direction_verified=True,
            sign=-1 if step['motor'] in {'right_arm_j1', 'right_arm_j3', 'right_arm_j4'} else 1,
        )
        for step in plan['steps']
    }
    profile = json.loads(args.teleop.read_text(encoding='utf-8'))
    workcell = workcell_path(calibration, device['asset_id'])
    from robot_platform.helm.task_capture import validate_config

    capture = validate_config(json.loads((DEVICES / 'minerva-task-capture.json').read_text(encoding='utf-8')))
    simulation = {
        'viewer': not args.no_viewer,
        'directory': str(args.out / 'receiver'),
        'task_scene': True,
        'visual_mode': args.visual_mode,
        'workcell': str(workcell) if workcell.is_file() else 'synthetic',
        'actuators': str(actuators_path(calibration, device['asset_id'])),
        # What helm --sim records (helm.teleop.TeleopSession._simulated_capture): the capture profile's cameras and rate.
        'capture': {'camera_roles': list(capture['camera_roles']), 'hz': capture['hz']},
    }
    video = control = None
    if args.watch:
        # As helm.cli does for --sim: the scene publishes its cameras and overview on loopback, Helm's relay runs here,
        # and the page keeps asking for the overview.
        from robot_platform.helm.camera_video import CameraVideo, local_relay
        from robot_platform.simulation.live_cameras import (
            CAMERA_ROLES,
            DEFAULT_VIEW,
            OVERVIEW,
            ViewControl,
            free_endpoints,
            relay_roles,
        )

        simulation['live'] = free_endpoints((*CAMERA_ROLES, OVERVIEW, 'head_pose', 'view'))
        roles = relay_roles(simulation['live'])
        video = CameraVideo(
            None, address=lambda: None, open_relay=local_relay(roles, simulation['live']['head_pose']), roles=roles
        )
        control = ViewControl(simulation['live']['view'])
    # Helm's loop clock (helm.teleop.TeleopSession): on Windows time.monotonic moves in ~15.6 ms steps, which alone
    # can age a command past the direct profile's 30 ms freshness.
    clock = time.perf_counter
    leaders = fixtures.Leaders(clock)
    bundle = dict(
        calibration_profile=str(calibration),
        bindings=bindings,
        directions=directions,
        limits=json.loads((DEVICES / 'minerva-production-01-joint-limits.json').read_text(encoding='utf-8')),
        teleop_profile=str(args.teleop),
        routes_path=None,
        route_edits={name: dict(sign=entry['sign'], verified=True) for name, entry in profile['routes'].items()},
        asset_id=device['asset_id'],
        leader_factory=None,
        receiver={'mode': 'virtual'},
        leader_ranges=fixtures.leader_ranges(),
        servo=load_servo(DEVICES / 'minerva-production-01-servo.json'),
        simulation=simulation,
        head=virtual_head(calibration, device['asset_id']),
    )
    report = {
        'kind': 'helm --sim wall-clock timing (local record, not a gate claim)',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip(),
        'git_dirty_paths': len(
            subprocess.run(
                ['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=False
            ).stdout.splitlines()
        ),
        'machine': {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpus': os.cpu_count(),
            'python': sys.version.split()[0],
            'mujoco': mujoco.__version__,
        },
        'settings': {
            'teleop_profile': str(args.teleop),
            'seconds': args.seconds,
            'amplitude_rad': args.amplitude,
            **{key: simulation[key] for key in ('viewer', 'visual_mode', 'workcell')},
        },
    }
    core = TeleopCore(bundle, open_leaders=lambda _profile: leaders, clock=clock)
    report['scheduling'] = str(prefer_responsive())
    ticks, gaps, iterations, scene_times, faults, states = [], [], [], [], [], []
    scene_log = []  # (s, scene error, recording state, recording error) as they change during the recording.
    live = []  # (wall, {role: relay sequence}) while recording, with --watch.
    period = None
    last_tick = [None]

    def paced(seconds, *, key=None, until=None, moving=False, sample=False):
        """Tick the loop every period on the wall clock for `seconds`, or until the lifecycle reaches `until`."""
        deadline = clock() + seconds
        next_tick = clock()
        first = True
        last_sample = 0.0
        while clock() < deadline:
            now = clock()
            if moving:
                t = now - started
                for side in fixtures.CENTERS:
                    for k in range(7):
                        leaders.offsets[side][k] = fixtures.HANG + args.amplitude * math.sin(1.3 * t + 0.4 * k)
                if args.headset:
                    core.head_pose(0.3 * math.sin(0.7 * t), -0.3 + 0.15 * math.sin(0.5 * t))  # Looking around.
            begun = time.perf_counter()
            if last_tick[0] is not None:
                gaps.append((begun - last_tick[0], now))
            last_tick[0] = begun
            core.tick(key if first else None, now)
            ticks.append(time.perf_counter() - begun)
            first = False
            state = core.session.lifecycle.state if core.session is not None else None
            if not states or states[-1][1] != state:
                states.append((round(now - origin, 3), state))
            if core.fault is not None:
                faults.append(
                    {
                        'fault': str(core.fault),
                        'at_s': round(now - origin, 3),
                        'state': state,
                        'largest_gaps_before_s': sorted((round(g, 4) for g, _ in gaps[-200:]), reverse=True)[:5],
                    }
                )
                raise RuntimeError(f'loop fault: {core.fault}')
            if sample and now - last_sample >= 0.05:
                last_sample = now
                state = view.snapshot()
                recording = state.get('recording') or {}
                seen = (state.get('error'), recording.get('state'), recording.get('error'))
                if not scene_log or scene_log[-1][1:] != seen:
                    scene_log.append((round(now - origin, 3), *seen))
                timing = state.get('timing') or {}
                interval = timing.get('physics_interval_s')
                if interval:
                    iterations.append(interval)
                scene_time = (state.get('task') or {}).get('scene_time')
                if scene_time is not None:
                    scene_times.append((now, scene_time))
                if video is not None:  # The relay's frame count per camera (its sequence), as a viewer sees them.
                    control.send(DEFAULT_VIEW)
                    cameras = video.snapshot()[0]['cameras']
                    live.append((now, {role: cameras[role]['sequence'] for role in cameras}))
            if until is not None and core.session.lifecycle.state == until:
                return
            next_tick += period
            time.sleep(max(0.0, next_tick - clock()))
        if until is not None:
            raise RuntimeError(f'still {core.session.lifecycle.state}, expected {until}: {core.message}')

    origin = clock()
    try:
        built = time.perf_counter()
        core.build()
        period = core.period_s
        view = core.task_capture
        if view is None:
            raise RuntimeError('the simulation built no task scene')
        report['build_s'] = time.perf_counter() - built
        if video is not None:
            # A viewer with the camera view open from before the session to after it; a headset asks for depth too.
            video.subscribe(depth=args.headset)
        warm = time.perf_counter()
        started = clock()
        # Render warm-up with the arms DISABLED (production order); keep ticking so the scene sees a fresh source.
        while not view.health()['available']:
            if view.health()['error']:
                raise RuntimeError(view.health()['error'])
            if time.perf_counter() - warm > 60:
                raise RuntimeError('scene and renderer did not start within 60 s')
            paced(0.1)
        report['scene_ready_s'] = time.perf_counter() - warm
        paced(0.1, key='I')
        paced(0.4, key='E')
        paced(20.0, key='T', until='TELEOP')
        started = clock()
        paced(2.0, moving=True)
        if not view.health()['capture_ready']:
            paced(5.0, moving=True)
        core.task_action('start_record')
        ticks.clear()
        recording = clock()
        paced(args.seconds, moving=True, sample=True)
        report['recorded_wall_s'] = clock() - recording
        core.task_action('stop_record')
        finish = clock() + 30
        while not (view.snapshot().get('recording') or {}).get('complete'):
            if clock() > finish:
                raise RuntimeError(f'recording did not finish: {view.snapshot().get("recording")}')
            paced(0.1, moving=True)
        status = view.snapshot().get('recording') or {}
        report['recording_status'] = {key: status.get(key) for key in ('state', 'complete', 'error', 'frames', 'path')}
        for side in fixtures.CENTERS:
            leaders.offsets[side] = [fixtures.HANG] * 7
        paced(1.0)
        paced(40.0, key='X', until='DISABLED')
    except Exception as exc:  # Report what happened; the record is the point.
        report['error'] = f'{type(exc).__name__}: {exc}'
        try:
            report['scene_health'] = view.health()
        except Exception:
            pass
    finally:
        core.close()
        if video is not None:
            video.close()
            control.close()
    path = (report.get('recording_status') or {}).get('path')
    if path:  # Read after the session: reading 50 MB between ticks would stall the loop the report measures.
        report['episode'] = _episode(Path(path))
    if len(live) > 1:
        (w0, first), (w1, last) = live[0], live[-1]
        report['live_frames_per_s'] = {role: (last[role] - first[role]) / (w1 - w0) for role in first}
    report['loop_tick_s'] = _quantiles(ticks)
    report['loop_gap_s'] = _quantiles([gap for gap, _ in gaps])  # Tick start to tick start, whole run.
    report['lifecycle'] = states
    report['scene_log'] = scene_log
    report['scene_iteration_physics_s_largest'] = sorted(iterations, reverse=True)[:10]
    report['loop_period_s'] = period
    report['scene_iteration_physics_s'] = _quantiles(iterations)
    if report['scene_iteration_physics_s']:
        report['scene_iteration_hz_median'] = 1.0 / report['scene_iteration_physics_s']['median']
    if len(scene_times) > 1:
        (w0, s0), (w1, s1) = scene_times[0], scene_times[-1]
        report['scene_time_per_wall_s'] = (s1 - s0) / (w1 - w0) if w1 > w0 else None
    report['faults'] = faults
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    print(
        json.dumps(
            {key: report.get(key) for key in ('error', 'episode', 'scene_iteration_hz_median', 'live_frames_per_s')},
            indent=2,
        )
    )
    print(f'report: {args.out / "report.json"}')
    return 1 if 'error' in report else 0


if __name__ == '__main__':
    sys.exit(main())

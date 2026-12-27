"""Bounded full TeleopCore/run_loop benchmark with synthetic input and no physical CAN.

Uses saved Minerva calibration, limits, servo settings and leader references.
The leader waveform and ideal virtual motors are synthetic. Full-loop timing
includes recorder work and UI construction, not physical leader/motor latency.
"""

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from multiprocessing import Pipe, get_context
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

from benchmark_direct_teleop import verified_source, verify_runtime_imports
from guarded_vcan_bench import Motors
from robot_platform.control.commissioning import motor_models, wire_ranges
from robot_platform.control.guarded import GuardedControllerClient
from robot_platform.control.guarded_transport import GuardedZmqTransport
from robot_platform.helm.session import HelmSession
from robot_platform.helm.teleop import TeleopCore, TeleopSession, run_loop
from robot_platform.simulation.control_harness import NativeControlHarness, default_binary
from robot_platform.teleop.latency import distribution, summarize
from robot_platform.teleop.openrb import LeaderSample


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_candidate(root, manifest=None):
    identity = verified_source(manifest, root=root)
    if manifest is not None:
        verify_runtime_imports(root)
    release = None
    if (root / 'release.json').is_file():
        from robot_platform.ops.release import activate

        release = activate(root)
    return identity, release


def require_virtual_mode(result):
    if result.get('mode') != 'virtual_can':
        raise ValueError('Benchmark endpoint did not identify itself as virtual_can; refusing authority')


def make_bundle(root, output, arm, runs=None, profile=None):
    """Load existing inputs unchanged; HelmSession only writes in output/runs."""
    devices = root / 'config/devices'
    seed = root / 'docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json'
    profile = profile or devices / 'minerva-teleop-direct.json'
    ranges_path = devices / 'gello-dual-leader-ranges.json'
    ranges = json.loads(ranges_path.read_text(encoding='utf-8'))
    operator_inputs = {}
    if runs is not None:
        from robot_platform.control.joint_calibration import load_plan

        bindings = load_plan(devices / 'minerva-joint-calibration.json')[-1]
        candidates = [
            path
            for path in runs.glob('minerva-production-01-directions*/session.json')
            if json.loads(path.read_text(encoding='utf-8')).get('bindings') == bindings
        ]
        if len(candidates) != 1:
            raise ValueError('Provided --runs must contain exactly one direction session matching current bindings')
        routes = runs / 'minerva-production-01-teleop/routes.json'
        if not routes.is_file():
            raise ValueError('Provided --runs has no saved direct-profile routes.json')
        for source, relative in (
            (candidates[0], Path('minerva-production-01-directions/session.json')),
            (routes, Path('minerva-production-01-teleop/routes.json')),
        ):
            destination = output / 'runs' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            operator_inputs[str(source.relative_to(runs))] = sha(source)
    helm = HelmSession(
        devices / 'minerva-joint-calibration.json',
        runs=output / 'runs',
        limits=devices / 'minerva-production-01-joint-limits.json',
        seed=seed if runs is None else None,
    )
    try:
        if helm.saved_limits_error:
            raise ValueError(helm.saved_limits_error)
        if helm.saved_limits is None:
            raise ValueError('Saved Minerva joint limits are required')
        session = TeleopSession(
            helm, profile, runs=output / 'runs', leaders=SimpleNamespace(saved=ranges, missing=lambda routes: [])
        )
        bundle = session._bundle()
        bundle['receiver'] = dict(mode='live', arm=arm, motor_models=motor_models(helm.device, root))
        if runs is None:
            bundle['routes_path'] = None
            bundle['route_edits'] = {}
        inputs = [
            profile,
            ranges_path,
            helm.profile_path,
            helm.limits_path,
            devices / 'minerva-production-01-servo.json',
            devices / 'gello-dual-viewer.json',
        ]
        if runs is None:
            inputs.append(seed)
        inputs += [root / b['hardware_profile'] for b in helm.device['buses']]
        # load_plan bindings also hash the reference, model and device inputs.
        identity = dict(
            bindings=helm.bindings,
            inputs={str(p.relative_to(root)): sha(p) for p in inputs},
            operator_runs=operator_inputs,
            directions_source='provided saved session' if runs else 'historical direction seed',
        )
        (output / 'bundle.json').write_text(json.dumps(bundle, indent=2) + '\n', encoding='utf-8')
        return bundle, ranges, identity
    finally:
        helm.close()


from _benchmark_direct_fixtures import (
    ConfiguredMotors,
    HarnessReceiver,
    MotorProcess,
    QuantizedLeaders,
    ScriptedCommands,
    ScriptedLeaders,
    VirtualReceiver,
    bind_owner,
    decode_signed,
    encode_signed,
    initial_positions,
    motor_process_main,
    virtual_service,
)

bind_owner(globals())


class BenchmarkCore(TeleopCore):
    driver_cycle = 0

    def finish_cycle(self, started, scheduled, completed, skipped_slots=0):
        super().finish_cycle(started, scheduled, completed, skipped_slots)
        self.driver_cycle += 1
        self._pending_latency['benchmark_phase'] = self.driver.phase
        self._pending_latency['lifecycle'] = self.session.lifecycle.state
        if getattr(self, 'benchmark_trial_origin', None) is None:
            origin = getattr(self.session.lifecycle, '_trial_origin', None)
            if origin is not None:
                self.benchmark_trial_origin = tuple(origin)
        if isinstance(self.driver.leaders, QuantizedLeaders):
            self._pending_latency['scripted_source_stage'] = self.driver.leaders.stage
            self._pending_latency['scripted_source_elapsed_s'] = self.driver.leaders.source_elapsed_s
            self._pending_latency['command_proposed_at'] = (self.session.last_cycle or {}).get('mapped_at')
        self.driver.observe_cycle(self._pending_latency)
        if self.driver.phase == 'follow' and self.session.lifecycle.state == 'TELEOP':
            self.driver.followed += 1


def summarize_loop(records, period):
    following = [r for r in records if r.get('benchmark_phase') == 'follow']
    timing = summarize(following, period)
    # The last following target is normally observed during the stop cycle.
    observations = [r for r in records if r.get('benchmark_phase') != 'follow']
    timing.update(
        {
            k: v
            for k, v in summarize(following + [dict(r, operation='observation') for r in observations], period).items()
            if k.startswith('receiver_')
        }
    )
    reasons = Counter(reason for r in following for values in (r.get('limits') or {}).values() for reason in values)
    stamps = [r['started_at'] for r in following if r.get('started_at') is not None]
    elapsed = max(stamps) - min(stamps) if len(stamps) > 1 else 0
    timing['unique_source_rate_hz'] = (timing['unique_source_samples'] - 1) / elapsed if elapsed > 0 else None
    timing['limit_reasons'] = dict(reasons)
    timing['all_loop_ms'] = distribution(r.get('full_loop_ms') for r in records)
    return timing


def moving_source_coverage(records, joints, *, position_only, trial=None, trial_origin=None):
    """Fail qualification if a successful timing run did not exercise the defect.

    Checks command requests before motor CAN quantization. The ideal emulator
    cannot establish physical tracking smoothness, friction or stopping distance.
    Only joints which actually moved need plateau arrival: a trial profile may
    deliberately latch every joint except one.
    """
    from robot_platform.control.gravity import gravity_effort

    following = [
        r
        for r in records
        if r.get('benchmark_phase') == 'follow' and r.get('lifecycle') == 'TELEOP' and r.get('accepted')
    ]
    count = len(joints)
    complete = bool(following) and all(
        all(
            isinstance(r.get(key), list)
            and len(r[key]) == count
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r[key])
            for key in ('desired', 'commanded', 'commanded_velocity', 'commanded_effort')
        )
        and len(r.get('source_sequence') or []) == count
        for r in following
    )
    result = dict(
        complete_command_observations=complete,
        stages={},
        moved_joints=[],
        reversed_joints=[],
        repeated_samples=0,
        fresh_unchanged_positions=0,
        immutable_repeats=True,
        position_only_required=position_only,
        zero_output_velocity=False,
        gravity_only_effort=False,
        plateau_reached={},
        checks={},
        complete=False,
        output_scope='direct_update joint values before motor CAN quantization',
        goal_tolerance_rad=1e-8,
    )
    if not complete:
        result['checks']['complete_command_observations'] = False
        return result
    stages = Counter(r.get('scripted_source_stage') for r in following)
    result['stages'] = dict(stages)
    origin_valid = not trial or trial_origin is not None and len(trial_origin) == count
    result['trial'] = trial
    result['trial_origin'] = list(trial_origin) if trial_origin is not None else None
    trial_bounds = (
        not trial
        or origin_valid
        and all(
            abs(command - origin) <= (trial['max_excursion_rad'] if joint['name'] == trial['motor'] else 0.0) + 1e-12
            for record in following
            for joint, origin, command in zip(joints, trial_origin, record['commanded'])
        )
    )
    trial_speed, reference_speeds = True, []
    for before, after in zip(following, following[1:]):
        times = [row.get('command_proposed_at') for row in (before, after)]
        if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in times) or times[1] <= times[0]:
            trial_speed = False
            continue
        dt = times[1] - times[0]
        increments = [abs(a - b) for a, b in zip(after['commanded'], before['commanded'])]
        reference_speeds.extend(delta / dt for delta in increments)
        if trial and any(delta > trial['max_velocity'] * dt + 1e-12 for delta in increments):
            trial_speed = False
    result['maximum_reference_speed_rad_s'] = max(reference_speeds, default=None)

    def goal(record):
        if not trial or not origin_valid:
            return record['desired']
        radius = trial['max_excursion_rad']
        return [
            max(origin - radius, min(origin + radius, desired)) if joint['name'] == trial['motor'] else origin
            for joint, origin, desired in zip(joints, trial_origin, record['desired'])
        ]

    moved, reversed_joints = [], []
    for i, joint in enumerate(joints):
        values = [r['commanded'][i] for r in following]
        differences = [b - a for a, b in zip(values, values[1:])]
        if max(values) - min(values) > 1e-5:
            moved.append(i)
            result['moved_joints'].append(joint['name'])
        if any(d > 1e-8 for d in differences) and any(d < -1e-8 for d in differences):
            reversed_joints.append(i)
            result['reversed_joints'].append(joint['name'])
    for before, after in zip(following, following[1:]):
        if before['source_sequence'] == after['source_sequence']:
            result['repeated_samples'] += 1
            stamps = [r.get('completed_at') is not None and r.get('source_age_ms') is not None for r in (before, after)]
            same_stamp = (
                all(stamps)
                and abs(
                    (before['completed_at'] - before['source_age_ms'] / 1000)
                    - (after['completed_at'] - after['source_age_ms'] / 1000)
                )
                <= 1e-8
            )
            result['immutable_repeats'] &= before['desired'] == after['desired'] and same_stamp
        elif before['desired'] == after['desired']:
            result['fresh_unchanged_positions'] += 1
    for stage in ('held_positive', 'held_negative', 'held_return'):
        result['plateau_reached'][stage] = sum(
            r.get('scripted_source_stage') == stage
            and bool(moved)
            and all(abs(r['commanded'][i] - goal(r)[i]) <= result['goal_tolerance_rad'] for i in moved)
            for r in following
        )
    result['zero_output_velocity'] = all(v == 0.0 for r in following for v in r['commanded_velocity'])
    errors = []
    for record in following:
        positions = dict(zip((j['name'] for j in joints), record['commanded']))
        for joint, effort in zip(joints, record['commanded_effort']):
            gravity = gravity_effort(joint.get('gravity') or [], positions)
            limit = 0.9 * joint.get('max_effort', math.inf)
            errors.append(abs(effort - max(-limit, min(limit, gravity))))
    result['maximum_non_gravity_effort_nm'] = max(errors)
    result['gravity_only_effort'] = max(errors) <= 1e-10
    result['checks'] = dict(
        complete_command_observations=True,
        trial_origin_observed=bool(origin_valid),
        trial_command_bounds=bool(trial_bounds),
        trial_command_speed=not trial or trial_speed,
        all_stages=all(stages.get(stage, 0) >= 2 for stage in QuantizedLeaders.stages),
        commanded_movement=bool(moved),
        commanded_reversal=bool(reversed_joints),
        repeated_samples=result['repeated_samples'] >= 2,
        immutable_repeats=result['immutable_repeats'],
        fresh_unchanged_positions=result['fresh_unchanged_positions'] >= 2,
        reached_plateaus=all(n >= 2 for n in result['plateau_reached'].values()),
        position_only_output=(not position_only or result['zero_output_velocity'] and result['gravity_only_effort']),
    )
    result['complete'] = all(result['checks'].values())
    return result


def main(argv=None, *, open_leaders=None, source_label=None, on_follow_ready=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--backend', choices=('harness', 'vcan'), default='harness')
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument(
        '--runs', type=Path, help='Saved operator runs to copy into output; missing/mismatched data fails'
    )
    parser.add_argument(
        '--profile', type=Path, help='Teleop profile within --root; default config/devices/minerva-teleop-direct.json'
    )
    parser.add_argument(
        '--source-mode',
        choices=('sine', 'quantized90'),
        default='sine',
        help='quantized90 exercises holds, ramps, reversals and reached goals over a 5-second pattern',
    )
    parser.add_argument('--arm', choices=('left', 'right', 'both'), default='both')
    parser.add_argument('--stop', choices=('H', 'X'), default='X')
    parser.add_argument('--cycles', type=int, default=3000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or not 10 <= args.cycles <= 30000:
        parser.error('Use a new output directory and 10-30000 cycles')
    if args.backend == 'vcan' and (sys.platform != 'linux' or args.binary is None):
        parser.error('vcan requires Linux and --binary guarded_controller')
    if args.source_mode == 'quantized90' and (open_leaders is not None or args.cycles < 500):
        parser.error('quantized90 needs at least 500 cycles and cannot replace an injected source')
    args.root, args.output = args.root.resolve(), args.output.resolve()
    if args.profile is not None:
        args.profile = (args.root / args.profile).resolve()
        if not args.profile.is_relative_to(args.root):
            parser.error('--profile must be inside --root')
    if (args.root / 'release.json').exists() and args.output.is_relative_to(args.root):
        parser.error('Release benchmark output must stay outside its verified candidate tree')
    args.output.mkdir(parents=True)
    report = dict(
        complete=False,
        failure=None,
        backend=args.backend,
        arm=args.arm,
        stop=args.stop,
        requested_cycles=args.cycles,
        physical_validation=False,
        synthetic_source=open_leaders is None,
        source_mode=args.source_mode if open_leaders is None else 'injected',
        source_delivery_delay_ms=15.0 if open_leaders is None and args.source_mode == 'quantized90' else None,
        source_waveform=(
            None
            if open_leaders is not None
            else '4096-count, 90 Hz immutable samples; 5 s holds/ramps/reversals, +/-6 counts on channels 1..6'
            if args.source_mode == 'quantized90'
            else 'saved leader reference + 0.01 rad sine, 0.5 Hz on channels 1..6'
        ),
        source_label=source_label or ('scripted leaders' if open_leaders is None else 'injected leader source'),
        independent_receiver_clock=args.backend == 'vcan',
        limitation=__doc__,
        script_sha256=sha(__file__),
    )
    core = receiver = driver = reader = writer = leaders = None
    view_report = dict(messages=0, error=None)

    def consume_views():
        try:
            while True:
                reader.recv()
                view_report['messages'] += 1
        except EOFError:
            pass
        except Exception as exc:
            view_report['error'] = str(exc)
        finally:
            reader.close()

    try:
        source, release = prepare_candidate(args.root, args.source_manifest)
        report['source_identity'] = source
        if release:
            report['release'] = dict(id=release['id'], content_sha256=release['content_sha256'])
        binary = (args.binary or default_binary()).resolve()
        if args.source_manifest and not binary.is_relative_to(args.root):
            raise ValueError('Verified candidate benchmark binary must be inside its root')
        report['binary_sha256'] = sha(binary)
        bundle, ranges, identity = make_bundle(
            args.root, args.output, args.arm, args.runs.resolve() if args.runs else None, args.profile
        )
        if args.source_manifest:
            verify_runtime_imports(args.root)
        report['inputs'] = identity

        def open_source(profile):
            nonlocal leaders
            leaders = (
                open_leaders(profile)
                if open_leaders is not None
                else QuantizedLeaders(ranges)
                if args.source_mode == 'quantized90'
                else ScriptedLeaders(ranges)
            )
            if driver is not None:
                driver.leaders = leaders
            return leaders

        def open_receiver(config, device, reference):
            nonlocal receiver
            (args.output / 'controller.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
            report['config_sha256'] = sha(args.output / 'controller.json')
            report['initial_positions'] = initial_positions(config, reference)
            receiver = (
                HarnessReceiver(config, reference, binary, args.output)
                if args.backend == 'harness'
                else VirtualReceiver(
                    config, reference, bundle['receiver']['motor_models'], binary, args.output, args.cycles / 100 + 65
                )
            )
            return receiver

        def no_geometry(_):
            raise RuntimeError('Direct benchmark attempted to construct collision geometry')

        core = BenchmarkCore(bundle, open_leaders=open_source, open_receiver=open_receiver, open_backend=no_geometry)
        if core.period_s != 0.01 or core.collision_mode != 'disabled':
            raise ValueError('This benchmark requires the saved 100 Hz collision-disabled profile')
        report['position_only'] = core.profile['receiver']['direct'].get('position_only', False)
        driver = ScriptedCommands(
            core, leaders, args.cycles, args.stop, args.cycles * 0.01 + 60, on_follow_ready=on_follow_ready
        )
        core.driver = driver
        reader, writer = Pipe(duplex=False)
        thread = threading.Thread(target=consume_views, daemon=True, name='benchmark-view-reader')
        thread.start()
        run_loop(driver, writer, core)
        thread.join(3)
        if args.source_manifest:
            verify_runtime_imports(args.root)
        report.update(
            failure=driver.failure or core.fault,
            transitions=driver.transitions,
            drain=dict(
                cycles=driver.drain_cycles,
                observed=driver.drain_observed,
                target=driver.last_following_target,
                maximum_seconds=driver.drain_max_seconds,
                maximum_cycles=driver.drain_max_cycles,
                included_in_following_timing=False,
            ),
            failure_snapshot=driver.failure_snapshot,
            phase=driver.phase,
            final_state=core.session.lifecycle.state if core.session else None,
            final_snapshot=receiver.last if receiver else None,
            first_fault=getattr(receiver, 'first_fault', None),
            startup_fault=getattr(receiver, 'startup_fault', None),
            emulator_error=getattr(receiver, 'close_error', None),
        )
        if report['emulator_error']:
            report['failure'] = report['failure'] or report['emulator_error']
    except Exception as exc:
        report['failure'] = str(exc)
        report['traceback'] = traceback.format_exc()
        if core:
            core.close()
    finally:
        trace = args.output / 'direct-latency.jsonl'
        records = (
            [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()] if trace.exists() else []
        )
        report['timing'] = summarize_loop(records, 0.01)
        report['views'] = view_report
        timing = report['timing']
        report['processing_target_ms'] = 8.0
        report['processing_target_met'] = bool(timing['full_loop_ms'] and timing['full_loop_ms']['p99'] < 8.0)
        report['scheduling_target_met'] = (
            timing['scheduled_cycles'] == args.cycles
            and timing['scheduled_deadline_misses'] == 0
            and timing['skipped_slots'] == 0
        )
        report['application_samples_complete'] = timing['receiver_unobserved_targets'] == 0
        if args.source_mode == 'quantized90':
            joints = core.session.lifecycle.joints if core is not None and core.session is not None else []
            report['moving_source_coverage'] = moving_source_coverage(
                records,
                joints,
                position_only=report.get('position_only', False),
                trial=core.profile.get('trial') if core is not None else None,
                trial_origin=getattr(core, 'benchmark_trial_origin', None),
            )
            if not report['moving_source_coverage']['complete']:
                report['failure'] = report['failure'] or 'Moving-source qualification coverage failed'
        report['complete'] = (
            report['failure'] is None
            and report.get('phase') == 'done'
            and report.get('final_state') == 'DISABLED'
            and timing['cycles'] == args.cycles
            and timing['accepted'] == args.cycles
            and timing['maximum_rpc_count'] == 1
            and report['application_samples_complete']
            and view_report['error'] is None
            and view_report['messages'] >= 2
            and report.get('final_snapshot', {}).get('hardware_enabled') is False
        )
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(
        json.dumps(
            {
                key: report[key]
                for key in ('complete', 'failure', 'processing_target_met', 'scheduling_target_met', 'timing')
            },
            indent=2,
        )
    )
    return 0 if report['complete'] and report['processing_target_met'] and report['scheduling_target_met'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

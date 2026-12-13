"""The task scene's cost per physics step on `helm --sim`'s path (MinervaTaskScene.update), and its exact trace.

    .venv-dev/Scripts/python.exe scripts/sim/scene_step_cost.py record <out.npz> [--motion contact|hang]
        [--workcell synthetic|measured|<file>] [--substeps] [--profile <out.prof>]
    .venv-dev/Scripts/python.exe scripts/sim/scene_step_cost.py compare <a.npz> <b.npz>

record plays a fixed motion through MinervaTaskScene.update, as the scene loop of `helm --sim` updates it, with
collision-proxy visuals:
  - contact (default): the frozen contact path (tests/fixtures/minerva_task_contact_path.json: the arms pick the cube
    up, hand it over and drop it in the bucket) in its 25 ms steps;
  - hang: `helm --sim`'s own joint map, both arms moving a little from hanging, in the scene loop's 33.5 ms updates.
After every update it keeps the scene's time, qpos and qvel and a digest of every geom's surface velocity, and at the
end the events and the invalid contacts; with --substeps, also every physics step's inputs (the posed robot and the
surface velocities) and results, chained. It prints the wall time per physics step and the real-time factor:
simulated seconds per wall second, which `helm --sim` needs above 1 with room to spare, since its scene runs beside
the control loop, the renderer and Helm. compare says whether two records took the same values bit for bit, and
where they first differ.

To check a change, record on the code before it and after it: run this file with the other checkout's interpreter
(its robot_platform, fixture and workcell are the ones used) and compare. Timing is this machine's under its load at
the time: a local record, not a gate test.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def _root():
    """The checkout whose robot_platform runs (its src/robot_platform), for its fixture and workcell."""
    import robot_platform

    return Path(robot_platform.__file__).resolve().parents[2]


def fixture_map(names):
    """The contact fixture's joint map (tests/unit/test_task_scene.py): arms one to one, jaws 10 mm per motor rad."""
    mapping = {n: {'actuator': n, 'scale': 1.0, 'offset': 0.0} for n in names if 'arm' in n}
    for side in ('left', 'right'):
        mapping[f'{side}_gripper_finger_a_slide'] = {'actuator': f'{side}_gripper', 'scale': 0.01, 'offset': 0.0}
    return mapping


class _Patched:
    """A module with some of its functions replaced (the scene calls MuJoCo through self.mj)."""

    def __init__(self, module, **functions):
        self._module, self._functions = module, functions

    def __getattr__(self, name):
        return self._functions.get(name) or getattr(self._module, name)


def _contact_motion():
    """The frozen contact path: (joint map, names, start, [q per update], seconds per update)."""
    fixture = json.loads((_root() / 'tests/fixtures/minerva_task_contact_path.json').read_text(encoding='utf-8'))
    names = fixture['joint_names']
    waypoints, updates = fixture['waypoints'], []
    q = np.array(waypoints[0]['q'])
    for point in waypoints[1:]:
        target = np.array(point['q'])
        updates += [q + (target - q) * (k + 1) / point['steps'] for k in range(point['steps'])]
        q = target
    return fixture_map(names), names, np.array(waypoints[0]['q']), updates, fixture['step_s']


def _hang_motion(seconds=10.0, amplitude=0.05):
    """helm --sim's own joint map (evaluation.plants.derive_stack, as Helm derives it), the arms from their start
    (hanging) moving in the small waveforms scripts/sim/helm_sim_timing.py gives the leaders, in the 33.5 ms updates
    of the scene loop's 30 Hz."""
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.simulation.task_scene import PHYSICS_DT

    stack = derive_stack()
    start = np.array(stack['derived']['initial'], dtype=float)
    step_s = max(PHYSICS_DT, round(1 / 30 / PHYSICS_DT) * PHYSICS_DT)
    k = np.arange(len(start))
    updates = [
        start + amplitude * np.sin(1.3 * t + 0.4 * k) for t in np.arange(1, round(seconds / step_s) + 1) * step_s
    ]
    return stack['derived']['joint_map'], list(stack['names']), start, updates, step_s


def record(out, workcell='synthetic', profile=None, motion='contact', substeps=False):
    import robot_platform
    from robot_platform.simulation.task_scene import PHYSICS_DT, MinervaTaskScene

    if workcell == 'measured':
        workcell = str(_root() / 'config/devices/simulation/minerva-production-01-workcell.json')
    joint_map, names, start, updates, step_s = _contact_motion() if motion == 'contact' else _hang_motion()
    scene = MinervaTaskScene(joint_map, names, width=64, height=48, workcell=workcell)
    trace = {'time': [], 'qpos': [], 'qvel': [], 'surface': [], 'substeps': []}
    if substeps:
        # Every physics step's inputs (the posed robot and every geom's surface velocity) just before it and its result
        # just after, chained into one digest per step. Slow: for checking a change, not for timing it.
        step, digest = scene.mj.mj_step, hashlib.sha256()

        def traced_step(model, data):
            digest.update(data.mocap_pos.tobytes() + data.mocap_quat.tobytes() + model.geom_surfacevel.tobytes())
            step(model, data)
            digest.update(data.qpos.tobytes() + data.qvel.tobytes())
            trace['substeps'].append(digest.digest())

        scene.mj = _Patched(scene.mj, mj_step=traced_step)
    try:
        scene._q = start.copy()
        scene.reset()  # From the motion's start: the contact fixture's prepositioned pose, or hanging.
        profiler = cProfile.Profile() if profile else None
        wall = 0.0
        for here in updates:
            if profiler:
                profiler.enable()
            begun = time.perf_counter()
            scene.update(here, step_s)
            wall += time.perf_counter() - begun
            if profiler:
                profiler.disable()
            trace['time'].append(float(scene.data.time))
            trace['qpos'].append(scene.data.qpos.copy())
            trace['qvel'].append(scene.data.qvel.copy())
            trace['surface'].append(hashlib.sha256(scene.model.geom_surfacevel.tobytes()).digest())
        if profiler:
            profiler.dump_stats(profile)
        state = scene.snapshot()
        steps = len(updates) * round(step_s / PHYSICS_DT)
        identity = {
            'source': str(Path(robot_platform.__file__).resolve().parents[1]),
            'motion': motion,
            'workcell': workcell,
            'events': state['events'],
            'invalid_contacts': sorted(map(str, scene._invalid_contacts.values())),
            'collision_geoms': int(len(scene._collision_ids)),
            'ngeom': int(scene.model.ngeom),
            'physics_steps': steps,
            'wall_s': wall,
            'us_per_step': wall / steps * 1e6,
            'realtime_factor': steps * PHYSICS_DT / wall,
            'profiled': bool(profile),
        }
    finally:
        scene.close()
    np.savez_compressed(
        out,
        time=np.array(trace['time']),
        qpos=np.array(trace['qpos']),
        qvel=np.array(trace['qvel']),
        surface=np.frombuffer(b''.join(trace['surface']), dtype=np.uint8).reshape(-1, 32),
        substeps=np.frombuffer(b''.join(trace['substeps']), dtype=np.uint8).reshape(-1, 32),
        identity=json.dumps(identity),
    )
    print(
        f'{identity["physics_steps"]} physics steps ({identity["collision_geoms"]} robot collision geoms) in '
        f'{wall:.2f} s: {identity["us_per_step"]:.0f} us per step, real-time factor {identity["realtime_factor"]:.2f}'
        + (' (profiled)' if profile else '')
    )
    kinds = {}
    for event in state['events']:
        kinds[event['kind']] = kinds.get(event['kind'], 0) + 1
    print('events: ' + ', '.join(f'{kind} x{count}' for kind, count in kinds.items()))
    return 0


def compare(a, b):
    first, second = np.load(a), np.load(b)
    ids = [json.loads(str(f['identity'])) for f in (first, second)]
    for f, identity in zip((a, b), ids):
        print(
            f'{f}: {identity["us_per_step"]:.0f} us/step, real-time x{identity["realtime_factor"]:.2f}, '
            f'source {identity["source"]}'
        )
    same = len(first['time']) == len(second['time'])
    if not same:
        print(f'different update counts: {len(first["time"])} and {len(second["time"])}')
    count = min(len(first['time']), len(second['time']))
    for key in ('time', 'qpos', 'qvel', 'surface'):
        x, y = first[key][:count], second[key][:count]
        if x.shape[1:] != y.shape[1:]:
            print(f'{key}: different shapes {x.shape} and {y.shape}')
            same = False
            continue
        differ = np.flatnonzero(np.any((x != y).reshape(count, -1), axis=1))
        if len(differ):
            print(f'{key}: first differs at update {differ[0]} ({len(differ)} updates differ)')
            same = False
        else:
            print(f'{key}: identical at all {count} updates')
    steps = [f['substeps'] if 'substeps' in f.files else np.empty((0, 32), np.uint8) for f in (first, second)]
    if len(steps[0]) and len(steps[1]):  # Both recorded with --substeps: every physics step, chained.
        n = min(len(steps[0]), len(steps[1]))
        differ = np.flatnonzero(np.any(steps[0][:n] != steps[1][:n], axis=1))
        if len(steps[0]) != len(steps[1]) or len(differ):
            print(f'physics steps: first differ at step {differ[0] if len(differ) else n} of {len(steps[0])}')
            same = False
        else:
            print(f'physics steps: inputs and results identical at all {n}')
    for key in ('events', 'invalid_contacts'):
        if ids[0][key] != ids[1][key]:
            print(f'{key} differ:', ids[0][key], ids[1][key], sep='\n')
            same = False
        else:
            print(f'{key} identical ({len(ids[0][key])})')
    print('BIT FOR BIT THE SAME' if same else 'DIFFERENT')
    return 0 if same else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('record')
    r.add_argument('out')
    r.add_argument('--workcell', default='synthetic', help="'synthetic' (the fixture's), 'measured', or a file")
    r.add_argument('--profile', help='also write a cProfile of the updates here (slows them)')
    r.add_argument(
        '--motion',
        choices=('contact', 'hang'),
        default='contact',
        help="'contact': the frozen pickup, handoff and drop; 'hang': helm --sim's joint map, small moves from hanging",
    )
    r.add_argument(
        '--substeps',
        action='store_true',
        help='also keep a digest of every physics step: the posed robot and surface velocities before it, the state after',
    )
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    args = parser.parse_args(argv)
    if args.command == 'record':
        return record(args.out, args.workcell, args.profile, args.motion, args.substeps)
    return compare(args.a, args.b)


if __name__ == '__main__':
    sys.exit(main())

"""More demonstrations for the motion prior than there is time to record: the scripted demonstrator, run in the light
scene (rl.practice) instead of the task scene. Planning one takes about 15 s and running it two.

    python -m robot_platform.rl.scripted handoff-1 --count 1000 --workers 6

It leaves one file, which `python -m robot_platform.rl <project> --also FILE` reads with the project's recordings. They
hold no pictures, and no receiver moved the arms: they teach the prior, and never a policy for the robot.
"""

import argparse
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

from .practice import ARM, GRIP, HZ, JAWS_OPEN, JAWS_SHUT, NAMES, REACH, Body, Demonstrations, Practice, Table

SAVED_EVERY = 10
SEED = 51001  # Apart from the tables RL practises on and is tried on (rl.__main__).
LONGEST = 1000  # steps


def run(practice, demonstrator, context, start):
    """One demonstration, as Demonstrations has its arrays, or None if it did not end in the box; and how it ended.
    `start` is the cube's pose."""
    names = list(context.joint_names)
    mine = np.array([names.index(name) for name in NAMES])
    p, ready = practice, demonstrator.start_pose(context)[mine]
    p.tables, p.cubes = [*p.tables[: p.known_tables], Table(context.workcell)], [start]
    p.begin(0, -1, ready)
    rows = {key: [] for key in ('q', 'command', 'cube', 'picked', 'passed')}
    for k in range(LONGEST):
        q = p.q[0].copy()
        asked = demonstrator({'t': k / HZ, 'q': q[np.argsort(mine)]})[0][mine]
        taught = asked if demonstrator.taught is None else demonstrator.taught[mine]
        rows['q'].append(q)
        rows['command'].append(taught.copy())
        rows['cube'].append(p.data[0].qpos[p.body.cube : p.body.cube + 7].copy())
        rows['picked'].append(bool(p.picked[0]))
        rows['passed'].append(bool(p.passed[0]))
        action = np.empty(len(NAMES))
        action[ARM] = (asked[ARM] - p.command[0, ARM]) / REACH
        action[GRIP] = 2 * (asked[GRIP] - JAWS_SHUT) / (JAWS_OPEN - JAWS_SHUT) - 1
        _, _, _, ended, cut, info = p.step(action[None])
        if ended[0] or cut[0]:
            if info['how'][0] != 1:
                return None, ('', 'won', 'hit something', 'dropped it', 'ran out of time')[int(info['how'][0])]
            arrays = {key: np.asarray(value) for key, value in rows.items()}
            n = len(arrays['q'])
            return dict(arrays, demo=np.zeros(n, int), step=np.arange(n), steps=np.full(n, n)), 'won'
    return None, 'ran out of time'


def work(number, known, out, count, seed):
    """One worker: demonstrations in `out`/part-<number>.npz, until it has `count`."""
    from robot_platform.evaluation.demonstrator import HandoffDemonstrator
    from robot_platform.evaluation.generate import draw_layout, layout_checks
    from robot_platform.evaluation.runner import RunConfig, TrialContext, TrialRunner
    from robot_platform.simulation.layouts import LayoutSampler
    from robot_platform.training.steps import RANDOMIZE, WANDER_RAD, WORKCELL
    from robot_platform.training.store import ROOT

    from .__main__ import quietly

    quietly()
    recorded = Demonstrations.load(known)
    practice = Practice(recorded, 1, threads=1, body=Body(recorded.scene), seed=seed + number)
    practice._draw = lambda: int(practice.firsts[0])
    runner = TrialRunner(RunConfig(plant='ideal'))
    sampler = LayoutSampler(str(ROOT / WORKCELL), str(ROOT / RANDOMIZE))
    camera = layout_checks(runner.stack, sampler.randomization)
    demonstrator = HandoffDemonstrator(one_start=True, wander=WANDER_RAD)
    plant, made, tried = runner._open_plant(), [], 0
    path = Path(out) / f'part-{number}.npz'
    say = lambda words: print(f'worker {number}: {words}', flush=True)  # noqa: E731
    while len(made) < count:
        tried += 1
        layout, _ = draw_layout(runner, demonstrator, sampler, [seed, number, tried], camera=camera)
        if layout is None:
            continue
        w, start = layout.workcell, layout.cube_start
        context = TrialContext(
            index=tried,
            cube_start=start,
            joint_names=tuple(plant.names),
            joint_map=plant.joint_map,
            lower=plant.lower.copy(),
            upper=plant.upper.copy(),
            home=plant.home.copy(),
            period_s=plant.period_s,
            plant='ideal',
            workcell=w,
            lead=plant.lead.copy(),
        )
        demonstrator.reset(context)  # As planned just now: its clock is wound back.
        half = start['yaw'] / 2
        pose = [start['x'], start['y'], w.table_top + w.cube_half + 0.001, np.cos(half), 0.0, 0.0, np.sin(half)]
        arrays, how = run(practice, demonstrator, context, np.array(pose))
        if arrays is None:
            say(f'table {tried}: {how}')
            continue
        made.append((arrays, w.describe()))
        if len(made) % SAVED_EVERY == 0 or len(made) == count:
            Demonstrations.join([Demonstrations(a, [layout], recorded.scene) for a, layout in made]).save(path)
            say(f'{len(made)} of {count}, from {tried} tables')
    runner.close()
    camera.close()


def main(argv=None):
    from robot_platform.training.store import Store

    p = argparse.ArgumentParser(prog='python -m robot_platform.rl.scripted', description=__doc__.split('\n\n')[0])
    p.add_argument('project', help='the training project whose recordings say what robot and scene it is')
    p.add_argument('--count', type=int, default=1000)
    p.add_argument('--workers', type=int, default=4, help='each plans in about 4 GB (default 4)')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--out', type=Path, help='the file to leave (default: rl/<project>-scripted.npz)')
    args = p.parse_args(argv)
    store = Store()
    out = args.out or store.data / 'rl' / f'{args.project}-scripted.npz'
    parts = out.with_suffix('')
    parts.mkdir(parents=True, exist_ok=True)
    known = parts / 'recorded.npz'
    Demonstrations.read(store.usable(store.project(args.project))).save(known)
    share = -(-args.count // args.workers)
    context = multiprocessing.get_context('spawn')
    workers = [
        context.Process(target=work, args=(k, known, parts, share, args.seed), daemon=True) for k in range(args.workers)
    ]
    for worker in workers:
        worker.start()
    try:
        while any(worker.is_alive() for worker in workers):
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    made = [Demonstrations.load(path) for path in sorted(parts.glob('part-*.npz'))]
    if not made:
        print('none were made')
        return 1
    joined = Demonstrations.join(made)
    joined.save(out)
    print(f'{len(joined.layouts)} demonstrations in {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

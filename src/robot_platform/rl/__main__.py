"""RL on the cube handoff, starting from a project's demonstrations and held to their motion (docs/data/RL.md):

    python -m robot_platform.rl handoff-1 [--steps 5000000] [--threads 4] [--prior-only]

It reads the project's demonstrations (robot_platform.training), makes the motion prior, practises, and leaves a
folder the evaluator runs: `--policy rl:<folder>`. It keeps off the computer's busy moments (low priority); Ctrl+C
keeps the best so far.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

HELD_OUT = 10  # Of the demonstrations, one in this many is kept from the prior and the practice, to try both on.
NEW_TABLES, TRIAL_SEED, PRACTICE_SEED = 48, 90001, 7


def quietly():
    """Let everything else on the computer go first."""
    if os.name == 'nt':
        import ctypes

        below_normal = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
    else:
        os.nice(10)


def parser():
    p = argparse.ArgumentParser(prog='python -m robot_platform.rl', description=__doc__.split('\n\n')[0])
    p.add_argument('project', help="a training project (train_policy.py): its simulated demonstrations are the prior's")
    p.add_argument('--steps', type=float, default=5e6, help='steps of practice, 15 to the second (default 5 million)')
    p.add_argument('--robots', type=int, default=64, help='robots practising at once (default 64)')
    p.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 4) // 3))
    p.add_argument('--also', type=Path, nargs='*', default=(), help='more demonstrations to learn from (rl.scripted)')
    p.add_argument('--prior-only', action='store_true', help='make and try the prior, with no RL')
    p.add_argument('--out', type=Path, help='the folder to leave (default: rl/<project>-<time> in the training folder)')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    quietly()
    import numpy as np

    from robot_platform.training.steps import RANDOMIZE, WORKCELL
    from robot_platform.training.store import ROOT, Store, stamp

    from . import learn, policy, practice as at

    store = Store()
    project = store.project(args.project)
    paths = store.usable(project)
    out = args.out or store.data / 'rl' / f'{args.project}-{stamp()}'
    out.mkdir(parents=True, exist_ok=True)
    say = lambda line: print(line, flush=True)  # noqa: E731
    say(f'{len(paths)} recordings: reading what each did')
    demos = at.Demonstrations.join([at.Demonstrations.read(paths), *map(at.Demonstrations.load, args.also)])
    a, body = demos.arrays, at.Body(demos.scene)
    seen, _, rows = at.taught(demos, body)
    held = [k for k in range(len(demos.layouts)) if k % HELD_OUT == 0]
    mine = ~np.isin(a['demo'][rows], held)
    inputs, plans = learn.lessons(demos, seen, rows)
    plan = learn.teach(inputs[mine], plans[mine], say=say)
    learn.save(plan, out / 'plan.npz', demonstrations=len(demos.layouts) - len(held))
    files = str(ROOT / WORKCELL), str(ROOT / RANDOMIZE)
    test = at.Practice(
        demos,
        min(32, args.robots),
        threads=args.threads,
        body=body,
        tables=at.fresh_tables(NEW_TABLES, TRIAL_SEED, *files),
    )
    policy.describe(test, out)
    trying, rounds = learn.Guided(test, plan), held + [-1 - k for k in range(NEW_TABLES)]

    def trial(nudge):
        results = learn.attempt(trying, nudge, rounds)
        known, new = learn.share(results, held), learn.share(results, rounds[len(held) :])
        hit = sum(how == 2 for how, _ in results.values())
        say(
            f'{time.strftime("%H:%M")} won {known:.0%} of the {len(held)} demonstrated tables kept back and {new:.0%} of '
            f'{NEW_TABLES} new ones (some cannot be done); hit something in {hit} of {len(results)}'
        )
        with (out / 'trials.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'kept_back': known, 'new': new, 'prior': nudge is None}) + '\n')
        return learn.share(results)

    say('the prior alone:')
    trial(None)
    if not args.prior_only:
        env = at.Practice(
            demos,
            args.robots,
            threads=args.threads,
            body=body,
            tables=at.fresh_tables(400, PRACTICE_SEED, *files),
            fresh=0.5,
            starts=0.15,
            trouble=0.4,
        )
        env.places = env.places[~np.isin(a['demo'][env.places], held)]
        try:
            learn.improve(
                learn.Guided(env, plan), steps=int(args.steps), folder=out, trial=trial, trial_every=60, say=say
            )
        except KeyboardInterrupt:
            say('stopped: the best so far is kept')
    say(f'try it in the full simulator: --policy rl:{out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

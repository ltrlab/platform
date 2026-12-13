"""Does the simulator order policies as the robot does? (docs/simulation/REAL2SIM.md, Rank)

Each correction round tries policies on the robot anyway; the same policies scored in the simulator on the same
cube places give pairs of success rates. From them: Pearson's r between the simulator's rates and the robot's, and
the mean maximum rank violation (SIMPLER's MMRV: for each policy, the largest real gap to another policy that the
simulator orders the wrong way, averaged), with each rate's Clopper-Pearson interval.

The simulator is trusted to rank once at least MIN_POLICIES policies of different quality give r >= TRUST_R (our
threshold: PolaRiS's worst environment reached 0.81; it is not a published standard). Its absolute rates are never
trusted: a bimanual MuJoCo twin kept 8 of 9 real rankings and missed the rates by 31 points.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

TRUST_R = 0.8
MIN_POLICIES = 5


def clopper_pearson(successes, trials, alpha=0.05):
    """The exact two-sided interval of a success rate."""
    from scipy.stats import beta

    if not 0 <= successes <= trials or trials < 1:
        raise ValueError('successes is between 0 and trials, and there is a trial')
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    high = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return low, high


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def mmrv(sim, real):
    """SIMPLER's mean maximum rank violation: for each policy, the largest real gap to a policy the simulator orders
    the other way, averaged over the policies (0: every pair ordered as on the robot)."""
    n = len(sim)
    worst = []
    for i in range(n):
        gaps = [
            abs(real[i] - real[j])
            for j in range(n)
            if j != i and (sim[i] < sim[j]) != (real[i] < real[j]) and real[i] != real[j]
        ]
        worst.append(max(gaps, default=0.0))
    return sum(worst) / n


def rank(pairs):
    """`pairs`: [{'policy', 'sim': (successes, trials), 'real': (successes, trials)}]. Returns the report."""
    rows = []
    for pair in pairs:
        (sk, sn), (rk, rn) = pair['sim'], pair['real']
        rows.append(
            {
                'policy': pair['policy'],
                'sim': {'successes': sk, 'trials': sn, 'rate': sk / sn, 'interval95': clopper_pearson(sk, sn)},
                'real': {'successes': rk, 'trials': rn, 'rate': rk / rn, 'interval95': clopper_pearson(rk, rn)},
            }
        )
    sim = [r['sim']['rate'] for r in rows]
    real = [r['real']['rate'] for r in rows]
    r = pearson(sim, real) if len(rows) >= 2 else None
    violations = mmrv(sim, real) if len(rows) >= 2 else None
    if len(rows) < MIN_POLICIES:
        verdict = f'not yet: {len(rows)} policies; {MIN_POLICIES} of different quality are needed'
    elif r is None:
        verdict = 'not yet: every policy scored alike in one of the two, so nothing is ordered'
    elif r >= TRUST_R:
        verdict = f'trusted to rank (r {r:.2f} >= {TRUST_R}); not to say how often a policy succeeds'
    else:
        verdict = (
            f'not trusted (r {r:.2f} < {TRUST_R}): check the replay, the colour fit, and floaters near the handoff'
        )
    return {
        'policies': rows,
        'pearson_r': r,
        'mmrv': violations,
        'mean_gap': sum(s - t for s, t in zip(sim, real)) / len(rows) if rows else None,
        'trusted': bool(r is not None and len(rows) >= MIN_POLICIES and r >= TRUST_R),
        'verdict': verdict,
    }


def from_reports(sim_path, real_path):
    """A pair from two evaluation reports (report.json, or the folder holding it): the simulator's and the robot's."""

    def read(path):
        path = Path(path)
        document = json.loads((path / 'report.json' if path.is_dir() else path).read_text(encoding='utf-8'))
        return document

    sim, real = read(sim_path), read(real_path)
    if sim.get('source') != 'simulation' or real.get('source') != 'real':
        raise ValueError("the first report is the simulator's and the second the robot's")
    return {
        'policy': sim.get('policy'),
        'sim': (int(sim['success']['count']), int(sim['trials']['counted'])),
        'real': (int(real['success']['count']), int(real['trials']['counted'])),
    }

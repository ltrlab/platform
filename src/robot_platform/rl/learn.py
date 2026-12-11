"""The motion prior, learned from the demonstrations, and RL that corrects it.

`teach` makes the prior: a network that plans the next second and a half of the demonstrated motion from where things
are (Plan). It is followed for a second before it plans again: asked every step, it waits where a demonstration
paused, for ever. `improve` is the RL (PPO): a second, small network watches every step and nudges the plan (Guided),
by at most NUDGE, paid for the task and charged for every nudge. So what it does is the demonstrated motion wherever
that works, and the task decides the rest.
"""

import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .practice import ARM, GRIP, JAWS_OPEN, JAWS_SHUT, OBSERVED, REACH

ACTIONS = 14
AHEAD, FOLLOW = 24, 15  # A plan's steps (at 15 a second), and how many are followed before the next.
HOLD = 3  # Steps a nudge is kept for: of FOLLOW's, a whole number.
PLAN_RAD = 0.1  # One unit of a plan is this far from where the joint was.
HIDDEN = slice(12, 24)  # How far the command leads each joint: a plan that saw it would only copy its own last move.
NUDGE = np.where(np.isin(np.arange(ACTIONS), GRIP), 0.6, 0.06)  # The most RL may add: rad, and of the jaws' range.
WATCHED = OBSERVED + 12 + 2 + 12 + 1  # What the nudging network sees: the same, and the plan.


class Net(nn.Module):
    """Layers of numbers: what goes in is centred and scaled first."""

    def __init__(self, inputs, outputs, wide, mean=None, std=None):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(np.zeros(inputs) if mean is None else mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(np.ones(inputs) if std is None else std, dtype=torch.float32))
        layers, last = [], inputs
        for size in wide:
            layers += [nn.Linear(last, size), nn.ELU()]
            last = size
        self.body, self.out = nn.Sequential(*layers), nn.Linear(last, outputs)

    def linears(self):
        return [m for m in self.body if isinstance(m, nn.Linear)] + [self.out]

    def forward(self, x):
        return self.out(self.body(((x - self.mean) / self.std).clamp(-8, 8)))


def save(net, path, **about):
    """The network as plain arrays: it runs where there is no torch (rl.policy)."""
    arrays = {'mean': net.mean, 'std': net.std}
    for k, layer in enumerate(net.linears()):
        arrays[f'w{k}'], arrays[f'b{k}'] = layer.weight, layer.bias
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, about=json.dumps(about), **{k: v.detach().cpu().numpy() for k, v in arrays.items()})


def load(path, device='cuda'):
    with np.load(path) as f:
        count = sum(1 for key in f.files if key.startswith('w'))
        wide = [f[f'w{k}'].shape[0] for k in range(count - 1)]
        net = Net(f['w0'].shape[1], f[f'w{count - 1}'].shape[0], wide, f['mean'], f['std'])
        with torch.no_grad():
            for k, layer in enumerate(net.linears()):
                layer.weight.copy_(torch.as_tensor(f[f'w{k}']))
                layer.bias.copy_(torch.as_tensor(f[f'b{k}']))
    return net.to(device)


# -- the prior -----------------------------------------------------------------------------------------------------


def lessons(demonstrations, seen, rows):
    """(what each frame saw, the plan its demonstration then followed) for `teach`."""
    a = demonstrations.arrays
    last = rows - a['step'][rows] + a['steps'][rows] - 2
    plans = np.empty((len(rows), AHEAD, ACTIONS), np.float32)
    for k in range(AHEAD):
        to = np.minimum(rows + k, last)
        plans[:, k, ARM] = (a['command'][to][:, ARM] - a['q'][rows][:, ARM]) / PLAN_RAD
        plans[:, k, GRIP] = 2 * (a['command'][to][:, GRIP] - JAWS_SHUT) / (JAWS_OPEN - JAWS_SHUT) - 1
    seen = seen.copy()
    seen[:, HIDDEN] = 0.0
    return seen, plans.reshape(len(rows), -1)


def teach(seen, plans, *, epochs=60, batch=1024, device='cuda', seed=0, say=print):
    """The prior."""
    torch.manual_seed(seed)
    net = Net(OBSERVED, AHEAD * ACTIONS, (1024, 512, 512), seen.mean(axis=0), np.maximum(seen.std(axis=0), 0.02))
    net = net.to(device)
    x, y = (torch.as_tensor(v, device=device) for v in (seen, plans))
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = max(1, len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=epochs * steps)
    for epoch in range(epochs):
        order, total = torch.randperm(len(x), device=device), 0.0
        for k in range(steps):
            rows = order[k * batch : (k + 1) * batch]
            jitter = 0.01 * net.std * torch.randn_like(x[rows])
            loss = nn.functional.smooth_l1_loss(net(x[rows] + jitter), y[rows], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        if epoch % 10 == 9:
            say(f'prior: pass {epoch + 1} of {epochs}, loss {total / steps:.5f}')
    return net


class Guided:
    """Robots practising (rl.practice) with the prior planning for each, for a network to nudge."""

    def __init__(self, practice, plan, device='cuda'):
        self.practice, self.plan, self.device = practice, plan, device
        n = practice.count
        self.plans, self.origin = np.zeros((n, AHEAD, ACTIONS)), np.zeros((n, ACTIONS))
        self.at = np.full(n, FOLLOW)
        self.seen = practice.seen()

    def reset(self):
        self.seen = self.practice.reset()
        self.at[:] = FOLLOW
        return self.watch()

    def again(self, i):
        """Robot `i` has been put somewhere else."""
        self.at[i] = FOLLOW

    def watch(self):
        """What the nudging network sees now: robots whose plan has run its course plan first."""
        p = self.practice
        self.seen = p.seen()
        due = self.at >= FOLLOW
        if due.any():
            seen = self.seen[due].copy()
            seen[:, HIDDEN] = 0.0
            with torch.no_grad():
                made = self.plan(torch.as_tensor(seen, device=self.device)).cpu().numpy()
            self.plans[due], self.origin[due], self.at[due] = made.reshape(-1, AHEAD, ACTIONS), p.q[due], 0
        now, later = (self.planned(self.at + k) for k in (0, 8))
        return np.concatenate(
            (
                self.seen,
                np.clip(10 * (now[:, ARM] - p.q[:, ARM]), -10, 10),
                now[:, GRIP],
                np.clip(10 * (later[:, ARM] - p.q[:, ARM]), -10, 10),
                self.at[:, None] / FOLLOW,
            ),
            axis=1,
        ).astype(np.float32)

    def planned(self, step):
        rows = self.plans[np.arange(len(self.plans)), np.minimum(step, AHEAD - 1)].copy()
        rows[:, ARM] = self.origin[:, ARM] + PLAN_RAD * rows[:, ARM]
        return rows

    def step(self, nudge):
        """As Practice.step, HOLD steps at once, with `nudge` (count, 14), in units of NUDGE, on top of the plan. A
        robot that has started again waits for the next nudge to count."""
        p, nudge = self.practice, np.clip(nudge, -1, 1)
        total, going = np.zeros(p.count), np.ones(p.count, dtype=bool)
        ended, cut, whole = (np.zeros(p.count, dtype=bool) for _ in range(3))
        how, stage = np.zeros(p.count, dtype=int), np.zeros(p.count, dtype=int)
        for _ in range(HOLD):
            if (self.at >= FOLLOW).any():
                self.watch()
            wanted = self.planned(self.at) + NUDGE * nudge * going[:, None]
            action = np.empty_like(wanted)
            action[:, ARM] = (wanted[:, ARM] - p.command[:, ARM]) / REACH
            action[:, GRIP] = wanted[:, GRIP]
            self.at += 1
            _, _, reward, over, short, info = p.step(action)
            total += going * (reward - 0.02 * np.square(nudge).mean(axis=1))
            ended |= going & over
            cut |= going & short
            how, stage, whole = (
                np.where(going, info[key], kept) for key, kept in (('how', how), ('stage', stage), ('whole', whole))
            )
            self.at[over | short] = FOLLOW
            going &= ~(over | short)
        self.at[~going] = FOLLOW
        return self.watch(), total, ended, cut, {'how': how, 'stage': stage, 'whole': whole}


def attempt(guided, nudge, rounds):
    """One try from the start of each of `rounds` (a demonstration's number, or -1 and down a fresh table); how each
    ended: {round: (1 won, 2 hit something, 3 dropped or lost it, 4 ran out of time; how far it got 0-3)}."""
    p, count = guided.practice, guided.practice.count
    waiting, now, results = list(rounds), [None] * count, {}
    best = np.zeros(count, dtype=int)

    def give(i):
        now[i] = waiting.pop(0) if waiting else None
        where = now[i] if now[i] is not None else rounds[0]
        p.begin(i, int(p.firsts[where]) if where >= 0 else int(where))
        guided.again(i)
        best[i] = 0

    draw, p._draw = p._draw, lambda: int(p.firsts[0])
    try:
        for i in range(count):
            give(i)
        watched = guided.watch()
        while any(k is not None for k in now):
            if nudge is None:
                act = np.zeros((count, ACTIONS))
            else:
                with torch.no_grad():
                    act = nudge(torch.as_tensor(watched, device=guided.device)).cpu().numpy()
            watched, _, ended, cut, info = guided.step(act)
            best = np.maximum(best, info['stage'])
            done = np.flatnonzero(ended | cut)
            for i in done:
                if now[i] is not None:
                    results[now[i]] = (int(info['how'][i]), int(best[i]))
                give(int(i))
            if len(done):
                watched = guided.watch()
    finally:
        p._draw = draw
    return results


def share(results, rounds=None):
    chosen = [results[k] for k in (rounds if rounds is not None else results)]
    return sum(how == 1 for how, _ in chosen) / max(1, len(chosen))


# -- the RL ----------------------------------------------------------------------------------------------------------


def improve(
    guided,
    *,
    steps,
    folder,
    start=None,
    horizon=48,
    rate=6e-5,
    gamma=0.985,
    lam=0.95,
    clip=0.2,
    epochs=4,
    batch=1024,
    spread=0.05,
    warm=8,
    trial=None,
    trial_every=40,
    say=print,
):
    """PPO on the nudges for `steps` steps. The newest and the best go in `folder`; `trial(nudge)` scores one.

    What it tries is small (`spread`, in units of NUDGE: 3 mrad a joint): this is done within millimetres of the
    table, and tries four times the size took four in five of the prior's wins from it (2026-12-11), so there was
    nothing left to learn from."""
    folder, device = Path(folder), guided.device
    folder.mkdir(parents=True, exist_ok=True)
    watched = guided.reset()
    mean, std = watched.mean(axis=0), np.maximum(watched.std(axis=0), 0.1)
    actor = start or Net(WATCHED, ACTIONS, (256, 256), mean, std).to(device)
    if start is None:
        with torch.no_grad():  # It starts by nudging nothing: the prior, as it is.
            actor.out.weight.mul_(0.01)
            actor.out.bias.zero_()
    critic = Net(WATCHED, 1, (512, 256), mean, std).to(device)
    width = nn.Parameter(torch.full((ACTIONS,), math.log(spread), device=device))
    parameters = [*actor.parameters(), width]
    optimizer = torch.optim.Adam([{'params': parameters, 'lr': rate}, {'params': critic.parameters(), 'lr': 1e-3}])
    count, done, best, began, iteration = guided.practice.count, 0, -1.0, time.time(), 0
    log = (folder / 'progress.jsonl').open('a', encoding='utf-8')
    tally = {'won': 0, 'whole': 0, 'ends': 0}
    while done < steps:
        optimizer.param_groups[0]['lr'] = rate * max(0.1, 1 - done / steps)
        S, A, P, R, E, C, V = ([] for _ in range(7))
        ends = np.zeros(5, dtype=int)
        for _ in range(horizon):
            x = torch.as_tensor(watched, device=device)
            with torch.no_grad():
                value, normal = critic(x)[:, 0], torch.distributions.Normal(actor(x), width.exp())
                action = normal.sample()
                logp = normal.log_prob(action).sum(1)
            watched, reward, ended, cut, info = guided.step(action.cpu().numpy())
            ends += np.bincount(info['how'], minlength=5)
            finished = (ended | cut) & info['whole']
            tally['won'] += int((finished & (info['how'] == 1)).sum())
            tally['whole'] += int(finished.sum())
            tally['ends'] = tally['ends'] + np.bincount(info['how'], minlength=5)
            # Cut short is not the end of the road: what the state was worth stands in for the rest.
            reward = torch.as_tensor(reward, device=device, dtype=torch.float32)
            reward = reward + gamma * value * torch.as_tensor(cut, device=device)
            for store, v in zip((S, A, P, V, R), (x, action, logp, value, reward)):
                store.append(v)
            E.append(torch.as_tensor(ended | cut, device=device))
        with torch.no_grad():
            after = critic(torch.as_tensor(watched, device=device))[:, 0]
        advantages, running = [], torch.zeros(count, device=device)
        for t in reversed(range(horizon)):
            going = ~E[t]
            running = R[t] + gamma * after * going - V[t] + gamma * lam * running * going
            after = V[t]
            advantages.insert(0, running)
        gain, value = torch.stack(advantages).flatten(), torch.stack(V).flatten()
        target, x, act, old = gain + value, torch.cat(S), torch.cat(A), torch.cat(P)
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
        kl = 0.0
        for _ in range(epochs):
            order = torch.randperm(len(x), device=device)
            for k in range(0, len(x), batch):
                rows = order[k : k + batch]
                loss = nn.functional.smooth_l1_loss(critic(x[rows])[:, 0], target[rows])
                if iteration >= warm and kl < 0.03:  # The critic first; and no further from here than it has seen.
                    middle = actor(x[rows])
                    normal = torch.distributions.Normal(middle, width.exp())
                    change = normal.log_prob(act[rows]).sum(1) - old[rows]
                    ratio = change.exp()
                    loss = loss - torch.min(ratio * gain[rows], ratio.clamp(1 - clip, 1 + clip) * gain[rows]).mean()
                    loss = loss + 0.01 * middle.square().mean() + 0.01 * (middle.abs() - 1).clamp(min=0).square().mean()
                    kl = float(((ratio - 1) - change).mean())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 0.5)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    width.clamp_(math.log(0.01), math.log(0.2))
        done += HOLD * horizon * count
        iteration += 1
        row = {
            'steps': done,
            'reward': float(torch.stack(R).mean()),
            'won': int(ends[1]),
            'hit': int(ends[2]),
            'dropped': int(ends[3]),
            'cut': int(ends[4]),
            'kl': kl,
            'nudge': float(act.clamp(-1, 1).abs().mean()),
            'spread': float(width.exp().mean()),
            'seconds': round(time.time() - began),
        }
        if iteration % trial_every == 0 or done >= steps:
            save(actor, folder / 'newest.npz', steps=done)
            row['whole'] = f'{tally["won"]}/{tally["whole"]}'
            row['ends'] = [int(v) for v in tally['ends'][1:]]
            tally = {'won': 0, 'whole': 0, 'ends': 0}
            if trial is not None:
                row['trial'] = trial(actor)
                watched = guided.reset()
                if row['trial'] >= best:
                    best = row['trial']
                    save(actor, folder / 'best.npz', won=best, steps=done)
        log.write(json.dumps(row) + '\n')
        log.flush()
        if iteration % 10 == 0 or 'trial' in row:
            say('rl: ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))
    log.close()
    return actor, best

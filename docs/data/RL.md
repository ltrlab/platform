# Reinforcement learning from demonstrated motion

RL on the cube handoff that starts from what the demonstrations did and only corrects it. In simulation only: what it
learns is told where the cube is, so it is a teacher for a policy that sees, never one for the robot (Helm refuses it
on the arms).

**Status.** New on 2026-12-11. The practice scene and the prior work; a first short run raised unseen tables won
from 18 to 23-25 of 48 there. Its first score in the task scene was 0 of 8, every try a hand into the table: the
practice table held the arm up then, and no longer does. No later run is scored there yet.

## Run it

From the repository root, with the training environment ([scripts/training_pc](../../scripts/training_pc/README.md))
and a project's simulated demonstrations recorded:

```powershell
~/minerva-training/venv/Scripts/python.exe -m robot_platform.rl handoff-1
```

It runs at low priority. It prints a score every few minutes, keeps the best in `rl/` in the training folder, and
says at the end how to score it in the task scene (`--policy rl:<folder>`,
[MINERVA_EVAL.md](../simulation/MINERVA_EVAL.md)). `--prior-only` stops before the RL.

## How it works

- **Where it practises** (`rl/model.py`, `rl/practice.py`): a light copy of the task scene. The task scene takes 2000
  physics steps a second from Python, a third of real time; here MuJoCo moves the arms itself, each joint following
  its command at the pace and top speed recorded ones did, and 64 robots practise at once. Of 32 demonstrations
  replayed there move for move, 31 put the cube in the box and one ran out of time.
- **Hitting things** ends a try, as in the task scene: the arms pass through the table, the box and each other there
  and here alike, and going 1.5 mm into one is a crash. Coming within 4 mm costs.
- **The prior** (`rl/learn.py`, `teach`): a network that plans the next 1.6 s of demonstrated motion and is followed
  for a second of it. Asked every step instead, it waits where a demonstration paused, for ever: following each plan
  for 0.27, 0.53 and 1 s won 1, 36 and 79 of 86 tables it had learned from.
- **The RL** (`improve`): PPO on a second, small network that nudges the plan every step by at most 0.06 rad a joint,
  and is charged for nudging. It starts by nudging nothing, so it starts as good as the prior. It practises from any
  moment of any demonstration, and from the start on tables nobody demonstrated.
- **What it is paid for**: getting further (hand to cube, cube to the handoff, the other hand to it, over the box, in
  the box), less time, jerks, nudges and near misses; 6 for the cube in the box, -3 for a crash or a drop.

## What to know

- The practice scene is rougher: hulls of 32 points, softer contacts, no receiver. Only the task scene's score counts.
- One in ten demonstrations is kept from the prior and the practice, to try both on. The "new tables" it is also tried
  on are not checked, so some cannot be done by anything: compare runs, not the number.

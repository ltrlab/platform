# Training on one PC

From demonstrations to a policy, on one Windows PC with an NVIDIA GPU: simulated demonstrations first, then the
robot's own. The robot's half is in [LIVE_POLICY_RUN.md](../../docs/operator/LIVE_POLICY_RUN.md); training on the
training server instead is in [TRAINING.md](../../docs/data/TRAINING.md).

**Status.** Every step has run, once through (2026-12-11): 100 demonstrations made a policy that won none of 10 tries,
and 4 of the same 10 once each of its answers was followed for longer. What was wrong is fixed (the demonstrations now
start alike and show the way back to the path), and the second, from 300 demonstrations, won 7 of 20 on tables it had
not seen. Of its 13 losses, 10 touched the table with a finger on the way down to the cube, in the first 8 s; 2 dropped
the cube and 1 was stopped by the receiver. A third, from 100 demonstrations on the one fixed table, was stopped at
about 45,000 of 80,000 steps (2026-12-12): simulated policies wait for real demonstrations from Minerva.
Nothing here has run against the robot. The robot's own demonstrations come next
([the order](../../docs/operator/LIVE_POLICY_RUN.md#the-order)): simulation here checks the pipeline and tries what a
dataset can teach; it does not stand in for them.

## Start here

Run these from the repository root, after `python scripts/dev.py setup` and building the simulated receiver
([SIMULATE.md](../../docs/getting-started/SIMULATE.md)). `handoff-1` is any name.

Once, build the training environment (about 6 GB, downloaded):

```powershell
python scripts/training_pc/train_policy.py setup
```

Once, if this drive is short of room, say where recordings and trainings go (100 demonstrations and a training take
about 15 GB):

```powershell
python scripts/training_pc/train_policy.py keep D:\minerva-training
```

Make a project:

```powershell
python scripts/training_pc/train_policy.py new handoff-1
```

Then everything, unattended: 100 demonstrations (about two hours), their dataset (about one), the training (about 6
hours), the packaged policy and its score (about 30 minutes):

```powershell
python scripts/training_pc/train_policy.py all handoff-1
```

Ctrl+C stops it, and the same command goes on from where it stopped. Add `--background` to let it run with the window
closed; `stop` ends it. It keeps the PC busy throughout, so do not run it while the robot is driven from the same PC.

```powershell
python scripts/training_pc/train_policy.py status
```

## One step at a time

| Step | Does | Takes |
| --- | --- | --- |
| `record NAME` | Demonstrations, each on a table of its own, several at once. `--episodes N` makes N more | 2.4 minutes each, about 85 MB |
| `dataset NAME` | Puts them in the form training reads (LeRobot), checked against the recordings | 40 seconds each |
| `check NAME` | Everything training does but change the policy, and how long it will take | A minute |
| `train NAME` | Trains ACT, 80,000 steps. A training that stopped goes on from its last copy, saved every 10,000 | 0.19 seconds a step |
| `package NAME` | Makes the newest copy a policy that Helm and `score` run. `--step N` for an older copy | A minute |
| `score NAME` | Tries it 10 times in simulation, each on a new table, and keeps a video of each | 3 minutes a try |

## Looking at it

**In The Kitchen**, on its Policies page, once this reports to it:

```powershell
python scripts/training_pc/train_policy.py serve --allow-start
```

Without `--allow-start` the page only shows. To let another computer ask, add `--host` with this PC's address, such as
its tailnet address. The first time, it makes a token in the data folder (`report-token`) and says where; give it to
The Kitchen once, on the Kitchen's computer, with `kitchen training token NAME` and the token on stdin. What it answers
is in [PIPELINE_REPORT.md](../../docs/data/PIPELINE_REPORT.md).

**In Helm**, on the simulated arms, with the policies to run and the project's demonstrations to replay:

```powershell
python scripts/training_pc/train_policy.py helm handoff-1
```

Set up the task, then Teleop > **Mode: Policy** ([POLICY_MODE.md](../../docs/operator/POLICY_MODE.md)).

## Where things are

`$MINERVA_TRAINING`, by default `~/minerva-training`, holds the environment (`venv/`) and the ResNet weights ACT starts
from. The rest is there too, unless `keep` named another folder: `projects/`, `recordings/`, `datasets/`, `trainings/`,
`checkpoints/`, `scores/` and `jobs/` (each job's log). Keep both out of a synced folder. Packaged policies go to
`calibration_runs/policies/` in this checkout, where `helm --sim` lists them. Only `setup` uses the network, and only
`fetch` and `install` reach the robot.

## What to know

- **Joints.** A dataset keeps the arms and grippers (`left,right`), the 14 axes the simulation and Helm's policy mode
  drive.
- **What training uses.** Every simulated demonstration but those marked Discard; of the robot's recordings, only those
  marked Keep.
- **More demonstrations later.** `record` again, then `all`: it makes a new dataset and a new training, and keeps the
  old ones.
- **The score is on tables it has not seen.** Their layouts come from a seed no demonstration uses, each one the
  scripted demonstrator can do, and the same for every policy. `--fixed` scores on the one measured bench instead. The
  policy is asked again every 0.7 seconds, as Helm asks it: asked more often, the first policy froze or drifted.
- **One fixed table.** `new NAME --fixed-table` makes a project whose demonstrations are all on the measured table and
  box, the cube over a grid of 9 places, each moved a little, and whose score is on that table too. That is how a first
  try on the robot is set up ([LIVE_POLICY_RUN.md](../../docs/operator/LIVE_POLICY_RUN.md)), so it shows in
  simulation what such a dataset can teach before anyone records one.
- **Simulated demonstrations mixed in.** `new NAME --robot --co-train SIMPROJECT --sim-share 0.5` makes a robot
  project whose dataset also holds an even pick of a simulation project's demonstrations, that share of the whole.
  It comes after the correction rounds ([REAL2SIM.md](../../docs/simulation/REAL2SIM.md#co-train)).
- **The start.** The demonstrations start with the arms raised, so a policy does too: `score` and simulated Helm raise
  them first. On the real robot the operator does, with the leaders.
- **Ten tries say little.** 6 of 10 is anywhere from 31% to 83%. To choose between two policies, score more.
- **It is simulation.** A good score ranks policies; it does not say one works on the robot
  ([SIM2REAL.md](../../docs/simulation/SIM2REAL.md)).

# Training on the simulation PC

From generated demonstrations to a policy that drives the simulated Minerva, on one Windows PC with an NVIDIA GPU. No
robot, Jetson or training server is involved. The same path for real demonstrations, on the training server, is in
[TRAINING.md](../../docs/data/TRAINING.md).

**Status.** Every step but the training itself has run, with an untrained policy in place of a trained one. No policy
has been trained this way yet.

## The steps

Run these from the repository root, after `python scripts/dev.py setup` and building the simulated receiver
([SIMULATE.md](../../docs/getting-started/SIMULATE.md)). `handoff-1` is any name.

Once, build the training environment (about 6 GB, downloaded):

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py setup
```

Generate demonstrations, each with its own layout (about 2.4 minutes and 80 MB each):

```powershell
.venv-dev/Scripts/python.exe -m robot_platform.evaluation generate --episodes 100 --workcell config/devices/simulation/minerva-production-01-workcell.json --randomize config/devices/simulation/minerva-production-01-randomization.json --out build/generated/handoff-1
```

Make them a dataset, and check it against the recordings (about 40 s a demonstration):

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py dataset handoff-1 build/generated/handoff-1
```

Check everything training needs, in a minute, without training:

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py check handoff-1
```

Train. `check` prints how long it will take. Ctrl+C stops it; `--resume` goes on from its last checkpoint, saved every
10,000 steps:

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py train handoff-1
```

Package the newest checkpoint, score it on the simulated task, and watch it in Helm:

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py package handoff-1
```

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py score handoff-1
```

```powershell
.venv-dev/Scripts/python.exe scripts/training_pc/train_policy.py helm
```

In Helm, set up the task, then Teleop > **Mode: Policy** ([POLICY_MODE.md](../../docs/operator/POLICY_MODE.md)).

## Where things are

`$MINERVA_TRAINING`, by default `~/minerva-training`, holds the environment (`venv/`), the datasets, the checkpoints and
the ResNet weights ACT starts from. Keep it out of a synced folder. Packaged policies go to `calibration_runs/policies/`,
where `helm --sim` lists them. Only `setup` uses the network: every other step runs LeRobot offline.

## What to know

- **Joints.** The dataset keeps the arms and grippers (`left,right`), the 14 axes the simulation and Helm's policy mode
  drive. A generated demonstration also has the head's two, fixed.
- **Reviews.** Generated demonstrations are exported unreviewed, since the generator keeps only successes. One marked
  Discard in Replay is left out.
- **The start.** The demonstrations start with the arms raised, so `package` writes their start into the policy and
  `score` starts there. In Helm, Engage aligns the arms to the policy's first action from wherever they are, a pose it
  may never have seen.
- **The score is on one bench.** `score` moves the cube over a grid on the measured bench. It does not draw the random
  tables, buckets and blocks the demonstrations have.
- **It is simulation.** A good score ranks policies; it does not say a policy works on the robot
  ([SIM2REAL.md](../../docs/simulation/SIM2REAL.md)).

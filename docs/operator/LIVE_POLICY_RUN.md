# From the robot's recordings to a policy on the robot

How to record demonstrations on Minerva, teach a policy from them on the training PC, and try it on the real arms. The
simulated half, which needs no robot, is in [scripts/training_pc](../../scripts/training_pc/README.md).

**Status.** Recording works on the robot: 104 complete format 9 episodes from 2026-12-14 to 12-20. No run of the steps
after it on real episodes is on record, nor a policy driving the arms ([Status](../STATUS.md)).

Read [Safety](SAFETY.md) first. Every step marked **Robot** needs a person at the robot with the foot switch in reach.
Commands run on the training PC, from the repository root. `real-1` is any name.

## The order

This page follows the order others have shown works for a task like this one:

1. **One fixed setup, about 100 demonstrations.** The table, the box and the cameras stay where they are; the cube goes
   on 10 marked spots, about 10 demonstrations on each. With ACT and ten fixed places, one study's policy went from
   45% at 50 demonstrations to 93% at 100 ([arXiv 2610.37170](https://arxiv.org/html/2610.37170v1)). LeRobot's own
   advice is at least 50, 10 a place, and not to add variety too soon
   ([LeRobot](https://huggingface.co/docs/lerobot/il_robots)).
2. **Rounds of corrections** (step 9). Run the policy, take over where it goes wrong, keep those tries, train again.
   Over three such rounds a two-arm folding policy went from 58% to 93%, where more fresh demonstrations alone
   levelled off ([arXiv 2609.03591](https://arxiv.org/html/2609.03591)).
3. **Only then** more variety (other cube spots, the box moved), simulated demonstrations beside the real ones, and
   [RL](../data/RL.md). No policy from simulation alone does this task reliably yet, even in simulation.

## 1. Make a project

```powershell
python scripts/training_pc/train_policy.py new real-1 --robot
```

A project from the robot wants about 100 recordings. Train the first rounds on the robot's recordings alone.
`--learn-from handoff-1` would start the training from a policy the simulation taught instead; leave that until a policy
works on the robot (see The order). Simulated and real demonstrations are never mixed in one dataset
(`lerobot_export.py` refuses mixed `data_source`; see [REAL2SIM.md](../simulation/REAL2SIM.md)).

## 2. Record (Robot)

1. Start Helm on Minerva, with all three cameras and the head live, and a session on **Live** and **Both**
   ([task workflow](HELM_TASK_WORKFLOW.md)).
2. **Record one sanity demonstration of about 30 seconds first** before a new campaign or after a release update, moving
   both arms and the head, and copy and check it (sections 3 and 4) before recording more.
3. **Fix the setup.** Tape where the box stands, and 10 spots for the cube over the part of the table the left hand
   reaches easily. Leave the cameras, the table and the box where they are for the whole project, the tries on the
   robot included. While the table is set, measure what the simulator still guesses about it: the blocks, the box
   and where the tags stand relative to the robot ([REAL2SIM.md](../simulation/REAL2SIM.md#measure)).
4. Then record the task: pick the cube up with the left hand, pass it to the right, put it in the box. Pedal **A**
   starts and stops each one.
   - About 10 on each spot, turning the cube a little each time. Go round the spots rather than doing one spot's 10
     together.
   - Begin each with the arms raised and still, in about the same pose. The policy will begin there too.
   - Do it the same way every time: the same grasp, the same place for the handoff, and no pauses. A policy learns
     hesitation too.
   - Keep going through small mistakes; stop and start over after big ones.
5. In **Replay**, mark the good ones **Keep** and the rest **Discard**. Only those marked Keep are ever used.

About 100 is the aim. 50 can be tried first, but the study above got about half as many successes from 50. Nobody has
yet measured how many this task takes.

## 3. Copy them here (Robot)

End the session first. This reads from the robot and changes nothing there.

```powershell
python scripts/training_pc/train_policy.py fetch real-1
```

`--dry-run` says what it would copy, and `--address` names the robot when it is not on its USB tether. Each recording is
several hundred megabytes. Asking again copies only what is new.

## 4. Check them

`fetch` ends with this, and it can be asked for again:

```powershell
python scripts/training_pc/train_policy.py inspect real-1
```

Every line should be marked `[x]`. `[!]` says what is wrong and in which recordings:

| It says | Look at |
| --- | --- |
| Format 9, with all 16 joints | Helm's release on the robot: an older one records format 8 |
| Steady, with no long gaps | The cameras: a wrist camera that stalls or drops off USB |
| The arms' effort is there | The receiver's feedback |
| The head is there, and fresh | The head was not live, or its pose feed is late |
| All three cameras moving | A camera that froze |
| Both arms moved | Fine, if that arm was not meant to move |
| Training can read it | The reason given; that recording is left out |

## 5. Teach it

```powershell
python scripts/training_pc/train_policy.py all real-1
```

This makes the dataset, checks it, trains (about 5 hours for 80,000 steps at batch 32 on an RTX 3080), packages the
policy and checks it for step 6. It keeps the PC busy, so do not run it while the robot is driven from the same PC. With
10 or more recordings it keeps one in ten out of training, to check the policy on.

## 6. Read the checks

```powershell
python scripts/training_pc/train_policy.py preflight real-1
```

They show the policy moments from the recordings and compare what it would do with what the person did. The most useful
line is **It does what the person did**, on recordings it never saw: if holding still would have been closer, do not try
it. Passing means it is worth a supervised try. It says nothing about safety.

## 7. Copy it to the robot (Robot)

```powershell
python scripts/training_pc/train_policy.py install real-1
```

It shows the checks, asks, and adds one folder under `~/minerva/policies` on the robot. It starts nothing, and never
replaces a policy that is there.

## 8. Try it (Robot)

**Before the arms:** in Helm on the Jetson, run the policy on the **virtual receiver** first. It should load, show
"chunks" counting up and no errors, and answer in well under a second.

**On the arms.** One person at Helm, one at the foot switch. Clear the table of everything but the cube and the box.
The production profile has **no collision checking**: nothing but the operator stops an arm meeting the table, the box or
the other arm.

1. **Teleop > Mode: Policy**, choose the policy, and **Start**. The leaders connect too, so that you can take over. For
   remote LAN policies (`remote:`, such as SmolVLA or Isaac GR00T) and live **Set task** instruction overrides, see
   [POLICY_MODE.md](POLICY_MODE.md).
2. Press **O** so that **you** drive first. Then **Idle (I)**, **Enable (E)**, **Engage (T)**.
3. With the leaders, raise the arms to where your demonstrations began, and hold still. A policy that starts with the
   arms hanging starts from a pose it has never seen.
4. Press **O** to hand over. The arms hold while the policy plans from there.
5. **Hands clear.** Press **T**: the arms move slowly to the policy's first action, and then it drives.
6. Stop it at any time:
   - **O** or pedal **B**: the arms hold, and you take over with the leaders.
   - **T**: the arms hold. **X**: they return. **H**: they disable and drop.
   - The **foot switch** cuts power.

Stop at the first thing that looks wrong. For the first tries keep a hand on **O** and let it run only a few seconds.

Pedal **A** records a try. Frames the policy drove and frames you corrected are labelled, and once marked Keep they come
back with `fetch` for the next training.

Write down each try:

```powershell
python scripts/training_pc/train_policy.py try real-1 success --seconds 40
```

In place of `success`: `dropped_cube`, `hit_something`, `timeout` or `stopped`. Add `--pickup` or `--handoff` for how far
it got. The score is on The Kitchen's Policies page and in `status`. Score every round the same way: two tries on each
of the 10 spots, 20 in all.

## 9. Correct it, and teach it again (Robot)

Each round:

1. Run the policy on each spot in turn, recording every try with pedal **A**.
2. When it starts to go wrong, press **O** and finish the task yourself with the leaders. Hand back with **O** if it is
   worth seeing more, or stop the recording.
3. In Replay, mark **Keep** the tries you corrected and the ones it did well. Then `fetch` (step 3) and `all` (step 5)
   again: a new dataset of everything marked Keep, and a new training.

Training takes what the policy drove, less its last second before each take-over, and what you did after it, each as a
stretch of its own ([dataset pipeline](../data/DATASET_PIPELINE.md)). The checks in step 6 compare a policy only with
what a person drove. Corrections where it most often goes wrong teach the most. Plan on three rounds, and score each
with the same 20 tries.

## When it does badly

| What it does | Try |
| --- | --- |
| Stands still, or hovers | More demonstrations with fewer pauses. Check its `minerva_policy.json` says `replan_s`: without it, Helm asks again at once and a policy can wait for ever |
| Misses the cube the same way each time | Check the cameras have not moved since recording |
| Works only on the taped spots | Expected at first. Once it does them well, add spots a few at a time |
| Goes wrong partway | Take over, put it right, and keep the recording: corrections are the best lessons |

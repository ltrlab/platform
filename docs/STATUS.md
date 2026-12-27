# Status

What has run on a real robot, what has only passed offline tests, and what is open. Updated 2026-12-26. The dated
records behind this page are in [`history/`](history/) and [`devices/`](devices/).

## Minerva

On 2026-12-23 Minerva ran release `20261223T185825Z-b0ef2d3` (which includes `d4248b0`, `f922233` and `b0ef2d3`). On
2026-12-26 it was updated to release `20261226T212937Z-e2b2a0d` (adding PR #17 `3cae9ae`, PR #18 `7c60d44` and PR #19
`efd0f63`; the subsequent monolith decomposition PR #20 and its Helm UI boot fix are queued for the next rollout, and a
multi-hour soak on the post-`b0ef2d3` release has not yet run). What
is below "In the release, not tried on the robot" has no record of working on the arms. [What v1 must do](robots/minerva/V1_ACCEPTANCE.md) lists what delivery needs against
this page.

### Proven on the robot

- Both arms teleoperated live from the GELLO leaders, on the 100 Hz direct profile with collision checking off. First
  powered teleop 2026-09-27, both arms 2026-10-09, a 12-minute two-arm session with the head on 2026-10-31.
- Helm as a service on the Jetson, over HTTPS with a login and one device in control, with the GELLO bridge on the
  operator station.
- The neck on its own receiver, steered by a Quest Pro, on the local network and over Tailscale from a phone hotspot.
- Recording in any session, in [episode format 9](data/EPISODE_FORMAT.md): 16 axes, effort and velocity, the head
  camera's pose per frame. 104 complete episodes from 2026-12-14 to 12-20. The 18 of 12-20 pass every check of the file
  itself (16 joints, effort and head valid on every frame, 14.9-15 Hz).
- Replaying recorded episodes on the arms, one or a list in a loop. On 2026-12-21 the left arm alone followed the 18
  episodes of 12-20 for 2 h and then 4 h with no fault and no late target, and the receiver missed 1 of its 8.7 million
  ticks. The longest replay with both arms is 36 minutes (see Open).
- The arms holding where they are after a fault, instead of lowering, and pausing when a camera drops off USB
  (2026-12-19).
- Joint zero (2026-11-01, right J4 and J5), pedals (2026-10-18), gripper force feedback felt on the real leaders
  (2026-10-24).
- An agent driving the arms over Helm's MCP tools (2026-12-22 and 12-23, release `20261223T185825Z-b0ef2d3`): 174
  recorded pick-and-place episodes of the red bird into the bin, planned by the simulator's place demonstrator and run
  with `follow_path`, 106 of them ending with the bird in the bin (32 of the last 38, after the aim and grasp-height
  fixes in the trial scripts). Every frame carries authority `agent`, and each session's `agent-episodes.jsonl` has the
  outcomes. The right arm ran 14 of them, before its gripper finger broke.
- A stop asked for in a fault ending the session when the arm cannot be re-armed (`f922233`): three times on
  2026-12-23, each in about 30 s with no process left running. Before it, the receiver was left holding the arms.
- A frame waiting for a camera that falls briefly behind (`b0ef2d3`): 18 episodes on 2026-12-23 with no
  camera-skew failure and no gap over 140 ms. Too few to prove it: the failure came about once in 20 episodes.

### Partly tried on the robot

| Feature | How far it got |
| --- | --- |
| VR arm teleop | A live session on 2026-11-03 ended in a joint-speed trip. No completed session is recorded. |
| Headset 3D view | The head steers over the ordinary link. The operator reports the 3D picture working in the headset when last tried (2026-11-08); no record shows it. |
| Remote headset over WebRTC | Video has never been seen working on a Quest. |
| Guided camera calibration | Stills taken live on 2026-11-02. No solve is recorded on the robot. |
| Table fiducials | Labels are stuck on the table, and the head camera fitted five of them at 0.75 px RMS. |

### Offline or in simulation only

- Policy mode. An exported 14-axis ACT policy loads and answers on the Jetson; no run of one on the arms is recorded
  here yet.
- [Real to sim](simulation/REAL2SIM.md): workcell values from the bench and a fingertip touch-off, a phone scan placed
  on the table's tags and drawn behind the simulator's robot, real demonstrations replayed in the simulator, and the
  simulator's ranking checked against the robot's. One real iPhone scan of Minerva's new room, without tags (no table
  yet), was read and trained into a splat that redraws held-out views at 22.7 dB; none placed on tags, no recording yet.

### In the release, not tried on the robot

These pass the offline gate and are in the running release, with no record of them working on the robot.

- The lift over USB serial (`firmware/lift_actuator`), tested only in its simulator. `lift` stays inactive in the
  robot's definition and has no receiver.
- The simulation line: scripted demonstrator, generated episodes, randomized layouts, table fiducials.
- **Restart head**, which re-arms a head its receiver stopped while the arms hold
  ([neck](robots/minerva/NECK_FEETECH.md)).

### Open

- **The left wrist's connection.** On 2026-12-23 the left J6 and gripper drives went silent together three times, in
  three poses, with no fault bits (they left Run mode: a reboot or their own watchdog). The J6 connector was reseated
  and no dropout followed in the rest of the day's sessions. Not yet explained beyond that.
- **Episodes ending on the head's pose feed.** 'no fresh head pose sample' ended one episode on 2026-12-23 after the
  camera wait was deployed; the wait for it added on 2026-12-22 did not cover it.
- **The right gripper's finger** broke on 2026-12-22; the right arm has not run since.
- **The gripper against its open stop.** Fully open commands the left jaw past its stop (it reads 0.07 rad short), and
  the gripper stayed at 60 C through a 45 minute rest. `AgentPlanner` (`helm/agent_planner.py`,
  `GRIPPER_OPEN_RESERVE = 0.07`, merged in `3cae9ae` and deployed in `20261226T212937Z-e2b2a0d`) now applies the 7%
  open-stop reserve in code, pending thermal verification on a long run.
- **Eight hours without a stop.** The longest run is 4 h, the left arm alone. What ends runs is hardware:
  - Right J2 to the gripper lose power together, by the evidence at the link between J1 and J2. It has ended sessions
    since 2026-12-13, last on 12-21, 36 minutes into a two-arm run.
  - Left J3 and J4 warm to about 64 °C in continuous replay and J4 reached 66 °C after 4 h; the receiver faults a drive
    at 70 °C.
  - The head's tilt servo passes its 65 °C limit after about 15 minutes at the aim that shows the table.
- **The receivers' memory.** On 2026-12-21 a page of the arms' receiver was read back from the SD card mid-run, and
  drive feedback was 25.4 ms old against the 30 ms timeout. The receivers now keep their pages in RAM, checked in a
  4-minute session that day; the loop's pages and the session logs followed in `d4248b0` (deployed in
  `20261223T185825Z-b0ef2d3` and `20261226T212937Z-e2b2a0d`; [CPU split](architecture/JETSON_CPU_SPLIT.md)). No long run
  has tested any of it.
- **Format 9's first live check is not finished.** The recorded files pass; losing the head mid-episode, and exporting a
  real episode and checking it on the training server, are not on record.
- **The wrist cameras drop off USB.** Four drops on 2026-11-08 across both wrists, before and after a reboot and after
  the head's servo adapter moved to another hub port; one ended an episode 6 s in with a timestamp-skew failure. The cause
  (cable, hub or interference) is not found. The selected frames' skew has a thin margin even without a drop: p99 19.8 ms
  against the 20 ms bound.
- **A policy trained on all of format 9's axes cannot drive the robot.** Policy mode runs the 14 arm axes and refuses a
  policy with other joints. It fails closed. The exporter cuts a format 9 episode to the arms by name
  (`--joints left,right`) and policy mode takes such a policy's joints by name, but neither has run on real format 9
  data. Driving the head from a policy is future work ([training](data/TRAINING.md)).
- **No policy does the handoff reliably yet, and no run of one on the robot is recorded here.** One command on the training PC records,
  trains, packages and scores a policy in simulation, and The Kitchen's Policies page shows how it is going
  ([scripts/training_pc](../scripts/training_pc/README.md)). The first one (2026-12-11, 100 simulated demonstrations)
  won none of 10 tries as Helm then ran it, and 4 of the same 10 following each answer for 1 s in place of 0.2. The
  second (300 demonstrations) won 7 of 20 on new tables; 10 of its losses touched the table on the way down. A third, on
  the one fixed table, was stopped at about 45,000 of 80,000 steps (2026-12-12): simulated policies wait for real
  demonstrations from Minerva. [RL from the demonstrations](data/RL.md) is paused: no gain yet. The path from
  the robot's recordings to a policy on the robot is written and tested offline, with no run on the robot recorded here
  ([LIVE_POLICY_RUN.md](operator/LIVE_POLICY_RUN.md)). It is next: one fixed table, about 100 demonstrations, then
  rounds of corrections, the order others have shown works.
- **No collision checking in the production teleop profile, and no hardware emergency stop that covers every actuator.**
  [Safety](operator/SAFETY.md) says exactly what stops what.
- **The install guides have not been followed on a fresh Jetson.** They were written from the code. The repository's
  profiles describe one unit: see [a new unit's profile](getting-started/NEW_UNIT_PROFILE.md).
- `lift` is not under control and there is no powered base.

## AIZEE

Kept as a robot option and not under active work. [Its page](robots/aizee/README.md) says what it runs and which
`aizee-*` names are really Minerva's.

## The offline gate

`python scripts/dev.py check` passes with no skips. It does not cover what needs torch, OpenCV or `aiortc`
(`tests/ml`, `tests/contract/test_simulation.py`, `tests/unit/test_helm_webrtc_peer.py`, the learning and
policy-session tests, the collector simulation process), Linux services or hardware. One timing test,
`test_a_live_head_cycles_in_a_process_of_its_own_so_the_arms_never_wait_for_it`, fails about one gate in four on a
Windows laptop, when a scheduler stall exceeds its bound. It has not been relaxed; rerun the gate.

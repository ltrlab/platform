# Policy mode

A policy fine-tuned on Minerva's demonstrations (local ACT TorchScript exports, or language-conditioned VLAs such as
SmolVLA and Isaac GR00T served over LAN) drives the arms from Helm. The operator keeps every control they have in
teleop. It shares its source interface with [Replay on the arms](LIVE_REPLAY.md). Safety: [Safety](SAFETY.md).

**Status.** Built and tested offline (a scripted policy against the real Rust receiver, guarded and direct profiles) and
rehearsed in `helm --sim` with `hold_still`. An ACT policy exported for the Jetson loads and runs there (about 37 ms a chunk at
the median on the Jetson's GPU). No completed policy run or policy-correction session is on record on the robot (a
0.6 s live ACT test on 2026-12-21 stopped on a gripper range edge, before range clamping and first-chunk blending were
added; see [Status](../STATUS.md)).
**It drives 14 axes**: `data/lerobot_policy.py` matches a policy's joints to the receiver's by name and refuses any other set.
A policy trained on [format 9](../data/EPISODE_FORMAT.md)'s 16 axes cannot drive the robot yet; one trained on an arms-only
export (`--joints left,right`, [training](../data/TRAINING.md)) can.

## Using it

Teleop > **Mode: Policy**. Choose a policy in the **POLICY MODE** card (`hold_still`, and the local or remote LAN
policies in `~/minerva/policies/`; **Refresh** reads them again), optionally enter or override the language task
instruction (defaults to the policy's `task` in `minerva_policy.json`), and press Start. It starts a teleop session
with the leaders connected and the live confirmation. **Enable (E)** shows the policy's first action as a preview,
unmoving; **Engage (T)** aligns to it at the alignment speed; the policy then drives. While holding (**Hold (T)**),
idle, disabled, or while the operator's leaders are driving in takeover (`ENGAGING`/`TELEOP`, `driver == 'leaders'`)—and
while no episode is recording—edit the task instruction and press **Set task** to switch a multi-task VLA to another
task and compute a fresh preview before engaging again. A card shows the chunks, their age,
inference time, stale cycles and errors. Task workflow, force feedback and Set zero are hidden or off. On the arms a
policy session runs only a trained checkpoint (`checkpoint:`, `lerobot:`, `remote:`) or `hold_still`; the evaluator's
other reference policies are simulation checks (`penetrating` drives a gripper through the table on purpose).

**Corrections.** Take over with pedal **B** (or **O**, or the card's **Take over (O)**): the arms hold where they are; line the
leaders up with them and Resume (B or T) aligns the arms to the leaders at the alignment speed. B again hands back the same way:
the arms hold, the policy plans from there, and Resume aligns them to its first action. Pedal **A** records an episode of both:
each frame is labelled with who drove it (`policy` or `correction`), and the LeRobot export keeps each stretch without the holds
and alignments between them ([dataset pipeline](../data/DATASET_PIPELINE.md)). Training does not yet weight corrections above the
policy's stretches.

### In simulation

In `helm --sim` a policy drives the simulated arms the same way. Set up the task first if the policy uses cameras:
that opens the scene, and the policy then reads the simulated cameras as it reads the robot's, through the capture
profile's rate, age and skew bounds, roles and recording size (`--capture-profile`, else
`config/devices/minerva-task-capture.json`) on the simulation's endpoints (`simulation.live_cameras.capture_profile`).
Pedal **A** records the rollout in the simulation's scene, each frame labelled `policy` or `correction` with the
lifecycle state, as on the robot. The card lists the policies in `<runs>/policies/` on this PC, beside the
simulation's recordings, and any of the evaluator's reference policies runs here, since no motors move. A trained
checkpoint needs torch in Helm's Python, which the development environment leaves out:
[scripts/training_pc](../../scripts/training_pc/README.md) builds one that has it and opens Helm in it. Only an untrained
ACT policy has run in the simulation so far: it loads, reads the cameras and drives.

A simulated session opens with the arms hanging, which a policy taught with them raised has never seen. So when a policy
says where its demonstrations began (`start_pose`), the first Engage in simulation aligns the arms to that pose, and
the policy plans from there. After that, and always on the robot, Engage aligns to the policy's own first action. On the
robot the operator raises the arms with the leaders and hands over ([LIVE_POLICY_RUN.md](LIVE_POLICY_RUN.md)).

## How it works

- **The source** (`teleop/policy_source.py`): a chunk answers an observation taken at `obs_time`; row k is meant for
  `obs_time + k * action_dt`. Inference takes real time (ACT on the Jetson 100-330 ms in the first measurement), so a chunk
  arrives late; the source starts it at the row for now and holds the last row past its end. Each new chunk crossfades in over
  0.2 s, the first one from the row the arms aligned to. A chunk is followed only within 1 s of its observation; without a fresh one the source gives no target and the lifecycle
  does what it does for lost leaders: it holds the last bounded target, then drops to Hold. An unanswered request is given up
  after 1 s and asked again.
- **How long a chunk is followed:** by default the next is asked for as soon as one arrives. A packaged policy may ask to be
  followed for a while first (`replan_s` in its `minerva_policy.json`, under that 1 s); those from the training PC ask for
  0.7 s, and a remote policy is followed for 0.7 s unless its file says otherwise. A policy that learned to pause and then move, asked again before the pause is over, never moves: the first one scored
  0 of 10 in simulation asked every 0.2 s, and 4 of 10 asked every second.
- **By lifecycle state:** Hold (after Enable) shows one preview chunk; Engage aligns to it; Teleop is the rollout, asking for a
  new chunk whenever none is pending (and the last has been followed for as long as the policy asks) and holding the aligned row until the first arrives; Hold (T), a source loss or a fault ends
  the rollout, and Engage aligns anew from a new preview. Engage before the preview has arrived is refused with a note to press T
  again.
- **The worker** (`teleop/policy_worker.py`): the policy runs in its own subprocess off the control CPUs so the loop never waits
  on inference. It loads through `evaluation.policies.load_policy`, the same policies the simulation evaluator runs, answers each
  observation (measured `q`, `dq`, effort, the receiver's `qcmd`, and the cameras' latest frames) with a chunk, and reports
  failures without dying.
- **Cameras:** the worker subscribes to the capture profile's loopback endpoints and decodes through the task capture's
  `CameraCache` (`helm/task_capture_cache.py`), taking the newest coherent set within the recording's age and skew
  bounds, stored at the recorded size (320 x 240). Without a fresh set the observation fails and the arms hold.
- **Export and LAN serving:** ACT exports (on the training server, with the pinned LeRobot) trace LeRobot's
  normalization and network into one TorchScript file plus `minerva_policy.json` (joints, fps, cameras, image shape),
  differing from LeRobot by 0.15 mrad (bound 1 mrad) and running on the Jetson with plain torch. Larger VLAs (SmolVLA,
  Isaac GR00T) run on a LAN GPU host through `scripts/training_server/serve_remote_policy.sh` or
  `python -m robot_platform.data.remote_policy serve --backend <smolvla|lerobot|groot|hold_still>` (with `write-config`
  to generate the Jetson's `minerva_policy.json` with `kind: "minerva_remote_policy"` pointing to
  `tcp://<server-address>:<port>`, and `ping` to check round-trip health; timeout 800 ms, below the 1 s chunk freshness
  bound). **Security:** `serve` defaults to unauthenticated `tcp://0.0.0.0:5580`; bind explicitly to the robot/tether
  interface (`--bind tcp://<lan-ip>:5580`) or firewall port 5580 rather than leaving it exposed on all networks. Both
  local and remote policies warm up before reporting ready. See [Training](../data/TRAINING.md).
- **Safety:** every target goes through the lifecycle (alignment speed, speed caps, settle), the receiver's limits, H and X, the
  pedals and the foot switch, as a leader target does. A target just past a joint's usable range is held at the end of
  it, as a leader pushed past its own end is: demonstrations rest there, so a policy's small errors land outside. One
  more than a tenth of the range past the end still stops following, and the arms hold. The state's
  `teleop.policy.at_end` names the joints held. A policy session records with `policy` authority, never `human`.

## Next

1. `hold_still` on the Jetson's virtual receiver, then live, attended: Engage aligns to the reference pose and holds.
2. ACT trained on new demonstrations, exported and copied to `~/minerva/policies/<name>`, run on the virtual receiver with the
   live cameras, then live.
3. Corrections recorded live. In `helm --sim` the policy's cameras and its recorded rollouts work
   ([In simulation](#in-simulation)); only an untrained policy has been run there.

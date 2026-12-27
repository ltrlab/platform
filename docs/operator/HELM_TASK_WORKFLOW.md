# Task recording: both arms, cube handoff and bucket

Helm's task card records episodes in a teleop session. It never creates another motor publisher and never enables the robot.
On the robot there is no setup step: every session on **Live** and **Both** can record. The card says why **Record**
cannot act when it cannot (which camera it waits for, the head pose, the arms neither holding nor following), and a failed
episode ends only itself: its partial file is kept with its reason and Record starts the next one in the same session. The same card runs against the simulator (`helm --sim`, for rehearsal; see
[Simulate](../getting-started/SIMULATE.md)) and against the robot.

**Status.** [Episode format 9](../data/EPISODE_FORMAT.md) (16 axes with the head, effort and velocity, and the head
camera's pose) is running on Minerva (104+ teleop episodes and 174 agent episodes recorded; file-level checks pass,
while mid-episode head-loss and training-server export checks remain unrecorded—see [Status](../STATUS.md)). Capture
refuses to record without a live head.

## In the simulator

Run Helm with `--sim` on a development PC ([Simulate](../getting-started/SIMULATE.md) has the command). The header says
**Simulation only**. The scene defaults to `--sim-visual-mode collision_proxy` (camera images from the collision geometry, to
reduce rendering cost); `cad` selects full CAD visuals. This changes appearance, not contact geometry or the watchdogs. The
process refuses physical connection, calibration, tuning, receiver and Jetson-target actions. The leaders' USB is opened only by
an explicit leader connection or session start; close other programs that own their serial ports first.

1. Open **Teleop**, then **Set up task** before starting the session (the simulator only: the button is hidden on the robot).
   It selects the cube, table and bucket contact scene; it opens no USB.
2. Check the saved leader identities, ranges and robot mappings in **Leaders**.
3. **Start session**. A MuJoCo window shows both arms, the cube, the table and the bucket. **Reset simulated scene** is
   available only in disabled or Idle states and never during a recording; it does not move the arms.
4. **Idle (I)**, **Enable (E)** to hold, **Engage (T)** to align and follow. T holds; H disables; X returns to the reference.
5. **Record** while holding or following. Pinch and lift the cube, hand it to the other gripper and release it into the
   bucket. The status reports contact-derived progress; a failed attempt is still a recorded attempt, never auto-labelled
   successful.
6. **Finish recording** (the same button) and wait for **Saved**; the file's path is under *How to record, and details*. Finishing does not stop the arms. Closing a session
   or scene during a recording aborts the episode; it does not publish a completed file.

The simulated arms keep the calibrated independent-joint response; contact reaction does not feed back into the arms, so this is
not a validated coupled dynamics model. See [the scene guide](../simulation/MINERVA_TASK_SCENE.md).

## On the robot

Helm on the Jetson starts with the capture profile `config/devices/minerva-task-capture.json`. An owned subprocess on the Jetson
receives bounded scalar snapshots from the teleop receiver and owns the camera subscriptions, JPEG decoding and the HDF5 writer.
RGB images stay on the Jetson and do not pass through the control loop's IPC or Helm's status RPC.

Prepare as for any live session ([Safety](SAFETY.md), [Check](HELM_MANUAL.md#check)): attended, foot switch in reach, a clear
path. Choose **Live** and **Both** and start the session; there is nothing to set up first. Before a session the task card says
whether a session started now would record, and if not, why: a one-arm or virtual receiver, or Helm started without
`--capture-profile`. A session of the head alone, a replay and a headset session record nothing, and the card says so. Do not
run the legacy collector beside Helm; Helm owns the receiver.

The capture requires **left_wrist, right_wrist and head**, the 16 named axes and the head pose feed. All must be fresh before
recording, and Helm never fills a missing view:

| Capture role | Publisher | Jetson loopback endpoint | Camera |
| --- | --- | --- | --- |
| left_wrist | `left_wrist` | `tcp://127.0.0.1:5563` | USB UVC |
| right_wrist | `right_wrist` | `tcp://127.0.0.1:5565` | USB UVC |
| head | `scene_cam` | `tcp://127.0.0.1:5564` | Intel RealSense D435 on the neck; pose recorded per frame |

Check the **3/3 cameras fresh** indication each session; service status says nothing about current freshness. Capture stores RGB
only, even though the D435 also publishes depth. The head camera moves with the neck: each frame records the neck's angles and
the camera's pose from the head pose feed (`tcp://127.0.0.1:5596`, at most 0.1 s old at the frame's cutoff). That pose is Helm's
saved head alignment when there is one, else the CAD mount. Stored images' intrinsics are not recorded.

`recording_image_size: [320, 240]` downsamples each 640 x 480 JPEG frame during decode with `Pillow.Image.draft`
(recorded as `operation: jpeg_dct_scale` with the Pillow version, shapes and RGB order), falling back to
`Image.reduce(2)` (`operation: integer_reduce`) or `BOX` for other sizes; live previews keep 640 x 480. The profile requests
**15 Hz** (the head publishes about 15 fps and every recorded frame needs a new acquisition from every camera). The wrist
cameras deliver about 50 fps whatever their configuration asks (measured 2026-11-08); the capture keeps each camera's newest
8 frames and records the newest set inside the bounds below. Admission bounds:
receiver age at most 30 ms, camera age at most 200 ms, inter-camera publisher timestamp skew at most 20 ms. These are capture
admission limits, not measured synchronization guarantees; publisher stamps are host read-complete times, not exposure times.
Check the recorded rate and timing.

1. Confirm all three cameras are fresh, and name the task in the card's **Task** box, in your own words (**Use** or Enter).
   Each episode records the task named when it starts; change it between episodes at any time.
2. Start the bimanual session. The task panel reports each camera as fresh, waiting or invalid and refuses missing, duplicate,
   backwards, stale, future, wrong-identity and malformed data.
3. Verify the saved limits and both arms' feedback before Idle, Enable, Engage. **Record** (or pedal **A**) becomes
   available only with a paired receiver sample, active command authority in Holding or Executing, and all cameras fresh at the
   conservative cutoff. Until then the card says what it waits for; the button's tooltip says the same.
4. Perform the task you named and finish the episode explicitly (A again, or **Finish recording**). Judge success by review; the collector
   does not infer contact or success.
5. Confirm the file reads, all 16 axes, the effort and head-pose masks, the three RGB streams, timestamps, action validity and
   provenance before promoting the episode into a dataset ([Replay](HELM_MANUAL.md#replay-tab) to review).

After preprocessing, a fresh monotonic clock checks the same paired sample against 30 ms and the same camera acquisitions against
200 ms; exhausting either budget aborts the capture rather than restamping a frame. Raw receiver stamps, the status interval, the
1 ms quantization uncertainty and the RPC round trip stay separate provenance fields.

## Files, failures and downstream use

`samples.f32`, `columns.json` and `events.jsonl` remain diagnostic outputs. The task writer produces
`episodes/task_episode_<id>.hdf5` under the session folder (`~/minerva/evidence/live-<time>/`). A file stays `.partial.hdf5`
until a successful finish drains and validates the writer, then it is atomically published. Stale data, queue overflow, decode or
disk errors, loss of the receiver's Holding/Executing authority, or an interrupted closure keep the incomplete data and report a
failure; parent loss cancels pending publication. Finish recording and wait for Saved before disabling or ending the session.
During teardown the owner uses one bounded 5-second budget; if it times out the child exits with failure and the partial file is
never published as complete. Each process keeps a `capture-worker-*.stderr.log` beside the episodes.

**A failed episode ends only itself.** Any of those failures during an episode (most often a wrist camera that stalls or drops
off USB) closes that episode's partial file with its reason, and Helm:

- writes `episode_failed` with the reason, the file and its frame count to the session's `events.jsonl`;
- stops following once: the arms move to their guarded HOLD with torque on, as when a camera drops off USB. **Engage (T)**
  follows again. An Enable or Engage pressed in the same instant as the failure is dropped: press it again. H and X still act;
- shows `Episode failed: <reason>. Its partial file is kept` on the task card. **Record** starts the next episode in the
  same session once every camera is fresh again.

A frame is never written past its freshness bounds. Before failing an episode, capture makes bounded waits—counted in
`task_state.admission_retries`—without ever restamping or admitting a frame past its bounds:

- **`AdmissionExpired`** (up to 1 period): a receiver sample that ages past 30 ms while images are prepared (about
  1 frame in 5,000 on 2026-12-20) is discarded and paired again with a newer sample on the next pass. A longer pause,
  or a stopped receiver, fails the episode with `Receiver sample expired before capture`.
- **`CameraLate`** (up to `CAMERA_WAIT_PERIODS = 2` periods): waits for a lagging camera to deliver a fresh, in-skew
  frame before failing.
- **`HeadStale`** (up to 1 period): waits for a fresh head pose sample before aborting.

A timestamp-skew failure names the camera that fell behind, for example `left_wrist's newest frame is 41 ms older than the
others' (stalling, or off USB?)`. A failed episode that does not close within 5 seconds stops the capture, as below.

**If the capture itself stops** (its worker process exits or stops answering), Helm writes `capture_failed`, holds the arms once
if an episode was recording, and the card says `Recording stopped: <reason>`. Nothing more records in that session: stop it and
start another. Following, Engage and the rest of the session are not locked.

**RECORDING FAILED** is for the session's own evidence log (`samples.f32`, `events.jsonl`): if it fails, Helm latches the
failure for the session, requests the episode abort and stops following the leaders: a healthy receiver moves to its guarded HOLD
with torque on. It does not return or disable the arms. Enable, engage, route and zero edits, tuning and new recordings stay
locked until the session is stopped and restarted. H still disables immediately; X and Stop session request the controlled
return, so make sure that path is clear of the table, the object and obstacles. Entering this HOLD captures the measured
positions of every axis, including both grippers, and may remove a grip squeeze. **Object retention is not qualified** through
any of these holds.

The raw capture ([EPISODE_FORMAT.md](../data/EPISODE_FORMAT.md)) declares the camera roles and joint names; paired measured and
emitted commanded motor coordinates; measured effort and velocity; the head's neck angles and camera pose; RGB images; source,
head, scene and camera clocks; per-frame task state; authority; terminal and authority-boundary action-validity masks; and source
provenance. An unavailable effort, velocity or head reading is NaN with its mask false. Simulation is labelled synthetic. The
format is deliberately excluded from legacy `episode_*.hdf5` discovery: a validator that honours the masks must promote it before
training. A completed recording is not automatically a validated dataset, a successful task, or a qualified policy. Export and
training: [Dataset pipeline](../data/DATASET_PIPELINE.md), [Training](../data/TRAINING.md).

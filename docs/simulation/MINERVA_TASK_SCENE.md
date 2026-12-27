# Minerva contact task scene and raw episode capture

**Status: done and in use** by `helm --sim`, the evaluation harness and generation. It is a simulation; no behaviour here is proven on the robot. The episode file layout is in [EPISODE_FORMAT.md](../data/EPISODE_FORMAT.md) (format 9), which is the authority; this page covers how the scene produces it.

The task is to pick up the cube with one gripper, pass it to the other, and release it into the bucket. Helm supplies both arm and gripper coordinates through the existing ArmPlant receiver adapter. The scene does not open USB, SSH, CAN, or physical motor services. The UI integration owns leader connections and explicit recording commands.

## Implemented mechanics and limits

`robot_platform.simulation.task_scene.MinervaTaskScene` (split across `task_scene.py`, XML builders in `task_scene_xml.py`, contact and appearance helpers in `task_scene_contacts.py`, and the subprocess wrapper `TaskSceneView` in `task_scene_view.py` / `task_scene_process.py`) uses the generated Minerva model for forward kinematics. The default `collision_proxy` visual mode draws the source collision meshes; `cad` remains available for full CAD visuals. The selected visual mode is recorded in every episode capability manifest. Both modes use identical contact geometry and object physics. Shadows, reflections and offscreen MSAA are disabled for capture; this is an explicit visual approximation, not a measured real-camera appearance model. The whole robot is drawn dark grey, and the scene stands in a house room ("Room and look" below). Colour and backdrop only: the nominal trial is bit for bit the same as before (`scripts/sim/trial_trace.py`). A separate MuJoCo model has one dynamically integrated body: a 36 mm, 35 g cube. The robot consists of FK-posed mocap bodies. A table and five-piece open bucket have ordinary rigid contact geometry. ArmPlant motor dynamics are outside this object scene; contact reaction does not load the arms or change motor response.

The source finger mesh is concave. MuJoCo's convex hull fills the open jaw, which prevented a valid pinch in an initial contact probe. The scene therefore splits each finger's paddle into convex pieces of its CAD surface: one per 5 mm slab from the tip, each the hull of the surface points in its slab, 20 per finger. The pieces follow the paddle's taper and chamfers. On a 0.5 mm voxel grid they stick out of the CAD by at most 1.8 mm, 95% of it within 1.0 mm. The paddle ends where the finger's cross-section narrows below 80% of its widest, 99 mm up. Above that, the rack and pinion mount sits inside the gripper and is left out of contact. A box fitted to the CAD vertex bounds of the straight terminal 30 mm still marks the grasp frame for `evaluation.reach`, but collides with nothing. Until 2026-10-17 that box was each finger's only contact, and a cube held higher up passed through the finger. Other robot collision meshes retain their source convex geometry. The capability manifest lists every active collision geometry and records the scene XML hash, MuJoCo version, task dimensions and limitations.

Moving mocap bodies have no generalized velocity. Native MuJoCo `geom_surfacevel`, calculated from finite differences of FK geometry poses, supplies tangential contact velocity. Normal contact still comes from geometry penetration. No attachment, grasp equality, adhesion, cube teleport during manipulation, or synthetic grasp force is used. **MuJoCo 3.15 or newer is required**; older versions fail explicitly rather than falling back to immobile friction surfaces.

Contact friction and cube properties are synthetic assumptions, not measurements. The robot has no coupled dynamics, calibrated finger force, or self-collision response. Robot/table/bucket contact cannot push a kinematic arm back, and the posed arms make no contact with each other. Explicit signed-distance checks record penetration deeper than 2 mm, of the robot into the table or bucket or of one arm into the other. They preserve the offending geometry names, and make the episode ineligible. These runs are never marked `sim2real_validated`. Two later additions change parts of this: the layout can come from a measured workcell file ([SIM_WORKCELL.md](SIM_WORKCELL.md)), and in the evaluation harness the grippers can be driven, stalling on the cube under their drive's torque ([SIM_GRIPPERS.md](SIM_GRIPPERS.md)).

The table is 0.28 m above the source model base. The bucket rim is 0.36 m high. These heights were selected after checking reach within the current source joint limits; an initially considered 0.50 m table was not reachable with downward fingers. Positions are synthetic task settings, not measurements of a real workcell.

## Room and look

A dark grey robot against a blurred, warm house room reads better to the cameras than a pitch-black robot. `simulation/room.py` holds that look (`LOOK`, a design choice, not measured):

- **The robot** is dark grey, 0.22 on each channel, through a material with a little specular (0.3, shininess 0.25) so that its edges read, and no reflection (`task_scene_xml.ROBOT_FINISH`, re-exported by `task_scene`, the capabilities' `robot_finish`). Every robot geom in both visual modes; the source model's colours are not used, and the appearance variation leaves the robot alone. Against the black table its grippers now stand out: in renders of the nominal trial (`scripts/sim/render_look.py`, CAD, 640 x 480), the grippers' mean sRGB luma is 62-84 against the table top's 20-21 in the head view, 71 against 13 in the left's wrist view as it closes on the block, and 45 against 10 in the right's; drawn black they were 7-12, darker than the table top's 10-21.
- **The room** is the skybox: a house room painted procedurally from the head camera's place (grey walls with a warm tint, a baseboard, a wooden floor of 14 cm planks with grain, a window's light between curtains, a framed picture, a doorway, a couch, a bookshelf, a rug, a ceiling light and a lamp, lit warm, corners darker), then blurred by 11 px (about 2 degrees) so that it reads as out of focus and infinitely far. Each face is painted with a margin of its neighbours so that the blur runs across the seams. `python -m robot_platform.simulation.room` paints the six 512 px faces and the floor's wood into `src/robot_platform/simulation/room/` the same for its seed (`tests/unit/test_room.py` checks that the committed files are what it paints, and where MuJoCo shows each face). No downloads.
- **The floor plane** carries the same wood (`room/floor.png`, 1024 px over its 4 x 4 m), lit by the scene's lights; the workcell's floor colour is not used. MuJoCo's horizon haze, in the backdrop's colour where its floor meets its walls, fades the plane's far edge into the backdrop. No fog.
- **The lights** (the headlight and the scene's directional light) are warm, 4500 K, at the strength they had: the colour is scaled to luma 1, so the table, the tags, the box and the block keep their brightness (in the head view the box's mean luma is 104 against 103 before, the block's 188 against 189, the tags' 160 against 160).
- **Render flags** (`task_scene_xml.RENDER_FLAGS`, re-exported by `task_scene`, for the scene's cameras and the viewer alike): no shadows, reflections or fog; the skybox and its haze on.

A workcell may give its own look (`look`: `robot_grey`, `room_tone` and `floor_tone` as three factors, `light_kelvin`; SIM_WORKCELL.md), and a training randomization file may draw one per layout (SIM_GENERATION.md): the scene takes the robot's grey and the lights' colour into its model, the floor tone onto the plane's colour, and the room tone onto the backdrop's pixels after compiling (the look is written into the scene's XML as a comment, so `scene_sha256` tells looks apart). The capabilities record the look (`look`) and where the backdrop came from (`room_backdrop`: the painting's seed and each file's sha256).

## Outcomes

A pickup requires force-bearing contacts on both opposing fingers of one gripper while the cube is above the table for at least 50 ms. A handoff requires simultaneous opposing contacts on both grippers followed by receiving-gripper support and giver release. Bucket placement requires the cube to be inside the bucket, contacting its bottom, released by both grippers and settled for 250 ms. A cube simply initialized or dropped into the bucket does not count as task success. A return to the table or floor after pickup records a dropped-cube failure. Forbidden penetration, of the table or bucket or of one arm into the other, also prevents success.

`reset()` restores cube state, counters and events, generates a new run ID, and keeps the current robot pose. `reset(cube={"position": ..., "quaternion": ...})` starts the cube there at that reset and later ones; a replay in `helm --sim` does, with the pose its episode's first frame recorded (`simulation/recorded_scene.py`). Position the arms clear of the table before resetting and recording. Reset during an active recording is refused so one episode cannot silently span multiple scenes.

## Process and capture interfaces

`TaskSceneView(scene, joint_map, names, directory=..., metadata=..., viewer=True, camera_roles=("right_wrist", "head"), visual_mode="collision_proxy")` (`simulation/task_scene_view.py` / `simulation/task_scene_process.py`, re-exported by `task_scene.py`) owns physics and capture commands in a separate subprocess. A second owned subprocess owns the visible MuJoCo window and renders one exact MuJoCo state at a time, returning pixels through a fixed shared-memory buffer. The controller sends only the latest paired motor sample; its callback never renders, serializes JSON or writes a pipe. A bounded sender thread and status reader handle IPC. The renderer cannot hold the controller or physics interpreter lock. Its interface is:

- `show(q, qcmd=None, source_time=None, authority="human", command_valid=True, head=None, lifecycle=None, drives=None)`: nonblocking latest paired receiver-snapshot mailbox. Coordinates use the supplied 14-axis arm motor order (the receiver’s) and joint map. Without a neck (below) the episode appends the neck's two axes at its zero; with one, `head` is the virtual head's latest reading (`HeadTeleop.sample()`) and the episode records it. The adapter must pass q, qcmd and time from the same receiver row and explicitly declare whether that receiver is armed and emitting valid commands. Loss of command validity during a recording aborts it, including a transient loss that might otherwise be overwritten in the latest-sample mailbox. With driven grippers (`TaskSceneView(grippers=...)`), `drives` is the command each gripper's drive holds; the scene moves the jaws under it.
- `command("reset" | "start_record" | "stop_record", payload=None)`: bounded asynchronous request with an ID. `snapshot()["last_command"]` reports pending, complete or failed.
- `health()`: small callback status containing readiness, availability and recording errors; no geometry/events are copied.
- `snapshot()`: cached task outcome, a bounded recent event tail (the complete history remains in the episode), capability manifest, capture readiness, camera timestamps, recording state and sticky failure information.
- `close()`: ends the scene. An unfinished recording is aborted, never published as complete.

The scene uses 0.5 ms contact steps and interpolates the latest robot pose over its measured source-time interval, preserving substep rounding remainder. Source gaps over 250 ms abort the scene/capture; readiness expires after 250 ms without source progress. These are provisional capture-quality bounds, not validated robot timing limits. Every interpolated moving substep is checked for forbidden penetration of the table or bucket, and of one arm into the other. Rotated world AABBs conservatively remove separated geometry pairs before the unchanged signed-distance test. They are compared body against body first, since a body's bounds hold all of its geoms', then geom against geom. A pair whose two geometry poses are exactly unchanged reuses the previous result; reset clears this cache. While every robot body stays inside bounds 1 cm larger than its own that the same comparisons found clear of the table, the bucket and the other arm, the cull would find nothing and is not run; with posed grippers an update's steps are worked out ahead ([Keeping real time again](#keeping-real-time-again-2026-12-08)). Neither changes a value any step takes. This is a sampled visual/object simulation, not a replay of every 400 Hz receiver tick. Capture stores both source receiver time and scene time. Each camera job freezes the exact MuJoCo state, paired receiver coordinates, source/scene timestamps and task state together. Physics continues while that job renders. Only one job may be pending; its 250 ms deadline is checked independently of worker heartbeat. Stop drains it before finalizing, and a newly forbidden contact or dropped cube aborts active capture even if rendering still holds an earlier valid snapshot; reset is refused while an episode owns a pending frame. Camera frames are rendered from that frozen state, with explicit synthetic camera timestamps. The configured record rate is a target: achieved rate comes from stored timestamps and may be lower. Camera/physics source gaps still enforce the 250 ms bound; no backlog is compressed into shorter simulated time. Worker EOF, timeout or death fails capture closed, and native worker stderr is retained in the run directory. Head and wrist camera views are synthetic viewpoints rather than calibrated physical camera extrinsics.

`TaskSceneView(..., live={role: endpoint})` also publishes the cameras' live pictures for Helm's camera view
(`simulation/live_cameras.py`). `helm --sim` gives the endpoints: loopback ports it picks at start-up, never the
robot's 5563-5565 or 5596.

- **Format.** Each role is a ZMQ XPUB sending `transport.wire.pack_camera` frames: a JPEG, the identity the robot's
  capture profile names (`left_wrist`, `right_wrist`, `scene_cam`) and a wall-clock timestamp. These are what Helm's
  camera relay checks.
- **Demand.** XPUB reports the first subscriber and the last one leaving, so the renderer draws live pictures only
  while Helm's relay runs, at most 15 a second. With live pictures configured, the scene keeps sending exact-state
  previews to the renderer outside recordings, as it does for the window.
- **Priority.** During a recording the recorded frame's pictures are reused. Any other picture is drawn only after the
  request's reply is written and only while no request waits, so it never counts against the 250 ms deadline or
  delays a recorded frame.
- **Failure.** Encoding and sending happen in the publisher's own thread and never block. A port that cannot be bound
  or a failed send stops the live pictures, never the renderer.
- **The window.** The MuJoCo window runs in its own thread on its own copy of the state (`task_render_process._Window`).
  Windows holds a window's event loop, and the viewer's lock, while its title bar is dragged, so a renderer that shared
  that lock stopped for as long as the drag, and the scene ended. Closing the window closes nothing else.
- **Late.** Only a recorded frame has the 250 ms deadline. A preview, which is never recorded, may come late; a
  renderer that answers nothing for 5 s is hung, and ends the scene. Likewise a gap over 250 ms in the source fails a
  recording, while a scene that is only watched moves the robot to where it is over 0.1 s and goes on, counting it in
  `timing.lapses`.
- **Not data.** The live pictures are for viewing; episodes take their frames from the shared-memory buffer as before.
- **The head's depth and pose.** Each live head picture goes with its depth, drawn from the same state
  (`MinervaTaskScene.render_depth`), as the robot's D435 node sends it: a `uint16` part in millimetres, the pinhole the
  scene renders with (`workcell.head_pinhole`), and the depth sensor at the colour camera. It is drawn only while no
  request waits. With a neck and a `head_pose` endpoint in `live`, the head's pose at that picture goes out first, in
  the robot's head pose feed format (`neck.head_pose.HeadPoseFeed`), stamped where the relay looks for it (20 ms before
  the picture's time, the lag it allows a real camera). The relay joins the two exactly, as it does on the robot, and
  compresses the depth only while a headset asks for it.
- **The overview.** With an `overview` endpoint and a `view` endpoint in `live`, the renderer also publishes the whole
  scene from a free camera (`OverviewCamera`, 640×480, identity `sim_overview`). Helm's page aims it
  (`POST /api/helm/sim/view`, simulation only, clamped by `view_request`); Helm forwards each request on the `view`
  endpoint (`ViewControl`). It is drawn only within 3 s of the last request, and Helm sends it only to a viewer that
  asks for it by name. Its GL context and meshes are made before the renderer reports ready: made later, the first
  overview took longer than the capture deadline between two recorded frames.

`TaskSceneView(..., neck=neck_spec(head_profile))` (`simulation/neck.py`) adds the head's neck to the scene, and
`helm --sim` turns it on when the session has a head. The `evaluation run` and `evaluation generate` CLIs also default
to `--neck config/devices/minerva-head.json`; pass `--neck none` (or omit `neck` on `TaskSceneView` /
`MinervaTaskScene`) to keep the workcell's fixed head camera.

- **Bodies.** The head-v1 model's (`urdf/minerva/onshape-to-robot-head-v1`) pan and tilt links, `part_6` and
  `awg_rgb_camera_5`, as mocap bodies with their visual meshes. They are drawn only: no contacts, not in
  `collision_geometries`, never audited for penetration. They are in their own geom group, which the head camera does
  not draw.
- **Head camera.** On a mocap body at the head profile's CAD mount (`config/devices/minerva-head.json`), posed by
  `neck.head_pose.CameraPose`, the same pose the headset's view uses. It keeps the workcell's head-camera pixels. At
  the neck's zero it sits about 1.27 m up, on the head, not at the workcell's fixed mount.
- **Following the head.** Every sample's `head` sets the neck's angles before the scene steps
  (`MinervaTaskScene.set_head`). The virtual head is only read: its commands come from Helm as on the robot.
- **Without a headset** the simulated head looks where the workcell's head camera does (`workcell.head_camera_target`,
  `Neck.look_at`), from the session's start, and Helm's sliders aim it (`HeadTeleop.aim`). At the neck's zero, where the
  real head goes, the camera sees only the wall: 0% of its picture was the workcell, against 87% from the workcell's
  own camera.
- **Recording.** The head's columns are its raw servo positions (radians around π, as the robot records them), each
  also its command because the virtual head follows its commands exactly. Each frame's head sample is the reading's
  time, the neck's CAD angles and the camera's pose (`head_camera_pose`); a reading newer than the arms' paired
  sample goes as no sample, so pairing stays causal. Head effort and velocity are NaN and masked.
  `metadata.head` says so.

`robot_platform.data.task_capture.TaskEpisodeWriter` is shared by simulation and real collectors. `append` is keyword-only: `q`, `qcmd`, `source_time`, `scene_time`, `images`, `camera_times`, `task_state`, optional `authority`, `torques`, `velocities` and `head` (time, neck angles, camera pose). A real collector passes `scene_time=None`, declared publisher timestamps and explicit camera/clock provenance. A publisher timestamp may describe exposure or host read-complete; that stage and exposure-time uncertainty must be explicit. A collector receive timestamp must not silently replace it. This is not exposure synchronization certification. The initial operator profile explicitly records `right_wrist` and `head`, while both arms, both grippers and the neck provide all 16 named axes. The writer validates the exact declared `camera_roles` roster and never fabricates a left-wrist image. An explicitly selected three-camera roster is also supported. Missing torque or velocity is NaN plus an explicit validity mask; a missing head sample is NaN with `timestamps/head_valid` false. Missing required coordinates, stale timestamps, dropped queue entries, or capture errors abort the episode.

HDF5 writes occur incrementally in a bounded worker queue. A unique `.partial.hdf5` remains unpublished until explicit `finish()` drains the queue, verifies at least two frames, closes and fsyncs the file, and atomically renames it. `abort(reason)` only signals failure and never publishes. Both methods expose sticky errors via `status()`.

## Raw schema and training boundary

Format 9 ([EPISODE_FORMAT.md](../data/EPISODE_FORMAT.md)) stores the familiar `observations/qpos`, `observations/qcmd`, `observations/images/<camera>` and `actions` arrays over 16 axes, plus `observations/torques`, `observations/torque_valid`, `observations/qvel`, `observations/qvel_valid`, `observations/neck_angles`, `observations/head_camera_pose`, `timestamps/head`, `timestamps/head_valid`, `timestamps/telem`, `timestamps/scene`, `timestamps/scene_valid`, declared camera publisher timestamps, per-frame authority and JSON task state. File metadata declares real/simulation source, clock domains, joint ordering, capabilities, calibration provenance supplied by the adapter, completion and promotion state.

Actions are next-sample qcmd, preserving the old collector's convention. `action_valid` is false on the terminal row and immediately before an authority change so training must not construct a chunk crossing an intervention. Both arms share authority; this interface does not implement mixed human/policy control of separate arms. Training readers must apply that mask across the entire chunk and validate clocks, active units, quality and split provenance.

Completed raw files use `task_episode_*.hdf5`, intentionally outside the legacy `episode_*.hdf5` discovery glob. The in-house trainer (`python/training/minerva_dataset.py`) reads the files but ignores the masks and the promotion contract. **Raw capture is not automatic training ingestion.** Dataset validation/promotion remains a separate deliverable. `capture_eligible` indicates local capture checks only; `training_promoted` and `sim2real_validated` remain false. Explicitly labelled scripted fixtures are never capture-eligible demonstrations.

## Evidence and reproduction

Run the focused regressions in the pinned developer environment (`.venv-dev`):

```powershell
.venv-dev/Scripts/python.exe -m pytest tests/unit/test_task_scene.py tests/unit/test_task_capture.py -q
```

`tests/fixtures/minerva_task_contact_path.json` is a frozen offline IK trajectory, with a prepositioned start and an explicit fixture-only gripper mapping. It exercises genuine pickup, overlapping bimanual contact, release to the other hand, transport, free drop and bucket settling. It does not exercise leader USB, the Rust receiver, ArmPlant tracking, or a safe approach from the hanging pose. The regression checks real MuJoCo forces/events, with no cube pose modifications during the trajectory. The fixture predates the arm-to-arm audit: its handoff passes the two arms through each other (wrists, forearms and fingers, from 2.9 s). So the regression expects contact to find every stage, and the audit to revoke success and eligibility without any penetration of the table or bucket. Negative controls prove bucket contact alone is not success and penetrating the table is ineligible.

Additional capture tests cover atomic publication, both real and simulation clocks, raw paired commands, missing torque, intervention boundaries, stale/missing cameras, malformed coordinates, queue overflow, abort and terminal samples. Rendered fixture evidence is explicitly marked scripted fixture and excluded from training promotion.


The required `tests/contract/test_task_receiver_capture.py` also runs the actual native receiver and ArmPlant behind scripted dual leader inputs, then the subprocess scene, actual right-wrist/head renderer and atomic episode writer. It verifies exact q/qcmd/source-row pairing (the receiver’s 14 axes, then the neck at its zero: 16 columns), two real rendered image arrays, next-command masks, explicit synthetic/proxy provenance, and failure on worker death. Its deliberately stepped simulation clock is a deterministic correctness check, not wall-clock timing qualification. Linux CI supplies an OSMesa offscreen context rather than skipping this test. Local wall-clock probe results belong to their recorded machine/load conditions and must not be inferred from this contract.


A Windows developer-workstation probe (2026-10-16) used the production startup order (DISABLED render warmup, then initialize/enable/teleop), continuous `perf_counter`, the existing responsive scheduling hints, the actual native receiver, current verified calibration bindings, and small scripted waveforms on all 14 leader channels. With an unrelated full-CAD browser renderer stopped, the default visible `collision_proxy` scene completed 30.26 seconds of recording: 237 head/right-wrist frames at 320×240, 29.92 seconds of source coverage, 7.89 Hz achieved, and 210 ms maximum frame gap. Across 4,201 controller cycles, the maximum callback duration was 15.78 ms and p95 was 4.85 ms; no receiver or capture fault occurred. The unchanged command and source-gap limits were enforced. This is a local timing result, not a 20 Hz claim or hardware/leader-USB qualification. Earlier runs with the additional browser CAD renderer active exceeded the source-gap bound and correctly left only partial episodes. These observations are consistent with GPU contention; they do not establish performance under arbitrary workstation load.

### Keeping real time again (2026-12-08)

The scene changes of 2026-10-17 made each physics step cost more than it simulates. They brought the measured
workcell, driven grippers, the fingers' paddle slices and the arm-to-arm audit, and no wall-clock run was recorded
after them. Those changes stopped `helm --sim` from recording.

**On `455b501`:** `scripts/sim/helm_sim_timing.py` (this probe, committed; the measured workcell, direct profile,
30 s) ran on a Ryzen 5 3600X with Windows 11. The scene iterated at about 4 Hz, each iteration integrating 0.24 s.
About 5 s into the recording it stopped on `source interval 0.360000s outside (0, 0.25]s`, and the recording
failed.

`scripts/sim/scene_step_cost.py` isolates the scene: the frozen contact path, or small moves from hanging through
`helm --sim`'s own joint map (`--motion hang`). It found:

- **The cost.** In free space each 0.5 ms step took 434 µs. Every one of its 20,033 audits found nothing, at
  about 120 µs each.
- **The fix.** Two changes, with every other step trimmed of work whose result was already known (table and bucket
  bounds, workcell constants, contact names built only for a snapshot):
  - **The audit's shortcut.** While every robot body stays inside bounds 1 cm larger than its own that the cull's
    own comparisons found clear of the table, the bucket and the other arm, the cull would find nothing, and it
    is not run (`task_scene_xml.CLEAR_GROWTH_M`, `task_scene_contacts._clear_of_everything`; `randomize_appearance`
    also lives in `task_scene_contacts.py`).
  - **Posed steps worked out ahead.** With posed grippers (`helm --sim`), where the robot's geoms are at each step
    does not depend on the physics, so an update works every step's pose, surface velocities and the audit's
    bounds out first, as arrays (`_posed_steps_ahead`). Driven grippers keep the step-at-a-time loop.
- **The proof.** Every physics step's inputs (the posed robot and every geom's surface velocity) and results
  (qpos, qvel) match `455b501` bit for bit on all three runs (69,033 steps, `scene_step_cost.py record
  --substeps`, then `compare`), with the same events and invalid contacts.
- **The result.** The free-space step costs 178 µs, 2.8 times faster than real time against 1.15 before; the
  contact path costs about 680 µs against about 900.

**Through `helm --sim` on the same machine** (`helm_sim_timing.py`), the scene iterated at a median 25 Hz with at most
50 ms integrated per iteration:

| Run | Frames | Achieved | Largest frame gap | Faults |
| --- | --- | --- | --- | --- |
| 30 s recording | 487 | 16.2 Hz | 100 ms | none |
| The same, with Helm's camera relay watching all three cameras (`--watch`) | 488 | 16.2 Hz | 90 ms | none |
| The same, with the overview asked for too (three runs) | 436–453 | 14.5–15.1 Hz | 100–110 ms | none |

In the watched run the relay delivered 6 frames a second per camera. These are local timing records under this
machine's load, not a real-time qualification. Contact-heavy moves (a grasp at the table) still take the audit's
full cull, and are slower than the free-space figure.

**With the neck and the head's depth** (the same machine, later the same day; the probe now gives its session the
virtual head Helm gives every simulated session, so the neck is on and is posed every sample). Compare within this
table only: the plain runs came out faster than the table above on unchanged physics, so the machine's load differed.

| Run | Frames | Achieved | Largest frame gap | Faults |
| --- | --- | --- | --- | --- |
| 30 s recording, nothing watching (two runs) | 558–572 | 18.6–19.1 Hz | 90–100 ms | none |
| Helm's camera relay watching every camera and the overview (`--watch`): head depth drawn with each head picture | 578 | 19.3 Hz | 110 ms | none |
| As a headset (`--watch --headset`): depth asked for, the head looking around (0.6 rad of pan) | 559 | 18.6 Hz | 93 ms | none |

The relay delivered 6.2–6.4 frames a second per camera, and every frame recorded a head sample. One further unwatched
run faulted before recording: the probe pressed Enable 91 ms after Idle, the guarded controller refused it
(`invalid_state`) and the receiver stopped itself. It did not recur in six other runs and is not investigated here.

**Recording what the robot's capture records** (2026-12-09, the same machine). `helm --sim` now records the capture
profile's camera roles at its rate (`helm/teleop_session_config.py`, `TeleopSession._simulated_capture`:
`--capture-profile`, else `config/devices/minerva-task-capture.json`, three cameras at 15 Hz), as the robot's capture
and the generator do; before, it recorded the right wrist and the head at 20 Hz. `TaskSceneView` keeps its own defaults
for other callers.

| Run (30 s, three cameras at 15 Hz, the neck on) | Frames | Achieved | Largest frame gap | Faults |
| --- | --- | --- | --- | --- |
| Nothing watching | 449 | 14.98 Hz | 110 ms | none |
| Helm's camera relay watching every camera and the overview (`--watch`) | 449 | 14.97 Hz | 110 ms | none |
| As a headset (`--watch --headset`): depth asked for, the head looking around | 450 | 14.98 Hz | 113 ms | none |

Those ran with `--no-viewer`. With the MuJoCo window open, as `helm --sim` runs, the same recordings reached only
13.7 Hz until the window had its own thread (below); they now reach 14.9–15.0 Hz with at most 112 ms.

**Near the table** (2026-12-09). The scene still fell behind real time wherever the arms came near the table, because
the penetration audit then ran its full cull at every physics step, and after 250 ms of falling behind the scene ended.
Replaying a generated episode took up to 1.2 times real time there (2.8 at worst), against 0.36 in free space. The
audit now works out, once an update, which pairs' bounds meet at any of its steps (`_audits_ahead`), and queries those
alone. The same replay takes 0.35–0.41 throughout, 0.62 at most with the cube gripped (69 contacts). Every physics step
(69,033) and every event match `455b501` bit for bit, and `tests/unit/test_task_scene_speed.py` checks that each step
queries the same pairs.

**Replays with driven grippers** (2026-12-10). A generated episode's gripper command closes about 1 rad past where the
cube stops the drive. Posed jaws follow it through the cube and throw it, so a replay of one drives its grippers as the
generator did (`step_driven`). One step at a time that took 1.3 times real time on that replay, 4.7 at worst.
`step_driven(ahead=True)` works out the arms' motion once an update, as the posed scene does: 0.61, 0.96 at worst. Two
things differ from taking each step as it comes. A jaw's surface velocity takes its slide where the update found it,
and its audit takes in everywhere it can slide during the update (`_jaw_slack`). Recordings and generation take every
step as it comes, with the values they took before.

In `helm --sim` the scene still fell more than 250 ms behind at times, because Windows slows a process without a window.
The scene's process now opts out (`prefer_responsive(priority=False)`): 363 µs a physics step with the cube gripped,
against 400 and 474 in two runs before. Two 50 s replays in a row, at full speed with the MuJoCo window open, then stayed about
0.1 s behind with no gap, and both ended with the cube handed over and in the bucket.

Frames come on the scene's iterations, so the gaps alternate around the 67 ms period (median 60–70 ms). The relay
delivered 6.0–6.2 frames a second per camera, and every frame recorded a head sample. A recorded frame now holds all
three cameras, so the live pictures and a policy's observation during a recording come from one frame.

That diagnostic episode is labelled `scripted_fixture`, moves all 14 arm axes (the neck stays at zero), has 236 valid nonterminal actions and a masked terminal row, and remains ineligible for demonstration ingestion or sim-to-real promotion. It does not execute the pickup/handoff task. The separate frozen contact trajectory proves the object-contact outcome; neither test substitutes for a complete leader-operated task demonstration.

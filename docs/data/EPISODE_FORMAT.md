# Minerva episode format 9

Task capture episodes are HDF5 files named `task_episode_<uuid>.hdf5`, written by
`robot_platform.data.task_capture.TaskEpisodeWriter` for both the live robot (Helm's task capture) and the simulation
(`simulation.task_scene`). This page is the reference for the file layout. Capture behaviour is in
[HELM_TASK_WORKFLOW.md](../operator/HELM_TASK_WORKFLOW.md) and
[MINERVA_TASK_SCENE.md](../simulation/MINERVA_TASK_SCENE.md). LeRobot export is in
[DATASET_PIPELINE.md](DATASET_PIPELINE.md).

## Which formats exist

| `format_version` | Written by | Axes | Read by |
| --- | --- | --- | --- |
| 4, 5 | AIZEE's collector (`data/formats/aizee.py`; 5 when a scene camera is recorded) | AIZEE's own | AIZEE's trainer ([LEARNING_PIPELINE.md](../robots/aizee/LEARNING_PIPELINE.md)) |
| 6, 7 | The older Minerva collector (`data/formats/minerva.py`; 7 when it records segments) | 17 slots | `python/training/minerva_dataset.py` (any joint count; format 6 or later) |
| 8 | Helm's task capture before the head was recorded | 14 (arms, grippers) | The exporter, Replay, `minerva_dataset.py` |
| **9** | **Helm's task capture now, and the simulator's generator** | **16 (adds the head)** | The exporter, Replay, `minerva_dataset.py` |

Format 9 is current and running on Minerva (104+ teleop episodes and 174 agent episodes recorded; file-level checks
pass, while mid-episode head-loss and training-server export checks remain unrecorded—see
[First live check of format 9](#first-live-check-of-format-9)).

Format 9 records the **whole robot**: 16 axes, the arms' measured effort and velocity, and the head's pose. Format 8
recorded the two arms and grippers alone (14 axes) and is still read by the exporter, Replay and the episode source.

## The 16 axes

Every per-axis array holds these 16 axes in the order its `minerva_joints` attribute lists them. Helm records the
receiver's order (each arm followed by its gripper), then the head; the tests write `robot_platform.data.roster.AXES`
(both arms, both grippers, the head). Find a column by its name, never by its position.

| Axes | Receiver | Units |
| --- | --- | --- |
| `left_arm_j1` … `left_arm_j6`, `left_gripper` | RobStride, CAN | receiver motor radians |
| `right_arm_j1` … `right_arm_j6`, `right_gripper` | RobStride, CAN | receiver motor radians |
| `head_pan`, `head_tilt` | Feetech STS3250, own process | raw servo radians (steps × 2π / 4096) |

These are motor coordinates, not CAD joint angles. The episode's `metadata_json` carries the joint map, with each
motor's sign, scale and offset onto its URDF joint. `head_pan` drives `neck_z` and `head_tilt` drives `neck_y`.

## Datasets

`T` is the number of frames. Numeric and image datasets are chunked `(1, *shape)` with gzip (level 1); string datasets
(`authority`, `task_state`) are chunked `(64,)` without compression.

| Dataset | Shape, type | Contents |
| --- | --- | --- |
| `observations/qpos` | `[T, 16]` float32 | Measured positions. |
| `observations/qcmd` | `[T, 16]` float32 | The commanded positions, from the same receiver row as `qpos`. |
| `observations/torques` | `[T, 16]` float32 | Measured effort, N m (see below). NaN where unavailable. |
| `observations/torque_valid` | `[T, 16]` bool | True where `torques` holds a reading. |
| `observations/qvel` | `[T, 16]` float32 | Measured velocity, rad/s in each axis's motor coordinates. NaN where unavailable. |
| `observations/qvel_valid` | `[T, 16]` bool | True where `qvel` holds a reading. |
| `observations/neck_angles` | `[T, 2]` float32 | The neck's CAD angles `neck_z`, `neck_y` (rad). NaN without a head sample. |
| `observations/head_camera_pose` | `[T, 7]` float64 | The head camera's `[x, y, z, qx, qy, qz, qw]` in the robot frame. NaN without a head sample. |
| `observations/images/<role>` | `[T, H, W, 3]` uint8 | RGB per camera role, as stored (the live profile reduces 640×480 to 320×240). |
| `actions` | `[T, 16]` float32 | The next frame's `qcmd`; the last row repeats its own. |
| `action_valid` | `[T]` bool | False on the last row and before any change of authority. |
| `authority` | `[T]` string | `human`, `policy`, `correction`, `agent` (an AI agent drove it through Helm's MCP endpoint, `helm.agent`) or `scripted_fixture`. |
| `task_state` | `[T]` string | JSON per frame: `lifecycle`, camera, receiver and head provenance (`cameras.<role>.image_transform`, e.g. `jpeg_dct_scale` via `Pillow.Image.draft`), task events. Live frames also carry `capture_admission_at` and `admission_retries` (retries of that frame after bounded `CameraLate`, `HeadStale`, or `AdmissionExpired` waits). |
| `timestamps/telem` | `[T]` float64 | The paired receiver sample's source time, s. Strictly increasing. |
| `timestamps/head` | `[T]` float64 | The head sample's time, in the same clock. Never later than `timestamps/telem`. |
| `timestamps/head_valid` | `[T]` bool | True where the frame has a head sample. |
| `timestamps/camera_<role>` | `[T]` float64 | Each camera's publisher timestamp, in the same clock. |
| `timestamps/scene` | `[T]` float64 | Simulation time; NaN for live capture. |
| `timestamps/scene_valid` | `[T]` bool | True in simulation. |

### Effort

- **Arms and grippers.** The effort each RobStride reports, as the receiver's feedback row carries it.
- **Neck.** The STS3250's `Present_Load` register (‰ of full load) × `full_load_nm` (4.9 N m) from
  `config/devices/minerva-head.json`. That is a rated figure, not a calibration, so the neck's effort is an estimate and
  coarser than the arms'.
- **Simulation.** Generated episodes carry the arms' effort from the simulated receiver (masks true for columns 0-13).
  The head has no effort, velocity or pose sample: those are NaN with their masks false, and the neck's `qpos`/`qcmd`
  columns are 0 (`metadata.head` says so). Because the head columns are masked, the exporter leaves out all three
  format 9 extras for a dataset made of them. Helm `--sim` episodes with the simulated neck
  ([MINERVA_TASK_SCENE.md](../simulation/MINERVA_TASK_SCENE.md)) record the virtual head instead: its raw servo
  positions as `qpos` and `qcmd`, and a head sample (time, `neck_angles`, `head_camera_pose`) on every frame whose
  reading is not newer than the arms'. Its effort and velocity stay NaN and masked.

### The head sample

The head runs on its own receiver and publishes its rows locally (`neck.head_pose.HeadPoseFeed`,
`tcp://127.0.0.1:5596`, one row per 40 ms cycle). Each live frame takes the newest head row that capture had
**received** by the frame's receiver cutoff and that is at most `head.max_age_s` (0.1 s) old at that cutoff. Without
one before recording starts, capture reports it is waiting for the head; during an active recording, a brief
`HeadStale` waits up to 1 period before aborting the episode (and never admits a stale head sample). A row may serve
two consecutive frames, because its own time is recorded. `task_state.head` records the row's publisher time, receive
time and age at the cutoff.

The camera pose is computed from the neck angles: from Helm's saved head alignment when there is one, else from the CAD
mount. The arms are not moved by this; recording the head adds no work to the arms' control loop.

## Attributes

| Attribute | Value |
| --- | --- |
| `format_version` | `9` |
| `task_capture_schema` | `2` |
| `minerva_joints` | The 16 axis names, comma-separated, in column order. |
| `head_joints` | `neck_z,neck_y`: the columns of `neck_angles`. |
| `head_camera_pose_layout` | `x,y,z,qx,qy,qz,qw; robot frame; optical axes x right, y down, z ahead` |
| `authority_scope` | `whole_robot`: one authority per frame, covering both arms and the head. |
| `torque_units`, `action_units` | Text, as above. |
| `action_space`, `action_semantics` | `absolute`; next paired receiver `qcmd`. |
| `requires_action_valid_mask` | `True` (consumers must honour `action_valid`). |
| `hz` | The requested recording rate. The achieved rate is in the timestamps. |
| `camera_roles` | JSON list of the recorded cameras. |
| `data_source` | `real` or `simulation`. |
| `metadata_json` | Capture profile, joint map, calibration and camera provenance. |
| `language_instruction` | The task, in the words the operator typed in Helm's **Task** box when the episode started; the generator's or the simulated scene's task in simulation; empty when none was named. |
| `collected_at` | ISO 8601 UTC. |
| `complete`, `frame_count` | Set when the episode is finished. A `.partial.hdf5` was never finished. |
| `final_task_state` | JSON string of the last frame's `task_state`. |
| `capture_eligible` | Capture's own checks passed. A scripted fixture never is. |
| `training_promoted`, `sim2real_validated` | Always false at capture; review is a separate step. |

## Reading it

- Apply `action_valid` over a whole action chunk: a chunk must not cross an authority change or the episode's end.
- Use a reading only where its mask is true. NaN is never replaced by zero.
- LeRobot export (`python -m robot_platform.data.lerobot_export`) writes `observation.state` = `qpos` and `action` =
  `actions` over all 16 axes, or with `--joints left,right` over the arms alone, each column found by its name. It adds
  `observation.effort`, `observation.velocity` and `observation.head_camera_pose` only when every exported row has them,
  and writes `meta/modality.json` alongside `meta/minerva_provenance.json`. The default fallback task is empty
  (`TASK = ''`), so recordings with empty `language_instruction` require `--task`. Agent-driven episodes are refused
  unless `--include-agent-outcomes` is passed; `--require-privacy-cleared` enforces `"privacy_cleared": true` in
  `reviews.jsonl`. Episodes that differ in axes, cameras, image size or those extras are never mixed in one dataset.
- A policy trained on all 16 axes cannot yet run on the robot: Helm's policy mode drives the 14 arm axes and refuses a
  policy with other joints (`data/lerobot_policy.py`, `data/remote_policy.py`). One trained on an arms-only export can.
  Driving the head from a policy is future work.
- Training from these files is in [TRAINING.md](TRAINING.md).

## First live check of format 9

The 18 episodes recorded on 2026-12-20 pass step 5's checks of the file, apart from how plausible the neck's effort is,
which nobody has looked at. Steps 6 and 7 are not on record. The whole check:

1. Start a session with both arms and the head live. The head's teleop publishes the pose feed that capture needs.
2. In Helm's task panel, wait for the three cameras and the head to be fresh. The phase reads "ready for recording".
   With the head stopped it reads "waiting for the head pose (a live head)" and Record stays disabled.
3. Record about 30 s, moving the head with the Quest and moving both arms. Stop.
4. In Replay, open the episode. The **Neck** lane moves with the head.
5. In the file (`h5py` or any HDF5 viewer):
   - `format_version` is 9 and `minerva_joints` lists 16 names.
   - `observations/torque_valid` is true for the 12 arm columns and 2 gripper columns on every row, and the neck's
     effort is finite and plausible for the head's pose (well under the 4.9 N m full-load figure).
   - `timestamps/head_valid` is true everywhere.
   - `task_state` for every row has `head.age_at_cutoff_s` under 0.1 s.
   - `observations/head_camera_pose` changes as the head moved.
   - The recorded rate is about 15 Hz (`frame_count` over the span of `timestamps/telem`).
6. Record again and stop the head's service partway through. The episode is aborted: it stays a `.partial.hdf5`, is
   never published as complete, and the exporter skips it.
7. Export the good episode and check it on the training server ([TRAINING.md](TRAINING.md)) (`--task` is required if
   any exported recording has an empty `language_instruction`):
   ```bash
   python -m robot_platform.data.lerobot_export --evidence <copy of ~/minerva/evidence> --out datasets/check \
       --include-unreviewed --task "<task description>"
   python scripts/training_server/check_lerobot_dataset.py datasets/check <source episode.hdf5>
   ```
   The checker's first line lists the extras; `observation.effort`, `observation.velocity` and
   `observation.head_camera_pose` should all be present.

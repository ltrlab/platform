# Simulate

You can run Helm against a simulated Minerva on a PC with no robot, no Jetson and no network. It is the safe way to
learn the interface, rehearse a session, and try changes to the teleop loop. This page covers Helm's simulation
(`helm --sim`), the model viewer, and the headless simulator, with links to the deeper simulation pages.

## Helm on a simulated Minerva

Install the development environment first (`python scripts/dev.py setup`, [DEVELOPMENT.md](../DEVELOPMENT.md)) and
build the receiver harness the simulation runs (`cargo build -p robot_control --bin control_harness`, which
`python scripts/dev.py check` also does; `ROBOT_CONTROL_HARNESS` names another binary). Then, from the repository root
on Windows:

```powershell
.venv-dev/Scripts/python.exe -m robot_platform helm --profile config/devices/minerva-joint-calibration.json --teleop config/devices/minerva-teleop-direct.json --sim
```

Open `http://127.0.0.1:8760/` (`--port` changes it). The header says **Simulation only** and the process prints
`SIMULATION ONLY; no physical robot connection`. A simulation-only Helm cannot make a robot connection: it never
opens SSH, the stopped-motor reader, Minerva Check, the sweep or drive-zero workspaces, the UPS watch or the Jetson's
episodes. `--sim` needs `--teleop` and cannot be combined with `--on-robot`. For the production profile's timing
(100 Hz, collision checking off) use `config/devices/minerva-teleop-direct-tuning.json` instead.

### What you need

- **Leaders: yes, for Teleop.** The simulated receiver is driven by the same GELLO leaders, over their USB ports on this
  PC. Teleop needs the leader ranges and zero saved (the profile's `leader_ranges`, edited in the Leaders tab), and a
  session owns the leaders' USB ports, so close the leader viewer and disconnect the Leaders tab first. Without
  leaders the pages still open and the 3D view works, but no session starts. The tests drive the same path with
  scripted leaders; there is no operator-facing switch for that.
- **A window: yes.** The first session start opens a MuJoCo window beside Helm that draws the arms. It draws at 30 Hz
  in its own thread and never steps the physics, so closing or covering it does not slow the loop. With the task set
  up, the task scene's three cameras also show in Helm's camera view ([Seeing it in Helm](#seeing-it-in-helm)), and its
  window can be moved or closed without touching them.
- **No robot files.** The profile names a device and SSH identity, but a simulation does not read them.

Close any other Helm first: two would share the runs folder's lock and the leaders' USB ports.

### Using it

In **Teleop**, keep the virtual receiver (the only choice in `--sim`) and start. The keys and pedals work as on the
robot: I Idle, E Enable, T Engage, X Shutdown, H Disable ([Helm manual](../operator/HELM_MANUAL.md)). The task setup
in `--sim` builds the simulated task scene (a table, bucket and cube from a workcell file, with simulated cameras);
`--sim-workcell` picks the workcell file or `synthetic`, and `--sim-visual-mode` chooses the cameras' appearance
(`collision_proxy`, the default, or full `cad`). See [SIM_WORKCELL.md](../simulation/SIM_WORKCELL.md) and
[MINERVA_TASK_SCENE.md](../simulation/MINERVA_TASK_SCENE.md).

### Seeing it in Helm

With the task set up and a session running, Helm's camera view shows the simulated left wrist, right wrist and head
cameras the way it shows the robot's, and so does the headset's mirror. Before the task is set up, or between
sessions, there is no scene, and the view waits for frames.

- **Where the pictures come from.** The task scene's renderer publishes them on loopback ports `helm --sim` picks at
  start-up, never the robot's camera ports. Helm runs the robot's own camera relay (`helm/camera_video_worker.py`) as a
  child process to carry them, so the browser and the headset read them exactly as they read the robot's. No SSH is
  opened.
- **When they are drawn.** Only while a viewer watches, at most 15 a second. The relay forwards at most 10 a second per
  camera, as on the robot.
- **Recording comes first.** A recorded frame's pictures are reused for the view. Any other picture is drawn only after
  the recorded frame's reply, and only while no recording request is waiting.
- **What stays off.** Camera settings and stills are refused: there is no physical camera.

**The overview.** While the task scene runs, the model pane shows the whole scene (robot, table, bucket and cube)
from a free camera, in place of the 3D model. The simulation draws it at 640×480 and Helm streams it like a camera,
so the browser draws no 3D itself and takes no GPU from the simulation.

- **Moving it.** Drag to orbit, use the wheel to zoom, and press **Reset view** to return to the scene's own view.
- **When it is drawn.** Only while the page asks for it: the pane asks every second, and the simulation stops
  drawing it 3 s after the last request.
- **Its cost.** On the development PC, 30 s recordings of the robot's three cameras at 15 Hz kept 15 Hz with at most
  113 ms between frames, with nothing watching, with every camera and the overview watched, and with a headset's
  depth asked for ([timing records](../simulation/MINERVA_TASK_SCENE.md#keeping-real-time-again-2026-12-08)).

**The head without a headset.** With the task set up, the simulated head looks at the place on the table the
workcell's own head camera looks at, from the session's start. The **Head** card's **Pan** and **Tilt** sliders turn
its neck while the arms are engaged (T), and **Look at the table** takes it back. A headset takes over while it is on;
after it, the head goes back to where it was aimed. The real head without a headset goes to its zero, as before.

### The headset with the simulation

A Quest drives the simulated arms the way it drives the robot's ([Head and headset](../operator/HELM_MANUAL.md#head-and-headset)):
start a session from the headset's page, and grab and drag the arms with the controllers. Its wrist pictures and
mirror are the simulated cameras. Turning the headset turns the simulated neck, and the head camera on it with it
(the virtual head follows the headset as the real one does). The 3D picture is the simulated head camera's depth,
held where the head saw it in the room, as on the robot. The remote
video link (WebRTC) stays off in simulation. The headset's page (`/xr`) needs a secure page, which the Quest gets one
of two ways:

- **USB cable (recommended).** Helm stays on this PC's loopback, and nobody else can reach it. On the PC run
  `adb reverse tcp:8760 tcp:8760`, then open `http://localhost:8760/xr` in the Quest's browser. A page on `localhost`
  counts as secure.
- **Wi-Fi.** Start Helm with `--host <this PC's LAN address> --access <access file> --tls-cert <cert> --tls-key <key>`
  and open `https://<that address>:8760/xr`, then log in and take control, as on the robot. The certificate can be a
  self-signed one (`python/web/cert.py`); the Quest asks once to trust it.

The gate's tests cover logging in, taking control and the headset dragging the simulated arms. Neither way has been
tried on a Quest against the simulation.

### Replaying simulated and generated runs

Helm's **Replay** tab lists the simulation's own recordings (`<runs>/minerva-production-01-sim/sim-<UTC>/`) and any
folder given with `--episodes` (repeat it for more): a folder of sessions such as a copy of the robot's `live-<UTC>`
folders, or a generated run's own folder (`python -m robot_platform.evaluation generate --out <folder>`). Each
session's heading says where it came from: **Simulated in Helm**, **Generated**, or nothing for the robot's. Keep and
Discard write their line beside the episode, as on the robot.

```powershell
.venv-dev/Scripts/python.exe -m robot_platform helm --profile config/devices/minerva-joint-calibration.json --teleop config/devices/minerva-teleop-direct.json --sim --episodes build/generated/bench-v1
```

**Replay on simulated Minerva** drives the simulated arms with the chosen episode, as [Replay on the
arms](../operator/LIVE_REPLAY.md) drives the robot's. Two folders of one name (two generated runs both called
`bench-v1`, say) are refused, because an episode's name would not say which it is: rename one. With the task set up
first, a replay runs in the task scene, with the live cameras and the overview; it needs no leaders.

A simulated episode is replayed in the scene it was recorded in: its table and bucket, its cube where its first frame
had it, and its grippers. The cube goes back there each time playback starts from the first frame, not after a pause.
A generated episode's grippers stall on the cube, as they did when it was recorded; everywhere else in `helm --sim`
they close as far as they are told, through the cube, and throw it. Helm's joint table and 3D model still show the
gripper closing all the way: only the scene feels the cube. A robot's recording does not say where its cube was, so it
is replayed in the scene as it is, and Helm says so.

A finished replay ends with the arms wherever the episode left them, often over or in the bucket. Engaging again takes
them straight to the first frame from there, and may pass through the bucket. Nothing stops that in simulation, and the
robot would take the same path.

**Policy mode** runs against the simulation too: a policy reads the simulated cameras the robot's way, and its rollout
records with each frame labelled `policy` or `correction` ([Policy mode, in
simulation](../operator/POLICY_MODE.md#in-simulation)). A headset session is not recorded, as on the robot.

### What it does

Helm derives the receiver for the simulation exactly as it does for the real arms: limits, gains, feed-forward and
lifecycle are the production ones, and the real Rust receiver runs it, ticking every 2.5 ms. Only what the receiver
drives differs: an `ArmPlant` per arm instead of motors.

Every joint's plant takes its values from measurement, in this order:

1. **Fitted on real teleop.** `config/devices/simulation/minerva-production-01-actuators.json` holds inertia, friction,
   damping, the drive's command delay and a gravity scale per motor, fitted from recorded sessions (see
   [SIM2REAL.md](../simulation/SIM2REAL.md), "Into the simulator"). The file binds each entry to the motor it was fitted
   on by UID and firmware, so it applies only to those motors. The session's `simulation` event records the file (path
   and sha256) and which motors took it.
2. **The Tune sweep.** A joint the file does not cover (both grippers, or a motor that does not match) carries the
   inertia, friction and gravity slices its Tune sweep measured.
3. **Rehearsal nominals.** Where a sweep measured none, the joint takes a rough value from the rehearsal tests
   (`NOMINAL` in `simulation/minerva_sim.py`, not measured), and the session's `events.jsonl` lists which joints. With
   the actuator file only the grippers are fully nominal; without it, left J1 and both grippers are, and right J1 and
   J3-J6 have nominal inertia.

Gearbox damping makes up a 0.6 damping ratio where the sweep's gains fall short of it; the fitted damping replaces
that where the file applies. The arm joints hold at the gains and on the day they were recorded.

### How it differs from the robot

- **It is the receiver and the operator loop on measured joints, not a physics scene.** The task scene adds a table,
  bucket and a cube with contact, but contact does not load the arms or change a motor's response, the joints do not
  load each other beyond their measured gravity, and the grippers' values are nominal (calibrating them needs objects
  to grasp).
- There is no CAN, no motor faults from real hardware, and no UPS. The cameras are the task scene's rendered ones, not
  the Jetson's.
- Timing differs: the loop runs on this PC, where Windows' 15.6 ms clock and scheduling can move the cycle. Helm's loop
  process sets its own scheduling, which a run without it showed to matter (two of three runs expired a command).
- The Teleop tab's Live receiver choices are hidden.
- The directions come from Helm's runs folder. For a joint it has not confirmed, `helm --sim` takes
  `minerva-production-01`'s documented one (right J1, J3 and J4 reversed:
  `evaluation.plants.documented_directions`, which the generator uses too) and says so when it starts. Nothing of it is
  saved, because a real robot's Helm reads the same folder. A folder seeded from
  `docs/devices/MINERVA_ARM_DIRECTIONS_20260924.json` alone counts only both J1s as confirmed, so it is right too.

### Where runs are written

`--runs` (default `calibration_runs`, git-ignored) holds Helm's state. A simulated session records every tick
(`samples.f32`) and its events under `<runs>/minerva-production-01-sim/sim-<UTC>/`, the way a live session records.
A task scene's episodes record what the robot's capture records: its three cameras at 15 Hz (the capture profile's
roles and rate, `--capture-profile` or the robot's own), the 16 axes and, with the neck, the head. More in
[MINERVA_TASK_SCENE.md](../simulation/MINERVA_TASK_SCENE.md).

## Other ways to look at Minerva

**The model viewer** shows the robot's model and jogs its joints. It commands no motor.

```powershell
.venv-dev/Scripts/python.exe -m robot_platform view --robot minerva
```

`view` takes `--robot`, `--model <model.json>` or `--urdf <file>`, and `--port`. See
[MODEL_VIEWER.md](../simulation/MODEL_VIEWER.md); it is also how a new robot's model is checked.

**The headless simulator** runs a robot's receiver against a loopback simulation, with scenarios for the failures
(`feedback-loss`, `frozen-feedback`, `malformed-feedback`, `camera-loss`, `emergency-stop`):

```powershell
.venv-dev/Scripts/python.exe -m robot_platform sim run --robot minerva --output simulation_runs/minerva-001
```

`--output` must not exist yet; `--duration` is in seconds (0 runs until Ctrl-C), `--seed` fixes the noise,
`--no-cameras` leaves the camera stream out. How the run's settings, freshness checks and evidence work is in
[SIMULATION_IMPLEMENTATION.md](../simulation/SIMULATION_IMPLEMENTATION.md).

## Further reading

- [MuJoCo plant and receiver](../simulation/MUJOCO.md) and [Minerva's MJCF](../simulation/MINERVA_MJCF.md)
- [Simulation against the real robot](../simulation/SIM2REAL.md): how the fitted values were found and how far to trust
  them
- [Policy evaluation](../simulation/MINERVA_EVAL.md): N-trial closed-loop runs in simulation or on the robot
- The generation line (`docs/simulation/SIM_*.md`): scripted demonstrators, randomised layouts, sim data for training

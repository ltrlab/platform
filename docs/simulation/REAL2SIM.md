# From the real workcell to the simulated one

**Status (2026-12-12): built and tested offline. One real iPhone capture has been read, imported without tags and
trained into a splat ([the first real scan](#the-first-real-scan)); none has yet been placed on the table's tags, and
nothing here has run on a real recording or the robot.**

The simulator's workcell is a hand-measured file ([SIM_WORKCELL.md](SIM_WORKCELL.md)), several of whose values are
still placeholders, and its cameras show MuJoCo's flat colours in front of a painted room. This page is how the real
workcell gets into it: measured values first, then the room's look from a phone scan, then checks that the result
behaves and ranks policies as the robot does. Code: `src/robot_platform/real2sim/`; every step is
`python -m robot_platform.real2sim <step>`, and every step takes `--workcell` (default: Minerva's file).

## Where it fits

The live run follows the order others have shown works ([the order](../operator/LIVE_POLICY_RUN.md#the-order)): about
100 real demonstrations at one fixed table, then rounds of corrections, and only then variety, simulation and RL. The
research behind this page (scanned twins in PolaRiS, DISCOVERSE, Re3Sim, YUBI-Real2Sim and others) gives each part of
it a place in that order:

| Stage | When | What it is for |
| --- | --- | --- |
| [Measure](#measure) | Beside the first ~100 demonstrations | The placeholders filled from the bench and the arm itself; a scan as a third check |
| [Replay](#replay) | Once there are recordings | The cheapest test of the simulator's physics: do the real demonstrations still work in it? |
| [Render](#render) | First correction round | The real room behind the simulator's robot, cube and box, in every camera |
| [Rank](#rank) | Every correction round | Whether the simulator orders policies as the robot does, from tries made anyway |
| [Co-train](#co-train) | After the corrections, with variety | Simulated demonstrations mixed into a real dataset |

A phone scan is a camera's view of the room, not a measurement of what the robot touches. iPhone LiDAR is good to about
a centimetre, and reads black and shiny surfaces worst; the table is both. The table, box and cube stay measured
primitives in the physics, whatever the scan shows.

## Measure

**Bench values.** Calipers on the blocks (the head camera suggests they are not all 38.1 mm cubes) and on the box's
walls, a kitchen scale for a block's mass, a tilt test for friction:

```powershell
python -m robot_platform.real2sim measure set cube.mass 0.0312 --source "kitchen scale 2026-12-12: 31.2 g"
python -m robot_platform.real2sim measure tilt 31.8
python -m robot_platform.real2sim measure set cube.friction "[0.62, 0.005, 0.0001]" --source "tilt test 31.8 deg on the finger pad"
```

A value is written with where it came from. A value measured already is only replaced with `--replace`, and what it
replaced goes to `<workcell>.history.jsonl` beside the file. A value the workcell cannot take is refused and the file
left as it was.

**The table's place, from the arm.** The most consequential placeholder is where the tag rectangle stands relative to
the robot (`fiducials.rectangle.robot_offsets`, `yaw_deg`): every simulated picture and cube start rests on it.
Record a short session in Helm in which one arm's fingertip touches the centres of three or more tags, holding still a
second on each, then:

```powershell
python -m robot_platform.real2sim touchoff <recording.hdf5> --tags 0,1,2,3 --side left --write
```

It finds the holds at the table, poses the simulator's model at those joints, and fits the rectangle's place and the
table top's height to the tags' calipered centres. It reports each touch's miss. A place that would put the tags off
the table is refused. The table's height, measured already, is kept unless `--replace`. The fit is only as good as the
arms' joint zeros and the fingertip's model: compare it with the head camera's own estimate.

**A scan as a third check.** See [Capture](#capture); then:

```powershell
python -m robot_platform.real2sim check <scene> --out check.json
```

It reads the table top's outline, the floor's depth below it, and where the robot's torso stands relative to the tags
(the simulator's torso fitted to the scan, as GSWorld places a scan by its robot), each beside the workcell's value.
It writes nothing into the file.

## Replay

```powershell
python -m robot_platform.real2sim replay <recordings...> --out replay
```

Each kept demonstration's commands, played open-loop in the simulator from its first measured pose. The cube starts
where its first head picture shows the block: the warm wood against the black table, cast onto the plane of its top
face through the recorded head pose, its side faces trimmed by the block's known size, its turn from its edges. Where
the block cannot be seen, `--cube <recording>=x,y,yaw` gives it; nothing is guessed. On the robot every kept
demonstration put the cube in the box; a simulator whose physics is right does about as often. Where it does not,
the fault is the simulator's (friction, the grippers' force, the block, the table's place), and the replay is what to
fit them against, as SIMPLER fitted its arms to logged trajectories. `replay/replay.json` holds each outcome.

## Capture

With the cube and box off the table, the tags in place and the room lit as for the robot's runs:

1. Install **Stray Scanner** on the iPhone (an iPhone with LiDAR). It records the colour video, the LiDAR depth with
   its confidence, and each frame's pose and lens. A finished-mesh app gives less: the importer needs the raw frames.
2. Move slowly for 2 to 5 minutes around the table and at several heights, the wrist cameras' height and distance
   among them, keeping each tag in view from several places.
3. Copy the capture's folder to this PC, then:

```powershell
python -m robot_platform.real2sim import <capture folder> --out <scene>
```

The importer keeps a frame each time the phone moved 5 cm or turned 5 degrees (at most 400), leaves out blurred ones,
finds the table's tags, triangulates their corners from the phone's own poses, and fits the one similarity (turn,
shift and scale) that puts them on their calipered places in the tag rectangle. The capture's camera axes are not
documented: its corners are triangulated both ways and the one that fits is used, or the capture refused. It reports
each tag's error and each tag's when left out, the phone's scale against the tags, and how its LiDAR agrees with them;
a fit worse than 10 mm is refused. The scene is written in the tags' rectangle, not the robot's frame, so it stays
right when the rectangle's place is measured.

**A room without the tags** (before its table is set up) can be imported with `--no-tags`. It is not placed: it stays
in the phone's own world, turned upright (ARKit's world is level), in the phone's own metres. Its camera axes are told
by carrying each kept picture onto the next by its LiDAR depth under either axes: under the right ones the pictures
agree several times better. A splat trained from it can be compared with the phone's pictures (`views`), but `clean`,
`check`, `preview` and the evaluator refuse it, since where it stands relative to the robot is not known.

What a real iPhone capture showed (Stray Scanner, 2026-12-12): its poses are in OpenCV's camera axes; its HEVC video
hides its first frame (pts -1, behind an edit list), so the picture shown at pts p is odometry row p + 1 and row 0 has
none (the pictures' motion between frames fits the rows' turns best at that offset); and FFmpeg's default slice threads
stall decoding it, so the reader uses frame threads.

## Render

```powershell
python -m robot_platform.real2sim train <scene> room-raw.ply
python -m robot_platform.real2sim clean room-raw.ply --out room.ply
python -m robot_platform.real2sim preview room.ply --out preview.png
```

`train` runs [the splat trainer](../../scripts/splat/train_head_scene.py) in this PC's WSL (gsplat), or directly on
Linux. It trains on all but every eighth frame and scores those with gsplat. `views <map> <scene> --out views.png` draws
them again with the renderer the simulator uses (base colour only) beside the phone's pictures, with each one's PSNR:
what the simulator's cameras would get. `--also <scene>` adds another capture in the same world. `clean` removes what
stands where the robot does (a box around it: where the robot stands relative to the tags is itself still a
placeholder), anything over the table top (only MuJoCo's box and cube belong there), and faint or huge Gaussians.
`preview` draws the three cameras with MuJoCo's room and with the scan.

In the simulator the splat draws the room, the table top included; MuJoCo draws the robot, cube and box, and keeps its
table, floor and table tags in the physics but out of the pictures. Each pixel shows whichever is nearer. The renderer
is 3D Gaussian Splatting's, in 16-pixel tiles, on numpy or on the GPU through torch; colour is the zeroth harmonic.

**To look round it in The Kitchen**, export it as a compact `.splat` and add it to the lab as a room scan:

```powershell
python -m robot_platform.real2sim export room-raw.ply --out room.splat
```

writes the most visible Gaussians first, 32 bytes each, up to 44 MB (`--max-mb`; The Kitchen keeps a scan of at most
45 MB). An unplaced scan is moved so that its floor is at z = 0 and its middle over the origin; a placed one keeps the
tags' rectangle. Then, in The Kitchen: Labs, the lab, **Add a room scan**, the `.splat` as its file, and where its
origin is in the lab (x, y and a turn about z). The 3D lab draws it as the room, in its VR view too, and **Room scan**
switches back to the room as drawn (The Kitchen's docs/LAB-3D.md). Helm's headset draws the same format. The first
real scan's 2.0 million Gaussians cut to 1.4 million (44 MB) scored 22.4 dB on the four held-out views, against 22.7
for the whole splat.

```powershell
python -m robot_platform.real2sim colours <recordings...> --backdrop room.ply --out colours.json
python -m robot_platform.evaluation run --policy <policy> --workcell <file> --backdrop room.ply --colours colours.json
```

`colours` fits an affine colour map per camera, from the simulator posed at a recording's first rows to the real
pictures. `run` and `generate` take `--backdrop` and `--colours`; a backdrop is the one fixed table, and is refused on
`--randomize` layouts.

## Rank

Score the same policies in the simulator (`--backdrop`, the fixed table) and log their tries on the robot
([real-robot trials](MINERVA_EVAL.md#real-robot-trials)), then:

```powershell
python -m robot_platform.real2sim rank --pair <sim report> <robot report> --pair ...
```

It reports each policy's two rates with their Clopper-Pearson intervals, Pearson's r between them, and SIMPLER's mean
maximum rank violation. The simulator is trusted to rank when at least 5 policies of different quality give r of 0.8 or
more (our threshold: PolaRiS's worst environment reached 0.81). Its rates are never trusted: a bimanual MuJoCo twin
kept 8 of 9 real rankings and missed the rates by 31 points on average. When it is not trusted, look at the replay,
the colour fit, and floaters near the handoff, in that order.

## Co-train

```powershell
python scripts/training_pc/train_policy.py new real-2 --robot --co-train handoff-fixed --sim-share 0.5
```

The robot project's dataset then holds its own kept recordings and an even pick of the simulation project's, as many
as make `--sim-share` of the whole. Both are linked into one evidence folder (`mixes/`), each under its own session's
name, so a dataset's provenance says which is which. Published gains from mixing fall as real data grows (large at
10 to 50 demonstrations, about none at 150), and no ACT result at about 100 is published: keep the real-only policy as
the baseline, and try more than one share.

## Rehearse without a phone

```powershell
python scripts/real2sim/rehearse_capture.py <capture>
python -m robot_platform.real2sim import <capture> --out <scene>
```

renders the simulated workcell from a phone's path around the table and writes it as Stray Scanner does (with ARKit's
camera axes, where the real app's turned out to be OpenCV's: `import` tells them apart either way), its phone world
turned, moved and 1.2 % out of scale, with the truth beside it (`truth.json`). On 2026-12-12 (120 frames, the
real tag detector): placed on all six tags at 0.5 mm RMS, the phone's scale found as 1.0120, within 0.6 mm of the truth;
`check` read the table's centre within 0.2 mm, its size within 0.5 mm, the floor 4 mm off, and the robot's place
relative to the tags within 0.4 mm and 0.13 degrees. A real phone adds what a renderer does not: blur, drift, LiDAR
on black.

## The first real scan

On 2026-12-12 a 44-second Stray Scanner capture of the room Minerva now stands in (an iPhone 17 Pro; 2,660 rows,
1920 x 1440 HEVC at 60 Hz) went through every step that does not need the tags. The room had no table or tags yet, so
it was imported with `--no-tags`:

- Read: 2,659 pictures (row 0 has none); 331 frames kept for moving 5 cm or turning 5 degrees, 75 of them too blurred,
  256 used.
- Camera axes: OpenCV's. The depth carried each picture onto the next 3.7 times better under them than under ARKit's
  (254 pairs); the same rule finds the rehearsal capture's ARKit axes 5.5 times better than OpenCV's.
- Upright and to scale: its LiDAR points put the floor in one band 0.21 degrees from level, the ceiling 2.59 m above
  it, and the phone 1.26 to 1.77 m above the floor.
- Splat: 7,000 steps in 9 minutes on the RTX 3080, 2.0 million Gaussians. Its 32 held-out frames score 24.7 dB PSNR
  with gsplat (every harmonic); `views` drew four of them at 22.7 dB with the simulator's renderer (base colour only),
  and 21.3 dB on the one where gsplat with base colour alone also gives 21.3. Plain white walls come out blotchy and
  the far doorways soft: a longer capture, slower, at more heights, fills them in.
- It found two faults the synthetic tests had not: the video reader's (above), and the renderer's, which smeared
  Gaussians beside the camera and out of view across the whole picture (11 dB) until it clamped the projection's
  direction to the view as gsplat does.

Not done with it: placing it, `check`, `clean`, and the simulator's cameras with it behind the robot. A capture with
the tags in view, once the table is in, does those.

## What is not verified

- A real capture placed on the tags: [the first real scan](#the-first-real-scan) had none in view. Its reading,
  camera axes, splat and renderer are verified; the tag detector has seen only the simulator's pictures.
- A touch-off, a replay or a colour fit on a real recording.
- Whether the simulator ranks policies as the robot does: that is what `rank` is for.

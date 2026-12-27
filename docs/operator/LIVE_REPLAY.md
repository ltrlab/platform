# Replay on the arms

A recorded demonstration can drive the arms. Live replay shows whether a demonstration is reproducible on the robot
(repeatability, calibration drift) before it trains anything, and it is the first source of targets other than the leaders;
[policy mode](POLICY_MODE.md) is the same thing with a model in place of the episode.

**Status.** Rehearsed in `helm --sim` on the real Rust receiver (guarded and direct profiles), tested offline, and run
live on Minerva (2026-12-21: 2 h and 4 h left-arm replay soaks and a 36 min both-arms replay run; see
[Status](../STATUS.md)). Keep live replays of new episodes attended, starting at 0.5x with a kept demonstration recorded
safely. Safety: [Safety](SAFETY.md).

## Using it

In Helm's **Replay** tab, choose a complete episode. In **ON THE ARMS**, pick a loop if wanted and press **Play on Minerva**
(Live: **Play LIVE on Minerva**, after the confirmation that the arms hang in the reference pose and the foot switch is in
reach). That one press starts the session on the receiver chosen in Teleop, and Helm itself steps **Idle (I)**, **Enable (E)**
and **Engage (T)** (aligning the arms to the frame at the alignment speed), each once the state before it has held 0.4 s, then
plays. The tab stays on Replay. The speed starts at the one shown under the cameras, at most 1x.

While the arms play the episode shown, the controls under the cameras are the arms' (the bar is outlined):

- **Play / Pause** (Space): Pause stops the episode's clock and the arms hold the frame; Play plays on.
- **Speed**: 0.1x to 1x, changed as it plays.
- **Scrubber, timeline, arrow keys, Home and End**: the arms pause and hold, then move to the frame at the alignment speed
  (Hold, then Engage, as an operator would); while you drag, they follow where you hold it, at most every 150 ms.
- **Play this on the arms**: with another episode chosen, the running replay switches to it. The episode is read in its own
  process, off the loop's CPUs; the arms go on as they are meanwhile, then hold and align to its first frame.
- **Loop**: *Once*, *Loop this episode* (at the end the arms hold, align back to the first frame and play again), or *Loop
  this session's episodes* (each complete episode of that session in the order recorded, round again). The box counts the
  rounds. A list's episodes (up to 64) are read ahead in one process of their own: started on a list, the session reads
  them before it powers the arms (a second or two of "loading the playlist"); chosen while the arms play, they are read
  then, once. At each episode's end the next comes from memory, with nothing started or read while the arms move: in the
  replay soaks of 2026-12-21 every stall of the arms' receiver came within 0.25 s of an episode's end, while the next
  one's reading process ran.
- **Return (X)**, **Disable (H)** and **Stop session** are in the box; the Teleop keys, the pedals and the foot switch work
  as ever. Any key of yours ends the one press's own steps.

Nothing is recorded: task recording is refused because a replayed demonstration is not a human demonstration. Helm refuses to
start unless the episode is complete and its joints cover the receiver's. After a fault the arms are held and nothing plays
until a new session; live, after Disable a new session is needed too.

## What it does

- The source (`EpisodeSource` in `src/robot_platform/teleop/episode_source.py`) uses the episode's recorded commands (`qcmd`,
  receiver motor radians) as the loop's target in place of the mapped leaders. It reads the joints by name in the receiver's order
  and refuses an episode missing any.
- The playback clock runs only while the lifecycle follows (TELEOP) and the replay is not paused. The position between recorded
  frames is interpolated linearly, never extrapolated. Hold (T) stops the clock too.
- At the end, the last frame holds and the loop disengages to HOLD at that pose; Engage or Play again rewinds to the first
  frame, aligning back to it first. With a loop, Helm does that itself.
- Replay's controls reach the loop as `POST /api/helm/teleop/replay` (`helm/server_routes_teleop.py`, handled by
  `TeleopCore.replay_control` in `helm/teleop_recording.py`). No move skips the
  lifecycle: a jump in the episode (a seek, another episode, a loop's next turn) while the arms follow is a Hold, then an
  Engage, so the arms reach the new frame at the alignment speed. Every target passes through the lifecycle (alignment speed,
  joint speed caps), the receiver's limits and the profile's collision mode (off in production), as a leader target does.
  H, X, the pedals and the foot switch are unchanged. The source never invents a pose.
- The episode is read from `~/minerva/evidence` by Replay's own name check. A session that replays binds no leader link.
  With the loop on this PC, it is read from Helm's local folders instead: `--episodes`, and in `helm --sim` the
  simulation's own recordings too, where the button reads **Play on simulated Minerva**
  ([SIMULATE.md](../getting-started/SIMULATE.md#replaying-simulated-and-generated-runs)). Generated runs replay there
  the same way, and a simulated episode's cube starts where its recording had it.

## Rehearsal result (simulation)

On a recorded 64.5 s right-arm demonstration in `helm --sim` with the real receiver: at 1x on the guarded profile, Engage aligned
to frame 0 and the replay ran to its end; the receiver's commands matched the recorded `qcmd` within 2.2 mrad on every arm joint,
and the simulated arm tracked them within 0.049 rad (the simulated gripper lagged up to 2 rad, a known simulator artifact). At
0.5x the playback rate measured 0.503. Rehearse in the simulator before a first live run.

One thing to watch: the rehearsal started on unconfirmed joint directions without a word, which draws mirrored joints in the
simulator; the robot's own confirmed directions file does not have this problem, and Check fails unconfirmed directions.

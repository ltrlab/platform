# An AI agent at the controls (Helm's MCP endpoint)

Helm has an endpoint an AI agent can use, through the Model Context Protocol (MCP), to read Minerva and drive her
arms, grippers and head. It is not the main way to drive Minerva: the leaders, the headset and policies are. It is for
trying things and for collecting data with an agent at the controls while the operator stands beside the robot.

Code: `src/robot_platform/helm/agent.py` (the endpoint and desk), `src/robot_platform/helm/agent_planner.py` (planner,
collision and range checks, grant, tool schemas), `src/robot_platform/teleop/agent_source.py` (what the control loop
follows), `src/robot_platform/helm/agent_bridge.py` (the stdio bridge an MCP client starts).

## Who can connect

- Helm serves the endpoint at `/mcp` when it starts with `--agent-token FILE`. Helm on Minerva always does
  (`ops/helm_service.py`): the file is `~/minerva/helm-agent-token`, readable by Helm's own user only, and it holds a
  new token each time Helm starts.
- Helm answers only a process on the same computer (the request comes from loopback) that shows that token. The
  login and the device in control are not involved, and nothing is opened to the network.
- So an agent on another computer reaches Minerva the way a deploy does: over SSH with the robot's key. The MCP client
  starts the bridge on the robot over SSH and speaks MCP on its standard input and output.

To give Claude Code on the operator PC the tools (the key and address are the ones deploys use):

```
claude mcp add minerva -- ssh -i ~/.ssh/minerva_deploy ltr@minerva.local "cd ~/minerva/current && PYTHONPATH=src exec python3 -m robot_platform.helm.agent_bridge"
```

For `helm --sim` on this PC, point the bridge at that Helm's port and token file:

```
python -m robot_platform helm --profile config/devices/minerva-joint-calibration.json --teleop config/devices/minerva-teleop-direct.json --sim --agent-token runs/helm-agent-token
python -m robot_platform.helm.agent_bridge --url http://127.0.0.1:8760/mcp --token-file runs/helm-agent-token call status
```

`agent_bridge call TOOL '{"json": "arguments"}'` runs one tool and prints its answer (`--save DIR` keeps camera
pictures): for scripts, and for checking the endpoint by hand.

## What the agent may do

| When | Tools |
| --- | --- |
| Always | `status` (the session, each arm's joints, limits, gripper and hand position, the move, the head, the recording) and `camera` (a picture from `head`, `left_wrist` or `right_wrist`) |
| In an agent session, once enabled | `engage` (from Hold only), `move_arms` (joint angles or deltas, gripper openings, or the named poses `ready` and `reference`), `move_hand` (the tool point by up to 15 cm in the base frame), `follow_path` (joint waypoints as one move, without stopping at them), `grip`, `stop_move`, `look` (pan and tilt), `hold`, `return_to_reference` (X), `record` (start or stop; with stop, the attempt's outcome) |
| In simulation; on the robot with the operator's grant | `start_session` (in simulation after setting up the task scene; on the robot Live on both arms) and `power_on` (Idle, then Enable) |
| On the robot with the operator's grant, no session running | `return_arm`: Return to reference (`helm/arm_return.py`) for an arm a start refused as off its reference: it connects to read the arm, refuses stale readings or ones outside the swept range, returns it slowly and leaves it disabled, hanging |
| Any time | `stop_session`: the arms are lowered first, as for any device |

On the robot, who starts the session and powers the motors is the operator's choice:

- **Without the grant** (the default) the operator does: Teleop, input **Agent**, Live, Both; Start and confirm the live
  session as usual; Idle (I), then Enable (E). The agent then engages and drives; Engage aligns to where the arms are, so
  it moves nothing.
- **With the grant** the agent does it all itself: `start_session`, `power_on`, `engage`. The operator switches it on in
  the Agent card (Teleop, input Agent: "Let the agent start live sessions and enable the motors"), from the device in
  control, after a confirmation that stands for the live session's: keep the foot switch in reach of someone watching
  Minerva whenever it is on. Each session the agent starts checks first, as any live start does, that both arms hang
  still in their reference pose. The grant is saved with the operator's files on Minerva (`agent-grant.json`) and holds
  across restarts until switched off; switching it off is a stop, open to any logged-in device.
- **A session the agent started is stopped** (the arms lowered first, then disabled) if the agent calls nothing for
  5 minutes (`IDLE_STOP_S`). A session the operator started is never stopped for the agent's silence.

Hold (T), Return (X), Disable (H), pedal B and the foot switch stay the operator's throughout. The agent never presses
Disable.

The base frame is Minerva's: +x toward her left, -y ahead, +z up, in metres. `look` pans to her left with a positive
pan and looks up with a positive tilt.

## What every move passes

Before a move reaches the loop, Helm checks it (`AgentPlanner.check`):

- each goal inside its joint's usable range (the saved limits less their reserve); for grippers,
  `GRIPPER_OPEN_RESERVE = 0.07` stops `opening = 1.0` 7% short of the swept open stop to prevent stall and heating;
- no arm joint turned more than 1.2 rad in one move, except to a named pose; big swings go in steps, each checked;
- timed at the agent's speed: an arm joint's peak speed at most half its receiver cap and never over 0.4 rad/s, a
  gripper at half its own cap, on a minimum-jerk path;
- the path, sampled every 0.02 rad, kept 10 mm clear between the collision model's keep-out shapes of one arm and the
  other, and between the forearm, wrist and gripper and the mast and head. Pairs already that close where the move
  starts may come at most 2 mm closer. Links joined by one joint are left out, and so are the shoulder and upper arm
  against the mast they turn beside: their keep-out shapes sit a few millimetres from it wherever the arm is, and
  their swept limits keep them off it;
- `move_hand`: the joints that put the tool point there are solved from where the arm is (the headset's solver,
  `teleop/arm_ik.py`), and refused if the hand would land more than 3 mm short.
- `follow_path`: one or both arms through a list of joint waypoints as one move. The arms do not stop at the
  waypoints: straight joint lines between them, and one speed profile over the whole path that rises over 0.8 s,
  cruises with the slowest joint at its agent speed, and falls over 0.8 s. A joint turns at most 0.3 rad between
  waypoints (a path is given finely), a path has at most 600 waypoints and takes at most 90 s. It is checked along
  its whole length as a move is, and the clearance is held against where the path starts.

The loop then checks the range and the speed again (`AgentSource.command`), and everything goes through the lifecycle
and the receiver as any target does.

What the checks do not see: **the table, the objects on it and anything else around the robot are not in the
collision model.** The agent looks through the cameras before it moves near them. On Minerva's direct profile the
receiver checks no collisions of its own, so these checks are the only ones.

## Recording

An agent session records like any Live both arms session: Record from the agent (`record`) or from the page. Every
frame's `authority` is `agent` (docs/data/EPISODE_FORMAT.md). The LeRobot export refuses agent-driven episodes by
default: they are never mixed in as human demonstrations. To opt them in explicitly, pass `--include-agent-outcomes`,
which exports only episodes logged with `"outcome": "success"` in `agent-episodes.jsonl`. Otherwise such episodes are
for trying things, checking the pipeline and the cameras, and measuring how the arms follow their commands.

`record` with `stop` takes how the agent says the attempt went: `outcome` (`success` or `failure`) and a `note`. It is
written as one line of `agent-episodes.jsonl` in the session's evidence folder, beside `episodes/`: the episode's file
name, the outcome, the note, the frame count and the task. The outcome is the agent's own judgement (from the cameras,
say), not a measurement.

## What this has been checked on

- Unit tests: `tests/unit/test_agent_source.py`, `tests/unit/test_helm_agent.py` (the endpoint, its token and
  loopback gate, the login gate leaving `/mcp` to the token, the bridge).
- The actual Rust receiver (virtual): `tests/contract/test_agent_mode.py` (engage from Hold only, a checked move to the
  ready pose, the hands brought together refused, the agent's Hold and look).
- `helm --sim` end to end through the bridge: start, power on, engage, the ready pose, a hand move, the grippers, the
  head and a recorded episode whose frames say `agent`.
- Live robot trials (2026-12-22 to 2026-12-23): 174 pick-and-place episodes recorded on Minerva through the MCP
  endpoint (see [Status](../STATUS.md)).

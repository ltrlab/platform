"""Helm's MCP endpoint: an AI agent reads Minerva and drives her arms, grippers and head through Helm.

The agent speaks the Model Context Protocol (MCP, streamable HTTP: JSON-RPC 2.0 by POST to /mcp, a JSON answer each)
to the Helm it runs beside. It is not the main way to drive Minerva: it is for trying things and collecting data
with an agent at the controls, the operator beside the robot.

Who may connect: a process on the computer Helm runs on (the request comes from loopback) that shows the agent token
Helm wrote at its start (`--agent-token FILE`, readable by Helm's own user only; a new one each start). On Minerva that
is a process run over SSH with the robot's key, such as the stdio bridge (helm.agent_bridge) an MCP client starts.
Nothing else is accepted, and the login and the device in control are not involved: the agent never holds Helm's
controls.

What it may do:
- Always: read the state (status) and the cameras (camera).
- In an agent session: Engage (from Hold only), move the arms and grippers (move_arms, move_hand, grip), stop a move,
  aim the head (look), Hold, Return (X: lower the arms to the reference), and record (record start/stop: frames
  labelled agent).
- Return an arm to its reference (return_arm: helm.arm_return), on the robot with the grant below.
- Start an agent session and Idle and Enable (start_session, power_on): in simulation always; on the robot once the
  operator has granted it in Helm (the Agent card's switch, saved on the robot until switched off: AgentGrant). Without
  the grant the operator starts the session and enables the motors. Never Disable (H): that is the operator's.
- Stopping a session is never refused (stop_session), as for any device. A session the agent started is stopped
  (the arms lowered first) if the agent calls nothing for IDLE_STOP_S.

Every move is checked here before it reaches the loop (AgentPlanner): each goal inside its joint's usable range, the
move timed under the agent's speed (teleop.agent_source), no joint asked to turn more than MAX_STEP_RAD at once, and
the path clear of the collision model's keep-out shapes (closer than CLEARANCE_M only where the arms already were).
The loop checks the range and speed again, then everything goes through the lifecycle and the receiver as any target
does. The operator's Hold, Return, Disable and the foot switch stay in charge.
"""

import asyncio
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import time

PROTOCOL_VERSIONS = ('2025-06-18', '2025-03-26', '2024-11-05')
SERVER_NAME = 'minerva-helm'
SESSION_IDLE_S = 12 * 3600.0
IDLE_STOP_S = 300.0  # A session the agent started, with no call from it this long, is stopped (the arms lowered first).
WATCH_S = 5.0
MAX_SESSIONS = 16
CLEARANCE_M = 0.01  # A move may not bring keep-out shapes closer than this, unless they started closer.
DEEPER_M = 0.002  # How much closer shapes that started inside the clearance may come.
# The pairs checked: one arm against the other, and an arm's forearm, wrist and gripper against the body (the mast, the
# head). Links joined by one joint sit inside each other's conservative keep-out shapes by design and are left out, as
# the receiver's own enforced check (scope inter_branch) leaves out its arm's neighbours; so are the shoulder and upper
# arm against the mast they turn beside (BODY_FROM_JOINT): their swept joint limits keep them off it, and their keep-out
# shapes sit a few millimetres from it wherever the arm hangs or reaches.
BODY_FROM_JOINT = 3
CHECKED_SCOPES = ('inter_branch', 'body')
PATH_STEP_RAD = 0.02  # The collision check's spacing along a move, at the joint that turns furthest.
MAX_STEP_RAD = 1.2  # The most one move turns a joint: big swings are made in steps, each checked.
MAX_HAND_STEP_M = 0.15  # The most one move_hand moves the tool point.
GRIPPER_OPEN_RESERVE = 0.07  # Reserve off swept open stop so opening=1.0 never stalls the jaw thermally.
HAND_TOLERANCE_M = 0.003  # move_hand's tool point must land within this of where it was asked.
WAIT_MARGIN_S = 3.0
SETTLE_S, SETTLED_RAD = (
    2.0,
    0.02,
)  # After a waited move: how long the arms may take to settle, and how close.  # A waited move that has not finished this long after its duration is reported unfinished.
CAMERA_WAIT_S = 6.0
CAMERA_LINGER_S = 60.0  # A camera subscription is kept this long after its last use, so the next is quick.
ARMS = ('left', 'right')
OUTCOMES = ('success', 'failure')  # How the agent says an attempt it recorded went (record stop).
NOTE_LENGTH = 500
OUTCOME_LOG = 'agent-episodes.jsonl'  # In the session's evidence folder, beside episodes/: one line an episode.
FRAME = (
    "Minerva's base frame, metres: +x toward her left, -y ahead (the way she faces), +z up; the hands' rotation is "
    'roll, pitch, yaw about x, y, z (radians).'
)
# Named poses for move_arms (CAD joints J1..J6, rad): the headset's ready pose (teleop.headset_source.READY: forearm
# forward, gripper level ahead; the hanging arm is singular, so hand moves start from here), and the reference the arms
# hang in.


class AgentError(ValueError):
    """A request the agent can fix: said back to it as a tool error, never a crash."""


# -- the token ------------------------------------------------------------------------------


def issue_token(path):
    """A new agent token, written to `path` for Helm's own user only; returns it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    temporary = path.with_name(path.name + '.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(token + '\n')
    os.replace(temporary, path)
    return token


LOOPBACK = ('127.0.0.1', '::1', '::ffff:127.0.0.1')


# -- checking moves ---------------------------------------------------------------------------


class AgentPlanner:
    """Moves checked against the receiver the agent session runs (`setup`: TeleopCore._agent_setup)."""

    def __init__(self, setup):
        self.setup = setup
        self.names = tuple(setup['names'])
        self.rows = {row['motor']: row for row in setup['report'] if row['motor'] in self.names}
        self.speeds = {name: float(value) for name, value in setup['speeds'].items()}
        by_cad = {row['cad_joint']: row for row in self.rows.values()}
        self.arms = {}
        for arm in ARMS:
            joints = [by_cad.get(f'{arm}_arm_j{n}') for n in range(1, 7)]
            if all(joints):
                self.arms[arm] = [row['motor'] for row in joints]
        # Keep full-open (opening=1.0) inside the jaw's mechanical open stop so the drive does not stall and heat up
        # at rest (2026-12-23: left gripper reads 0.07 rad short of swept max_rad and held 60 C until backed off).
        self.grippers = {}  # {arm: (motor, open, closed)}
        for arm in self.arms:
            row = self.rows.get(f'{arm}_gripper')
            if row is not None and row.get('opens') in (-1, 1):
                low, high = row['usable']
                opened, closed = (high, low) if row['opens'] > 0 else (low, high)
                opened = closed + (1.0 - GRIPPER_OPEN_RESERVE) * (opened - closed)
                self.grippers[arm] = (row['motor'], opened, closed)
        self._model = self._kinematics = self._backend = self._adjacent = None
        self._backend_error = None

    # Units: the receiver's motors (rad) against the model's CAD joints (rad): cad = scale * motor + offset.

    def cad(self, arm, motors):
        return [self.rows[m]['scale'] * motors[m] + self.rows[m]['offset'] for m in self.arms[arm]]

    def motors(self, arm, cad):
        return {m: (q - self.rows[m]['offset']) / self.rows[m]['scale'] for m, q in zip(self.arms[arm], cad)}

    def limits(self, arm):
        """[(low, high)] of each arm joint in CAD radians (the usable range)."""
        out = []
        for m in self.arms[arm]:
            row = self.rows[m]
            a, b = (row['scale'] * v + row['offset'] for v in row['usable'])
            out.append((min(a, b), max(a, b)))
        return out

    def opening(self, arm, motors):
        """The gripper's opening, 0 closed to 1 open, or None."""
        if arm not in self.grippers or self.grippers[arm][0] not in motors:
            return None
        motor, opened, closed = self.grippers[arm]
        return (motors[motor] - closed) / (opened - closed)

    def gripper(self, arm, opening):
        motor, opened, closed = self.grippers[arm]
        return motor, closed + opening * (opened - closed)

    # The model, built on first use (seconds): forward and inverse kinematics, and the keep-out shapes.

    def model(self):
        if self._model is None:
            from robot_platform.models import ModelProfile, UrdfModel

            self._model = UrdfModel(ModelProfile.load(self.setup['model']))
        return self._model

    def kinematics(self, arm):
        if self._kinematics is None:
            self._kinematics = {}
        if arm not in self._kinematics:
            from robot_platform.teleop.arm_ik import ArmKinematics

            joints = [f'{arm}_arm_j{n}' for n in range(1, 7)]
            self._kinematics[arm] = ArmKinematics(self.model(), arm, dict(zip(joints, self.limits(arm))))
        return self._kinematics[arm]

    def hand(self, arm, motors):
        """The tool point's position (m) and roll, pitch, yaw (rad) in the base frame."""
        from scipy.spatial.transform import Rotation

        pose = self.kinematics(arm).pose(self.cad(arm, motors))
        return [float(v) for v in pose[:3, 3]], [float(v) for v in Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')]

    def reach(self, arm, motors, delta):
        """The arm's CAD joints that move its tool point by `delta` (m, base frame), keeping its orientation."""
        import numpy as np

        kinematics = self.kinematics(arm)
        seed = self.cad(arm, motors)
        target = kinematics.pose(seed).copy()
        target[:3, 3] += np.asarray(delta, dtype=float)
        solution = kinematics.solve(target, seed, max_iterations=200)
        if solution.position_error_m > HAND_TOLERANCE_M:
            limit = f' ({", ".join(solution.at_limit)} at a limit)' if solution.at_limit else ''
            raise AgentError(
                f'The {arm} hand cannot get there: it stops {solution.position_error_m * 1000:.0f} mm short{limit}'
            )
        return list(solution.positions)

    def warm(self):
        """Load what checking a move needs: the model, each arm's kinematics and the collision model."""
        for arm in self.arms:
            self.kinematics(arm)
        try:
            self.backend()
        except AgentError:
            pass  # Said again at the first move, which it refuses.

    def backend(self):
        if self._backend is None and self._backend_error is None:
            try:
                from robot_platform.simulation.native_collision import NativeCollisionBackend
                from robot_platform.simulation.runtime_model import RuntimeCollisionModel

                self._backend = NativeCollisionBackend(
                    RuntimeCollisionModel(self.model().profile), geometry_mode='keepout'
                )
            except Exception as exc:  # noqa: BLE001 - said to the agent: no move goes unchecked
                self._backend_error = str(exc) or type(exc).__name__
        if self._backend is None:
            raise AgentError(f'The collision check is unavailable ({self._backend_error}): the arms cannot be moved')
        return self._backend

    def _near(self, motors):
        from robot_platform.control.guarded_config import to_cad

        cad = dict(self.setup.get('fixed') or {})
        cad.update(to_cad(self.setup['joint_map'], motors, self.setup.get('cad_limits')))
        if self._adjacent is None:
            self._adjacent = {frozenset((j['parent'], j['child'])) for j in self.model().joints}
            self._depth = self._arm_depths()
        near = {}
        for scope in CHECKED_SCOPES:
            result = self.backend().proximity(cad, threshold=CLEARANCE_M, scope=scope)
            for pair in result['near_pairs']:
                shapes = tuple(pair['shapes'])
                links = [shape.rsplit('/', 1)[0] for shape in shapes]
                if frozenset(links) in self._adjacent:
                    continue
                if scope == 'body' and max(self._depth.get(link, 0) for link in links) < BODY_FROM_JOINT:
                    continue
                near[shapes] = pair['distance_m']
        return near

    def _arm_depths(self):
        """{link: n} for every link an arm carries: n of the arm joint J<n> it turns with."""
        model = self.model()
        children = {}
        for joint in model.joints:
            children.setdefault(joint['parent'], []).append(joint)
        depth = {}
        for arm in ARMS:
            for n in range(1, 7):
                name = f'{arm}_arm_j{n}'
                if name not in model.by_name:
                    continue
                pending = [model.by_name[name]['child']]
                while pending:
                    link = pending.pop()
                    depth[link] = n
                    pending.extend(j['child'] for j in children.get(link, ()) if j['type'] == 'fixed')
        return depth

    def named(self, pose):
        """{motor: rad} of both arms at a named pose: 'ready' or 'reference'."""
        if pose == 'reference':
            reference = self.setup.get('reference') or {}
            return {m: float(reference[m]) for arm in self.arms for m in self.arms[arm] if m in reference}
        if pose == 'ready':
            from robot_platform.teleop.headset_source import READY

            goal = {}
            for arm in self.arms:
                goal.update(self.motors(arm, READY[arm]))
            return goal
        raise AgentError('A named pose is ready or reference')

    def check(self, start, goal, *, named=False):
        """Refuse a move from `start` to `goal` ({motor: rad}) that is out of range, turns a joint too far at once
        (except to a named pose), or brings keep-out shapes together along its path. Returns what was checked."""
        for name, value in goal.items():
            low, high = self.rows[name]['usable']
            if not low <= value <= high:
                raise AgentError(
                    f'{name} would leave its usable range ({value:.3f} rad, range {low:.3f} to {high:.3f})'
                )
        turns = {name: abs(goal[name] - start[name]) for name in goal}
        grippers = {motor for motor, _, _ in self.grippers.values()}
        far = (
            {}
            if named
            else {name: turn for name, turn in turns.items() if turn > MAX_STEP_RAD and name not in grippers}
        )
        if far:
            raise AgentError(
                f'Too far at once: {", ".join(f"{n} {t:.2f} rad" for n, t in far.items())}; one move turns a joint '
                f'at most {MAX_STEP_RAD:g} rad'
            )
        return self._clear(start, [goal])

    def check_path(self, start, points):
        """Refuse a path from `start` through `points` ([{motor: rad}], each naming the same motors) with a point out
        of range or a stretch that brings keep-out shapes together. The clearance is held against where the path
        starts, as a move's is, along every stretch of it. Returns what was checked."""
        for index, point in enumerate(points):
            for name, value in point.items():
                low, high = self.rows[name]['usable']
                if not low <= value <= high:
                    raise AgentError(
                        f'{name} would leave its usable range at point {index} ({value:.3f} rad, range {low:.3f} to '
                        f'{high:.3f})'
                    )
        return self._clear(start, points)

    def _clear(self, start, points):
        """The keep-out check along the straight joint lines from `start` through `points`, every PATH_STEP_RAD."""
        grippers = {motor for motor, _, _ in self.grippers.values()}
        before = self._near(start)
        touching = sorted(f'{a} / {b}' for (a, b), d in before.items() if d <= 0.0)
        closest, samples, last = None, 0, dict(start)
        for index, point in enumerate(points):
            turn = max((abs(point[name] - last[name]) for name in point if name not in grippers), default=0.0)
            steps = max(1, math.ceil(turn / PATH_STEP_RAD))
            for k in range(1, steps + 1):
                share = k / steps
                pose = dict(last)
                pose.update({name: last[name] + (point[name] - last[name]) * share for name in point})
                for shapes, distance in self._near(pose).items():
                    allowed = before[shapes] - DEEPER_M if shapes in before else CLEARANCE_M
                    if distance < allowed:
                        where = f'{share:.0%} of the way' + (f' to point {index}' if len(points) > 1 else '')
                        raise AgentError(
                            f'The path brings {shapes[0]} and {shapes[1]} within {distance * 1000:.0f} mm '
                            f'({where}): choose another way'
                        )
                    closest = distance if closest is None else min(closest, distance)
            samples += steps
            last = {**last, **point}
        # Shapes already touching where the move starts cannot be told to come closer (a keep-out distance stops at 0).
        return {
            'samples': samples,
            'closest_m': None if closest is None else round(closest, 4),
            'touching_at_start': touching[:6],
        }


# -- the operator's grant ------------------------------------------------------------------------


class AgentGrant:
    """Whether the operator lets the agent start live sessions and enable the motors itself, saved in `path` (on
    Minerva beside the operator's other files) so it holds until switched off. Off when the file is missing or unreadable."""

    def __init__(self, path):
        self.path = None if path is None else Path(path)
        self.state = {'enabled': False}
        if self.path is not None and self.path.is_file():
            try:
                document = json.loads(self.path.read_text(encoding='utf-8'))
                if document.get('kind') == 'helm_agent_grant' and document.get('enabled') is True:
                    self.state = {key: document.get(key) for key in ('enabled', 'device', 'at')}
            except (OSError, ValueError):
                pass

    @property
    def enabled(self):
        return self.state.get('enabled') is True

    def set(self, enabled, device):
        if type(enabled) is not bool:
            raise ValueError('enabled is true or false')
        state = {
            'enabled': enabled,
            'device': str(device or 'this computer')[:64],
            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + '.tmp')
            temporary.write_text(json.dumps(dict(state, kind='helm_agent_grant'), indent=1) + '\n', encoding='utf-8')
            os.replace(temporary, self.path)
        self.state = state
        return dict(state)


# -- the endpoint ------------------------------------------------------------------------------


def _schema(properties, required=()):
    return {'type': 'object', 'properties': properties, 'required': list(required), 'additionalProperties': False}


_JOINTS = {
    'type': 'array',
    'items': {'type': 'number'},
    'minItems': 6,
    'maxItems': 6,
    'description': 'J1..J6 in radians (CAD angles, as status reports them)',
}
_WAIT = {'type': 'boolean', 'description': 'Wait for the move to finish (default true)'}
_DURATION = {
    'type': 'number',
    'description': 'Seconds; at least what the agent speed allows (status says the speed), which is used if omitted',
}

TOOLS = [
    {
        'name': 'status',
        'description': (
            "Minerva's state: the session (phase, lifecycle state, fault, message), whether an agent session runs and "
            'what to do next, each arm (joints, limits, gripper opening, hand position), the move in progress, the head '
            'and the recording. Read it first and after anything unexpected.'
        ),
        'inputSchema': _schema({}),
    },
    {
        'name': 'camera',
        'description': 'A picture from one of the cameras: head, left_wrist or right_wrist.',
        'inputSchema': _schema({'role': {'type': 'string', 'enum': ['head', 'left_wrist', 'right_wrist']}}, ['role']),
    },
    {
        'name': 'engage',
        'description': (
            'Engage the arms so the agent drives them: from Hold only (the operator enables the motors with Idle I '
            'then Enable E). Engage aligns to where the arms are, so nothing moves.'
        ),
        'inputSchema': _schema({}),
    },
    {
        'name': 'move_arms',
        'description': (
            'Move one or both arms to joint angles (or by joint deltas with relative true), and/or set gripper '
            'openings (0 closed, 1 open), on a smooth path. Refused if a goal is out of range, a joint would turn more '
            'than 1.2 rad at once, or the path brings the arms together or into the mast or head (the table and '
            'objects are not in this check: look first). pose "ready" raises both arms to a '
            'well-conditioned pose (forearms forward, grippers level: start hand moves from it); pose "reference" '
            'lowers them to where they hang.'
        ),
        'inputSchema': _schema(
            {
                'pose': {'type': 'string', 'enum': ['ready', 'reference']},
                'left': _JOINTS,
                'right': _JOINTS,
                'relative': {'type': 'boolean', 'description': 'left/right are changes from the current target'},
                'left_gripper': {'type': 'number', 'minimum': 0, 'maximum': 1},
                'right_gripper': {'type': 'number', 'minimum': 0, 'maximum': 1},
                'duration_s': _DURATION,
                'wait': _WAIT,
            }
        ),
    },
    {
        'name': 'move_hand',
        'description': (
            "Move one hand's tool point (between its fingers) by dx, dy, dz metres in the base frame, keeping its "
            'orientation, at most 0.15 m per call. +z up, -y ahead, x across. The joints are solved here and checked '
            'as move_arms checks them.'
        ),
        'inputSchema': _schema(
            {
                'arm': {'type': 'string', 'enum': list(ARMS)},
                'dx': {'type': 'number'},
                'dy': {'type': 'number'},
                'dz': {'type': 'number'},
                'duration_s': _DURATION,
                'wait': _WAIT,
            },
            ['arm'],
        ),
    },
    {
        'name': 'follow_path',
        'description': (
            'Move one or both arms through a list of joint waypoints (CAD angles) as one move: the arms do not stop at '
            'the waypoints, and start and stop once (straight joint lines between waypoints, one smooth profile over '
            'the whole path, every joint under the agent speed). Give the path finely: a joint turns at most 0.3 rad '
            'between waypoints. With both arms, the two lists have the same length. Checked along its whole length '
            'as move_arms checks a move (the table and objects are not in this check: look first).'
        ),
        'inputSchema': _schema(
            {
                'left': {'type': 'array', 'items': _JOINTS, 'minItems': 1},
                'right': {'type': 'array', 'items': _JOINTS, 'minItems': 1},
                'duration_s': _DURATION,
                'wait': _WAIT,
            }
        ),
    },
    {
        'name': 'grip',
        'description': "Set one gripper's opening: 0 closed, 1 open.",
        'inputSchema': _schema(
            {
                'arm': {'type': 'string', 'enum': list(ARMS)},
                'opening': {'type': 'number', 'minimum': 0, 'maximum': 1},
                'duration_s': _DURATION,
                'wait': _WAIT,
            },
            ['arm', 'opening'],
        ),
    },
    {
        'name': 'stop_move',
        'description': 'End the move in progress where it has got to; the arms hold there, still engaged.',
        'inputSchema': _schema({}),
    },
    {
        'name': 'look',
        'description': (
            'Aim the head: pan (+ turns to her left) and tilt (+ looks up), radians from its zero; it moves at its own '
            'speeds, inside its range and clear of the shoulders, while the arms are engaged.'
        ),
        'inputSchema': _schema({'pan': {'type': 'number'}, 'tilt': {'type': 'number'}}, ['pan', 'tilt']),
    },
    {
        'name': 'hold',
        'description': 'Hold: the arms stop following and hold where they are (engage again to drive).',
        'inputSchema': _schema({}),
    },
    {
        'name': 'return_to_reference',
        'description': 'Return (X): lower the arms slowly to their reference pose; the operator enables them again.',
        'inputSchema': _schema({}),
    },
    {
        'name': 'record',
        'description': (
            "Start or stop recording an episode (the robot's cameras and joints; every frame labelled agent). Start "
            'while the arms hold or follow. With stop, say how the attempt went: outcome success or failure, and a '
            "note; it is written beside the episodes in the session's agent-episodes.jsonl."
        ),
        'inputSchema': _schema(
            {
                'action': {'type': 'string', 'enum': ['start', 'stop']},
                'outcome': {'type': 'string', 'enum': list(OUTCOMES)},
                'note': {'type': 'string', 'maxLength': NOTE_LENGTH},
            },
            ['action'],
        ),
    },
    {
        'name': 'stop_session',
        'description': 'Stop the session: the arms are lowered to the reference first, then disabled.',
        'inputSchema': _schema({}),
    },
    {
        'name': 'start_session',
        'description': (
            'Start an agent session: in simulation (the task scene set up first), or on the robot as Live on both arms '
            'once the operator has let the agent start sessions in Helm. The arms must hang still in their reference '
            'pose. A session you start is stopped if you call nothing for 5 minutes.'
        ),
        'inputSchema': _schema({}),
    },
    {
        'name': 'return_arm',
        'description': (
            'Return to reference: bring one arm from where it rests back to the pose it hangs in, slowly, then disable '
            'it (the motors off, the arm hanging). For an arm a session start refused as off its reference. No session '
            "may be running. On the robot only, with the operator's grant; it reads the arm first and refuses "
            'readings outside the swept range.'
        ),
        'inputSchema': _schema({'arm': {'type': 'string', 'enum': list(ARMS)}}, ['arm']),
    },
    {
        'name': 'power_on',
        'description': (
            'Idle (I) then Enable (E): the motors hold the arms where they are, so engage can follow. On the robot only '
            'once the operator has let the agent do so in Helm.'
        ),
        'inputSchema': _schema({}),
    },
]
TOOL_NAMES = {tool['name'] for tool in TOOLS}

INSTRUCTIONS = (
    'You are driving Minerva, a two-armed robot, through Helm. Someone can stop her at any time. Call status first: it '
    'says whether you may start a session and enable the motors yourself (start_session, power_on) or the operator '
    'does. Then engage, move in small checked steps, look through the cameras before and after moving, hold or return '
    'when unsure, and end with return_to_reference or stop_session. '
    'Moves are refused rather than clipped: read the refusal and choose another move. ' + FRAME
)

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


class AgentDesk:
    """The MCP endpoint's state: the token, the MCP sessions, the planner of the running agent session, and the
    camera subscription. `bind` gives it Helm's teleop session and its hooks (helm.server.create_app)."""

    def __init__(self, token_path, *, grant_path=None, clock=time.monotonic):
        self.token_path = Path(token_path)
        self.grant = AgentGrant(grant_path)
        self.started = False  # The running session is one the agent started (stopped if the agent goes quiet).
        self.heard = None  # When the agent last called (any authorized request).
        self.idle_stops = 0
        self._watch = None
        self.token = issue_token(self.token_path)
        self.clock = clock
        self.sessions = {}  # {MCP session id: {'client', 'created', 'seen', 'calls'}}
        self.teleop = self.camera_video = self.hooks = None
        self.simulation = False
        self._planner = None  # (setup digest, AgentPlanner)
        self._camera = None  # (subscription token, last use)
        self._linger = None
        self._planning = None  # The planner's own low-priority thread (_plan).
        self.last_call = None  # {'tool', 'at', 'ok'} for Helm's page.
        self.clients = {}  # {client name: last heard}: one-shot callers end their MCP session at once.

    def bind(self, *, teleop, camera_video=None, hooks=None, simulation=False):
        self.teleop, self.camera_video, self.hooks, self.simulation = teleop, camera_video, hooks or {}, simulation

    def snapshot(self):
        """For Helm's page: who is connected and what the agent did last."""
        now = self.clock()
        connected = [
            dict(client=client, seen_s=round(now - seen, 1))
            for client, seen in sorted(self.clients.items(), key=lambda item: -item[1])
            if now - seen < 300
        ]
        last = None if self.last_call is None else dict(self.last_call, ago_s=round(now - self.last_call['at'], 1))
        return {
            'connected': connected,
            'last_call': last,
            'grant': dict(self.grant.state),
            'simulation': self.simulation,
            'started': self.started,
            'idle_stop_s': IDLE_STOP_S,
            'idle_stops': self.idle_stops,
        }

    def may_start(self):
        """Why the agent may not start a session or enable the motors here, or None."""
        if self.simulation or self.grant.enabled:
            return None
        return (
            'The operator has not let the agent start sessions on the robot: in Helm, Teleop, input Agent, switch on '
            '"Let the agent start live sessions and enable the motors". Until then the operator starts the session and '
            'enables the motors (Idle I, then Enable E)'
        )

    async def watch(self, app=None):
        """Stop a session the agent started once the agent has called nothing for IDLE_STOP_S (aiohttp on_startup)."""
        self._watch = asyncio.get_running_loop().create_task(self._watching())

    async def unwatch(self, app=None):
        if self._watch is not None:
            self._watch.cancel()

    async def _watching(self):
        while True:
            await asyncio.sleep(WATCH_S)
            try:
                await self._check_idle()
            except Exception:  # noqa: BLE001 - the watch goes on; the next check tries again
                pass

    async def _check_idle(self):
        if not self.started or self.teleop is None:
            return
        view = await self._off(self._view)
        if view.get('phase') not in ('running', 'starting') or view.get('agent') is None:
            self.started = False  # Ended: by the agent, the operator or a fault.
            return
        if self.heard is not None and self.clock() - self.heard > IDLE_STOP_S:
            self.started = False
            self.idle_stops += 1
            self.last_call = {'tool': 'idle stop', 'at': self.clock(), 'ok': True}
            await self._off(self.teleop.stop)

    def close(self):
        token = self._camera[0] if self._camera else None
        self._camera = None
        if token is not None and self.camera_video is not None:
            self.camera_video.unsubscribe(token)

    # -- HTTP --------------------------------------------------------------------------

    def authorized(self, remote, authorization):
        if remote not in LOOPBACK:
            return False
        expected = f'Bearer {self.token}'
        return secrets.compare_digest((authorization or '').encode(), expected.encode())

    async def handle(self, request):
        """aiohttp handler for /mcp: POST one JSON-RPC message; DELETE ends the MCP session; GET has no stream."""
        from aiohttp import web

        if not self.authorized(request.remote, request.headers.get('Authorization')):
            return web.json_response({'error': 'The agent token is missing or wrong'}, status=401)
        self.heard = self.clock()
        if request.headers.get('Origin') is not None:
            return web.json_response({'error': 'Browsers may not use the agent endpoint'}, status=403)
        self._expire()
        if request.method == 'GET':
            return web.Response(status=405, headers={'Allow': 'POST, DELETE'})
        session_id = request.headers.get('Mcp-Session-Id')
        if request.method == 'DELETE':
            self.sessions.pop(session_id, None)
            return web.Response(status=204)
        try:
            message = json.loads(await request.text())
        except ValueError:
            return web.json_response(_error(None, -32700, 'Parse error'), status=400)
        if (
            not isinstance(message, dict)
            or message.get('jsonrpc') != '2.0'
            or not isinstance(message.get('method'), str)
        ):
            if isinstance(message, dict) and ('result' in message or 'error' in message):
                return web.Response(status=202)  # A response to nothing we asked: accepted, ignored.
            return web.json_response(_error(None, -32600, 'Invalid request'), status=400)
        method, ident = message['method'], message.get('id')
        if method == 'initialize':
            if len(self.sessions) >= MAX_SESSIONS:
                oldest = min(self.sessions, key=lambda k: self.sessions[k]['seen'])
                self.sessions.pop(oldest)
            session_id = secrets.token_hex(16)
            params = message.get('params') or {}
            client = (params.get('clientInfo') or {}).get('name') or 'agent'
            now = self.clock()
            self.sessions[session_id] = {'client': str(client)[:64], 'created': now, 'seen': now, 'calls': 0}
            self.clients[str(client)[:64]] = now
            if len(self.clients) > MAX_SESSIONS:
                self.clients.pop(min(self.clients, key=self.clients.get))
            asked = params.get('protocolVersion')
            result = {
                'protocolVersion': asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': SERVER_NAME, 'version': '1'},
                'instructions': INSTRUCTIONS,
            }
            return web.json_response(_result(ident, result), headers={'Mcp-Session-Id': session_id})
        if session_id not in self.sessions:
            return web.json_response(
                _error(ident, -32600, 'Unknown or expired MCP session: initialize again'), status=404
            )
        session = self.sessions[session_id]
        session['seen'] = self.clients[session['client']] = self.clock()
        if 'id' not in message:
            return web.Response(status=202)  # A notification (notifications/initialized, cancelled): nothing to say.
        if method == 'ping':
            return web.json_response(_result(ident, {}))
        if method == 'tools/list':
            return web.json_response(_result(ident, {'tools': TOOLS}))
        if method == 'tools/call':
            params = message.get('params') or {}
            name, arguments = params.get('name'), params.get('arguments') or {}
            if name not in TOOL_NAMES or not isinstance(arguments, dict):
                return web.json_response(_error(ident, -32602, f'Unknown tool {name!r}'))
            session['calls'] += 1
            content, failed = await self.call(name, arguments)
            return web.json_response(_result(ident, {'content': content, 'isError': failed}))
        return web.json_response(_error(ident, -32601, f'Method not found: {method}'))

    def _expire(self):
        now = self.clock()
        for key in [k for k, s in self.sessions.items() if now - s['seen'] > SESSION_IDLE_S]:
            self.sessions.pop(key)

    # -- tools -------------------------------------------------------------------------

    async def call(self, name, arguments):
        """([MCP content], is_error) for one tool call."""
        try:
            result = await getattr(self, f'tool_{name}')(**arguments)
        except TypeError as exc:
            content, failed = [_text({'error': f'Bad arguments for {name}: {exc}'})], True
        except (AgentError, ValueError, RuntimeError, OSError) as exc:
            content, failed = [_text({'error': str(exc) or type(exc).__name__})], True
        except Exception as exc:  # noqa: BLE001 - said to the agent as a tool error; Helm itself goes on
            content, failed = [_text({'error': f'{type(exc).__name__}: {exc}'})], True
        else:
            content = result if isinstance(result, list) else [_text(result)]
            failed = False
        self.last_call = {'tool': name, 'at': self.clock(), 'ok': not failed}
        return content, failed

    async def _plan(self, function):
        """Run planner work (kinematics, the collision model and its checks) on the agent's own thread, at a low CPU
        priority: on Minerva Helm shares its CPUs with the recording capture, which fails an episode whose head sample
        is 0.1 s late. The first episode an agent recorded failed so, as its first move loaded the collision model."""
        if self._planning is None:
            from concurrent.futures import ThreadPoolExecutor

            self._planning = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='helm-agent-plan', initializer=_yield_cpu
            )
        return await asyncio.get_running_loop().run_in_executor(self._planning, function)

    async def _off(self, function):
        return await asyncio.get_running_loop().run_in_executor(None, function)

    def _need_teleop(self):
        if self.teleop is None:
            raise AgentError('Helm was started without a teleop profile')
        return self.teleop

    def _view(self):
        return self._need_teleop().snapshot()

    def _agent_view(self, view=None):
        """The running agent session's view, or why there is none."""
        view = view if view is not None else self._view()
        if view.get('phase') not in ('running', 'starting'):
            raise AgentError(self._next_step(view))
        agent = view.get('agent')
        if agent is None:
            raise AgentError(
                'The running session is not an agent session: the operator stops it and starts one with the Agent input'
            )
        if agent.get('loading') or view.get('phase') != 'running':
            raise AgentError('The agent session is still starting')
        return agent

    def _next_step(self, view):
        if self.may_start() is None:
            return 'No session is running: call start_session, then power_on and engage'
        return (
            'No session is running: the operator starts an agent session in Helm (Teleop, input Agent, Live, Both) and '
            'enables the motors (Idle I, then Enable E); then engage'
        )

    async def _warm(self):
        """Build and warm the planner if the session lets it; a session that cannot is told so at its first move."""
        try:
            await self._setup_planner()
        except (AgentError, ValueError):
            pass

    async def _setup_planner(self):
        """The running session's planner, built and warmed (its model, kinematics and collision model loaded) the
        first time: the agent's status, engage or start of a recording does that before anything records."""
        setup = await self._off(lambda: self.teleop.agent({'op': 'setup'}))
        digest = hashlib.sha256(json.dumps(setup, sort_keys=True, default=str).encode()).hexdigest()
        if self._planner is None or self._planner[0] != digest:
            planner = AgentPlanner(setup)
            await self._plan(planner.warm)
            self._planner = (digest, planner)
        return self._planner[1]

    async def tool_status(self):
        view = await self._off(self._view)
        result = {
            'helm': 'simulation' if self.simulation else 'robot',
            'session': {
                key: view.get(key)
                for key in (
                    'phase',
                    'state',
                    'fault',
                    'held_fault',
                    'hold_reason',
                    'message',
                    'input_error',
                    'recording_fault',
                )
            },
            'frame': FRAME,
        }
        agent = view.get('agent')
        running = view.get('phase') == 'running'
        faulted = bool(view.get('fault') or view.get('held_fault'))
        # A faulted session is no session to drive: its status still answers (its fault and what comes next), without
        # the planner, whose setup a faulted session refuses (2026-12-14: status itself failed after a fault). Arms held
        # after a fault (held_fault) are one too: Engage needs a new session.
        result['agent_session'] = running and not faulted and agent is not None and not agent.get('loading')
        result['may_start_and_enable'] = self.may_start() is None
        if faulted and view.get('phase') in ('running', 'starting', 'fault'):
            result['next'] = (
                'The session faulted: Helm holds the arms where the receiver stopped them and never lowers them on its '
                'own (lowered, they come down onto the table). Ask the operator to clear the table from below the arms, '
                'then call stop_session (it lowers them to their reference first), and start a new session to go on'
            )
        elif view.get('phase') not in ('running', 'starting'):
            result['next'] = self._next_step(view)
        elif agent is None:
            result['next'] = (
                'The running session is not an agent session: the operator stops it and starts one with the Agent input'
            )
        elif view.get('state') in ('DISABLED', 'IDLE'):
            result['next'] = (
                'Call power_on, then engage'
                if self.may_start() is None
                else 'The operator enables the motors (Idle I, then Enable E); then engage'
            )
        elif view.get('state') == 'HOLD':
            result['next'] = 'Engage to drive the arms'
        result['recording'] = _recording(view)
        head = view.get('head') or {}
        joints = head.get('joints') or {}
        result['head'] = {
            'pan': joints.get('neck_z'),
            'tilt': joints.get('neck_y'),
            'following': head.get('source'),
            'fault': head.get('fault'),
        }
        tuning = view.get('tuning') or {}
        if tuning.get('enabled'):
            # Motor tuning (the direct profile on Minerva): a joint the operator's preset does not let follow holds
            # where it is, whatever it is told.
            held = [row.get('motor') for row in tuning.get('rows') or [] if row.get('follow') is False]
            result['joints_that_hold'] = held
            if held:
                result['note'] = (
                    "These joints hold where they are (the operator's motor tuning does not let them follow): "
                    + ', '.join(held)
                )
        if result['agent_session']:
            planner = await self._setup_planner()
            result['speeds_rad_s'] = sorted(set(round(v, 3) for v in planner.speeds.values()))
            measured, target = agent.get('measured') or {}, agent.get('target')
            arms = {}
            for arm in planner.arms:
                if any(m not in measured for m in planner.arms[arm]):
                    continue
                entry = {
                    'joints_rad': [round(q, 4) for q in planner.cad(arm, measured)],
                    'limits_rad': [[round(a, 3), round(b, 3)] for a, b in planner.limits(arm)],
                }
                if target is not None:
                    entry['target_rad'] = [round(q, 4) for q in planner.cad(arm, target)]
                opening = planner.opening(arm, measured)
                if opening is not None:
                    entry['gripper_opening'] = round(opening, 3)
                try:
                    position, rpy = await self._plan(lambda arm=arm: planner.hand(arm, measured))
                    entry['hand_xyz_m'] = [round(v, 4) for v in position]
                    entry['hand_rpy_rad'] = [round(v, 3) for v in rpy]
                except Exception as exc:  # noqa: BLE001 - the joints still help without the hand
                    entry['hand_error'] = str(exc) or type(exc).__name__
                arms[arm] = entry
            result['arms'] = arms
            result['move'] = agent.get('move')
            result['last_move'] = agent.get('finished')
            result['look'] = agent.get('look')
        return result

    async def tool_camera(self, role):
        if self.camera_video is None:
            raise AgentError('Helm has no live camera video here')
        if role not in getattr(self.camera_video, 'roles', {}):
            raise AgentError(f'No {role} camera here; there are {", ".join(sorted(self.camera_video.roles))}')
        if self._camera is None:
            self._camera = (await self._off(self.camera_video.subscribe), self.clock())
        self._camera = (self._camera[0], self.clock())
        self._schedule_linger()
        deadline = self.clock() + CAMERA_WAIT_S
        while True:
            status, frames = self.camera_video.snapshot()
            if role in frames:
                header, jpeg = frames[role]
                return [
                    {'type': 'image', 'data': base64.b64encode(jpeg).decode('ascii'), 'mimeType': 'image/jpeg'},
                    _text({'role': role, 'age_s': round(header['age_s'], 3), 'sequence': header['sequence']}),
                ]
            if self.clock() > deadline:
                error = (status.get('cameras') or {}).get(role, {}).get('error')
                raise AgentError(f'No fresh {role} frame: {error or "the camera is not sending"}')
            await asyncio.sleep(0.1)

    def _schedule_linger(self):
        loop = asyncio.get_running_loop()
        if self._linger is not None:
            self._linger.cancel()

        def release():
            if self._camera is not None and self.clock() - self._camera[1] >= CAMERA_LINGER_S - 1:
                token, self._camera = self._camera[0], None
                loop.run_in_executor(None, self.camera_video.unsubscribe, token)

        self._linger = loop.call_later(CAMERA_LINGER_S, release)

    async def _ask(self, request):
        self._agent_view()
        return await self._off(lambda: self.teleop.agent(request))

    async def tool_engage(self):
        await self._ask({'op': 'engage'})
        await self._warm()  # Now, before anything records.
        view = await self._settle(lambda v: v.get('state') == 'TELEOP', 10.0)
        return {'engaged': view.get('state') == 'TELEOP', 'state': view.get('state'), 'message': view.get('message')}

    async def tool_hold(self):
        await self._ask({'op': 'hold'})
        view = await self._settle(lambda v: v.get('state') == 'HOLD', 5.0)
        return {'state': view.get('state'), 'message': view.get('message')}

    async def tool_stop_move(self):
        return await self._ask({'op': 'stop'})

    async def tool_look(self, pan, tilt):
        return await self._ask({'op': 'look', 'yaw': pan, 'pitch': tilt})

    async def tool_return_to_reference(self):
        self._agent_view()
        await self._off(lambda: self.teleop.key('X'))
        return {'asked': 'return', 'note': 'The arms lower slowly to the reference; the operator enables them again'}

    async def tool_record(self, action, outcome=None, note=None):
        if action not in ('start', 'stop'):
            raise AgentError('record takes start or stop')
        if outcome is not None and (action != 'stop' or outcome not in OUTCOMES):
            raise AgentError('outcome is success or failure, given with stop')
        if note is not None and (action != 'stop' or not isinstance(note, str) or len(note) > NOTE_LENGTH):
            raise AgentError(f'note is text of at most {NOTE_LENGTH} characters, given with stop')
        self._agent_view()
        hook = (self.hooks or {}).get('record')
        if hook is None:
            raise AgentError('Recording is not available here')
        if action == 'start':
            await self._warm()  # Its first load is heavy: never in the middle of an episode.
        await hook(f'{action}_record')
        want = action == 'start'

        def settled(view):
            recording = (view.get('task') or {}).get('recording') or {}
            return bool(recording.get('active')) == want and recording.get('state') not in ('starting', 'stopping')

        view = await self._settle(settled, 10.0)
        recording = _recording(view)
        last = recording.get('last_command') or {}
        if last.get('state') == 'failed' or (want and not recording.get('active')):
            # The capture refused it (its readiness check: a fresh receiver sample, fresh cameras, the head's feed).
            raise AgentError(
                f'Recording did not {action}: '
                + (last.get('error') or recording.get('error') or 'the capture did not start within 10 s')
            )
        result = {'recording': recording}
        if action == 'stop' and (outcome is not None or note is not None):
            result['outcome'] = await self._off(lambda: _log_outcome(recording, outcome, note))
        return result

    async def tool_stop_session(self):
        await self._off(self._need_teleop().stop)
        return {'stopped': True}

    async def tool_start_session(self):
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        await self.hooks['start_session']()
        self.started = True
        view = await self._settle(
            lambda v: v.get('phase') != 'starting' and (v.get('agent') or {}).get('loading') is not True, 120.0
        )
        return {'phase': view.get('phase'), 'message': view.get('message'), 'fault': view.get('fault')}

    async def tool_return_arm(self, arm):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        if self.simulation:
            raise AgentError('The simulated arms start at their reference: there is nothing to return')
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        hook = (self.hooks or {}).get('return_arm')
        if hook is None:
            raise AgentError('Return to reference is not available here')
        return await hook(arm)

    async def tool_power_on(self):
        reason = self.may_start()
        if reason:
            raise AgentError(reason)
        self._agent_view()
        for key, state in (('I', 'IDLE'), ('E', 'HOLD')):
            await self._off(lambda key=key: self.teleop.key(key))
            view = await self._settle(lambda v, state=state: v.get('state') == state, 15.0)
            if view.get('state') != state:
                raise AgentError(f'{key} did not reach {state}: {view.get("message")}')
        return {'state': 'HOLD', 'next': 'engage'}

    async def _settle(self, done, timeout_s):
        deadline = self.clock() + timeout_s
        while True:
            view = await self._off(self._view)
            if done(view) or view.get('fault') or self.clock() > deadline:
                return view
            await asyncio.sleep(0.05)

    # Moves.

    async def tool_move_arms(
        self,
        pose=None,
        left=None,
        right=None,
        relative=False,
        left_gripper=None,
        right_gripper=None,
        duration_s=None,
        wait=True,
    ):
        agent = self._agent_view()
        planner = await self._setup_planner()
        target = self._following(agent)
        goal = {}
        if pose is not None:
            if left is not None or right is not None or relative:
                raise AgentError('A named pose moves both arms: give pose alone, or left/right')
            goal.update(planner.named(pose))
        for arm, joints in (('left', left), ('right', right)):
            if joints is None:
                continue
            if arm not in planner.arms:
                raise AgentError(f'This session has no {arm} arm')
            if not isinstance(joints, list) or len(joints) != 6 or not all(_finite(q) for q in joints):
                raise AgentError(f'{arm} is six finite joint angles')
            if relative:
                joints = [q + d for q, d in zip(planner.cad(arm, target), joints)]
            goal.update(planner.motors(arm, joints))
        for arm, opening in (('left', left_gripper), ('right', right_gripper)):
            if opening is None:
                continue
            if arm not in planner.grippers:
                raise AgentError(f'This session has no {arm} gripper')
            if not _finite(opening) or not 0 <= opening <= 1:
                raise AgentError('A gripper opening is 0 (closed) to 1 (open)')
            motor, position = planner.gripper(arm, opening)
            goal[motor] = position
        if not goal:
            raise AgentError('Nothing to move: give left, right, left_gripper or right_gripper')
        return await self._move(planner, target, goal, duration_s, wait, named=pose is not None)

    async def tool_follow_path(self, left=None, right=None, duration_s=None, wait=True):
        from robot_platform.teleop.agent_source import MAX_PATH_DURATION_S, MAX_PATH_POINTS, shortest_path_duration

        agent = self._agent_view()
        planner = await self._setup_planner()
        start = self._following(agent)
        given = {arm: path for arm, path in (('left', left), ('right', right)) if path is not None}
        if not given:
            raise AgentError('Nothing to follow: give left or right')
        if type(wait) is not bool:
            raise AgentError('wait is true or false')
        for arm, path in given.items():
            if arm not in planner.arms:
                raise AgentError(f'This session has no {arm} arm')
            if not isinstance(path, list) or not 1 <= len(path) <= MAX_PATH_POINTS:
                raise AgentError(f'{arm} is a list of 1 to {MAX_PATH_POINTS} waypoints')
            for joints in path:
                if not isinstance(joints, list) or len(joints) != 6 or not all(_finite(q) for q in joints):
                    raise AgentError(f'Each {arm} waypoint is six finite joint angles')
        if len({len(path) for path in given.values()}) != 1:
            raise AgentError('left and right have the same number of waypoints')
        points = []
        for index in range(len(next(iter(given.values())))):
            point = {}
            for arm, path in given.items():
                point.update(planner.motors(arm, path[index]))
            points.append(point)
        fastest = shortest_path_duration(start, points, planner.speeds)
        if duration_s is None:
            duration = fastest
        elif not _finite(duration_s) or duration_s < fastest - 1e-9:
            raise AgentError(f'This path takes at least {fastest:.2f} s at the agent speed')
        else:
            duration = float(duration_s)
        if duration > MAX_PATH_DURATION_S:
            raise AgentError(f'A path takes at most {MAX_PATH_DURATION_S:g} s: follow it in parts')
        checked = await self._plan(lambda: planner.check_path(start, points))
        answer = await self._ask({'op': 'path', 'points': points, 'duration_s': duration})
        result = {'move': answer['move'], 'points': len(points), 'duration_s': round(duration, 3), 'checked': checked}
        return await self._finish(planner, answer, points[-1], duration, wait, result)

    async def tool_grip(self, arm, opening, duration_s=None, wait=True):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        return await self.tool_move_arms(**{f'{arm}_gripper': opening}, duration_s=duration_s, wait=wait)

    async def tool_move_hand(self, arm, dx=0.0, dy=0.0, dz=0.0, duration_s=None, wait=True):
        if arm not in ARMS:
            raise AgentError('arm is left or right')
        delta = [dx, dy, dz]
        if not all(_finite(v) for v in delta):
            raise AgentError('dx, dy and dz are finite metres')
        if math.dist(delta, (0, 0, 0)) > MAX_HAND_STEP_M:
            raise AgentError(f'One move_hand moves the hand at most {MAX_HAND_STEP_M:g} m')
        agent = self._agent_view()
        planner = await self._setup_planner()
        target = self._following(agent)
        if arm not in planner.arms:
            raise AgentError(f'This session has no {arm} arm')
        joints = await self._plan(lambda: planner.reach(arm, target, delta))
        return await self._move(planner, target, planner.motors(arm, joints), duration_s, wait)

    def _following(self, agent):
        target = agent.get('target')
        if not agent.get('following') or target is None:
            raise AgentError('The arms are not engaged: engage first (from Hold)')
        if agent.get('move') is not None:
            # Each move is checked from where the arms are commanded: one at a time, from where the last one ended.
            raise AgentError('A move is in progress: wait for it to finish, or stop_move, then move again')
        return target

    async def _move(self, planner, start, goal, duration_s, wait, named=False):
        from robot_platform.teleop.agent_source import MAX_DURATION_S, shortest_duration

        if type(wait) is not bool:
            raise AgentError('wait is true or false')
        fastest = shortest_duration(start, goal, planner.speeds)
        if duration_s is None:
            duration = fastest
        elif not _finite(duration_s) or duration_s < fastest - 1e-9:
            raise AgentError(f'This move takes at least {fastest:.2f} s at the agent speed')
        else:
            duration = float(duration_s)
        if duration > MAX_DURATION_S:
            raise AgentError(f'A move takes at most {MAX_DURATION_S:g} s')
        checked = await self._plan(lambda: planner.check(start, goal, named=named))
        answer = await self._ask({'op': 'move', 'goal': goal, 'duration_s': duration})
        result = {'move': answer['move'], 'duration_s': round(duration, 3), 'checked': checked}
        return await self._finish(planner, answer, goal, duration, wait, result)

    async def _finish(self, planner, answer, goal, duration, wait, result):
        """Wait for move `answer` to reach `goal` and settle there (unless `wait` is False); `result` with how it
        ended."""
        if not wait:
            return result
        deadline = self.clock() + duration + WAIT_MARGIN_S
        while True:
            await asyncio.sleep(0.05)
            view = await self._off(self._view)
            agent = view.get('agent') or {}
            finished = agent.get('finished') or {}
            if finished.get('id') == answer['move'] or view.get('fault') or view.get('state') != 'TELEOP':
                break
            if self.clock() > deadline:
                result['note'] = 'Still moving when the wait ended'
                break
        reached = bool(finished.get('id') == answer['move'] and finished.get('reached'))
        grippers = {motor for motor, _, _ in planner.grippers.values()}
        joints = [name for name in goal if name not in grippers]

        def error(agent):
            measured = agent.get('measured') or {}
            if not joints or any(name not in measured for name in joints):
                return None
            return max(abs(measured[name] - goal[name]) for name in joints)

        # The arms trail their command: once it has arrived, give them a moment to settle on it.
        settle_until = self.clock() + SETTLE_S
        while reached and view.get('state') == 'TELEOP' and not view.get('fault') and self.clock() < settle_until:
            if (error(agent) or 0.0) <= SETTLED_RAD:
                break
            await asyncio.sleep(0.05)
            view = await self._off(self._view)
            agent = view.get('agent') or {}
        result.update(reached=reached, state=view.get('state'), fault=view.get('fault'))
        largest = error(agent)
        if largest is not None:
            result['largest_joint_error_rad'] = round(largest, 4)
        measured = agent.get('measured') or {}
        for arm, (motor, _, _) in planner.grippers.items():
            if motor in goal and motor in measured:
                result[f'{arm}_gripper_opening'] = round(planner.opening(arm, measured), 3)
        if result['state'] != 'TELEOP':
            result['message'] = view.get('message')
        return result


def _recording(view):
    """The capture's state for the agent: whether it records, and why not (its last command and error)."""
    task = view.get('task') or {}
    recording = task.get('recording') or {}
    out = {
        'available': view.get('task') is not None,
        'unavailable': view.get('task_unavailable'),
        # The task the next episode records, in the operator's words (data.task_text); `task` is this episode's.
        'named_task': view.get('recording_task'),
        **{key: recording.get(key) for key in ('active', 'state', 'episode', 'task', 'frames', 'complete', 'path')},
    }
    for key in ('capture_ready', 'failed', 'error', 'source_age_s'):
        if key in task:
            out[key] = task[key]
    if task.get('last_command') is not None:
        out['last_command'] = {k: task['last_command'].get(k) for k in ('action', 'state', 'error')}
    return out


def _log_outcome(recording, outcome, note):
    """Write how the agent says the episode just recorded went, as one line of OUTCOME_LOG in the session's evidence
    folder (the parent of the episode's episodes/ folder). Returns the line, or why it was not written."""
    path = recording.get('path')
    if not path:
        return {'written': False, 'reason': 'the recording names no episode file'}
    episode = Path(path)
    line = {
        'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'episode': episode.name,
        'driver': 'agent',
        'outcome': outcome,
        'note': note,
        'frames': recording.get('frames'),
        'complete': recording.get('complete'),
        'task': recording.get('task'),
    }
    try:
        with open(episode.parent.parent / OUTCOME_LOG, 'a', encoding='utf-8') as log:
            log.write(json.dumps(line, sort_keys=True) + '\n')
    except OSError as error:
        return {'written': False, 'reason': str(error)}
    return {'written': True, 'log': str(episode.parent.parent / OUTCOME_LOG), **line}


def _yield_cpu():
    """The planner thread's priority: the lowest, where the system lets a thread set its own (Linux)."""
    try:
        import threading

        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
    except (AttributeError, OSError):
        pass


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _compact(value, indent=0):
    """JSON with objects one key a line and lists of plain values on one line: short enough to read whole."""
    pad = ' ' * (indent + 1)
    if isinstance(value, dict) and value:
        rows = [f'{pad}{json.dumps(str(k))}: {_compact(v, indent + 1)}' for k, v in value.items()]
        return '{\n' + ',\n'.join(rows) + '\n' + ' ' * indent + '}'
    if isinstance(value, (list, tuple)) and any(isinstance(v, (dict, list, tuple)) for v in value):
        rows = [f'{pad}{_compact(v, indent + 1)}' for v in value]
        return '[\n' + ',\n'.join(rows) + '\n' + ' ' * indent + ']'
    return json.dumps(value, default=str)


def _text(value):
    return {'type': 'text', 'text': value if isinstance(value, str) else _compact(value)}


def _result(ident, result):
    return {'jsonrpc': '2.0', 'id': ident, 'result': result}


def _error(ident, code, message):
    return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': code, 'message': message}}

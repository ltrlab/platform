"""Contact manipulation scene for the existing ArmPlant-driven Minerva.

The robot is a set of FK-posed mocap bodies. Only the cube is dynamically
integrated: robot masses, grip force and contact parameters are NOT calibrated.
No attachments, constraints or scripted success motions are used.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np

from . import room
from .fiducials import cell_center, grid, white_runs
from .minerva_sim import ModelPose, SCENE
from .recorded_scene import cube_pose
from .workcell import APPEARANCE, LEG_HALF, SYNTHETIC, resolve as resolve_workcell

CAMERAS = ('left_wrist', 'right_wrist', 'head')
JAW_BODIES = {'right': ('carriage_lwl7b', 'carriage_lwl7b_2'), 'left': ('carriage_lwl7b_3', 'carriage_lwl7b_4')}
WRISTS = {'right': '1_1_02_eb571_960_stp', 'left': '1_1_02_eb571_960_stp_2'}
# The synthetic layout's values, which the frozen fixture and older callers use. A scene's own layout
# is its `workcell` (simulation.workcell).
TABLE_TOP = SYNTHETIC.table_top
CUBE_HALF = SYNTHETIC.cube_half
CUBE_START = (SYNTHETIC.cube_start[0], SYNTHETIC.cube_start[1], TABLE_TOP + CUBE_HALF + 0.002)
BUCKET_CENTER = SYNTHETIC.bucket_center
BUCKET_HALF = SYNTHETIC.bucket_inner[0] / 2
BUCKET_HEIGHT = SYNTHETIC.bucket_height
PHYSICS_DT = 0.0005
MAX_SOURCE_GAP_S = 0.25
# A scene that is only watched, never one recording, takes a longer gap (a busy machine, a stalled loop) as a lapse: it
# moves the robot to where it is now over this much scene time and goes on.
LAPSE_CATCH_UP_S = 0.1
# The penetration audit's shortcut (MinervaTaskScene._clear_of_everything): bounds found clear of the table, bucket and
# other arm with this much room on every side stay clear while the bodies stay inside them; after bounds that are not,
# the next check waits this many audits. A speed setting only: the audit's verdicts are the same at any values.
CLEAR_GROWTH_M = 0.01
CLEAR_RETRY_AUDITS = 20
# The simulated neck's geoms (simulation.neck): drawn in every view but the head camera's own, which sits inside them.
NECK_GROUP = 4
# The simulated robot has no neck: its head camera is fixed where the real one looks with the neck at zero. Episodes
# (format 9) still record the head's two axes, at that zero, with no head pose sample or effort (NaN, masked).
SIMULATED_HEAD = "fixed at the neck's zero: the simulation has no neck; no head pose sample or effort is recorded"


def with_fixed_head(frame):
    """A rendered frame for the 16-axis episode writer: the arms' 14 axes, then the head's at the neck's zero. Efforts,
    if the frame has them, are the arms' alone: the head has none (NaN, masked)."""
    from robot_platform.data.roster import HEAD_AXES

    zero = (0.0,) * len(HEAD_AXES)
    result = dict(frame, q=tuple(frame['q']) + zero, qcmd=tuple(frame['qcmd']) + zero)
    if frame.get('torques') is not None:
        result['torques'] = tuple(frame['torques']) + (float('nan'),) * len(HEAD_AXES)
    return result


SIMULATED_NECK = (
    "the simulated neck (simulation.neck): the virtual head's raw servo positions, which its harness follows "
    "exactly, so each is also its command; the head camera's pose from the neck's angles at the head profile's CAD "
    'mount; no head effort'
)


def with_neck_head(frame):
    """A rendered frame with the virtual head's reading (`head`: helm.head_teleop.HeadTeleop.sample) and the head
    camera's pose for it (`head_pose`), for the 16-axis episode writer: the arms' 14 axes, then the head's raw servo
    positions as the robot records its own (each also the command: the head's harness follows its commands exactly),
    and its sample: the reading's time, the neck's two CAD angles and the camera's pose. A reading newer than the arms'
    paired sample, which the writer refuses, goes as no head sample. Head efforts are NaN (masked); the simulation
    records no velocities, the arms' or the head's."""
    from robot_platform.data.roster import HEAD_AXES, HEAD_JOINTS

    reading = frame['head']
    head = tuple(float(reading['position'][motor]) for motor in HEAD_AXES)
    result = {key: value for key, value in frame.items() if key not in ('head', 'head_pose')}
    result.update(q=tuple(frame['q']) + head, qcmd=tuple(frame['qcmd']) + head)
    if frame.get('torques') is not None:
        result['torques'] = tuple(frame['torques']) + (float('nan'),) * len(HEAD_AXES)
    if reading['time'] <= frame['source_time']:
        result['head'] = {
            'time': float(reading['time']),
            'angles': [float(reading['angles'][joint]) for joint in HEAD_JOINTS],
            'camera_pose': [float(v) for v in frame['head_pose']],
        }
    return result


# Driven grippers: the rotor's inertia rides on the drive hinge as armature. The rotor and jaw bodies need some mass
# to move at all; these are deliberately tiny next to the reflected rotor inertia (0.002 kg m2 at the motor is about
# 24 kg at a jaw through 9.2 mm/rad). The gear train is held as stiff as the physics step resolves.
DRIVE_BODY_MASS, DRIVE_BODY_INERTIA = 1e-3, 1e-8
JAW_BODY_MASS, JAW_BODY_INERTIA = 1e-3, 1e-8
# MuJoCo's soft constraints are acceleration-level: with a light jaw, a default-impedance coupling stretches
# millimetres under a few newtons. Near-unit impedance holds the gear train, and a 1 ms contact time constant keeps
# the pads within a fraction of a millimetre of the cube at hundreds of newtons. Numerical choices, not measurements.
TRANSMISSION_SOLREF, TRANSMISSION_SOLIMP = (2 * PHYSICS_DT, 1.0), (0.9999, 0.9999, 0.001)
GRIP_SOLREF, GRIP_SOLIMP = (2 * PHYSICS_DT, 1.0), (0.99, 0.999, 0.001)
# A finger's paddle collides as convex pieces of its CAD surface, FINGER_SLICE slabs along it. The paddle ends where
# the finger's cross-section narrows below FINGER_NECK of its widest: above it, its rack and pinion mount sits inside
# the gripper.
FINGER_SLICE, FINGER_NECK = 0.005, 0.8  # m, share
_FINGER_PIECES = {}  # _finger_pieces by posed finger surface.
DRIVE_FIELDS = ('inertia', 'friction', 'viscous', 'max_effort')
# As fast as a driven jaw slides (its drive's 10 rad/s, 9.2 mm a radian, and a little more): how far one may have gone
# from where it was when its audits are worked out ahead.
JAW_SPEED_M_S = 0.1
PENETRATION_M = 0.002  # A robot geom this deep in the table, the bucket or the other arm is a forbidden contact.
# A fiducial tag is drawn as flat boxes stacked this far apart on the table top: its white label, the black square on
# that and the code's white cells on top, so the renderer draws each over the one below. A drawing order, not the
# paper's thickness, which is not modelled.
FIDUCIAL_LAYER = 0.0001  # m
# The real Minerva is black all over, but drawn pitch black its grippers vanished against the black table (the user,
# 2026-10-18: "The whole robot shouldn't be pitch black, make it a rather dark gray"). Every robot geom, its CAD visuals
# and its collision proxies alike, is drawn in the look's dark grey (room.LOOK['robot_grey'], or the workcell's own look)
# with a little specular, so that its edges read, and no reflection. The source model's colours are not used.
ROBOT_MATERIAL = 'task/robot/dark_grey'
ROBOT_RGBA = (room.LOOK['robot_grey'],) * 3 + (1.0,)
ROBOT_FINISH = {
    'rgba': list(ROBOT_RGBA),
    'specular': room.ROBOT_SPECULAR,
    'shininess': room.ROBOT_SHININESS,
    'reflectance': 0.0,
    'source': room.LOOK_SOURCE,
}
# How the scene renders: no shadows or reflections (each camera's image costs one pass), no fog; the room backdrop
# (skybox) and its horizon haze, which fades the floor plane's far edge into the backdrop.
RENDER_FLAGS = {
    'mjRND_SHADOW': False,
    'mjRND_REFLECTION': False,
    'mjRND_FOG': False,
    'mjRND_SKYBOX': True,
    'mjRND_HAZE': True,
}
ROOM_BACKDROP = 'task/room/backdrop'
ROOM_FLOOR = 'task/room/floor'


def scene_look(workcell):
    """The scene's look: room.LOOK with the workcell's own values over it."""
    return dict(room.LOOK, **workcell.look)


def robot_finish(workcell):
    """The robot's finish in `workcell`'s look (ROBOT_FINISH with its grey)."""
    grey = scene_look(workcell)['robot_grey']
    return dict(
        ROBOT_FINISH,
        rgba=[grey, grey, grey, 1.0],
        source=room.LOOK_SOURCE
        if 'robot_grey' not in workcell.look
        else workcell.sources.get('look.robot_grey', "the workcell's look"),
    )


def _world_aabbs(model, data, ids):
    """Conservative world bounds of compiled local geom bounds, including rotation."""
    local = model.geom_aabb[ids]
    rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
    centers = data.geom_xpos[ids] + np.einsum('nij,nj->ni', rotation, local[:, :3])
    half_sizes = np.einsum('nij,nj->ni', np.abs(rotation), local[:, 3:])
    return centers, half_sizes


def _numbers(values):
    return ' '.join(str(float(v)) for v in values)


def _yaw_quat(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _environment(world, workcell, grip_contact=False):
    """The workcell's floor, table (with its trim and legs), open bucket and free cube. Returns the static geoms.
    `grip_contact` gives the cube the driven grippers' stiff contact (GRIP_SOLREF, GRIP_SOLIMP)."""
    w = workcell
    # The floor is the room's wood (room.floor_texture), its colour the look's floor tone: the workcell's floor colour
    # is not used.
    floor = ET.SubElement(
        world,
        'geom',
        name='task/floor',
        type='plane',
        size='2 2 .05',
        rgba=_numbers((*scene_look(w)['floor_tone'], 1.0)),
        material=ROOM_FLOOR,
        contype='1',
        conaffinity='3',
    )
    if w.floor_z:
        floor.set('pos', _numbers((0, 0, w.floor_z)))
    environment = []

    def box(name, pos, size, rgba, yaw=0.0):
        environment.append(name)
        geom = ET.SubElement(
            world,
            'geom',
            name=name,
            type='box',
            pos=_numbers(pos),
            size=_numbers(size),
            rgba=_numbers(rgba),
            contype='1',
            conaffinity='3',
            friction='1 .005 .0001',
        )
        if yaw:
            geom.set('quat', _numbers(_yaw_quat(yaw)))

    top, (cx, cy), (sx, sy), thick = w.table_top, w.table_center, w.table_size, w.table_thickness
    turn = w.table_yaw  # The table, its trim and its legs turn about the table's centre (legs placed already).
    tc, ts = math.cos(turn), math.sin(turn)
    inner = (sx / 2 - w.trim_width, sy / 2 - w.trim_width)
    if w.table_shape == 'round':
        # A disc: the same contact and friction as the box table's top.
        environment.append('task/table')
        ET.SubElement(
            world,
            'geom',
            name='task/table',
            type='cylinder',
            pos=_numbers((cx, cy, top - thick / 2)),
            size=_numbers((sx / 2, thick / 2)),
            rgba=_numbers(w.color('table')),
            contype='1',
            conaffinity='3',
            friction='1 .005 .0001',
        )
    else:
        box('task/table', (cx, cy, top - thick / 2), (inner[0], inner[1], thick / 2), w.color('table'), turn)
    if w.trim_width:
        # A border strip flush with the top: the x-side strips run the full depth, the y-side strips between them.
        for axis in (0, 1):
            for sign in (-1, 1):
                offset = [0.0, 0.0]
                offset[axis] = sign * (inner[axis] + w.trim_width / 2)
                pos = (cx + tc * offset[0] - ts * offset[1], cy + ts * offset[0] + tc * offset[1], top - thick / 2)
                size = [w.trim_width / 2, sy / 2, thick / 2] if axis == 0 else [inner[0], w.trim_width / 2, thick / 2]
                box(f'task/table/trim/{axis}/{sign}', pos, size, w.color('trim'), turn)
    under = top - thick
    for x, y in w.table_legs:
        box(
            f'task/leg/{x}/{y}',
            (x, y, (w.floor_z + under) / 2),
            (LEG_HALF, LEG_HALF, (under - w.floor_z) / 2),
            w.color('leg'),
            turn,
        )
    (bx, by), yaw = w.bucket_center, w.bucket_yaw
    c, s = math.cos(yaw), math.sin(yaw)
    half = (w.bucket_inner[0] / 2, w.bucket_inner[1] / 2)

    def at(dx, dy, z):
        return (bx + c * dx - s * dy, by + s * dx + c * dy, z)

    box(
        'task/bucket/bottom',
        at(0.0, 0.0, top + w.bucket_bottom / 2),
        (half[0], half[1], w.bucket_bottom / 2),
        w.color('bucket_bottom'),
        yaw,
    )
    for axis in (0, 1):
        for sign in (-1, 1):
            offset = [0.0, 0.0]
            offset[axis] = sign * (half[axis] + w.bucket_wall / 2)
            size = [half[0] + w.bucket_wall, half[1] + w.bucket_wall, w.bucket_height / 2]
            size[axis] = w.bucket_wall / 2
            box(
                f'task/bucket/wall/{axis}/{sign}',
                at(*offset, top + w.bucket_height / 2),
                size,
                w.color('bucket_wall'),
                yaw,
            )
    start = (w.cube_start[0], w.cube_start[1], top + w.cube_half + 0.002)
    cube = ET.SubElement(world, 'body', name='task/cube', pos=_numbers(start))
    if w.cube_start[2]:
        cube.set('quat', _numbers(_yaw_quat(w.cube_start[2])))
    ET.SubElement(cube, 'freejoint', name='task/cube/free')
    ET.SubElement(
        cube,
        'geom',
        name='task/cube/geom',
        type='box',
        size=_numbers([edge / 2 for edge in w.block]),
        mass=str(w.cube_mass),
        rgba=_numbers(w.color('cube')),
        contype='1',
        conaffinity='3',
        friction=_numbers(w.cube_friction),
        condim='4',
        solref=_numbers(GRIP_SOLREF) if grip_contact else '.004 1',
        solimp=_numbers(GRIP_SOLIMP) if grip_contact else '.95 .99 .001',
    )
    return environment


def _fiducials(world, workcell):
    """The workcell's fiducial tags, visual only: no contacts, no mass, and not among the audited environment. Each tag
    is a body in its marker frame (simulation.fiducials), flat on the table top or upright on a bucket wall, holding
    its white label, the black square and the code's white cells, one box per run of white cells along a row. The
    scene adds them after every other body, so every other body and geom keeps its index."""
    f = workcell.fiducials
    if not f:
        return
    family, square = f['family'], f['square']
    size = square / grid(family)
    paper, ink = workcell.color('fiducial_label'), workcell.color('fiducial_print')
    for tag_id, x, y, z, yaw, tilt in f['tags']:
        # Turned `yaw` about z, then tipped `tilt` about the marker's own x axis (fiducials.marker_axes).
        quat = (
            math.cos(yaw / 2) * math.cos(tilt / 2),
            math.cos(yaw / 2) * math.sin(tilt / 2),
            math.sin(yaw / 2) * math.sin(tilt / 2),
            math.sin(yaw / 2) * math.cos(tilt / 2),
        )
        body = ET.SubElement(
            world, 'body', name=f'task/fiducial/{tag_id}', pos=_numbers((x, y, z)), quat=_numbers(quat)
        )

        def flat(name, center, half, layer, rgba):
            ET.SubElement(
                body,
                'geom',
                name=f'task/fiducial/{tag_id}/{name}',
                type='box',
                pos=_numbers((*center, (layer - 0.5) * FIDUCIAL_LAYER)),
                size=_numbers((*half, FIDUCIAL_LAYER / 2)),
                rgba=_numbers(rgba),
                contype='0',
                conaffinity='0',
                mass='0',
            )

        flat('label', (0.0, -f['tag_offset']), (f['label'][0] / 2, f['label'][1] / 2), 1, paper)
        flat('square', (0.0, 0.0), (square / 2, square / 2), 2, ink)
        for row, first, last in white_runs(family, tag_id):
            (x0, y0), (x1, _) = cell_center(family, square, row, first), cell_center(family, square, row, last)
            flat(f'cells/{row}/{first}', ((x0 + x1) / 2, y0), ((last - first + 1) * size / 2, size / 2), 3, paper)


def _camera_pixels(camera, values):
    """Give a camera element its pixels: the real camera's intrinsics when the workcell has them, else its fovy."""
    if values.get('intrinsics'):
        # The real camera's pixel intrinsics, for the image as published; its fovy follows from them. MuJoCo takes
        # pixel intrinsics only with a sensor size, of which only the ratio to the focal length matters: 1 um pixels.
        # MuJoCo's principalpixel is the image centre's offset from the principal point (workcell.head_pinhole).
        intrinsics = values['intrinsics']
        camera.set('resolution', ' '.join(str(round(v)) for v in intrinsics['resolution']))
        camera.set('sensorsize', _numbers(np.multiply(intrinsics['resolution'], 1e-6)))
        camera.set('focalpixel', _numbers(intrinsics['focalpixel']))
        camera.set('principalpixel', _numbers(intrinsics['principalpixel']))
    else:
        camera.set('fovy', str(values['fovy']))


def _drive_body(wrist, side, drive):
    """A gripper's motor as a hinge on its wrist: the rotor's inertia as armature, its friction and damping."""
    body = ET.SubElement(wrist, 'body', name=f'task/{side}_gripper/drive')
    # The rotor's inertia rides on the joint (armature); the body only needs a nonzero mass to move.
    ET.SubElement(
        body, 'inertial', pos='0 0 0', mass=str(DRIVE_BODY_MASS), diaginertia=_numbers([DRIVE_BODY_INERTIA] * 3)
    )
    ET.SubElement(
        body,
        'joint',
        name=f'task/{side}_gripper/drive',
        type='hinge',
        axis='0 0 1',
        armature=str(drive['inertia']),
        frictionloss=str(drive['friction']),
        damping=str(drive['viscous']),
    )


def _edges(vertices, faces):
    """Each face edge's two end points."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return vertices[edges[:, 0]], vertices[edges[:, 1]]


def _surface_points(vertices, edges, z0, z1):
    """A mesh's surface points in the slab z0..z1: its vertices inside, and its edges' crossings of the slab's planes
    (a long straight face has no vertices inside a slab)."""
    a, b = edges
    points = [vertices[(vertices[:, 2] >= z0) & (vertices[:, 2] <= z1)]]
    for plane in (z0, z1):
        crossing = (a[:, 2] - plane) * (b[:, 2] - plane) < 0
        share = (plane - a[crossing, 2]) / (b[crossing, 2] - a[crossing, 2])
        points.append(a[crossing] + share[:, None] * (b[crossing] - a[crossing]))
    return np.unique(np.round(np.concatenate(points), 7), axis=0)


def _paddle_top(vertices, edges):
    """Where a finger's paddle ends: going up from its tip in 1 mm slabs (the finger points down in the model's
    default pose), the first whose cross-section is narrower than FINGER_NECK of the widest below it. The paddle
    widens all the way up (12 to 54 mm); the rack and pinion mount above it is a 22-30 mm neck."""
    bottom, top = vertices[:, 2].min(), vertices[:, 2].max()
    widest, z = 0.0, bottom
    while z < top - 0.001:
        points = _surface_points(vertices, edges, z, z + 0.001)
        if len(points):
            width = (points[:, :2].max(axis=0) - points[:, :2].min(axis=0)).max()
            if width < FINGER_NECK * widest:
                return z
            widest = max(widest, width)
        z += 0.001
    return top


def _finger_pieces(vertices, faces):
    """A finger's paddle as convex pieces: its surface points slab by slab from the tip (FINGER_SLICE). Each piece's
    convex hull follows the paddle's taper and chamfers, where axis-aligned boxes over the same slabs stuck out up to
    15 mm. Built once per posed finger surface in a process (a trial's scene and its planner's share them)."""
    key = hashlib.sha256(vertices.tobytes() + faces.tobytes()).digest()
    if key not in _FINGER_PIECES:
        edges = _edges(vertices, faces)
        bottom, end = vertices[:, 2].min(), _paddle_top(vertices, edges)
        pieces, z = [], bottom
        while z < end - 1e-9:
            points = _surface_points(vertices, edges, z, min(z + FINGER_SLICE, end))
            if len(points) >= 4 and np.all(points.max(axis=0) - points.min(axis=0) > 1e-4):
                pieces.append(points)
            z = min(z + FINGER_SLICE, end)
        _FINGER_PIECES[key] = tuple(pieces)
    return _FINGER_PIECES[key]


def _scene_xml(source, fk_model, fk_data, visual_mode='cad', workcell=SYNTHETIC, drives=None, neck=None):
    """Flatten CAD bodies into mocap bodies, preserving local visual/collision geometry. With `neck`
    (simulation.neck.Neck), the neck's links are drawn and the head camera rides on it; without, the XML is as before.

    The source's placeholder inertias and joints are deliberately not copied. All
    CAD collision geoms collide with the cube. Robot/environment penetration is
    measured separately because two kinematic bodies cannot react to each other.

    With `drives` ({side: inertia, friction, viscous, max_effort, scale, offset, mimic}), each gripper's two jaws
    instead slide on their wrist, coupled to a motor hinge by the gripper's transmission, so contact pushes back
    on the motor. The arms stay kinematic.
    """
    import mujoco

    mujoco.mj_kinematics(fk_model, fk_data)
    source = Path(source).resolve()
    original = ET.parse(source).getroot()
    # scene.xml is a presentation wrapper; its single include holds the robot.
    if original.find('include') is not None:
        source = source.parent / original.find('include').get('file')
        original = ET.parse(source).getroot()
    root = ET.Element('mujoco', model='minerva_cube_handoff_v1')
    ET.SubElement(root, 'compiler', angle='radian', meshdir=str((source.parent / '..').resolve()))
    ET.SubElement(root, 'option', timestep=str(PHYSICS_DT), gravity='0 0 -9.81', integrator='implicitfast')
    ET.SubElement(root, 'size', njmax='4000', nconmax='1000')
    look = scene_look(workcell)
    warm = room.kelvin_rgb(look['light_kelvin'])  # The lights' colour, as bright as white light.
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'headlight', ambient=_numbers(0.35 * warm), diffuse=_numbers(0.7 * warm))
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960', azimuth='90', elevation='-20')
    # The floor plane's far edge fades into the backdrop's colour at the floor's horizon (room.HAZE).
    ET.SubElement(visual, 'map', haze=str(room.HAZE_SPAN))
    ET.SubElement(visual, 'rgba', haze=_numbers((*(np.asarray(room.HAZE) * look['room_tone']), 1.0)))
    # The look in the XML, so that the scene's hash tells looks apart: the backdrop's tone is applied after compiling.
    root.append(
        ET.Comment(
            ' look '
            + json.dumps({k: v if isinstance(v, float) else list(v) for k, v in look.items()}, sort_keys=True)
            + ' '
        )
    )
    ET.SubElement(root, 'statistic', center='0 -.15 .65', extent='1.3')
    root.append(copy.deepcopy(original.find('asset')))
    asset = root.find('asset')
    finish = robot_finish(workcell)
    ET.SubElement(
        asset,
        'material',
        name=ROBOT_MATERIAL,
        rgba=_numbers(finish['rgba']),
        specular=str(finish['specular']),
        shininess=str(finish['shininess']),
        reflectance=str(finish['reflectance']),
    )
    # The room: its backdrop as the skybox (room.backdrop, painted and blurred), and its wood on the floor plane.
    ET.SubElement(
        asset,
        'texture',
        name=ROOM_BACKDROP,
        type='skybox',
        **{f'file{face}': (room.ASSETS / f'{face}.png').as_posix() for face in room.FACES},
    )
    ET.SubElement(asset, 'texture', name=ROOM_FLOOR, type='2d', file=(room.ASSETS / 'floor.png').as_posix())
    ET.SubElement(
        asset,
        'material',
        name=ROOM_FLOOR,
        texture=ROOM_FLOOR,
        texrepeat='1 1',
        texuniform='false',
        specular='.15',
        shininess='.2',
        reflectance='0',
    )
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -1 2.5', dir='0 .3 -1', directional='true', diffuse=_numbers(0.7 * warm))
    environment = _environment(world, workcell, grip_contact=drives is not None)
    bodies, collision_names, pieces = [], [], None
    flats = {}
    jaw_side = {jaw: side for side, pair in JAW_BODIES.items() for jaw in pair}
    for body in original.find('worldbody').iter('body'):
        name = body.get('name')
        if not body.findall('geom'):
            continue
        if drives is not None and name in jaw_side:
            # A driven jaw keeps its CAD placement on the wrist and its slide joint; it is not a mocap body.
            side = jaw_side[name]
            bid = mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_BODY, name)
            parent = mujoco.mj_id2name(fk_model, mujoco.mjtObj.mjOBJ_BODY, int(fk_model.body_parentid[bid]))
            if parent != WRISTS[side] or parent not in flats:
                raise ValueError(f'driven jaw {name} must hang directly from the {side} wrist, not {parent}')
            flat = ET.SubElement(
                flats[parent],
                'body',
                name=name,
                pos=_numbers(fk_model.body_pos[bid]),
                quat=_numbers(fk_model.body_quat[bid]),
            )
            joints = body.findall('joint')
            if len(joints) != 1 or joints[0].get('type') != 'slide':
                raise ValueError(f'driven jaw {name} needs exactly one slide joint')
            slide = ET.SubElement(
                flat,
                'joint',
                name=joints[0].get('name'),
                type='slide',
                axis=joints[0].get('axis', '0 0 1'),
                limited='true',
                range=_numbers(
                    fk_model.jnt_range[mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_JOINT, joints[0].get('name'))]
                ),
            )
            if joints[0].get('pos'):
                slide.set('pos', joints[0].get('pos'))
            ET.SubElement(
                flat, 'inertial', pos='0 0 0', mass=str(JAW_BODY_MASS), diaginertia=_numbers([JAW_BODY_INERTIA] * 3)
            )
        else:
            flat = ET.SubElement(world, 'body', name=name, mocap='true')
            bodies.append(name)
        flats[name] = flat
        for geom in body.findall('geom'):
            item = copy.deepcopy(geom)
            collides = '/collision/' in item.get('name', '')
            if visual_mode == 'collision_proxy' and not collides:
                continue
            item.set('contype', '2' if collides else '0')
            item.set('conaffinity', '1' if collides else '0')
            if (
                collides
                and name in {n for pair in JAW_BODIES.values() for n in pair}
                and Path(item.get('mesh', '')).name.startswith(('part_40', 'part_41'))
            ):
                # A convex hull of the concave one-piece finger fills the open jaw. The finger's paddle collides as
                # convex pieces of its CAD surface instead (_finger_pieces), so the cube cannot pass through it, nor
                # one gripper's fingers through the other's. The straight terminal 30 mm keeps a box (terminal_pad)
                # that only marks the grasp frame (evaluation.reach) and collides with nothing.
                gid = mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_GEOM, item.get('name'))
                bid = int(fk_model.geom_bodyid[gid])
                mid = int(fk_model.geom_dataid[gid])
                start, count = int(fk_model.mesh_vertadr[mid]), int(fk_model.mesh_vertnum[mid])
                vertices = (
                    fk_model.mesh_vert[start : start + count] @ fk_data.geom_xmat[gid].reshape(3, 3).T
                    + fk_data.geom_xpos[gid]
                )
                tip = vertices[vertices[:, 2] < vertices[:, 2].min() + 0.030001]
                lo, hi = tip.min(axis=0), tip.max(axis=0)
                rotation = fk_data.xmat[bid].reshape(3, 3)
                center = rotation.T @ ((lo + hi) / 2 - fk_data.xpos[bid])
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, rotation.T.reshape(9))
                faces = fk_model.mesh_face[
                    int(fk_model.mesh_faceadr[mid]) : int(fk_model.mesh_faceadr[mid]) + int(fk_model.mesh_facenum[mid])
                ]
                pieces = []
                for k, points in enumerate(_finger_pieces(vertices, faces)):
                    piece_name = f'{item.get("name")}/finger/{k}'
                    # Body-frame vertices with no faces: MuJoCo makes the piece their convex hull.
                    ET.SubElement(
                        asset,
                        'mesh',
                        name=piece_name,
                        vertex=_numbers(((points - fk_data.xpos[bid]) @ rotation).ravel()),
                    )
                    piece = copy.deepcopy(item)
                    for key in ('pos', 'quat'):
                        piece.attrib.pop(key, None)
                    piece.set('name', piece_name)
                    piece.set('mesh', piece_name)
                    pieces.append(piece)
                ET.SubElement(
                    flat,
                    'geom',
                    name=item.get('name') + '/terminal_pad',
                    type='box',
                    pos=_numbers(center),
                    quat=_numbers(quat),
                    size=_numbers((hi - lo) / 2),
                    contype='0',
                    conaffinity='0',
                    group='5',
                    rgba='0 0 0 0',
                )
            for element in pieces if pieces is not None else [item]:
                # Dark grey (robot_finish). Colour only: no contact or mass changes.
                element.set('rgba', _numbers(finish['rgba']))
                element.set('material', ROBOT_MATERIAL)
                if collides:
                    collision_names.append(element.get('name'))
                    element.set('friction', '1 .005 .0001')
                    element.set('condim', '4')
                    element.set('solref', '.004 1')
                    if drives is not None and '/finger/' in element.get('name', ''):
                        element.set('solref', _numbers(GRIP_SOLREF))
                        element.set('solimp', _numbers(GRIP_SOLIMP))
                flat.append(element)
            pieces = None
        for side, wrist in WRISTS.items():
            if name == wrist:
                # The wrist camera's local optical direction follows the tool. A workcell with a calibrated camera
                # gives its place on this link and its pixels; otherwise a synthetic viewpoint.
                calibrated = workcell.wrist_cameras.get(side)
                if calibrated:
                    wrist_camera = ET.SubElement(
                        flat,
                        'camera',
                        name=f'{side}_wrist',
                        pos=_numbers(calibrated['pos']),
                        xyaxes=_numbers(calibrated['xyaxes']),
                    )
                    _camera_pixels(wrist_camera, calibrated)
                else:
                    ET.SubElement(
                        flat, 'camera', name=f'{side}_wrist', pos='0 .035 .035', xyaxes='1 0 0 0 .606 .795', fovy='85'
                    )
    head = workcell.head_camera
    if neck is None:
        # Head overview is fixed to the unactuated torso, aimed at the workspace; the workcell places it.
        camera = ET.SubElement(world, 'camera', name='head', pos=_numbers(head['pos']), xyaxes=_numbers(head['xyaxes']))
    else:
        # The simulated neck (simulation.neck): its links drawn only (no contact), and the head camera riding on it,
        # posed from the neck's angles (MinervaTaskScene.set_head). The camera's pixels are the workcell's camera's.
        for link, visuals in neck.visuals.items():
            body = ET.SubElement(world, 'body', name=f'neck/{link}', mocap='true')
            for index, (mesh, scale, local) in enumerate(visuals):
                name = f'neck/{link}/{index}'
                ET.SubElement(asset, 'mesh', name=name, file=Path(mesh).as_posix(), scale=_numbers(scale))
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, local[:3, :3].reshape(-1))
                ET.SubElement(
                    body,
                    'geom',
                    name=f'{name}/visual',
                    type='mesh',
                    mesh=name,
                    pos=_numbers(local[:3, 3]),
                    quat=_numbers(quat),
                    group=str(NECK_GROUP),
                    contype='0',
                    conaffinity='0',
                    material=ROBOT_MATERIAL,
                )
        mount = ET.SubElement(world, 'body', name='neck/head_camera', mocap='true')
        camera = ET.SubElement(mount, 'camera', name='head', pos='0 0 0', quat='1 0 0 0')
    _camera_pixels(camera, head)
    if drives is not None:
        equality = ET.SubElement(root, 'equality')
        actuator = ET.SubElement(root, 'actuator')
        for side, drive in drives.items():
            _drive_body(flats[WRISTS[side]], side, drive)
            first, second = (f'{side}_gripper_finger_a_slide', f'{side}_gripper_finger_b_slide')
            # The transmission (jaw a = offset + scale * motor) and the mimic jaw (b = a0 + a1 * a), held stiff.
            ET.SubElement(
                equality,
                'joint',
                name=f'task/{side}_gripper/transmission',
                joint1=first,
                joint2=f'task/{side}_gripper/drive',
                polycoef=_numbers((drive['offset'], drive['scale'], 0, 0, 0)),
                solref=_numbers(TRANSMISSION_SOLREF),
                solimp=_numbers(TRANSMISSION_SOLIMP),
            )
            ET.SubElement(
                equality,
                'joint',
                name=f'task/{side}_gripper/mimic',
                joint1=second,
                joint2=first,
                polycoef=_numbers((*drive['mimic'], 0, 0, 0)),
                solref=_numbers(TRANSMISSION_SOLREF),
                solimp=_numbers(TRANSMISSION_SOLIMP),
            )
            ET.SubElement(
                actuator,
                'motor',
                name=f'task/{side}_gripper/drive',
                joint=f'task/{side}_gripper/drive',
                ctrllimited='true',
                ctrlrange=_numbers((-drive['max_effort'], drive['max_effort'])),
            )
    _fiducials(world, workcell)
    # Hidden CAD meshes still allocate/upload GPU assets in MuJoCo. Remove them
    # from the explicit proxy model; the full CAD mode retains every visual.
    used_meshes = {g.get('mesh') for g in world.iter('geom') if g.get('mesh')}
    asset = root.find('asset')
    for mesh in list(asset.findall('mesh')):
        if mesh.get('name') not in used_meshes:
            asset.remove(mesh)
    return ET.tostring(root, encoding='unicode'), bodies, collision_names, environment


@functools.lru_cache(maxsize=1)
def _fk_model(source, changed):
    """The robot's own model, which every scene poses its bodies by and none ever writes to: read once a process. It
    holds the full CAD (2.5 GB to read), and the generator and the evaluation build a scene or more for every layout."""
    import mujoco

    return mujoco.MjModel.from_xml_path(str(source))


class MinervaTaskScene:
    """Single-thread-owned MuJoCo scene. q uses receiver motor coordinates/names."""

    def __init__(
        self,
        joint_map,
        names,
        *,
        scene=SCENE,
        seed=1,
        width=320,
        height=240,
        visual_mode='collision_proxy',
        workcell=None,
        grippers=None,
        neck=None,
        backdrop=None,
    ):
        """`grippers` ({left_gripper: {inertia, friction, viscous, max_effort, source}, right_gripper: ...}) makes
        the grippers driven: their jaws move under the drive's MIT law (step_driven) and stall on what they hold.
        Without it every robot body, the jaws included, is posed kinematically (update).

        `neck` (simulation.neck.neck_spec) draws the neck and puts the head camera on it, posed by set_head from the
        neck's angles; without it the head camera is the workcell's, fixed, and the scene is as before.

        `backdrop` (real2sim.backdrop.Backdrop, or a splat map's path) draws the scanned room behind the robot, cube
        and box in every camera; the table, floor and table tags then collide but are not drawn."""
        import mujoco

        if tuple(int(x) for x in mujoco.__version__.split('.')[:2]) < (3, 15):
            raise RuntimeError('Minerva task contacts require MuJoCo >=3.15 with native geom_surfacevel support')
        if visual_mode not in {'collision_proxy', 'cad'}:
            raise ValueError('visual_mode must be collision_proxy or cad')
        self.source = Path(scene).resolve()
        self.visual_mode = visual_mode
        self.workcell = resolve_workcell(workcell)
        self.mj = mujoco
        self.names = tuple(names)
        if len(set(self.names)) != len(self.names) or not self.names:
            raise ValueError('joint names must be nonempty and unique')
        self.width, self.height = int(width), int(height)
        if min(self.width, self.height) <= 0 or self.width > 1280 or self.height > 960:
            raise ValueError('camera dimensions exceed scene framebuffer')
        self.fk_model = _fk_model(self.source, self.source.stat().st_mtime_ns)
        self.fk_data = mujoco.MjData(self.fk_model)
        self.pose = ModelPose(self.fk_model, joint_map, self.names, self.workcell.joint_zero_offsets)
        self.driven = grippers is not None
        self.grippers_spec = copy.deepcopy(grippers)
        drives = self._drive_parameters(joint_map, grippers) if self.driven else None
        from .neck import Neck

        self.neck_spec = None if neck is None else dict(neck)
        self.neck = None if neck is None else Neck(neck)
        self._head_angles = {}  # The neck's CAD angles now (set_head); its zero until the head says.
        xml, bodies, collision_names, environment = _scene_xml(
            scene, self.fk_model, self.fk_data, visual_mode, self.workcell, drives, self.neck
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        tone = np.asarray(scene_look(self.workcell)['room_tone'], dtype=float)
        if np.any(tone != 1.0):
            # The backdrop's tone (the look's room_tone) on its pixels; a renderer uploads textures when it opens.
            texture = self._id('texture', ROOM_BACKDROP)
            channels = int(self.model.tex_nchannel[texture])
            start = int(self.model.tex_adr[texture])
            count = int(self.model.tex_width[texture]) * int(self.model.tex_height[texture]) * channels
            pixels = self.model.tex_data[start : start + count].reshape(-1, channels)
            pixels[:, :3] = np.clip(np.round(pixels[:, :3] * tone), 0, 255)
        self.data = mujoco.MjData(self.model)
        self._drives = {}
        for side, drive in (drives or {}).items():
            hinge = self._id('joint', f'task/{side}_gripper/drive')
            slides = [self._id('joint', f'{side}_gripper_finger_{jaw}_slide') for jaw in 'ab']
            self._drives[side] = dict(
                drive,
                index=self.names.index(drive['motor']),
                qpos=int(self.model.jnt_qposadr[hinge]),
                dof=int(self.model.jnt_dofadr[hinge]),
                slides=[(int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])) for j in slides],
                slide=slides[0],  # Both jaws slide along one axis.
                actuator=self._id('actuator', f'task/{side}_gripper/drive'),
                wrist=self._id('body', WRISTS[side]),
                torque=0.0,
            )
        self.model.flg_surfacevel = True
        self.model.vis.quality.offsamples = 0
        self._body_pairs = [
            (self._id('body', n, self.fk_model), int(self.model.body_mocapid[self._id('body', n)])) for n in bodies
        ]
        self._fk_ids = np.array([p[0] for p in self._body_pairs])
        self._mocap_ids = np.array([p[1] for p in self._body_pairs])
        self._neck_mocap = {}
        if self.neck is not None:
            for link in (*self.neck.links, 'head_camera'):
                self._neck_mocap[link] = int(self.model.body_mocapid[self._id('body', f'neck/{link}')])
        self.cube_id = self._id('body', 'task/cube')
        self.cube_geom = self._id('geom', 'task/cube/geom')
        self.cube_qadr = int(self.model.jnt_qposadr[self._id('joint', 'task/cube/free')])
        self._collision_ids = np.array([self._id('geom', n) for n in collision_names], dtype=int)
        self._environment_ids = np.array([self._id('geom', n) for n in environment], dtype=int)
        contact_hash = hashlib.sha256()
        for gid, name in zip(self._collision_ids, collision_names):
            contact_hash.update(name.encode())
            for value in (
                self.model.geom_type[gid : gid + 1],
                self.model.geom_pos[gid],
                self.model.geom_quat[gid],
                self.model.geom_size[gid],
            ):
                contact_hash.update(value.tobytes())
            if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(self.model.geom_dataid[gid])
                first, count = int(self.model.mesh_vertadr[mid]), int(self.model.mesh_vertnum[mid])
                contact_hash.update(self.model.mesh_vert[first : first + count].tobytes())
                first, count = int(self.model.mesh_faceadr[mid]), int(self.model.mesh_facenum[mid])
                contact_hash.update(self.model.mesh_face[first : first + count].tobytes())

        self._geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(self.model.ngeom)]
        # The penetration audit checks every collision geom against the table and bucket, and one arm's against
        # the other's. Its bounds cull body against body first (_overlapping): the collision bodies, each row's body,
        # and each body's bounds in its own frame, holding every corner of its geoms' bounds.
        bodies = self.model.geom_bodyid[self._collision_ids]
        arms = [self._arm(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(b))) for b in bodies]
        self._arm_rows = {
            side: np.array([r for r, arm in enumerate(arms) if arm == side], dtype=int) for side in ('left', 'right')
        }
        self._bodies, self._row_body = np.unique(bodies, return_inverse=True)
        self._arm_bodies = {side: np.unique(self._row_body[rows]) for side, rows in self._arm_rows.items()}
        corners = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
        low, high = np.full((len(self._bodies), 3), np.inf), np.full((len(self._bodies), 3), -np.inf)
        frame = np.empty(9)
        for row, gid in enumerate(self._collision_ids):
            local, body = self.model.geom_aabb[gid], self._row_body[row]
            mujoco.mju_quat2Mat(frame, self.model.geom_quat[gid])
            points = self.model.geom_pos[gid] + (local[:3] + corners * local[3:]) @ frame.reshape(3, 3).T
            low[body], high[body] = (
                np.minimum(low[body], points.min(axis=0)),
                np.maximum(high[body], points.max(axis=0)),
            )
        self._body_bounds = (low + high) / 2, (high - low) / 2
        self._jaw_ids = {
            self._id('body', n): (side, jaw) for side, ns in JAW_BODIES.items() for jaw, n in enumerate(ns)
        }
        # Contact tracking, every physics step: each geom's jaw (an index into _jaws, or -1), and the surfaces the
        # cube can come to rest on.
        self._jaws = sorted(self._jaw_ids.values())
        self._pyramidal = self.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        self._geom_jaw = np.array(
            [
                self._jaws.index(self._jaw_ids[int(b)]) if int(b) in self._jaw_ids else -1
                for b in self.model.geom_bodyid
            ],
            dtype=int,
        )
        self._table_geoms = {
            g
            for g, n in enumerate(self._geom_names)
            if n in ('task/floor', 'task/table') or (n or '').startswith('task/table/')
        }
        self._bucket_bottom = self._id('geom', 'task/bucket/bottom')
        # Driven jaws move on their own slides: their surface velocity carries only their wrist's motion.
        self._jaw_rows = {
            side: np.array(
                [
                    row
                    for row, gid in enumerate(self._collision_ids)
                    if self._jaw_ids.get(int(self.model.geom_bodyid[gid]), ('',))[0] == side
                ],
                dtype=int,
            )
            for side in self._drives
        }
        self._renderer = None
        if backdrop is not None and not hasattr(backdrop, 'draw'):
            from robot_platform.real2sim.backdrop import Backdrop

            backdrop = Backdrop(backdrop, self.workcell)
        self.backdrop = backdrop
        flat_tags = {t[0] for t in (self.workcell.fiducials or {}).get('tags', ()) if t[5] == 0.0}
        self._scanned_hidden = np.array(
            [
                g
                for g, n in enumerate(self._geom_names)
                if (n or '').startswith(('task/floor', 'task/table', 'task/leg/'))
                or any((n or '').startswith(f'task/fiducial/{t}/') for t in flat_tags)
            ],
            dtype=int,
        )
        self._q = None
        self._cube_start = None  # Where reset() puts the cube, once told: else the workcell's start.
        self.seed = int(seed)
        workcell = self.workcell
        placeholders = workcell.placeholders()
        gripper_drives = {
            drive['motor']: {key: drive[key] for key in (*DRIVE_FIELDS, 'scale', 'offset', 'source')}
            for drive in self._drives.values()
        }
        self.capabilities = {
            'schema': 1,
            'data_source': 'simulation',
            'evidence': 'synthetic',
            'joint_names': list(self.names),
            'motor_to_model_joint_map': copy.deepcopy(joint_map),
            'robot_motion': (
                'ArmPlant motor response; FK-posed MuJoCo mocap arms; grippers driven in MuJoCo by the '
                "drive's MIT law through their transmission"
                if self.driven
                else 'ArmPlant motor response; FK-posed MuJoCo mocap bodies'
            ),
            'object_physics': 'MuJoCo free cube with robot, table and bucket contacts',
            'finger_collision': "convex pieces of each finger paddle's CAD surface in 5 mm slices (its rack and pinion "
            'mount, inside the gripper, omitted); a terminal 30 mm pad box marks the grasp frame only',
            'other_robot_collision': 'source CAD convex meshes',
            'attachment_assistance': False,
            'coupled_robot_dynamics': 'grippers only: contact pushes back on the gripper drives'
            if self.driven
            else False,
            'gripper_drives': gripper_drives or None,
            'robot_self_collision': False,
            **(
                {
                    'neck': {
                        'model_profile': self.neck.spec['model_profile'],
                        'links': list(self.neck.links),
                        'drawn_only': True,
                        'head_camera': f"on the neck's {self.neck.spec['camera']['link']} at the head profile's CAD mount "
                        f"{self.neck.spec['camera']['origin_m']} m, with the workcell camera's pixels",
                    }
                }
                if self.neck is not None
                else {}
            ),
            'robot_environment_response': False,
            'robot_environment_penetration_audit': True,
            'robot_robot_penetration_audit': True,
            'collision_geometries': collision_names,
            'contact_geometry_sha256': contact_hash.hexdigest(),
            'mesh_vertices': int(self.model.nmeshvert),
            'mesh_faces': int(self.model.nmeshface),
            'render_geometry_count': int(sum(self.model.geom_group == (3 if visual_mode == 'collision_proxy' else 2))),
            'scene_sha256': hashlib.sha256(xml.encode()).hexdigest(),
            'physics_timestep_s': PHYSICS_DT,
            'mujoco_version': mujoco.__version__,
            'moving_contact_velocity': 'native MuJoCo geom_surfacevel from finite-difference FK poses',
            'task_parameters': {
                'cube_edge_m': workcell.cube_edge,
                'cube_size_m': list(workcell.block),
                'cube_mass_kg': workcell.cube_mass,
                'friction': list(workcell.cube_friction),
                'table_top_m': workcell.table_top,
                'cube_start_m': [
                    workcell.cube_start[0],
                    workcell.cube_start[1],
                    workcell.table_top + workcell.cube_half + 0.002,
                ],
                'bucket_center_m': list(workcell.bucket_center),
                'bucket_inner_m': list(workcell.bucket_inner),
                'bucket_height_m': workcell.bucket_height,
            },
            'workcell': workcell.describe(),
            'workcell_placeholders': placeholders,
            'contact_parameters_measured': False,
            'sim2real_validated': False,
            'cameras': list(CAMERAS),
            'camera_calibration': 'wrist cameras placed by the workcell (pinhole: lens distortion not rendered)'
            if workcell.wrist_cameras
            else 'synthetic task viewpoints',
            'joint_zero_offsets_rad': dict(workcell.joint_zero_offsets),
            'visual_mode': visual_mode,
            'visual_geometry': 'source collision meshes' if visual_mode == 'collision_proxy' else 'full CAD visuals',
            'robot_finish': dict(
                robot_finish(workcell), note='every robot geom; appearance variation leaves the robot alone'
            ),
            'look': {
                key: value if isinstance(value, float) else list(value) for key, value in scene_look(workcell).items()
            },
            'room_backdrop': room.provenance(),
            **({'scanned_backdrop': self.backdrop.describe()} if self.backdrop is not None else {}),
            'render_shadows': False,
            'render_reflections': False,
            'offscreen_msaa': 0,
            'limitations': (
                [
                    'Arm motion ignores contact reaction; the grippers feel it through their drives, whose '
                    "inertia and friction are nominal and whose torque limit is the receiver's max_effort"
                ]
                if self.driven
                else ['Robot motion ignores contact reaction and motor force limits at the fingers']
            )
            + [
                'Fingers collide by their paddles, as convex 5 mm slices of the CAD surface; other meshes are convex',
                'Real contact properties are unmeasured',
                "Kinematic robot/environment penetration, or one arm's into the other's, invalidates episode "
                'eligibility',
            ]
            + (
                [
                    "Fiducial tags are drawn as their codes on plain white labels, without the labels' "
                    'text and scale; they are visual only'
                ]
                if workcell.fiducials
                else []
            )
            + ([f'Workcell {workcell.name}: not yet measured: {", ".join(placeholders)}'] if placeholders else []),
        }
        self.reset()

    def _id(self, kind, name, model=None):
        value = self.mj.mj_name2id(model or self.model, getattr(self.mj.mjtObj, f'mjOBJ_{kind.upper()}'), name)
        if value < 0:
            raise ValueError(f'scene lacks {kind} {name}')
        return value

    def _arm(self, body):
        """'left' or 'right' for a body on that arm of the robot model (its own or an ancestor's joint says so)."""
        m = self.fk_model
        bid = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_BODY, body or '')
        while bid > 0:
            for j in range(int(m.body_jntadr[bid]), int(m.body_jntadr[bid]) + int(m.body_jntnum[bid])):
                name = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_JOINT, j) or ''
                if name.startswith(('left_', 'right_')):
                    return name.split('_', 1)[0]
            bid = int(m.body_parentid[bid])
        return None

    def _drive_parameters(self, joint_map, grippers):
        """{side: drive values} for driven grippers: the receiver's drive values and the model's transmission."""
        mj, drives = self.mj, {}
        for side in ('left', 'right'):
            motor, first, second = f'{side}_gripper', f'{side}_gripper_finger_a_slide', f'{side}_gripper_finger_b_slide'
            spec = (grippers or {}).get(motor)
            if motor not in self.names or not isinstance(spec, dict):
                raise ValueError(f'driven grippers need {motor} among the joints and its drive values')
            row = joint_map.get(first)
            if not row or row.get('actuator') != motor:
                raise ValueError(f'the joint map does not drive {first} from {motor}')
            mimic = [
                (float(self.fk_model.eq_data[e][0]), float(self.fk_model.eq_data[e][1]))
                for e in range(self.fk_model.neq)
                if self.fk_model.eq_type[e] == mj.mjtEq.mjEQ_JOINT
                and mj.mj_id2name(self.fk_model, mj.mjtObj.mjOBJ_JOINT, self.fk_model.eq_obj1id[e]) == second
                and mj.mj_id2name(self.fk_model, mj.mjtObj.mjOBJ_JOINT, self.fk_model.eq_obj2id[e]) == first
            ]
            if len(mimic) != 1:
                raise ValueError(f'the model needs one mimic equality from {first} to {second}')
            values = {key: float(spec[key]) for key in DRIVE_FIELDS}
            if (
                not all(math.isfinite(v) for v in values.values())
                or values['inertia'] <= 0
                or values['friction'] < 0
                or values['viscous'] < 0
                or values['max_effort'] <= 0
            ):
                raise ValueError(f'{motor} drive values must be finite, with positive inertia and torque limit')
            drives[side] = dict(
                values,
                motor=motor,
                scale=float(row['scale']),
                offset=float(row['offset']),
                mimic=mimic[0],
                source=str(spec.get('source', '')),
            )
        return drives

    def _pose(self, q):
        self.pose.apply(self.fk_data, q)
        self.data.mocap_pos[self._mocap_ids] = self.fk_data.xpos[self._fk_ids]
        self.data.mocap_quat[self._mocap_ids] = self.fk_data.xquat[self._fk_ids]

    def set_head(self, angles):
        """Pose the simulated neck and the head camera on it at the neck's CAD angles ({neck_z, neck_y}: rad). It only
        moves what is drawn: the neck has no contact, and the arms and the cube take the same steps with it."""
        if self.neck is None:
            raise RuntimeError('this scene has no neck (MinervaTaskScene(neck=...))')
        self._head_angles = {joint: float(angles[joint]) for joint in self.neck.camera.joints}
        self._place_neck()

    def _place_neck(self):
        if self.neck is None:
            return
        frames = dict(
            self.neck.link_poses(self._head_angles),
            head_camera=self.neck.camera_frame(self._head_angles) @ self._head_mount(),
        )
        quat = np.empty(4)
        for link, mocap in self._neck_mocap.items():
            frame = frames[link]
            self.mj.mju_mat2Quat(quat, np.ascontiguousarray(frame[:3, :3]).reshape(-1))
            self.data.mocap_pos[mocap], self.data.mocap_quat[mocap] = frame[:3, 3], quat

    def _head_mount(self):
        """The measured head camera's place in the CAD camera's frame (4x4, MuJoCo camera axes): the workcell's head
        camera pose, taken at the neck angles it names (head_camera['neck_angles']), against the CAD camera there.
        The identity for a workcell that names none: the camera then sits at the CAD mount."""
        if getattr(self, '_measured_head_mount', None) is None:
            head, mount = self.workcell.head_camera, np.eye(4)
            if head.get('neck_angles'):
                x, up = np.asarray(head['xyaxes'][:3], dtype=float), np.asarray(head['xyaxes'][3:], dtype=float)
                x = x / np.linalg.norm(x)
                up = up - (up @ x) * x
                up = up / np.linalg.norm(up)
                measured = np.eye(4)
                measured[:3, :3], measured[:3, 3] = np.column_stack([x, up, np.cross(x, up)]), head['pos']
                at = dict(zip(('neck_z', 'neck_y'), head['neck_angles']))
                mount = np.linalg.inv(self.neck.camera_frame(at)) @ measured
            self._measured_head_mount = mount
        return self._measured_head_mount

    def head_camera_pose(self):
        """The head camera's optical pose [x, y, z, qx, qy, qz, qw] in the robot frame now (the neck's), as the robot's
        head pose feed gives it; None without a neck."""
        return None if self.neck is None else self.neck.camera_pose7(self._head_angles)

    def head_sample(self):
        """The head now as the robot's head pose feed carries it (neck.head_pose.HeadPoseFeed): the neck's joints,
        the head camera's pose at their zero, their angles and the camera's pose. None without a neck."""
        if self.neck is None:
            return None
        from robot_platform.neck.head_pose import pose7

        joints = list(self.neck.camera.joints)
        return {
            'joints': joints,
            'zero': pose7(self.neck.camera.zero),
            'angles': [self._head_angles.get(joint, 0.0) for joint in joints],
            'pose': self.head_camera_pose(),
        }

    def head_angles(self):
        """The neck's angles ({joint: rad}) the scene is posed at; empty at the neck's zero before any were set."""
        return dict(self._head_angles)

    def _place_drives(self, q):
        """Set each driven gripper to its motor coordinate in `q` at rest, its jaws where the transmission puts them."""
        for drive in self._drives.values():
            motor = float(q[drive['index']])
            first = drive['offset'] + drive['scale'] * motor
            self.data.qpos[drive['qpos']] = motor
            self.data.qvel[drive['dof']] = 0.0
            for (address, dof), value in zip(drive['slides'], (first, drive['mimic'][0] + drive['mimic'][1] * first)):
                self.data.qpos[address], self.data.qvel[dof] = value, 0.0
            self.data.ctrl[drive['actuator']] = drive['torque'] = 0.0

    def gripper_state(self):
        """{motor: (q, v, torque)} of each driven gripper: its motor coordinate, speed and last drive torque."""
        return {
            drive['motor']: (
                float(self.data.qpos[drive['qpos']]),
                float(self.data.qvel[drive['dof']]),
                float(drive['torque']),
            )
            for drive in self._drives.values()
        }

    def reset(self, seed=None, cube=None):
        """The scene from its start, the robot where it is. `cube` (recorded_scene.cube_pose) is where the cube starts
        from now on, at this reset and later ones, instead of at the workcell's own start."""
        if cube is not None:
            self._cube_start = cube_pose(cube)
        if seed is not None:
            self.seed = int(seed)
        self.mj.mj_resetData(self.model, self.data)
        if self._cube_start is not None:
            address = self.cube_qadr
            self.data.qpos[address : address + 3] = self._cube_start['position']
            self.data.qpos[address + 3 : address + 7] = self._cube_start['quaternion']
        self.model.geom_surfacevel[:] = 0.0
        self.run_id = uuid.uuid4().hex
        self.events = []
        self.first_gripper = None
        self.handoff = False
        self._overlap = False
        self._grasp_time = {'left': 0.0, 'right': 0.0}
        self._bucket_time = 0.0
        self.bucket_settled = False
        self.success = False
        self.dropped = False
        self._drop_time = 0.0
        self._invalid_contacts = {}
        self._audited_poses = None
        self._clear_bounds, self._clear_wait = None, 0  # _clear_of_everything
        self._environment_kept = None  # _environment_bounds
        self._ahead = getattr(self, '_ahead', None)  # _posed_steps_ahead's own data, kept across resets
        self._contacts = {'left': [], 'right': []}
        self._touched = set()  # The geoms on the cube bearing force (snapshot() names them).
        w = self.workcell
        # What _track_contacts compares every physics step, by the expressions it compared before, taken once.
        self._task_bounds = {
            'raised_z': w.table_top + w.cube_half + 0.025,
            'bucket_x': w.bucket_center[0],
            'bucket_y': w.bucket_center[1],
            'bucket_cos': math.cos(w.bucket_yaw),
            'bucket_sin': math.sin(w.bucket_yaw),
            'inside_x': w.bucket_inner[0] / 2 - min(w.block) / 2,
            'inside_y': w.bucket_inner[1] / 2 - min(w.block) / 2,
            'table_top': w.table_top,
            'inside_top': w.table_top + w.bucket_bottom + max(w.block) / 2 + 0.008,
        }
        q = self._q if self._q is not None else np.zeros(len(self.names))
        self._pose(q)
        self._place_drives(q)
        self._place_neck()  # Resetting the data put the neck's bodies back at their XML places.
        self.mj.mj_forward(self.model, self.data)
        self._emit('reset')
        return self.snapshot()

    def _emit(self, kind, **values):
        self.events.append(dict(kind=kind, scene_time=float(self.data.time), **values))

    def update(self, q, dt):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.names),) or not np.all(np.isfinite(q)):
            raise ValueError('q must contain one finite motor coordinate per named joint')
        if not math.isfinite(dt) or dt <= 0 or dt > 0.1:
            raise ValueError('scene dt must be finite in (0, .1] seconds')
        count = round(dt / PHYSICS_DT)
        if count < 1 or abs(count * PHYSICS_DT - dt) > 1e-8:
            raise ValueError('scene dt must be an integer number of physics steps')
        if self._q is None:
            self._pose(q)
            self._place_drives(q)
            self.mj.mj_kinematics(self.model, self.data)
        start = self._q if self._q is not None else q
        warning = int(self.data.warning.number.sum())
        if self._drives:
            self._posed_steps(start, q, count)
        else:
            self._posed_steps_ahead(start, q, count)
        self._q = q.copy()
        self.mj.mj_forward(self.model, self.data)
        if not np.all(np.isfinite(self.data.qpos)) or int(self.data.warning.number.sum()) > warning:
            raise RuntimeError('MuJoCo numerical warning; episode must be quarantined')
        self._audit_penetration()
        return self.snapshot()

    def _posed_steps(self, start, q, count):
        """update()'s `count` physics steps, the robot posed from `start` to `q` and moved one step at a time."""
        for step in range(count):
            previous = self._geom_poses()
            here = start + (q - start) * ((step + 1) / count)
            self._pose(here)
            # Posed, not driven: a driven gripper's jaws are placed at their motor coordinate too.
            self._place_drives(here)
            self.mj.mj_kinematics(self.model, self.data)
            self._surface_velocity(*previous)
            self.mj.mj_step(self.model, self.data)
            if step == 0 or np.any(q != start):
                self._audit_penetration()
            self._track_contacts()

    def _posed_steps_ahead(self, start, q, count, commands=None):
        """_posed_steps for a robot that is posed throughout (no driven gripper), with the same values at every step,
        worked out ahead. Where a posed robot's geoms are at each step does not depend on the physics, so before the
        steps are taken: every step's pose (as _pose), where that puts the geoms (kinematics on a data of its own), the
        geoms' surface velocities, all at once (as _surface_velocity, step by step), and every body's bounds over the
        steps the audit would check. Each physics step then gets the posed robot and surface velocities it got one
        step at a time. The steps' audits are taken only when those bounds are not clear of everything: bounds inside
        bounds found clear (_clear_of_everything) would find no pair at any of them. Otherwise the pairs each step's
        audit would query are worked out ahead too (_audits_ahead): near the table most steps have none, and finding
        that out at every step cost more than all the physics. scripts/sim/scene_step_cost.py checks every physics
        step's inputs and results, and the events, against _posed_steps, bit for bit.

        With `commands` the grippers are driven (step_driven): only their jaws' slides are the physics' to move, and
        what is worked out ahead takes them as they are now. A jaw's surface velocity is its wrist's motion there, and
        its audits take in everywhere it can slide meanwhile (_jaw_slack)."""
        mj, ids, mocap = self.mj, self._collision_ids, self._mocap_ids
        if self._ahead is None:
            self._ahead = mj.MjData(self.model)
        ahead, slack = self._ahead, None
        moving = commands is not None or bool(np.any(q != start))
        if commands is not None:
            ahead.qpos[:], slack = self.data.qpos, self._jaw_slack(count)
        poses = {
            'mocap_pos': np.empty((count, len(mocap), 3)),
            'mocap_quat': np.empty((count, len(mocap), 4)),
            # The geoms before each step (and after the last), as _geom_poses reads them.
            'geom_pos': np.empty((count + 1, len(ids), 3)),
            'geom_rot': np.empty((count + 1, len(ids), 9)),
            'body_pos': np.empty((count, len(self._bodies), 3)),
            'body_rot': np.empty((count, len(self._bodies), 9)),
        }
        poses['geom_pos'][0], poses['geom_rot'][0] = self.data.geom_xpos[ids], self.data.geom_xmat[ids]
        for step in range(count):
            here = start + (q - start) * ((step + 1) / count)
            self.pose.apply(self.fk_data, here)
            poses['mocap_pos'][step], poses['mocap_quat'][step] = (
                self.fk_data.xpos[self._fk_ids],
                self.fk_data.xquat[self._fk_ids],
            )
            ahead.mocap_pos[mocap], ahead.mocap_quat[mocap] = poses['mocap_pos'][step], poses['mocap_quat'][step]
            mj.mj_kinematics(self.model, ahead)
            poses['geom_pos'][step + 1], poses['geom_rot'][step + 1] = ahead.geom_xpos[ids], ahead.geom_xmat[ids]
            poses['body_pos'][step], poses['body_rot'][step] = ahead.xpos[self._bodies], ahead.xmat[self._bodies]
        surface = self._surface_velocities(poses['geom_pos'], poses['geom_rot'])
        audited = count if moving else 1  # The steps whose audits _posed_steps takes: all while moving, else the first.
        bounds = self._envelope(poses['body_pos'][:audited], poses['body_rot'][:audited])
        if slack is not None:
            room = np.zeros_like(bounds[0])
            np.maximum.at(room, self._row_body, slack)
            bounds = (bounds[0] - room, bounds[1] + room)
        audits = {}
        if not self._clear_of_everything(*bounds):
            audits = self._audits_ahead(
                poses['geom_pos'][: audited + 1], poses['geom_rot'][: audited + 1], bounds, slack
            )
        for step in range(count):
            self.data.mocap_pos[mocap], self.data.mocap_quat[mocap] = (
                poses['mocap_pos'][step],
                poses['mocap_quat'][step],
            )
            self.model.geom_surfacevel[ids] = surface[step]
            if commands is not None:
                self._command_drives(commands)
            mj.mj_step(self.model, self.data)
            if step in audits:
                self._audit_pairs(audits[step])
            self._track_contacts()
        # The audits' poses, as the last of them would have kept them.
        self._audited_poses = np.concatenate((poses['geom_pos'][audited], poses['geom_rot'][audited]), axis=1)

    def _jaw_slack(self, count):
        """How far each collision geom may be, along each world axis, from where the steps ahead take it to be: a
        driven jaw slides meanwhile (0 for every other geom)."""
        slack = np.zeros((len(self._collision_ids), 3))
        for side, rows in self._jaw_rows.items():
            slack[rows] = 0.001 + count * PHYSICS_DT * JAW_SPEED_M_S * np.abs(
                self.data.xaxis[self._drives[side]['slide']]
            )
        return slack

    def _audits_ahead(self, position, rotation, bounds, slack=None):
        """{step: [(robot geom, other geom, event kind)]}: the pairs each step's audit (_audit_penetration) would
        query, for the collision geoms' poses before the first step and after each ((steps + 1, geoms, 3), (steps + 1,
        geoms, 9)); a step with none is left out. `bounds`: the bodies' bounds over all those steps (_envelope).

        Only geoms of bodies whose bounds come near something can be in a pair, and of those only pairs whose bounds,
        swept over the steps, meet; each is then tested at every step as _overlapping tests it: the same pairs, in
        its order, for geoms that moved since the audit before. With driven jaws, `slack` (_jaw_slack) is taken into
        their bounds, so pairs that do not meet are queried too: the query's verdict is the same."""
        ids, environment, body, margin = self._collision_ids, self._environment_ids, self._row_body, 1e-12
        fixed, fixed_halves = self._environment_bounds()
        near, hit = self._near_bodies(*bounds, margin)
        rows = np.flatnonzero((near | hit)[body])
        if not len(rows):
            return {}
        steps, local = len(position) - 1, self.model.geom_aabb[ids[rows]]
        turn = rotation[1:, rows].reshape(-1, 3, 3)
        local = np.tile(local, (steps, 1))  # _world_aabbs' arithmetic, over every step at once.
        shape = (steps, len(rows), 3)
        centers = (position[1:, rows].reshape(-1, 3) + np.einsum('nij,nj->ni', turn, local[:, :3])).reshape(shape)
        halves = np.einsum('nij,nj->ni', np.abs(turn), local[:, 3:]).reshape(shape)
        if slack is not None:
            halves = halves + slack[rows]
        low, high = (centers - halves).min(axis=0) - 1e-9, (centers + halves).max(axis=0) + 1e-9
        # Geoms no deeper in each other than their bounds overlap along any axis are never in the query's 2 mm.
        meet = margin if slack is None else 1e-6 - PENETRATION_M
        # The geoms that moved in each step: against the last audit's poses for the first.
        poses = np.concatenate((position[:, rows], rotation[:, rows]), axis=2)
        last = np.full(poses.shape[1:], np.nan) if self._audited_poses is None else self._audited_poses[rows]
        moved = np.any(poses[1:] != np.concatenate((last[None], poses[1:-1])), axis=2)  # All, with no audit before.
        if slack is not None:
            moved |= np.any(slack[rows] > 0.0, axis=1)  # A driven jaw may slide in any step.
        audits = {}

        def add(pairs, meets, kind):
            for step, k in zip(*(index.tolist() for index in np.nonzero(meets))):
                audits.setdefault(step, []).append((*pairs[k], kind))

        with_env = near[body[rows]]
        swept = np.all(
            (low[:, None] <= (fixed + fixed_halves)[None]) & ((fixed - fixed_halves)[None] <= high[:, None]), axis=2
        )
        a, e = np.nonzero(swept & with_env[:, None])
        if len(a):
            meets = np.all(np.abs(centers[:, a] - fixed[e]) <= halves[:, a] + fixed_halves[e] + meet, axis=2)
            pairs = [(int(ids[rows[i]]), int(environment[j])) for i, j in zip(a, e)]
            add(pairs, meets & moved[:, a], 'forbidden_robot_environment_penetration')
        place = {int(row): k for k, row in enumerate(rows)}
        left, right = (
            np.array([place[int(row)] for row in self._arm_rows[side] if hit[body[row]]], dtype=int)
            for side in ('left', 'right')
        )
        if len(left) and len(right):
            swept = np.all(
                (low[left][:, None] <= high[right][None]) & (low[right][None] <= high[left][:, None]), axis=2
            )
            i, j = np.nonzero(swept)
            a, b = left[i], right[j]
            if len(a):
                meets = np.all(np.abs(centers[:, a] - centers[:, b]) <= halves[:, a] + halves[:, b] + meet, axis=2)
                pairs = [(int(ids[rows[m]]), int(ids[rows[n]])) for m, n in zip(a, b)]
                add(pairs, meets & (moved[:, a] | moved[:, b]), 'forbidden_robot_robot_penetration')
        return audits

    def _surface_velocities(self, position, rotation):
        """Every step's surface velocities (steps, geoms, 6) for the geoms' poses before each step and after the last
        ((steps + 1, geoms, 3), (steps + 1, geoms, 9)): _surface_velocity's arithmetic, element for element, over all
        the steps at once."""
        steps, count = len(position) - 1, len(self._collision_ids)
        now = rotation[1:].reshape(-1, 3, 3)
        linear = (position[1:] - position[:-1]).reshape(-1, 3) / PHYSICS_DT
        delta = now @ rotation[:-1].reshape(-1, 3, 3).transpose(0, 2, 1)
        angular = np.stack(
            (delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0], delta[:, 1, 0] - delta[:, 0, 1]), axis=1
        ) / (2 * PHYSICS_DT)
        surface = np.empty((steps, count, 6))
        surface[:, :, :3] = np.einsum('nji,nj->ni', now, linear).reshape(steps, count, 3)
        surface[:, :, 3:] = np.einsum('nji,nj->ni', now, angular).reshape(steps, count, 3)
        return surface

    def _envelope(self, position, rotation):
        """The bounds (low, high) holding every collision body's world bounds (_body_world_bounds) at each of the
        steps whose bodies' poses are given ((steps, bodies, 3), (steps, bodies, 9))."""
        steps = len(position)
        turn = rotation.reshape(-1, 3, 3)
        center, half = (np.tile(value, (steps, 1)) for value in self._body_bounds)
        center = position.reshape(-1, 3) + np.einsum('nij,nj->ni', turn, center)
        half = np.einsum('nij,nj->ni', np.abs(turn), half) + 1e-9
        low, high = (center - half).reshape(steps, -1, 3), (center + half).reshape(steps, -1, 3)
        return low.min(axis=0), high.max(axis=0)

    def step_driven(self, start, end, commands, dt, *, ahead=False):
        """Advance `dt` with the arms posed from `start` to `end` (receiver motor coordinates) and each driven
        gripper under its drive's MIT law: kp (position - q) + kd (velocity - v) + effort, clipped to the drive's
        torque limit, from `commands` ({motor: the receiver's command dict, or None while the drive is limp}).
        Returns gripper_state(): where the drives actually are, stalled on whatever the jaws hold.

        `ahead` works out ahead what the arms' motion settles (_posed_steps_ahead), as a live scene needs to keep real
        time; a recording takes every step as it comes."""
        if not self.driven:
            raise RuntimeError('step_driven needs driven grippers (MinervaTaskScene(grippers=...))')
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if (
            start.shape != (len(self.names),)
            or end.shape != start.shape
            or not np.all(np.isfinite(start))
            or not np.all(np.isfinite(end))
        ):
            raise ValueError('start and end must hold one finite motor coordinate per named joint')
        count = round(dt / PHYSICS_DT) if math.isfinite(dt) else 0
        if count < 1 or abs(count * PHYSICS_DT - dt) > 1e-8 or dt > 0.1:
            raise ValueError('a driven step is a whole number of physics steps, at most 0.1 s')
        warning = int(self.data.warning.number.sum())
        if ahead:
            self._posed_steps_ahead(start, end, count, commands)
        for step in range(0 if ahead else count):
            previous = self._geom_poses()
            wrists = {
                side: (self.data.xpos[d['wrist']].copy(), self.data.xmat[d['wrist']].reshape(3, 3).copy())
                for side, d in self._drives.items()
            }
            self._pose(start + (end - start) * ((step + 1) / count))
            self.mj.mj_kinematics(self.model, self.data)
            self._surface_velocity(*previous, wrists=wrists)
            self._command_drives(commands)
            self.mj.mj_step(self.model, self.data)
            self._audit_penetration()
            self._track_contacts()
        state = self.gripper_state()
        self._q = end.copy()
        for drive in self._drives.values():
            self._q[drive['index']] = state[drive['motor']][0]
        self.mj.mj_forward(self.model, self.data)
        if not np.all(np.isfinite(self.data.qpos)) or int(self.data.warning.number.sum()) > warning:
            raise RuntimeError('MuJoCo numerical warning; episode must be quarantined')
        self._audit_penetration()
        return state

    def _command_drives(self, commands):
        """Each driven gripper's torque for the coming physics step, by its drive's MIT law (step_driven)."""
        for drive in self._drives.values():
            command = commands.get(drive['motor'])
            torque = 0.0
            if command is not None:
                q, v = self.data.qpos[drive['qpos']], self.data.qvel[drive['dof']]
                torque = (
                    command['kp'] * (command['position'] - q)
                    + command['kd'] * (command['velocity'] - v)
                    + command['effort']
                )
                torque = min(drive['max_effort'], max(-drive['max_effort'], torque))
            self.data.ctrl[drive['actuator']] = drive['torque'] = torque

    def _geom_poses(self):
        return (
            self.data.geom_xpos[self._collision_ids].copy(),
            self.data.geom_xmat[self._collision_ids].reshape(-1, 3, 3).copy(),
        )

    def _surface_velocity(self, previous_pos, previous_rot, wrists=None):
        """Set each robot collision geom's surface velocity from its pose change over the coming physics step.

        Mocap bodies have no generalized velocity. The native surface velocity contributes moving-boundary friction
        without attaching the cube or inventing a robot mass; normal contact still comes from penetration. A driven
        jaw already moves on its slide, so `wrists` ({side: (position, rotation) before}) gives it only its wrist's
        motion."""
        rotation = self.data.geom_xmat[self._collision_ids].reshape(-1, 3, 3)
        linear = (self.data.geom_xpos[self._collision_ids] - previous_pos) / PHYSICS_DT
        delta = rotation @ previous_rot.transpose(0, 2, 1)
        angular = np.stack(
            (delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0], delta[:, 1, 0] - delta[:, 0, 1]), axis=1
        ) / (2 * PHYSICS_DT)
        for side, (position, frame) in (wrists or {}).items():
            body = self._drives[side]['wrist']
            now = self.data.xpos[body]
            turn = self.data.xmat[body].reshape(3, 3) @ frame.T
            spin = np.array((turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1])) / (
                2 * PHYSICS_DT
            )
            rows = self._jaw_rows[side]
            # spin x (geom - wrist), written out: np.cross cost more than the rest of this method.
            arm = self.data.geom_xpos[self._collision_ids[rows]] - now
            swept = np.stack(
                (
                    spin[1] * arm[:, 2] - spin[2] * arm[:, 1],
                    spin[2] * arm[:, 0] - spin[0] * arm[:, 2],
                    spin[0] * arm[:, 1] - spin[1] * arm[:, 0],
                ),
                axis=1,
            )
            linear[rows] = (now - position) / PHYSICS_DT + swept
            angular[rows] = spin
        self.model.geom_surfacevel[self._collision_ids, :3] = np.einsum('nji,nj->ni', rotation, linear)
        self.model.geom_surfacevel[self._collision_ids, 3:] = np.einsum('nji,nj->ni', rotation, angular)

    def _normal_forces(self, contact, rows):
        """mj_contactForce's normal force for these contacts, by array. A pyramidal cone's is the sum of its edges'
        forces, added in the order mju_decodePyramid adds them; an elliptic cone's, or a frictionless contact's, is
        its first constraint row's. An inactive contact's is 0."""
        address, dim = contact.efc_address[rows], contact.dim[rows]
        edges = np.where(dim > 1, 2 * (dim - 1), 1) if self._pyramidal else np.ones_like(dim)
        force, efc, active = np.zeros(len(rows)), self.data.efc_force, address >= 0
        for count in set(edges[active].tolist()):  # Each group writes only its own rows: any order gives the same.
            take = active & (edges == count)
            rows_of, total = efc[address[take, None] + np.arange(count)], np.zeros(int(take.sum()))
            for k in range(count):
                total += rows_of[:, k]
            force[take] = total
        return force

    def _track_contacts(self):
        # The cube's contacts that bear force, by array: a loop over them (the jaws' pieces on the cube make dozens)
        # cost more than the physics step.
        contact = self.data.contact
        first, second = contact.geom1, contact.geom2
        rows = np.flatnonzero((first == self.cube_geom) | (second == self.cube_geom))
        rows = rows[self._normal_forces(contact, rows) > 0.001]
        others = np.where(first[rows] == self.cube_geom, second[rows], first[rows])
        jaws = {'left': set(), 'right': set()}
        codes = self._geom_jaw[others]
        for code in set(codes[codes >= 0].tolist()):
            side, jaw = self._jaws[code]
            jaws[side].add(jaw)
        touched = set(others.tolist())
        self._contacts = {side: sorted(value) for side, value in jaws.items()}
        self._touched = touched  # Named for snapshot() only when it is read.
        xyz = self.data.xpos[self.cube_id]
        bounds = self._task_bounds
        raised = xyz[2] > bounds['raised_z']
        grasped = set()
        for side, value in jaws.items():
            self._grasp_time[side] = self._grasp_time[side] + PHYSICS_DT if len(value) == 2 and raised else 0.0
            if self._grasp_time[side] >= 0.05:
                grasped.add(side)
        if self.first_gripper is None and len(grasped) == 1:
            self.first_gripper = next(iter(grasped))
            self._emit('pickup', gripper=self.first_gripper)
        if self.first_gripper and len(grasped) == 2:
            self._overlap = True
        if self.first_gripper and self._overlap and not self.handoff:
            receiver = 'right' if self.first_gripper == 'left' else 'left'
            if receiver in grasped and not jaws[self.first_gripper]:
                self.handoff = True
                self._emit('handoff', giver=self.first_gripper, receiver=receiver)
        returned_to_surface = self.first_gripper and not self._table_geoms.isdisjoint(touched)
        self._drop_time = self._drop_time + PHYSICS_DT if returned_to_surface else 0.0
        if self._drop_time >= 0.03 and not self.dropped:
            self.dropped = True
            self._overlap = False
            self._emit('dropped_outside_bucket')
        # bucket_frame, term for term, with the bucket's place and turn taken once (_task_bounds).
        dx, dy = xyz[0] - bounds['bucket_x'], xyz[1] - bounds['bucket_y']
        c, s = bounds['bucket_cos'], bounds['bucket_sin']
        along_x, along_y = c * dx + s * dy, -s * dx + c * dy
        # A block may come to rest on any face: its centre within the inside by its shortest half edge, and no
        # higher than its longest half edge above the bottom (a cube: its half edge either way).
        inside = (
            abs(along_x) < bounds['inside_x']
            and abs(along_y) < bounds['inside_y']
            and bounds['table_top'] < xyz[2] < bounds['inside_top']
        )
        settled = (
            inside
            and self._bucket_bottom in touched
            and not any(jaws.values())
            and np.linalg.norm(self.data.qvel[:3]) < 0.04
        )
        self._bucket_time = self._bucket_time + PHYSICS_DT if settled else 0.0
        if self._bucket_time >= 0.25 and not self.bucket_settled:
            self.bucket_settled = True
            # A 'place' workcell needs no handoff (workcell.TASKS); a handoff there is allowed.
            passed = self.handoff or self.workcell.task == 'place'
            self.success = bool(self.first_gripper and passed and not self.dropped and not self._invalid_contacts)
            self._emit('bucket_settled', task_success=self.success)

    def _body_world_bounds(self):
        """Each collision body's world bounds (low, high): its own frame's bounds turned by its pose, with room for
        rounding."""
        rotation = self.data.xmat[self._bodies].reshape(-1, 3, 3)
        center, half = self._body_bounds
        center = self.data.xpos[self._bodies] + np.einsum('nij,nj->ni', rotation, center)
        half = np.einsum('nij,nj->ni', np.abs(rotation), half) + 1e-9
        return center - half, center + half

    def _environment_bounds(self):
        """The table's and bucket's geoms' world bounds (centres, half sizes), as _world_aabbs gives them. They never
        move, so they are kept, and computed again whenever their poses or their own bounds differ from those they
        were computed from; bounds found clear of the old ones (_clear_of_everything) are then dropped."""
        ids = self._environment_ids
        inputs = (self.data.geom_xpos[ids], self.data.geom_xmat[ids], self.model.geom_aabb[ids])
        kept = self._environment_kept
        if kept is None or not all(np.array_equal(old, new) for old, new in zip(kept[0], inputs)):
            kept = self._environment_kept = (
                tuple(value.copy() for value in inputs),
                _world_aabbs(self.model, self.data, ids),
            )
            self._clear_bounds = None
        return kept[1]

    def _near_bodies(self, low, high, margin):
        """Per collision body, from its world bounds (low, high): whether they come within `margin` of a table or
        bucket geom's (near), and of a body of the other arm (hit). The arms are posed, so MuJoCo makes no contact
        between them either."""
        fixed, fixed_halves = self._environment_bounds()
        near = np.all(
            (low[:, None] <= (fixed + fixed_halves)[None] + margin)
            & ((fixed - fixed_halves)[None] <= high[:, None] + margin),
            axis=2,
        ).any(axis=1)
        left, right = self._arm_bodies['left'], self._arm_bodies['right']
        close = np.all(
            (low[left][:, None] <= high[right][None] + margin) & (low[right][None] <= high[left][:, None] + margin),
            axis=2,
        )
        hit = np.zeros(len(self._bodies), dtype=bool)
        hit[left[close.any(axis=1)]] = True
        hit[right[close.any(axis=0)]] = True
        return near, hit

    def _overlapping(self, margin, moved=None, bounds=None):
        """[(robot geom, other geom, event kind)] for each pair whose world bounds come within `margin` of each
        other: every robot collision geom against the table and bucket, and one arm's against the other's. With
        `moved` (a flag per collision geom), only the pairs with a geom that moved. `bounds`: the bodies' world
        bounds now (_body_world_bounds), when the caller has them.

        Bounds cull body against body first. A body's bounds hold all of its geoms', so a pair of geoms within
        `margin` always has its bodies' bounds within it too: the pairs are the same as geom against geom alone."""
        ids, environment, body = self._collision_ids, self._environment_ids, self._row_body
        low, high = self._body_world_bounds() if bounds is None else bounds
        fixed, fixed_halves = self._environment_bounds()
        near, hit = self._near_bodies(low, high, margin)
        rows = np.flatnonzero(near[body] if moved is None else near[body] & moved)
        left, right = self._arm_rows['left'], self._arm_rows['right']
        left, right = left[hit[body[left]]], right[hit[body[right]]]
        # Geom bounds only for the geoms of bodies that came near something.
        pairs = []
        if not len(rows) and not len(left):
            return pairs
        centers, halves = _world_aabbs(self.model, self.data, ids[np.concatenate((rows, left, right))])
        a, b = len(rows), len(rows) + len(left)
        if a:
            overlap = np.all(
                np.abs(centers[:a, None] - fixed[None, :]) <= halves[:a, None] + fixed_halves[None, :] + margin, axis=2
            )
            pairs += [
                (int(ids[rows[r]]), int(environment[e]), 'forbidden_robot_environment_penetration')
                for r, e in np.argwhere(overlap)
            ]
        if len(left):
            overlap = np.all(
                np.abs(centers[a:b, None] - centers[None, b:]) <= halves[a:b, None] + halves[None, b:] + margin, axis=2
            )
            if moved is not None:
                overlap &= moved[left][:, None] | moved[right][None, :]
            pairs += [
                (int(ids[left[i]]), int(ids[right[j]]), 'forbidden_robot_robot_penetration')
                for i, j in np.argwhere(overlap)
            ]
        return pairs

    def _clear_of_everything(self, low, high):
        """Whether the bounds cull (_overlapping) would find no pair now, shown without running it: every collision
        body's world bounds (low, high) lie inside the grown bounds (CLEAR_GROWTH_M more on every side) that the last
        check found clear of the table, the bucket and the other arm, by the cull's own comparisons. Bounds inside
        bounds that are clear are clear too: each comparison the cull makes keeps its answer.

        When a body leaves its grown bounds, grown bounds around where the bodies are now are checked. A check that
        is not clear waits CLEAR_RETRY_AUDITS audits before the next; the cull runs meanwhile."""
        self._environment_bounds()  # Drops the clear bounds if the table's or bucket's bounds changed.
        clear = self._clear_bounds
        if clear is not None:
            if np.all(low >= clear[0]) and np.all(high <= clear[1]):
                return True
            self._clear_bounds = None
        if self._clear_wait > 0:
            self._clear_wait -= 1
            return False
        grown = (low - CLEAR_GROWTH_M, high + CLEAR_GROWTH_M)
        near, hit = self._near_bodies(*grown, 1e-12)
        if near.any() or hit.any():
            self._clear_wait = CLEAR_RETRY_AUDITS
            return False
        self._clear_bounds = grown
        return True

    def _audit_penetration(self):
        # MuJoCo does not resolve mocap-vs-world contacts, nor contacts between the posed arms. Bounds cull
        # separated pairs (_overlapping); every overlapping pair with a geom whose pose changed since the last audit
        # still gets the same exact signed-distance query and verdict. Unchanged poses were audited already. While
        # every body stays inside bounds already found clear of everything, the cull would find nothing, and is
        # not run (_clear_of_everything).
        ids = self._collision_ids
        poses = np.concatenate((self.data.geom_xpos[ids], self.data.geom_xmat[ids]), axis=1)
        bounds = self._body_world_bounds()
        if self._clear_of_everything(*bounds):
            self._audited_poses = poses
            return
        changed = (
            np.ones(len(poses), dtype=bool)
            if self._audited_poses is None
            else np.any(poses != self._audited_poses, axis=1)
        )
        self._audited_poses = poses
        if not changed.any():
            return
        self._audit_pairs(self._overlapping(1e-12, changed, bounds))

    def _audit_pairs(self, pairs):
        """The exact signed-distance query and verdict for each pair whose bounds overlap now."""
        for robot, other, kind in pairs:
            key = (robot, other)
            if key in self._invalid_contacts:
                continue
            distance = self.mj.mj_geomDistance(self.model, self.data, robot, other, PENETRATION_M, None)
            if distance < -PENETRATION_M:
                names = [self._geom_names[i] for i in key]
                self._invalid_contacts[key] = names
                self.success = False
                self._emit(kind, geoms=names, depth_m=-distance)

    def snapshot(self):
        return {
            'run_id': self.run_id,
            'scene_time': float(self.data.time),
            'seed': self.seed,
            'cube_position': self.data.xpos[self.cube_id].tolist(),
            'cube_quaternion': self.data.xquat[self.cube_id].tolist(),
            'jaw_contacts': self._contacts,
            'cube_contacts': sorted({self._geom_names[g] for g in self._touched}),
            'first_gripper': self.first_gripper,
            'handoff': self.handoff,
            'bucket_settled': self.bucket_settled,
            'success': self.success,
            'dropped': self.dropped,
            'training_eligible': not bool(self._invalid_contacts),
            'sim2real_validated': False,
            'forbidden_contacts': list(self._invalid_contacts.values()),
            'events': copy.deepcopy(self.events),
            **(
                {
                    'grippers': {
                        motor: dict(zip(('q', 'v', 'torque'), values)) for motor, values in self.gripper_state().items()
                    }
                }
                if self.driven
                else {}
            ),
        }

    @property
    def visual_groups(self):
        groups = [1, 0, 0, 1, 0, 0] if self.visual_mode == 'collision_proxy' else [1, 0, 1, 0, 0, 0]
        if self.neck is not None:
            groups[NECK_GROUP] = 1
        return groups

    def render(self, camera_roles=CAMERAS, *, data=None):
        if (
            isinstance(camera_roles, str)
            or not camera_roles
            or len(set(camera_roles)) != len(camera_roles)
            or not set(camera_roles).issubset(CAMERAS)
        ):
            raise ValueError('render camera roles must be a distinct supported nonempty subset')
        data = self.data if data is None else data
        images = {}
        for name in camera_roles:
            if self.backdrop is None:
                self._view(name, data)
                images[name] = self._renderer.render().copy()
            else:
                images[name] = self._render_scanned(name, data)
        return images, {name: float(data.time) for name in camera_roles}

    def _render_scanned(self, name, data):
        """Camera `name`'s picture with the scanned room behind MuJoCo's robot, cube and box (real2sim.backdrop):
        MuJoCo draws without the table, floor and table tags (alpha 0 leaves a geom out of a picture, not out of the
        physics), its depth decides which of the two each pixel shows."""
        from robot_platform.real2sim.backdrop import camera_pinhole

        hidden = self._scanned_hidden
        rgba, material = self.model.geom_rgba[hidden].copy(), self.model.geom_matid[hidden].copy()
        self.model.geom_rgba[hidden, 3] = 0.0
        self.model.geom_matid[hidden] = -1
        try:
            self._view(name, data)
            image = self._renderer.render().copy()
            self._renderer.enable_depth_rendering()
            try:
                depth = self._renderer.render().copy()
            finally:
                self._renderer.disable_depth_rendering()
        finally:
            self.model.geom_rgba[hidden] = rgba
            self.model.geom_matid[hidden] = material
        depth[depth >= self.model.vis.map.zfar * self.model.stat.extent * 0.999] = 0.0
        k, pose = camera_pinhole(self.model, data, name, self.width, self.height)
        return self.backdrop.draw(name, pose, k, image, depth)

    def render_depth(self, name='head', *, data=None):
        """What camera `name` sees as render() draws it, as depth: metres along its optical axis (HxW float32), 0
        where it sees nothing nearer than the far plane (past the room)."""
        if name not in CAMERAS:
            raise ValueError(f'no camera {name!r}')
        data = self.data if data is None else data
        self._view(name, data)
        self._renderer.enable_depth_rendering()
        try:
            depth = self._renderer.render().copy()
        finally:
            self._renderer.disable_depth_rendering()
        depth[depth >= self.model.vis.map.zfar * self.model.stat.extent * 0.999] = 0.0
        return depth

    def _view(self, name, data):
        """The renderer's scene from camera `name`: the scene's visual groups and render flags."""
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.model, height=self.height, width=self.width)
        options = self.mj.MjvOption()
        options.geomgroup[:] = self.visual_groups
        # The head camera sits inside the neck's camera housing: it sees past it, as the real one does.
        options.geomgroup[NECK_GROUP] = int(self.neck is not None and name != 'head')
        self._renderer.update_scene(data, camera=name, scene_option=options)
        for flag, value in RENDER_FLAGS.items():
            self._renderer.scene.flags[getattr(self.mj.mjtRndFlag, flag)] = value

    def randomize_appearance(self, rng, *, light=0.3, color=0.1, camera_shift=0.01, camera_turn_deg=2.0, cameras=None):
        """Vary what the cameras see, not the physics: the lights' strength (x U[1-light, 1+light]), the workcell's
        and the cube's colours (each channel x U[1-color, 1+color]), and each camera's place (+/- camera_shift m per
        axis) and aim (a turn of up to camera_turn_deg about a random axis): every camera, or those named in
        `cameras` (a drawn layout places the head camera itself). The robot keeps its black (ROBOT_FINISH). Each call
        starts from the scene's own appearance. Returns what it chose, for the episode's metadata."""
        mj, model = self.mj, self.model
        if not hasattr(self, '_appearance'):
            self._appearance = {
                'light_diffuse': model.light_diffuse.copy(),
                'light_ambient': model.light_ambient.copy(),
                'headlight': (np.array(model.vis.headlight.ambient), np.array(model.vis.headlight.diffuse)),
                'geom_rgba': model.geom_rgba.copy(),
                'cam_pos': model.cam_pos.copy(),
                'cam_quat': model.cam_quat.copy(),
            }
        self.restore_appearance()
        original = self._appearance
        scale = rng.uniform(1 - light, 1 + light)
        model.light_diffuse[:] = np.clip(original['light_diffuse'] * scale, 0, 1)
        model.light_ambient[:] = np.clip(original['light_ambient'] * scale, 0, 1)
        model.vis.headlight.ambient[:] = np.clip(original['headlight'][0] * scale, 0, 1)
        model.vis.headlight.diffuse[:] = np.clip(original['headlight'][1] * scale, 0, 1)
        tinted = {}
        for gid in [*self._environment_ids, self.cube_geom, self._id('geom', 'task/floor')]:
            factor = rng.uniform(1 - color, 1 + color, size=3)
            model.geom_rgba[gid, :3] = np.clip(original['geom_rgba'][gid, :3] * factor, 0, 1)
            tinted[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, gid)] = factor.round(4).tolist()
        moved, cameras = cameras, {}
        if moved is not None and not set(moved) <= set(CAMERAS):
            raise ValueError(f'cameras are some of {CAMERAS}')
        for cid in range(model.ncam):
            if moved is not None and mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, cid) not in moved:
                continue
            shift = rng.uniform(-camera_shift, camera_shift, size=3)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = math.radians(rng.uniform(0, camera_turn_deg))
            turn = np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])
            quat = np.empty(4)
            mj.mju_mulQuat(quat, original['cam_quat'][cid], turn)
            model.cam_pos[cid] = original['cam_pos'][cid] + shift
            model.cam_quat[cid] = quat / np.linalg.norm(quat)
            cameras[mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, cid)] = {
                'shift_m': shift.round(5).tolist(),
                'turn_deg': round(math.degrees(angle), 4),
                'axis': axis.round(4).tolist(),
            }
        return {
            'light_scale': round(float(scale), 4),
            'color_factors': tinted,
            'cameras': cameras,
            'bounds': {
                'light': light,
                'color': color,
                'camera_shift_m': camera_shift,
                'camera_turn_deg': camera_turn_deg,
                'cameras': None if moved is None else list(moved),
            },
        }

    def restore_appearance(self):
        """The scene's own lights, colours and camera places."""
        original = getattr(self, '_appearance', None)
        if original is None:
            return
        model = self.model
        model.light_diffuse[:], model.light_ambient[:] = original['light_diffuse'], original['light_ambient']
        model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = original['headlight']
        model.geom_rgba[:] = original['geom_rgba']
        model.cam_pos[:], model.cam_quat[:] = original['cam_pos'], original['cam_quat']

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


from .task_render_process import SceneRenderer as _SceneRenderer


class SourceTimeline:
    """Quantize source intervals without accumulating clock drift; never compress a stall."""

    def __init__(self):
        self.previous = None
        self.remainder = 0.0

    def advance(self, stamp):
        if stamp is None or not math.isfinite(stamp):
            raise ValueError('paired source timestamp must be finite')
        if self.previous is None:
            self.previous = float(stamp)
            return 0.0, 0.0
        interval = float(stamp) - self.previous
        if interval <= 0 or interval > MAX_SOURCE_GAP_S + 1e-8:
            raise ValueError(f'source interval {interval:.6f}s outside (0, {MAX_SOURCE_GAP_S}]s; reset required')
        duration = round((interval + self.remainder) / PHYSICS_DT) * PHYSICS_DT
        self.remainder += interval - duration
        self.previous = float(stamp)
        return duration, interval

    def lapsed(self, stamp):
        """Whether the source has gone on past what `advance` takes."""
        return self.previous is not None and math.isfinite(stamp) and stamp - self.previous > MAX_SOURCE_GAP_S + 1e-8

    def resume(self, stamp):
        """Take up again after a lapse, for a scene nobody is recording: (scene time to spend, the source's)."""
        interval, self.previous, self.remainder = float(stamp) - self.previous, float(stamp), 0.0
        return LAPSE_CATCH_UP_S, interval


class _ThreadTaskSceneView:
    """Latest-sample mailbox; all scene, renderer and episode work runs off control thread."""

    # Its frames record who drove them (show's authority and lifecycle), as the robot's capture labels its own
    # (helm.teleop.TeleopCore.task_action): a policy rollout may be recorded.
    labels = True

    def __init__(
        self,
        scene,
        joint_map,
        names,
        *,
        directory,
        metadata=None,
        seed=1,
        viewer=True,
        rate_hz=30.0,
        record_hz=20.0,
        width=320,
        height=240,
        camera_roles=('right_wrist', 'head'),
        visual_mode='collision_proxy',
        workcell=None,
        live=None,
        neck=None,
        grippers=None,
    ):
        """`live`: {role: loopback endpoint} where the renderer publishes the cameras' live pictures while someone
        watches (simulation.live_cameras), or None for none. `neck` (simulation.neck.neck_spec): the scene draws the
        neck, posed from each sample's head reading, and the episodes record the head as the robot's do. `grippers`
        (MinervaTaskScene's): the grippers move under each sample's drive commands and stall on what they hold."""
        if rate_hz <= 0 or record_hz <= 0 or record_hz > rate_hz:
            raise ValueError('rates must satisfy 0 < record_hz <= rate_hz')
        if (
            isinstance(camera_roles, str)
            or not camera_roles
            or len(set(camera_roles)) != len(camera_roles)
            or not set(camera_roles).issubset(CAMERAS)
        ):
            raise ValueError('capture camera roles must be a distinct supported nonempty subset')
        self.camera_roles = tuple(camera_roles)
        self.live = dict(live) if live else None
        self._args = (joint_map, tuple(names))
        self._kwargs = dict(
            scene=scene,
            seed=seed,
            width=width,
            height=height,
            visual_mode=visual_mode,
            workcell=workcell,
            neck=neck,
            grippers=grippers,
        )
        self.directory = Path(directory)
        self.metadata = copy.deepcopy(metadata or {})
        self.metadata['camera_roles'] = list(self.camera_roles)
        self.viewer, self.rate_hz, self.record_hz = viewer, rate_hz, record_hz
        self._writer = None
        self._latest = None
        self._source_changed_wall = None
        self._lapses = 0  # Gaps in the source it took while only watched (LAPSE_CATCH_UP_S).
        self._lock = threading.Lock()
        self._commands = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._state = {
            'available': False,
            'capabilities': {},
            'task': {},
            'recording': {'active': False},
            'error': None,
            'last_command': None,
            'cameras': {'ready': False, 'timestamps': {}},
            'capture_ready': False,
        }
        self._thread = threading.Thread(target=self._run, daemon=True, name='minerva-task-scene')
        self._thread.start()

    def show(
        self,
        q,
        qcmd=None,
        source_time=None,
        authority='human',
        command_valid=True,
        head=None,
        lifecycle=None,
        drives=None,
    ):
        sample = (
            tuple(q),
            None if qcmd is None else tuple(qcmd),
            source_time,
            str(authority),
            command_valid is True,
            head,  # The virtual head's reading (helm.head_teleop.HeadTeleop.sample) with this sample, or None.
            lifecycle,  # The lifecycle state (helm.teleop._capture_label), recorded in its frames' task state.
            drives,  # Driven grippers: each drive's command (step_driven's), or None while they are limp.
        )
        with self._lock:
            if self._latest is None or source_time != self._latest[2]:
                self._source_changed_wall = time.monotonic()
            self._latest = sample

    def command(self, action, payload=None):
        if action not in {'reset', 'start_record', 'stop_record'}:
            raise ValueError('unknown task scene command')
        if self._stop.is_set():
            raise RuntimeError('task scene is closed')
        identity = uuid.uuid4().hex
        self._publish(last_command={'id': identity, 'action': action, 'state': 'pending'})
        try:
            self._commands.put_nowait((identity, action, dict(payload or {})))
        except queue.Full as exc:
            self._publish(
                last_command={'id': identity, 'action': action, 'state': 'failed', 'error': 'command queue full'}
            )
            raise RuntimeError('task scene command queue is full') from exc
        return {'accepted': True, 'id': identity}

    def snapshot(self):
        with self._lock:
            state = self._state.copy()
            changed = self._source_changed_wall
        # UI-sized copies never hold the mailbox lock used by the control callback.
        result = copy.deepcopy(state)
        age = None if changed is None else time.monotonic() - changed
        result['source_age_s'] = age
        result['capture_ready'] = bool(result['capture_ready'] and age is not None and age <= MAX_SOURCE_GAP_S)
        return result

    def health(self):
        """Small control-callback status; no geometry, event, image or disk work."""
        with self._lock:
            age = None if self._source_changed_wall is None else time.monotonic() - self._source_changed_wall
            recording = self._state['recording']
            return {
                'available': self._state['available'],
                'error': self._state['error'],
                'source_age_s': age,
                'capture_ready': bool(self._state['capture_ready'] and age is not None and age <= MAX_SOURCE_GAP_S),
                'recording': {key: recording.get(key) for key in ('active', 'error', 'state', 'complete')},
            }

    def _publish(self, **values):
        with self._lock:
            self._state.update(values)

    def _run(self):
        scene, writer, renderer = None, None, None
        render_pending, pending_stop = False, None
        next_record = 0.0
        last_source = None
        timeline = SourceTimeline()
        try:
            from robot_platform.data.task_capture import TaskEpisodeWriter

            scene = MinervaTaskScene(*self._args, **self._kwargs)
            driven = getattr(scene, 'driven', False)
            # Compile/upload render assets before advertising readiness or admitting a recording.
            renderer = _SceneRenderer(
                scene, self.camera_roles, directory=self.directory, viewer=self.viewer, live=self.live
            )
            if not renderer.ready.wait(30):
                raise RuntimeError('camera renderer initialization timed out')
            if renderer.error:
                raise RuntimeError(renderer.error)
            self._publish(
                available=True,
                capabilities=scene.capabilities,
                task=scene.snapshot(),
                renderer={'pid': getattr(getattr(renderer, '_process', None), 'pid', None)},
            )
            dt = max(PHYSICS_DT, round(1 / self.rate_hz / PHYSICS_DT) * PHYSICS_DT)
            while not self._stop.is_set():
                started = time.monotonic()
                rendered = renderer.result()
                if rendered is not None:
                    render_pending = False
                if rendered is not None and not rendered.get('preview'):
                    if writer is None:
                        raise RuntimeError('rendered frame lost its recording owner')
                    writer.append(**(with_neck_head(rendered) if rendered.get('head') else with_fixed_head(rendered)))
                    render_pending = False
                    self._publish(
                        recording=writer.status(),
                        cameras={
                            'ready': True,
                            'timestamps': rendered['camera_times'],
                            'source_time': rendered['source_time'],
                            'clock': 'simulation seconds',
                        },
                    )
                with self._lock:
                    sample = self._latest
                while True:
                    try:
                        identity, action, payload = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    result = {'id': identity, 'action': action, 'ok': False}
                    try:
                        if action == 'reset':
                            if writer is not None:
                                raise ValueError('finish recording before resetting the scene')
                            scene.reset(payload.get('seed'), cube=payload.get('cube'))
                            timeline = SourceTimeline()
                        elif action == 'start_record':
                            if writer is not None:
                                raise ValueError('a recording is already active')
                            if (
                                sample is None
                                or sample[1] is None
                                or sample[2] is None
                                or not self.snapshot()['capture_ready']
                            ):
                                raise ValueError('recording requires paired q, qcmd and source timestamp')
                            metadata = dict(
                                self.metadata,
                                data_source='simulation',
                                evidence='synthetic',
                                run_id=scene.run_id,
                                scene=scene.capabilities,
                                sample_policy='latest paired motor snapshot; FK interpolation over actual source-time interval',
                                max_source_gap_s=MAX_SOURCE_GAP_S,
                                language_instruction=payload.get(
                                    'language_instruction',
                                    getattr(getattr(scene, 'workcell', None), 'instruction', '')
                                    or 'Pick up the cube, pass it to the other gripper, then drop it into the bucket',
                                ),
                            )
                            from robot_platform.data.roster import HEAD_AXES

                            metadata['head'] = (
                                SIMULATED_NECK if getattr(scene, 'neck', None) is not None else SIMULATED_HEAD
                            )
                            writer = TaskEpisodeWriter(
                                self.directory, self._args[1] + HEAD_AXES, metadata, hz=self.record_hz
                            )
                            self._writer = writer
                            next_record, last_source = float(scene.data.time), None
                        elif action == 'stop_record':
                            if writer is None:
                                raise ValueError('no recording is active')
                            if pending_stop is not None:
                                raise ValueError('recording stop is already pending')
                            pending_stop = result
                            continue
                        result['ok'] = True
                    except Exception as exc:
                        result['error'] = str(exc)
                        if writer is not None:
                            self._publish(recording=writer.status())
                    result['state'] = 'complete' if result['ok'] else 'failed'
                    self._publish(last_command=result)
                if sample is not None:
                    if getattr(scene, 'neck', None) is not None and sample[5]:
                        scene.set_head(sample[5]['angles'])  # The neck as the head's latest reading has it.
                    age = time.monotonic() - self._source_changed_wall
                    ready = sample[1] is not None and sample[2] is not None and sample[4] and age <= MAX_SOURCE_GAP_S
                    self._publish(capture_ready=ready)
                    if writer is not None and not ready:
                        raise RuntimeError(
                            'paired motor source stalled, became incomplete, or lost valid armed commands during recording'
                        )
                    timing = {'max_source_gap_s': MAX_SOURCE_GAP_S, 'source_interval_s': 0.0, 'physics_interval_s': 0.0}
                    if sample[2] is not None and sample[2] != timeline.previous:
                        if writer is None and timeline.lapsed(sample[2]):
                            duration, interval = timeline.resume(sample[2])
                            self._lapses += 1  # While only watched, since the scene opened.
                        else:  # A recording never takes a gap: it fails.
                            duration, interval = timeline.advance(sample[2])
                        timing.update(source_interval_s=interval, physics_interval_s=duration)
                        target = np.asarray(sample[0], dtype=float)
                        if target.shape != (len(scene.names),) or not np.all(np.isfinite(target)):
                            raise ValueError('source pose must have one finite coordinate per joint')
                        if interval == 0.0:
                            scene._q = target.copy()
                            scene._pose(target)
                            if driven:
                                scene._place_drives(target)
                            scene.mj.mj_forward(scene.model, scene.data)
                        else:
                            initial = scene._q.copy()
                            steps = round(duration / PHYSICS_DT)
                            completed = 0
                            while completed < steps:
                                count = min(200, steps - completed)
                                completed += count
                                here = initial + (target - initial) * (completed / steps)
                                if driven:
                                    scene.step_driven(scene._q, here, sample[7] or {}, count * PHYSICS_DT, ahead=True)
                                else:
                                    scene.update(here, count * PHYSICS_DT)
                    if self._lapses:
                        timing['lapses'] = self._lapses
                    self._publish(timing=timing)
                    if writer is not None and sample[2] != last_source and scene.data.time >= next_record - 1e-8:
                        if sample[2] is None or sample[2] == last_source:
                            raise RuntimeError('motor source stalled while recording')
                        if not render_pending and pending_stop is None:
                            renderer.submit(
                                dict(
                                    q=sample[0],
                                    qcmd=sample[1],
                                    source_time=sample[2],
                                    scene_time=float(scene.data.time),
                                    task_state=dict(
                                        scene.snapshot(),
                                        timing=timing,
                                        command_valid=sample[4],
                                        **({'lifecycle': sample[6]} if sample[6] is not None else {}),
                                    ),
                                    authority=sample[3],
                                    **(
                                        {'head': sample[5], 'head_pose': scene.head_camera_pose()}
                                        if getattr(scene, 'neck', None) is not None and sample[5]
                                        else {}
                                    ),
                                )
                            )
                            render_pending = True
                            while next_record <= scene.data.time + 1e-8:
                                next_record += 1 / self.record_hz
                            last_source = sample[2]
                if writer is not None and (
                    scene.snapshot().get('forbidden_contacts') or scene.snapshot().get('dropped')
                ):
                    raise RuntimeError('task became invalid during recording: forbidden contact or dropped cube')
                if pending_stop is not None and not render_pending:
                    writer.finish()
                    self._publish(recording=writer.status(), last_command=dict(pending_stop, ok=True, state='complete'))
                    writer = self._writer = pending_stop = None
                self._publish(task=scene.snapshot())
                if (self.viewer or self.live) and writer is None and not render_pending:
                    # Bounded exact-state preview for the window and the live pictures; no episode row or pixels
                    # copied. While recording, the recorded frames serve both.
                    renderer.submit(None)
                    render_pending = True
                self._stop.wait(max(0.0, dt - (time.monotonic() - started)))
        except Exception as exc:
            self._publish(error=f'{type(exc).__name__}: {exc}', available=False, capture_ready=False)
            if writer is not None:
                writer.abort(str(exc))
                self._publish(recording=writer.status())
                writer = None
        finally:
            if writer is not None:
                writer.abort('scene or session closed before explicit stop_record')
                self._publish(recording=writer.status())
            if renderer is not None:
                renderer.close()
            if scene is not None:
                scene.close()
            self._stop.set()
            self._publish(available=False, capture_ready=False)

    def abort(self, reason):
        writer = self._writer
        if writer is not None:
            writer.abort(reason)
            self._publish(recording=writer.status())

    def close(self, *, timeout=5.0):
        deadline = time.monotonic() + timeout
        self.abort('scene or session closed before explicit stop_record')
        self._stop.set()
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            self._publish(error='task scene shutdown still draining; partial episode is not published')
            raise TimeoutError('Task scene worker did not close; partial episode integrity is unconfirmed')
        # Error paths retain self._writer even when the scene-local variable was
        # cleared. Admission closed is not proof that HDF5 has finished closing.
        writer = self._writer
        if writer is not None:
            writer.wait_closed(timeout=max(0.0, deadline - time.monotonic()))
            self._publish(recording=writer.status())
            self._writer = None


# A subprocess isolates CAD rendering and Python physics/audit work from the control GIL.
from .task_scene_process import TaskSceneView

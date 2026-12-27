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

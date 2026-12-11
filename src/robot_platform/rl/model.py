"""A light copy of the cube handoff scene to practise in: the same robot, table, bucket and cube, hundreds of times
faster, and rougher.

The task scene (simulation.task_scene) poses the robot and takes 2000 physics steps a second from Python, about a
third of real time. Here MuJoCo moves the robot itself, so a whole control step runs without Python:

- each arm joint follows its command at the pace and top speed recorded demonstrations followed theirs (FOLLOW), in
  place of the Rust receiver and its drives;
- the grippers squeeze by the same drive law, with softer contacts on 2 ms steps;
- the robot's links are convex hulls of a few dozen points (HULL_POINTS), without the upper arms, which reach nothing.

What is learned here is scored in the task scene, through the receiver (evaluation.runner): this one only teaches.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from robot_platform.simulation.task_scene import (
    JAW_BODIES,
    _environment,
    _finger_pieces,
    _numbers,
)

ROOT = Path(__file__).resolve().parents[3]
ROBOT = ROOT / 'urdf/minerva/mujoco/minerva.xml'
STEP_S = 0.002
HULL_POINTS = 32
SLICES = 3  # The task scene's 5 mm finger slices to one hull here.
FAR = ('ikea_desk_leg', 'bearing', 'bearing_2', 'part_66', 'part_66_2')  # Links that reach neither table nor arm.
ARMS = tuple(f'{side}_arm_j{k}' for side in ('left', 'right') for k in range(1, 7))
# How an arm joint follows its command, measured on generated demonstrations (2026-12-11): its speed for each radian
# the command leads it (1/s), and its top speed (rad/s).
FOLLOW = {
    'left': ((13.4, 8.4, 18.5, 16.0, 8.3, 14.5), (0.32, 0.35, 0.52, 0.52, 0.65, 0.6)),
    'right': ((15.4, 6.5, 8.4, 6.9, 18.6, 15.3), (0.34, 0.36, 0.30, 0.32, 0.75, 0.42)),
}
GHOST = '/ghost'
DRAG = 100.0  # N m s/rad: far above anything a cube can push, so only FOLLOW decides how a joint moves.
GRIP_KP, GRIP_KD = 2.0, 0.12  # The grippers' drive law in motor radians: the squeeze recorded a radian past touching.
GRIP_N = 80.0  # N: opens and shuts them as fast, and squeezes less: a 50 g cube needs little, and 200 N shakes it.
# What meets what, by MuJoCo's (contype, conaffinity): the table and the box are solid to the cube alone, the cube to
# everything, each arm to the cube. The task scene's arms pass through the table, the box and each other, and that is a
# crash; so here each meets a ghost of them too, which is noticed within NEAR_M and pushes on nothing. Solid, a policy
# learned to lean on the table.
KINDS = {'world': (1, 8), 'cube': (8, 7), 'left': (2, 8), 'right': (4, 8), 'world ghost': (0, 6), 'right ghost': (0, 2)}
NEAR_M = 0.004


def _hull(points, count=HULL_POINTS):
    """At most `count` corners of the points' convex hull, spread over it."""
    from scipy.spatial import ConvexHull

    points = points[ConvexHull(points).vertices]
    if len(points) <= count:
        return points
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < count:
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


def _turn(quat):
    import mujoco

    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    return matrix.reshape(3, 3)


def _shapes(source=ROBOT):
    """{body: [convex point sets in its frame]} of the robot's collision meshes, and {jaw body: (pad centre, finger
    direction, closing direction)} in its frame, as task_scene places its terminal pads. Reads the collision meshes
    only: the CAD takes 2.5 GB."""
    import mujoco

    root = ET.parse(source).getroot()
    root.find('compiler').set('meshdir', str((Path(source).parent / '..').resolve()))
    used = set()
    for body in root.iter('body'):
        for geom in body.findall('geom'):
            if '/collision/' not in geom.get('name', ''):
                body.remove(geom)
            else:
                used.add(geom.get('mesh'))
    assets = root.find('asset')
    for mesh in list(assets):
        if mesh.tag != 'mesh' or mesh.get('name') not in used:
            assets.remove(mesh)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    jaws = {name for pair in JAW_BODIES.values() for name in pair}
    shapes, pads = {}, {}
    for geom in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom]))
        mesh = int(model.geom_dataid[geom])
        if body in FAR or mesh < 0:
            continue
        first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        local = model.mesh_vert[first : first + count]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh)
        points = local @ _turn(model.geom_quat[geom]).T + model.geom_pos[geom]
        if body in jaws and Path(name).name.startswith(('part_40', 'part_41')):
            bid = int(model.geom_bodyid[geom])
            turn, origin = data.xmat[bid].reshape(3, 3), data.xpos[bid]
            world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            tip = world[world[:, 2] < world[:, 2].min() + 0.030001]
            low, high = tip.min(axis=0), tip.max(axis=0)
            # The pad's own frame, as evaluation.reach reads it: fingers along its z, jaws closing along its x.
            pads[body] = (turn.T @ ((low + high) / 2 - origin), turn.T[:, 2], turn.T[:, 0])
            at, number = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            slices = _finger_pieces(world, model.mesh_face[at : at + number])
            for k in range(0, len(slices), SLICES):
                group = np.concatenate(slices[k : k + SLICES])
                shapes.setdefault(body, []).append(('finger', _hull((group - origin) @ turn)))
        else:
            shapes.setdefault(body, []).append(('link', _hull(points)))
    return shapes, pads


def _ghost(geom, kind):
    """A geom where `geom` is, noticed by what comes within NEAR_M of it and pushing on nothing."""
    contype, conaffinity = KINDS[kind]
    return ET.Element(
        'geom',
        dict(
            {k: v for k, v in geom.attrib.items() if k in ('type', 'mesh', 'size')},
            name=geom.get('name') + GHOST,
            contype=str(contype),
            conaffinity=str(conaffinity),
            condim='1',
            mass='0',
            margin='-.1',  # Noticed NEAR_M away (margin + gap), and pushing only 10 cm inside: never.
            gap=str(0.1 + NEAR_M),
        ),
    )


def build(recorded, source=ROBOT):
    """The light scene's XML for what a recording says of its own scene (its metadata's `scene`)."""
    shapes, pads = _shapes(source)
    drives = recorded['gripper_drives']
    root = ET.Element('mujoco', model='minerva_handoff_practice')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true', inertiafromgeom='auto')
    ET.SubElement(root, 'option', timestep=str(STEP_S), gravity='0 0 -9.81', integrator='implicitfast')
    ET.SubElement(root, 'size', memory='4M')
    asset, world = ET.SubElement(root, 'asset'), ET.SubElement(root, 'worldbody')
    _environment(world, workcell_of(recorded), grip_contact=False)
    for geom in list(world.iter('geom')):
        geom.attrib.pop('material', None)
        cube = geom.get('name') == 'task/cube/geom'
        contype, conaffinity = KINDS['cube' if cube else 'world']
        geom.set('contype', str(contype))
        geom.set('conaffinity', str(conaffinity))
        if cube:
            geom.set('solref', '.008 1')
            geom.set('solimp', '.95 .99 .001')
        elif geom.get('type') == 'box':
            # Each on a body of its own, which lay_out moves: MuJoCo's collision trees are by body, in its frame.
            world.remove(geom)
            if geom.get('name').startswith('task/leg'):
                continue  # Under the table, and named by where they stand, which each layout changes.
            body = ET.SubElement(world, 'body', name=geom.get('name'))
            for key in ('pos', 'quat'):
                if key in geom.attrib:
                    body.set(key, geom.attrib.pop(key))
            body.append(geom)
            body.append(_ghost(geom, 'world ghost'))

    def side_of(body):
        for joint in body.iter('joint'):
            if joint.get('name', '').startswith(('left_', 'right_')):
                return joint.get('name').split('_')[0]
        return None

    def copy(original, parent, side):
        name = original.get('name')
        body = ET.SubElement(parent, 'body', {k: v for k, v in original.attrib.items() if k in ('name', 'pos', 'quat')})
        body.set('gravcomp', '1')
        for joint in original.findall('joint'):
            side = joint.get('name').split('_')[0]
            attributes = {k: v for k, v in joint.attrib.items() if k in ('name', 'type', 'axis', 'pos')}
            if joint.get('name') in ARMS:
                attributes.update(armature='0.5', damping=str(DRAG))
            else:
                drive = drives[f'{side}_gripper']
                scale = drive['scale'] ** 2
                first = joint.get('name').endswith('_a_slide')
                attributes.update(range=joint.get('range'), armature=str(drive['inertia'] / scale / 2))
                if first:
                    attributes.update(
                        damping=str(drive['viscous'] / scale),
                        frictionloss=str(drive['friction'] / abs(drive['scale'])),
                    )
            ET.SubElement(body, 'joint', attributes)
        ET.SubElement(body, 'inertial', pos='0 0 0', mass='0.001', diaginertia='1e-6 1e-6 1e-6')
        for k, (what, points) in enumerate(shapes.get(name, ())):
            mesh = f'{name}/{what}/{k}'
            ET.SubElement(asset, 'mesh', name=mesh, vertex=_numbers(points.ravel()))
            contype, conaffinity = KINDS[side]
            solid = ET.SubElement(
                body,
                'geom',
                name=mesh,
                type='mesh',
                mesh=mesh,
                mass='0',
                contype=str(contype),
                conaffinity=str(conaffinity),
                condim='4',
                friction='1 .005 .0001',
                solref='.008 1',
                solimp='.95 .99 .001',
            )
            if side == 'right':
                body.append(_ghost(solid, 'right ghost'))
        if name in pads:
            ET.SubElement(body, 'site', name=f'{name}/pad', pos=_numbers(pads[name][0]))
        for child in original.findall('body'):
            copy(child, body, side)

    original = ET.parse(source).getroot()
    for body in original.find('worldbody').findall('body'):
        copy(body, world, side_of(body))
    equality, actuator = ET.SubElement(root, 'equality'), ET.SubElement(root, 'actuator')
    for row in original.find('equality'):
        ET.SubElement(equality, 'joint', dict(row.attrib, solref='.004 1'))
    for side, (pace, speed) in FOLLOW.items():
        for k in range(6):
            ET.SubElement(
                actuator,
                'position',
                name=f'{side}_arm_j{k + 1}',
                joint=f'{side}_arm_j{k + 1}',
                kp=str(DRAG * pace[k]),
                forcerange=_numbers((-DRAG * speed[k], DRAG * speed[k])),
            )
        drive = drives[f'{side}_gripper']
        scale = abs(drive['scale'])
        ET.SubElement(
            actuator,
            'position',
            name=f'{side}_gripper',
            joint=f'{side}_gripper_finger_a_slide',
            kp=str(GRIP_KP / scale**2),
            kv=str(GRIP_KD / scale**2),
            forcerange=_numbers((-GRIP_N, GRIP_N)),
        )
    return ET.tostring(root, encoding='unicode'), pads


def workcell_of(recorded):
    """The workcell a recording's scene was, from its description."""
    from dataclasses import fields

    from robot_platform.simulation.workcell import Workcell

    known = {f.name for f in fields(Workcell)}

    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    given = {k: v for k, v in recorded['workcell'].items() if k in known}
    return Workcell(**{k: v if isinstance(v, dict) else tuples(v) for k, v in given.items()})


def environment_of(workcell):
    """{geom: (position, quaternion, size)} of the table, the bucket and the cube in `workcell`."""
    world = ET.Element('worldbody')
    _environment(world, workcell)
    numbers = lambda text: np.array([float(v) for v in text.split()])  # noqa: E731
    found = {}
    for geom in world.iter('geom'):
        if geom.get('type') == 'box' and not geom.get('name').startswith('task/leg'):
            found[geom.get('name')] = (
                numbers(geom.get('pos', '0 0 0')),
                numbers(geom.get('quat', '1 0 0 0')),
                numbers(geom.get('size')),
            )
    return found


def lay_out(model, workcell, environment=None):
    """Make a compiled light scene's table, bucket and cube `workcell`'s, with no compiling again."""
    import mujoco

    for name, (position, quaternion, size) in (environment or environment_of(workcell)).items():
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom < 0:
            raise ValueError(f'the light scene has no {name}')
        body = int(model.geom_bodyid[geom])
        first = int(model.body_geomadr[body])
        for each in range(first, first + int(model.body_geomnum[body])):  # It, and its ghost.
            model.geom_size[each] = size
            model.geom_rbound[each] = float(np.linalg.norm(size))
            model.geom_aabb[each] = (*np.zeros(3), *size)
        trees = int(model.body_bvhadr[body])
        model.bvh_aabb[trees : trees + int(model.body_bvhnum[body])] = (*np.zeros(3), *size)
        if name != 'task/cube/geom':
            model.body_pos[body], model.body_quat[body] = position, quaternion
        else:
            mass = float(workcell.cube_mass)
            x, y, z = 2 * size
            model.body_mass[body] = mass
            model.body_inertia[body] = mass / 12 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
    mujoco.mj_setConst(model, mujoco.MjData(model))  # What the solver keeps of the masses.

"""Minerva MuJoCo task scene (XML builders in task_scene_xml, contacts in task_scene_contacts, view in task_scene_view)."""

from .task_render_process import SceneRenderer as _SceneRenderer
from .task_scene_contacts import _TaskSceneContactsMixin
from .task_scene_xml import (
    APPEARANCE,
    BUCKET_CENTER,
    BUCKET_HALF,
    BUCKET_HEIGHT,
    CAMERAS,
    CLEAR_GROWTH_M,
    CLEAR_RETRY_AUDITS,
    CUBE_HALF,
    CUBE_START,
    DRIVE_BODY_INERTIA,
    DRIVE_BODY_MASS,
    DRIVE_FIELDS,
    ET,
    FIDUCIAL_LAYER,
    FINGER_NECK,
    FINGER_SLICE,
    GRIP_SOLIMP,
    GRIP_SOLREF,
    JAW_BODIES,
    JAW_BODY_INERTIA,
    JAW_BODY_MASS,
    JAW_SPEED_M_S,
    LAPSE_CATCH_UP_S,
    LEG_HALF,
    MAX_SOURCE_GAP_S,
    ModelPose,
    NECK_GROUP,
    PENETRATION_M,
    PHYSICS_DT,
    Path,
    RENDER_FLAGS,
    ROBOT_FINISH,
    ROBOT_MATERIAL,
    ROBOT_RGBA,
    ROOM_BACKDROP,
    ROOM_FLOOR,
    SCENE,
    SIMULATED_HEAD,
    SIMULATED_NECK,
    SYNTHETIC,
    TABLE_TOP,
    TRANSMISSION_SOLIMP,
    TRANSMISSION_SOLREF,
    WRISTS,
    _FINGER_PIECES,
    _camera_pixels,
    _drive_body,
    _edges,
    _environment,
    _fiducials,
    _finger_pieces,
    _fk_model,
    _numbers,
    _paddle_top,
    _scene_xml,
    _surface_points,
    _world_aabbs,
    _yaw_quat,
    annotations,
    cell_center,
    copy,
    cube_pose,
    functools,
    grid,
    hashlib,
    json,
    math,
    np,
    queue,
    resolve_workcell,
    robot_finish,
    room,
    scene_look,
    threading,
    time,
    uuid,
    white_runs,
    with_fixed_head,
    with_neck_head,
)


class MinervaTaskScene(_TaskSceneContactsMixin):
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


from .task_scene_view import (
    SourceTimeline,
    TaskSceneView,
    _ThreadTaskSceneView,
)  # noqa: E402, F401

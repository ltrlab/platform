"""Contact tracking, appearance randomization, and goal/audit helpers for MinervaTaskScene."""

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


class _TaskSceneContactsMixin:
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

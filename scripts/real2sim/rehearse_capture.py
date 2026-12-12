"""A phone capture of the simulated workcell, written as Stray Scanner writes one: to rehearse the real-to-sim
pipeline (docs/simulation/REAL2SIM.md) end to end without a phone, and to know the answer it should give.

The simulator's own room, table, tags and robot are rendered from a phone's path around the table (a circle at a
few heights, looking at the tags' rectangle): colour at 960 x 720, depth at 256 x 192 as the LiDAR gives it, each
pose in a "phone world" that is the robot's frame turned so that y is up (ARKit's), moved and scaled by SCALE,
written with ARKit's camera axes (x right, y up, z back). The true placement goes to truth.json beside it.

    python scripts/real2sim/rehearse_capture.py <out> [--frames 120] [--workcell FILE]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORKCELL = ROOT / 'config/devices/simulation/minerva-production-01-workcell.json'
SIZE = (960, 720)
DEPTH = (256, 192)
SCALE = 1.012  # The phone's own scale is about a percent out: the tags should find it.


def phone_world():
    """The phone world from the robot's frame: y up, turned, moved, and scaled (a 4 x 4 similarity)."""
    from robot_platform.real2sim.geometry import quat_matrix, similarity_matrix

    y_up = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # Robot z (up) -> phone y.
    turn = quat_matrix((0.0, math.sin(0.3), 0.0, math.cos(0.3))) @ y_up
    return similarity_matrix(1 / SCALE, turn, (0.4, -1.1, 2.3))


def main(argv=None):
    import mujoco

    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.real2sim.geometry import OPENGL_TO_OPENCV, apply, pose_list
    from robot_platform.real2sim.register import rectangle_frame
    from robot_platform.simulation.task_scene import MinervaTaskScene
    from robot_platform.simulation.workcell import load_workcell

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out')
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--workcell', default=str(WORKCELL))
    args = parser.parse_args(argv)
    out = Path(args.out)
    for name in ('rgb', 'depth', 'confidence'):
        (out / name).mkdir(parents=True, exist_ok=True)

    workcell = load_workcell(args.workcell)
    target = apply(rectangle_frame(workcell), np.array([[0.325, 0.22, 0.0]]))[0]  # The rectangle's middle.
    stack = derive_stack()
    scene = MinervaTaskScene(
        stack['derived']['joint_map'],
        stack['names'],
        width=SIZE[0],
        height=SIZE[1],
        workcell=args.workcell,
        visual_mode='cad',
    )
    world = phone_world()
    rows = []
    try:
        model, data = scene.model, scene.data
        color = mujoco.Renderer(model, height=SIZE[1], width=SIZE[0])
        depth = mujoco.Renderer(model, height=DEPTH[1], width=DEPTH[0])
        depth.enable_depth_rendering()
        options = mujoco.MjvOption()
        options.geomgroup[:] = scene.visual_groups
        far = model.vis.map.zfar * model.stat.extent * 0.999
        f = SIZE[1] / 2 / math.tan(math.radians(model.vis.global_.fovy) / 2)
        k = np.array([[f, 0, (SIZE[0] - 1) / 2], [0, f, (SIZE[1] - 1) / 2], [0, 0, 1.0]])
        for i in range(args.frames):
            lap = i / args.frames
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = target + (0.08 * math.sin(6 * math.pi * lap), 0.06 * math.cos(4 * math.pi * lap), 0.0)
            camera.distance = 0.85 + 0.15 * math.sin(4 * math.pi * lap)
            camera.azimuth = -30 + 240 * lap  # Round the front and the sides; the robot stands at the back.
            camera.elevation = -(30 + 20 * math.sin(2 * math.pi * lap * 3))
            color.update_scene(data, camera=camera, scene_option=options)
            picture = color.render()
            # MuJoCo draws a mono picture from the mean of its two eyes, ipd apart: that is the camera.
            gl = mujoco.mjv_averageCamera(color.scene.camera[0], color.scene.camera[1])
            ahead, up = np.array(gl.forward, float), np.array(gl.up, float)
            pose = np.eye(4)
            pose[:3, :3] = np.stack([np.cross(ahead, up), -up, ahead], 1)  # OpenCV axes, the robot's frame.
            pose[:3, 3] = gl.pos
            depth.update_scene(data, camera=camera, scene_option=options)
            metres = depth.render().copy()
            metres[metres >= far] = 0.0
            Image.fromarray(picture).save(out / 'rgb' / f'{i:06d}.jpg', quality=93)
            Image.fromarray(np.round(metres * 1000 / SCALE).astype(np.uint16)).save(out / 'depth' / f'{i:06d}.png')
            Image.fromarray(np.where(metres > 0, 2, 0).astype(np.uint8)).save(out / 'confidence' / f'{i:06d}.png')
            phone = np.eye(4)
            phone[:3, :3] = world[:3, :3] * SCALE @ pose[:3, :3] @ OPENGL_TO_OPENCV  # ARKit's axes.
            phone[:3, 3] = apply(world, pose[:3, 3][None])[0]
            x, y, z, qx, qy, qz, qw = pose_list(phone)
            rows.append(
                f'{i / 30:.4f}, {i}, {x}, {y}, {z}, {qx}, {qy}, {qz}, {qw}, {k[0, 0]}, {k[1, 1]}, {k[0, 2]}, {k[1, 2]}, , '
            )
        color.close()
        depth.close()
    finally:
        scene.close()
    header = 'timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y'
    (out / 'odometry.csv').write_text('\n'.join([header, *rows]) + '\n', encoding='utf-8')
    # The truth: phone world -> the tags' rectangle.
    to_rectangle = np.linalg.inv(rectangle_frame(workcell)) @ np.linalg.inv(world)
    (out / 'truth.json').write_text(
        json.dumps({'phone_to_rectangle': to_rectangle.tolist(), 'scale': SCALE, 'frames': args.frames}, indent=1),
        encoding='utf-8',
    )
    print(f'{args.frames} frames written to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

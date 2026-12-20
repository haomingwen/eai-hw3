"""Drive the trained Go2 through the maze using measured pose and BFS waypoints."""

import dataclasses
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import tyro

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from part3.go2_eval import RunArgs, load_run, recording_steps, topdown_frame
from part3.go2_maze_env import Go2MazeEnv
from scripts import depth_viz, lidar_viz


@dataclasses.dataclass
class Args(RunArgs):
    max_seconds: float = 60.0
    speed: float = 0.65
    tolerance: float = 0.20
    visualize: bool = True


def waypoint_command(position, yaw, target, speed):
    """Map the world-frame error to a forward, lateral and yaw-rate command."""
    dx, dy = target[0] - position[0], target[1] - position[1]
    forward = math.cos(yaw) * dx + math.sin(yaw) * dy
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    heading = math.atan2(lateral, forward)
    # Slow down before corners and turn in place for large heading errors.
    turn = max(-1.0, min(1.0, 2.0 * heading))
    if abs(heading) > 0.8:
        return 0.0, 0.0, turn
    return min(speed, 1.6 * forward), max(-0.5, min(0.5, lateral)), turn


@torch.no_grad()
def navigate(env, policy, args):
    steps, stride = recording_steps(args.max_seconds, args.fps, env.dt)
    target = 1
    frames, clouds, times = [], [], []
    status = "time limit"
    with imageio.get_writer(args.output / "maze_topdown.mp4", fps=args.fps, codec="libx264") as video:
        for tick in range(steps):
            xy = env.base_pos[0, :2].tolist()
            yaw = math.radians(env.base_euler[0, 2].item())
            command = waypoint_command(xy, yaw, env.waypoints[target], args.speed)
            obs = env.set_command(*command)
            _, _, done, _ = env.step(policy(obs))
            xy = env.base_pos[0, :2].tolist()
            if math.dist(xy, env.waypoints[target]) <= args.tolerance:
                target += 1
            if done.item():
                status = "tilt limit"
            elif target == len(env.waypoints):
                status = "goal reached"
            if tick % stride == 0:
                video.append_data(topdown_frame(env, 0, 0, 10.5))
                frames.append(env.depth.read_image().cpu().numpy().copy())
                clouds.append(env.lidar.read().points.reshape(-1, 3).cpu().numpy().copy())
                times.append((tick + 1) * env.dt)
            if done.item() or target == len(env.waypoints):
                break

    print(f"Maze result: {status} after {(tick + 1) * env.dt:.2f} s, "
          f"{target - 1}/{len(env.waypoints) - 1} waypoints, final position {xy}")
    depth_file = args.output / "maze_depth_data.npz"
    lidar_file = args.output / "maze_lidar_data.npz"
    np.savez_compressed(depth_file, depth_image_data=frames, time_s=times)
    np.savez_compressed(lidar_file, lidar_data=clouds, time_s=times)
    if args.visualize:
        depth_viz.main(depth_viz.Args(depth_file, args.output / "maze_depth_vis.mp4", fps=args.fps))
        lidar_viz.main(lidar_viz.Args(
            str(lidar_file), str(args.output / "maze_lidar_vis.mp4"),
            fps=args.fps, xy_limit=4.0, z_max=1.2, elev=35,
        ))
    return status


def main(args: Args):
    if not 0 < args.tolerance < 0.5 or not 0 < args.speed <= 1:
        raise ValueError("Use a tolerance in (0, 0.5) metres and speed in (0, 1] m/s.")
    env, policy = load_run(args, Go2MazeEnv)
    # A maze run can exceed a training episode. Keep the fall limit active.
    env.max_episode_length = math.ceil(args.max_seconds / env.dt) + 1
    navigate(env, policy, args)


if __name__ == "__main__":
    main(tyro.cli(Args))

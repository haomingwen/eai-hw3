"""One metre grid maze and Go2-mounted range sensors."""

import sys
from pathlib import Path

import genesis as gs

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from part2.lidar import attach_sensors, bfs_path, find_start_goal, grid_to_world
if __package__:
    from .go2_env import Go2Env
else:
    from go2_env import Go2Env


MAZE = [
    "########",
    "#OO#OOO#",
    "#OO#O#G#",
    "##OOOO##",
    "###O#OO#",
    "#OOOO#O#",
    "#SO#OOO#",
    "########",
]


def cell_center(row, col):
    x, y = grid_to_world(row, col, MAZE, 1.0)
    return x + 0.5, y - 0.5


class Go2MazeEnv(Go2Env):
    start, goal = find_start_goal(MAZE)
    waypoints = tuple(cell_center(*cell) for cell in bfs_path(MAZE, start, goal))

    def __init__(self, num_envs, env_cfg, *args, **kwargs):
        # Spawn and reset at S without changing the training configuration.
        maze_cfg = dict(env_cfg, base_init_pos=[*self.waypoints[0], env_cfg["base_init_pos"][2]],
                        max_collision_pairs=256)
        super().__init__(num_envs, maze_cfg, *args, **kwargs)

    def build_terrain(self):
        for row, cells in enumerate(MAZE):
            for col, cell in enumerate(cells):
                x, y = cell_center(row, col)
                if cell == "#":
                    self.scene.add_entity(
                        gs.morphs.Box(pos=(x, y, 0.5), size=(1, 1, 1), fixed=True)
                    )
                elif cell in "SG":
                    color = (0.12, 0.76, 0.34) if cell == "S" else (0.96, 0.18, 0.11)
                    self.scene.add_entity(
                        gs.morphs.Box(pos=(x, y, 0.002), size=(0.55, 0.55, 0.003),
                                      fixed=True, collision=False),
                        surface=gs.surfaces.Default(color=color),
                    )
        self.lidar, self.depth = attach_sensors(self.scene, self.robot, world_frame=True)

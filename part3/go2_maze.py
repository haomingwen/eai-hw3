"""Compatibility import for the original assignment filename."""

if __package__:
    from .go2_maze_env import MAZE, Go2MazeEnv
else:
    from go2_maze_env import MAZE, Go2MazeEnv

__all__ = ["MAZE", "Go2MazeEnv"]

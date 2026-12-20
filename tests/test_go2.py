"""CPU regression tests for the Go2 assignment. Run with uv run python -m unittest discover -s tests."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from part3.go2_eval import COMMANDS, RunArgs, checkpoint_path, recording_steps
from part3.go2_maze import MAZE, Go2MazeEnv
from part3.go2_maze_env import cell_center
from part3.go2_maze_run import waypoint_command
from part3.go2_train import Go2Env, get_cfgs, init_sim


class Go2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_sim("cpu", 1)
        cls.env = Go2Env(4, *get_cfgs())

    def setUp(self):
        self.env.inference = False
        self.env.simulate_action_latency = True
        self.env.reset()

    def test_observations_and_manual_commands(self):
        env = self.env
        env.inference = True
        self.assertEqual(env.obs_buf.shape, (4, 48))
        self.assertEqual(env.actions.shape, (4, 12))
        torch.testing.assert_close(env.projected_gravity, env.global_gravity)
        for command in COMMANDS:
            obs = env.set_command(*command)
            before = obs.clone()
            env.episode_length_buf[:] = 199
            new_obs, _, _, extras = env.step(torch.ones_like(env.actions))
            torch.testing.assert_close(obs, before)
            torch.testing.assert_close(new_obs[:, -3:], before[:, -3:])
            torch.testing.assert_close(new_obs[0, -3:], torch.tensor(command) * env.commands_scale)
            self.assertIs(new_obs, extras["observations"]["critic"])

    def test_timeout_and_selective_reset(self):
        env = self.env
        env.episode_length_buf[1] = env.max_episode_length - 1
        env.episode_sums["tracking_lin_vel"][:] = 2
        _, reward, done, info = env.step(torch.ones_like(env.actions))
        self.assertEqual(done.tolist(), [False, True, False, False])
        self.assertEqual(info["time_outs"].tolist(), [0, 1, 0, 0])
        self.assertEqual(env.episode_length_buf.tolist(), [1, 0, 1, 1])
        self.assertGreaterEqual(info["episode"]["rew_tracking_lin_vel"].item(), 2)
        self.assertGreaterEqual(env.episode_sums["tracking_lin_vel"][0].item(), 2)
        self.assertTrue(all(total[1] == 0 for total in env.episode_sums.values()))
        torch.testing.assert_close(env.robot.get_pos()[1], env.base_init_pos)
        torch.testing.assert_close(env.robot.get_dofs_position(env.motors_dof_idx)[1], env.default_dof_pos)
        self.assertNotEqual(reward[1].item(), 0)
        self.assertEqual(env.last_actions[:, 0].tolist(), [1, 0, 1, 1])
        self.assertNotIn("episode", env.step(torch.zeros_like(env.actions))[3])

    def test_latency_and_reward_weights(self):
        env = self.env
        env.set_command(0.5, 0, 0.5)
        expected = torch.full((4,), math.exp(-1))
        torch.testing.assert_close(env._reward_tracking_ang_vel(), expected)
        torch.testing.assert_close(env._reward_tracking_lin_vel(), expected)
        self.assertEqual(env.reward_cfg["reward_scales"]["lin_vel_z"], -1.0)
        self.assertEqual(env.reward_scales["lin_vel_z"], -env.dt)
        with patch.object(env.robot, "control_dofs_position", wraps=env.robot.control_dofs_position) as pd:
            env.step(torch.ones_like(env.actions))
            torch.testing.assert_close(pd.call_args.args[0][0], env.default_dof_pos)
            env.simulate_action_latency = False
            env.step(torch.full_like(env.actions, 0.5))
            torch.testing.assert_close(pd.call_args.args[0][0], env.default_dof_pos + 0.125)

    def test_command_sampling(self):
        env = self.env
        with patch.dict(env.command_cfg, single_axis_probability=1.0):
            env._resample_commands(torch.arange(4))
            self.assertTrue((env.commands.count_nonzero(dim=1) == 1).all())
        env._resample_commands(torch.arange(4))
        self.assertTrue((env.commands.count_nonzero(dim=1) == 3).all())


class RunTests(unittest.TestCase):
    def test_recording_and_checkpoint(self):
        self.assertEqual(recording_steps(10, 25, 0.02), (500, 2))
        with self.assertRaises(ValueError):
            recording_steps(10, 0, 0.02)
        with tempfile.TemporaryDirectory() as root:
            args = RunArgs(log_root=Path(root))
            run = args.log_root / args.exp_name
            run.mkdir()
            for index in (99, 101):
                (run / f"model_{index}.pt").touch()
            self.assertEqual(checkpoint_path(args).name, "model_101.pt")
            args.checkpoint = 99
            self.assertEqual(checkpoint_path(args).name, "model_99.pt")

    def test_waypoints_with_ideal_velocity_tracking(self):
        path = Go2MazeEnv.waypoints
        self.assertEqual(path[0], cell_center(*Go2MazeEnv.start))
        self.assertEqual(path[-1], cell_center(*Go2MazeEnv.goal))
        x, y = path[0]
        yaw = 0.0
        for target in path[1:]:
            for _ in range(500):
                vx, vy, omega = waypoint_command((x, y), yaw, target, 0.65)
                x += 0.02 * (vx * math.cos(yaw) - vy * math.sin(yaw))
                y += 0.02 * (vx * math.sin(yaw) + vy * math.cos(yaw))
                yaw += 0.02 * omega
                self.assertNotEqual(MAZE[math.floor(4-y)][math.floor(x+4)], "#")
                if math.dist((x, y), target) <= 0.2:
                    break
            self.assertLessEqual(math.dist((x, y), target), 0.2)

import math

import genesis as gs
import torch
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class Go2Env:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, *,
                 inference=False, record=False):
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device

        self.inference = inference
        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.dt = 0.02  # control frequency on real robot is 50hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"].copy()

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                # for this locomotion policy there are usually no more than 30 collision pairs
                # set a low value can save memory
                max_collision_pairs=env_cfg.get("max_collision_pairs", 30),
            ),
            show_viewer=show_viewer,
        )

        # add plane
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        # add robot
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=gs.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=gs.device)
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
            ),
        )

        # add terrain
        self.build_terrain()

        if record:
            self.camera = self.scene.add_camera(
                res=(768, 768), pos=(0, 0, 5), lookat=(0, 0, 0),
                up=(0, 1, 0), fov=50, GUI=False,
            )

        # build
        self.scene.build(n_envs=num_envs)

        # names to indices
        self.motors_dof_idx = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.env_cfg["joint_names"]]

        # PD control parameters
        self.robot.set_dofs_kp([self.env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)

        # initialize buffers
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=gs.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
        self.rew_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=gs.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=gs.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=gs.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["joint_names"]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        self.base_euler = torch.zeros_like(self.base_pos)
        self.reset()
        if self.obs_buf.shape[1] != self.num_obs:
            raise ValueError(f"Configured {self.num_obs} observations but constructed {self.obs_buf.shape[1]}")

    def _resample_commands(self, envs_idx):
        if len(envs_idx) == 0:
            return
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), gs.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), gs.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), gs.device)

        probability = self.command_cfg.get("single_axis_probability", 0.0)
        if probability:
            # Keep mixed commands for navigation and train isolated axes for evaluation.
            single = torch.rand(len(envs_idx), device=self.device) < probability
            axis = torch.randint(3, (len(envs_idx), 1), device=self.device)
            keep = (axis == torch.arange(3, device=self.device)) | ~single[:, None]
            self.commands[envs_idx] *= keep

    def build_terrain(self):
        """Subclasses can add obstacles and sensors before the scene is built."""

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)
        self.scene.step()
        self.episode_length_buf += 1

        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler[:] = quat_to_xyz(self.base_quat, rpy=True, degrees=True)
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)
        self.projected_gravity[:] = transform_by_quat(self.global_gravity, inv_base_quat)

        time_out = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = (
            time_out
            | (self.base_euler[:, 1].abs() > self.env_cfg["termination_if_pitch_greater_than"])
            | (self.base_euler[:, 0].abs() > self.env_cfg["termination_if_roll_greater_than"])
        )
        self.extras = {"time_outs": time_out.float(), "observations": {}}

        # Score the transition against the command that produced it, including the last step.
        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self.last_actions[:] = self.actions
        self.last_dof_vel[:] = self.dof_vel
        if not self.inference:
            interval = max(1, round(self.env_cfg["resampling_time_s"] / self.dt))
            due = (self.episode_length_buf % interval == 0) & ~self.reset_buf
            self._resample_commands(due.nonzero().flatten())
            self.reset_idx(self.reset_buf.nonzero().flatten())

        self._update_observations()
        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _update_observations(self):
        # PPO still holds the preceding observation until step() returns.
        self.obs_buf = torch.cat(
            [
                self.actions,
                self.base_lin_vel * self.obs_scales["lin_vel"],
                self.base_ang_vel * self.obs_scales["ang_vel"],
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
            ],
            dim=1,
        )
        self.extras["observations"]["critic"] = self.obs_buf

    def set_command(self, lin_vel_x, lin_vel_y, ang_vel):
        self.commands[:, 0] = lin_vel_x
        self.commands[:, 1] = lin_vel_y
        self.commands[:, 2] = ang_vel
        self._update_observations()
        return self.obs_buf

    def get_observations(self):
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return None

    def reset_idx(self, envs_idx, *, log_episode=True):
        """Reset only finished robots, preserving terminal rewards and done flags."""
        if len(envs_idx) == 0:
            return
        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            self.dof_pos[envs_idx], dofs_idx_local=self.motors_dof_idx,
            envs_idx=envs_idx, zero_velocity=True,
        )
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat
        self.robot.set_pos(self.base_pos[envs_idx], envs_idx=envs_idx, zero_velocity=False)
        self.robot.set_quat(self.base_quat[envs_idx], envs_idx=envs_idx, zero_velocity=False)
        self.base_euler[envs_idx] = quat_to_xyz(self.base_quat[envs_idx], rpy=True, degrees=True)
        self.projected_gravity[envs_idx] = transform_by_quat(
            self.global_gravity[envs_idx], inv_quat(self.base_quat[envs_idx])
        )
        self.base_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0
        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0

        if log_episode:
            self.extras["episode"] = {
                "rew_" + name: totals[envs_idx].mean() for name, totals in self.episode_sums.items()
            }
        for totals in self.episode_sums.values():
            totals[envs_idx] = 0.0
        if self.inference:
            self.commands[envs_idx] = 0.0
        else:
            self._resample_commands(envs_idx)

    def reset(self):
        self.extras = {"observations": {}}
        self.reset_buf.zero_()
        self.rew_buf.zero_()
        self.reset_idx(torch.arange(self.num_envs, device=self.device), log_episode=False)
        self._update_observations()
        return self.get_observations()

    # Reward functions return unweighted per-environment terms.
    def _reward_tracking_lin_vel(self):
        error = (self.commands[:, :2] - self.base_lin_vel[:, :2]).square().sum(dim=1)
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        error = (self.commands[:, 2] - self.base_ang_vel[:, 2]).square()
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return self.base_lin_vel[:, 2].square()

    def _reward_action_rate(self):
        return (self.actions - self.last_actions).square().sum(dim=1)

    def _reward_similar_to_default(self):
        return (self.dof_pos - self.default_dof_pos).abs().sum(dim=1)

    def _reward_base_height(self):
        return (self.base_pos[:, 2] - self.reward_cfg["base_height_target"]).square()

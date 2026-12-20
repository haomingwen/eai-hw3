"""Evaluate a saved Go2 policy on the three constant commands from the assignment."""

import dataclasses
import pickle
from pathlib import Path
from typing import Literal

import imageio.v2 as imageio
import numpy as np
import torch
import tyro
from matplotlib.figure import Figure
from rsl_rl.modules import ActorCritic

if __package__:
    from .go2_train import Go2Env, init_sim
else:
    from go2_train import Go2Env, init_sim


COMMANDS = ((1.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0))


@dataclasses.dataclass
class RunArgs:
    exp_name: str = "go2-locomotion"
    log_root: Path = Path("logs")
    checkpoint: int = -1  # -1 loads the highest numbered checkpoint.
    output: Path = Path(__file__).resolve().parent
    backend: Literal["auto", "cpu", "cuda"] = "auto"
    fps: int = 25
    show_viewer: bool = False


@dataclasses.dataclass
class Args(RunArgs):
    seconds: float = 10.0


def checkpoint_path(args):
    directory = args.log_root / args.exp_name
    if args.checkpoint == -1:
        indices = [int(p.stem[6:]) for p in directory.glob("model_*.pt") if p.stem[6:].isdigit()]
        if not indices:
            raise FileNotFoundError(f"No trained model in {directory}. Run part3/go2_train.py first.")
        index = max(indices)
    else:
        index = args.checkpoint
    path = directory / f"model_{index}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_run(args, env_type=Go2Env):
    path = checkpoint_path(args)
    print(f"Loading {path}")
    with (path.parent / "cfgs.pkl").open("rb") as stream:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(stream)
    init_sim(args.backend, train_cfg["seed"])
    env = env_type(1, env_cfg, obs_cfg, reward_cfg, command_cfg,
                   show_viewer=args.show_viewer, inference=True, record=True)
    policy_cfg = train_cfg["policy"].copy()
    policy_cfg.pop("class_name")
    model = ActorCritic(env.num_obs, env.num_obs, env.num_actions, **policy_cfg).to(env.device)
    state = torch.load(path, map_location=env.device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    return env, model.act_inference


def recording_steps(seconds, fps, dt):
    hz = round(1 / dt)
    if fps <= 0 or hz % fps:
        raise ValueError(f"fps must be a positive divisor of {hz}")
    if seconds < dt:
        raise ValueError(f"Duration must be at least one simulation step ({dt} s)")
    return round(seconds / dt), hz // fps


def topdown_frame(env, x, y, height):
    env.camera.set_pose(pos=(x, y, height), lookat=(x, y, 0), up=(0, 1, 0))
    return env.camera.render()[0]


def save_results(prefix, times, actual, command):
    targets = np.broadcast_to(command, actual.shape)
    np.savetxt(prefix.with_name(prefix.name + "_velocities.csv"),
               np.column_stack((times, targets, actual)), delimiter=",", comments="",
               header="time_s,cmd_vx,cmd_vy,cmd_yaw_rate,vx,vy,yaw_rate")
    fig = Figure(figsize=(9, 6.5), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    labels = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"$\omega_z$ (rad/s)"]
    fig.suptitle(f"Go2 body velocities   /   Command {command}", fontsize=15)
    for i, ax in enumerate(axes):
        ax.plot(times, actual[:, i], color="#146485", lw=1.5, label="Measured")
        ax.axhline(command[i], color="#bf4a16", lw=1.6, ls="--", label="Command")
        ax.set_ylabel(labels[i])
        ax.set_xlim(0, times[-1])
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncols=2, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(prefix.with_name(prefix.name + "_plot.png"), dpi=160)


@torch.no_grad()
def evaluate(env, policy, args):
    steps, stride = recording_steps(args.seconds, args.fps, env.dt)
    times = np.arange(1, steps + 1) * env.dt
    for i, command in enumerate(COMMANDS, 1):
        env.reset()
        obs = env.set_command(*command)
        prefix = args.output / f"eval_c{i}"
        measured = torch.empty((steps, 3), device=env.device)
        with imageio.get_writer(f"{prefix}_topdown.mp4", fps=args.fps, codec="libx264") as video:
            for tick in range(steps):
                obs, _, _, _ = env.step(policy(obs))
                measured[tick, :2] = env.base_lin_vel[0, :2]
                measured[tick, 2] = env.base_ang_vel[0, 2]
                if tick % stride == 0:
                    x, y = env.base_pos[0, :2].tolist()
                    video.append_data(topdown_frame(env, x, y, 3.5))
        actual = measured.cpu().numpy()
        save_results(prefix, times, actual, command)
        print(f"c{i} mean velocities {actual.mean(axis=0)}, recorded {steps} steps")


def main(args: Args):
    env, policy = load_run(args)
    evaluate(env, policy, args)


if __name__ == "__main__":
    main(tyro.cli(Args))

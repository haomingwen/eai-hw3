"""
Assignment: Sensors – IMU (Part 2)
Course: Embodied AI 2026 Fall

Objective:
    In this exercise, you will attach an IMU sensor to the Franka arm’s
    end-effector, move the robot in a circular path, and record the IMU
    readings for both measured and ground-truth acceleration.
    You will:
        - Attach the IMU to the robot’s end-effector.
        - Implement circular motion control for the end-effector.
        - Read IMU data during simulation.
        - Visualize and compare measured vs. ground-truth acceleration.
"""

from pathlib import Path

import genesis as gs
import numpy as np
import tyro
import dataclasses
import typing
import matplotlib.pyplot as plt


@dataclasses.dataclass
class Args:
    """Command-line arguments for the IMU simulation."""
    backend: typing.Literal["cpu", "cuda"] = "cpu"
    show_viewer: bool = True
    steps: int = 1000
    circle_radius: float = 0.15


def main(args: Args):
    # ============================================================
    # Scene Setup
    # ============================================================
    gs.init(backend=gs.cuda if args.backend == "cuda" else gs.cpu)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.5, 0.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
        ),
        sim_options=gs.options.SimOptions(dt=0.01),
        show_viewer=args.show_viewer,
    )

    # Add plane and Franka robot
    scene.add_entity(gs.morphs.Plane())
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    end_effector = franka.get_link("hand")
    motors_dof = np.arange(7)

    # ============================================================
    # Attach IMU sensor to the end-effector
    # ============================================================
    imu = scene.add_sensor(
        gs.sensors.imu.IMUOptions(
            entity_idx=franka.idx,
            link_idx_local=end_effector.idx_local,
            # sensor characteristics
            acc_axes_skew=(0.0, 0.1, 0.2),
            acc_bias=(0.3, 0.4, 0.5),
            acc_noise=(0.1, 0.1, 0.1),
            gyro_noise=(0.1, 0.1, 0.1),
        )
    )

    # ============================================================
    # Build Scene and Configure Controller
    # ============================================================
    scene.build()
    franka.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]))
    franka.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]))

    circle_center = np.array([0.4, 0.0, 0.5])
    rate = 10 / 180 * np.pi  # angular speed in rad/step

    # ============================================================
    # Implement circular motion control
    # ============================================================
    def control_franka_circle_path(i):
        pos = circle_center + args.circle_radius * np.array([np.cos(i * rate), np.sin(i * rate), 0.0])
        qpos = franka.inverse_kinematics(link=end_effector, pos=pos)
        franka.control_dofs_position(qpos[:7], motors_dof)

    # ============================================================
    # Simulation Loop and Data Recording
    # ============================================================
    acc_measured, acc_gt = [], []

    for i in range(args.steps):
        control_franka_circle_path(i)
        scene.step()

        # Read and record IMU data (both measured & ground truth)
        acc_measured.append(imu.read().lin_acc.cpu().numpy().copy())
        acc_gt.append(imu.read_ground_truth().lin_acc.cpu().numpy().copy())

    if not acc_measured:
        return

    acc_measured = np.asarray(acc_measured).reshape(-1, 3)
    acc_gt = np.asarray(acc_gt).reshape(-1, 3)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    fig.suptitle("IMU linear acceleration")
    for i, axis in enumerate(axes):
        axis.plot(acc_measured[:, i], label="Measured", linewidth=1)
        axis.plot(acc_gt[:, i], "--", label="Ground truth", linewidth=1)
        axis.set_ylabel(f"{'XYZ'[i]} (m/s²)")
        axis.grid(alpha=0.25)

    axes[0].legend()
    axes[-1].set_xlabel("Simulation step")
    fig.savefig(Path(__file__).with_name("imu_acceleration_plot.png"), dpi=150)
    if args.show_viewer:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)

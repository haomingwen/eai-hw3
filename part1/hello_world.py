"""
Assignment: Hello World (Part 1)
Course: Embodied AI 2026 Fall

Objective:
    In this exercise, you will learn the basics of creating and running 
    a simulation scene using the Genesis framework.
    You will:
        - Build a table with a tabletop and legs.
        - Load multiple robots and models into the scene.
        - Set their positions and orientations correctly.
        - Add a camera and optionally record a short simulation.
"""

import genesis as gs
import dataclasses
from pathlib import Path
import typing
import tyro
import numpy as np


@dataclasses.dataclass
class Args:
    backend: typing.Literal["cpu", "cuda"] = "cpu"
    fixed: bool = False
    show_viewer: bool = True
    output: Path = Path("part1/hello_world.mp4")


def add_table(scene: gs.Scene, table_pos: tuple[float, float, float], tabletop_size: tuple[float, float, float], leg_size: tuple[float, float, float]):
    table_x, table_y, table_z = table_pos
    tabletop_dx, tabletop_dy, tabletop_dz = tabletop_size
    leg_dx, leg_dy, leg_dz = leg_size

    tablelegs = []
    for i, j in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        # compute leg_center_x, leg_center_y, leg_center_z based on table position and leg size
        leg_center_x = table_x + i * (tabletop_dx / 2 - leg_dx / 2)
        leg_center_y = table_y + j * (tabletop_dy / 2 - leg_dy / 2)
        leg_center_z = table_z + leg_dz / 2
        leg = scene.add_entity(
            gs.morphs.Box(
                size=leg_size,
                pos=(leg_center_x, leg_center_y, leg_center_z),
                fixed=True,
            )
        )
        tablelegs.append(leg)

    # compute tabletop_center_z based on leg height and tabletop thickness
    tabletop_center_z = table_z + leg_dz + tabletop_dz / 2
    tabletop = scene.add_entity(
        gs.morphs.Box(
            size=tabletop_size,
            pos=(table_x, table_y, tabletop_center_z),
            fixed=True,
        )
    )

    return tabletop, tablelegs


def main(args: Args):
    gs.init(backend=gs.cuda if args.backend == "cuda" else gs.cpu)
    scene = gs.Scene(show_viewer=args.show_viewer)
    plane = scene.add_entity(gs.morphs.Plane())

    tabletop_size = (1.0, 1.0, 0.05)
    leg_size = (0.05, 0.05, 0.8)
    table_height = leg_size[2] + tabletop_size[2]

    # Root heights refer to the Go2 trunk, G1 pelvis and ALOHA footprint.
    go2 = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/go2/urdf/go2.urdf",
            fixed=args.fixed,
            pos=(-1.0, 0, 0.320),
            euler=(0, 0, 0),
        )
    )
    g1 = scene.add_entity(
        gs.morphs.URDF(
            file="assets/Robots/g1/g1.urdf",
            fixed=args.fixed,
            pos=(0, 1.02, 0.792),
            euler=(0, 0, -90),
        )
    )
    aloha = scene.add_entity(
        gs.morphs.URDF(
            file="assets/Robots/aloha/aloha.urdf",
            fixed=args.fixed,
            pos=(1.06, 0, 0.0031),
            euler=(0, 0, 180),
        )
    )

    table = add_table(
        scene=scene,
        table_pos=(0, 0, 0),
        tabletop_size=tabletop_size,
        leg_size=leg_size,
    )
    franka = scene.add_entity(
        gs.morphs.URDF(
            file="urdf/panda_bullet/panda.urdf",
            fixed=True,
            pos=(0, 0.30, table_height),
            euler=(0, 0, -90),
        )
    )

    # Both OBJs use +Y up and +Z forward. Rotate to +Z up and +X forward.
    # Offset each origin by its scaled distance above the lowest vertex.
    object_euler = (90, 0, 90)
    airplane_scale = 0.002
    wheel_clearance = 0.0015  # Allow for the convex hull around the landing gear.
    duck_scale = 0.00056
    airplane = scene.add_entity(
        gs.morphs.Mesh(
            file="assets/models/Airplane/airplane.obj",
            scale=airplane_scale,
            pos=(-0.17, -0.16, table_height + 0.1962 * airplane_scale + wheel_clearance),
            euler=object_euler,
            fixed=False,
            collision=True,
        )
    )
    duck = scene.add_entity(
        gs.morphs.Mesh(
            file="assets/models/duck/duck.obj",
            scale=duck_scale,
            pos=(0.21, -0.16, table_height + 78.62778 * duck_scale),
            euler=object_euler,
            fixed=False,
            collision=True,
        )
    )

    # Center the orbit slightly toward ALOHA to include its rear arms.
    camera_target = (0.14, 0.0, 0.62)
    orbit_radius = 4.05

    def camera_position(step):
        angle = np.deg2rad(-122) + step / 50
        return (
            camera_target[0] + orbit_radius * np.cos(angle),
            camera_target[1] + orbit_radius * np.sin(angle),
            2.65,
        )

    cam = scene.add_camera(
        res=(1280, 720),
        pos=camera_position(0),
        lookat=camera_target,
        up=(0.0, 0.0, 1.0),
        fov=45,
        GUI=False,
    )

    record_length = 300
    record_step = 0

    scene.build()

    # Bend both leg segments symmetrically so the feet support the trunk.
    leg_dofs = [
        go2.get_joint(f"{leg}_{joint}_joint").dofs_idx_local[0]
        for leg in ("FL", "FR", "RL", "RR")
        for joint in ("thigh", "calf")
    ]
    go2.set_dofs_position(np.tile([0.8, -1.6], 4), dofs_idx_local=leg_dofs)

    fixed_targets = []
    if args.fixed:
        for robot in (go2, g1, aloha, franka):
            fixed_targets.append((robot, robot.get_dofs_position().clone()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cam.start_recording()
    while True:
        for robot, target in fixed_targets:
            robot.control_dofs_position(target)
        scene.step()
        cam.set_pose(pos=camera_position(record_step), lookat=camera_target, up=(0.0, 0.0, 1.0))
        cam.render()
        record_step += 1
        if record_step >= record_length:
            cam.stop_recording(
                save_to_filename=str(args.output),
                fps=30,
            )
            break

if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)

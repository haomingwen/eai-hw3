import dataclasses
import shutil
import tyro
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


@dataclasses.dataclass
class Args:
    """Visualization arguments."""
    input: str
    output: str
    fps: int = 60
    elev: int = 20
    azim_speed: float = 0.5  # deg/frame
    xy_limit: float = 8.0
    z_max: float = 3.0


def main(args: Args):
    # ============================================================
    # Load Data
    # ============================================================
    with np.load(args.input, allow_pickle=True) as data:
        lidar_frames = data["lidar_data"]

    # ============================================================
    # Setup Figure
    # ============================================================
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(-args.xy_limit, args.xy_limit)
    ax.set_ylim(-args.xy_limit, args.xy_limit)
    ax.set_zlim(0, args.z_max)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("LiDAR Point Cloud Animation")

    scatter = ax.scatter([], [], [], s=1, c="tab:blue")

    # ============================================================
    # Animation Function
    # ============================================================
    def update(frame):
        points = lidar_frames[frame]
        scatter._offsets3d = (points[:, 0], points[:, 1], points[:, 2])
        ax.view_init(elev=args.elev, azim=frame * args.azim_speed)
        return scatter,

    ani = FuncAnimation(fig, update, frames=len(lidar_frames), interval=1000/args.fps, blit=False)
    if not shutil.which("ffmpeg"):
        from imageio_ffmpeg import get_ffmpeg_exe
        plt.rcParams["animation.ffmpeg_path"] = get_ffmpeg_exe()
    ani.save(args.output, writer="ffmpeg", fps=args.fps)
    plt.close(fig)
    print(f"Saved LiDAR animation to {args.output}")


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)

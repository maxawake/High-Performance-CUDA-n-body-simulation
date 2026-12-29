from pathlib import Path

import h5py


def render_position_video(
    positions,
    times,
    output_path,
    *,
    duration=15.0,
    fps=30,
    elevation=20,
    azimuth=35,
    marker_size=25,
    dpi=120,
):
    """Export filtered positions (T, 3, N), in metres, to an MP4.

    Times must be increasing seconds. Frames are interpolated uniformly in
    simulation time and streamed to ffmpeg. Pass filter-interior samples only.
    Colors are computed from the first frame's ellipsoid radius and stay
    attached to each ion. Camera, axis limits, and physical aspect ratio stay
    fixed. ``duration`` is playback seconds, not simulation seconds.
    """
    import numpy as np
    from matplotlib.animation import FFMpegWriter, writers
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import hsv_to_rgb
    from matplotlib.figure import Figure

    positions = np.asarray(positions)
    times = np.asarray(times, dtype=float)
    if (
        positions.ndim != 3
        or positions.shape[1] != 3
        or positions.shape[2] == 0
        or times.shape != (positions.shape[0],)
        or len(times) < 2
    ):
        raise ValueError("Expected positions (T, 3, N) and times (T,), T >= 2 and N >= 1")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Positions/times must be finite and times strictly increasing")
    if not np.isfinite(duration) or not np.isfinite(fps) or duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be positive and finite")
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("Use an .mp4 output path")
    if not writers.is_available("ffmpeg"):
        raise RuntimeError("MP4 export requires ffmpeg installed on PATH")

    first = positions[0]
    scale = np.maximum(np.sqrt(np.mean(first**2, axis=1)), 1e-12)
    radius = np.linalg.norm(first / scale[:, None], axis=0)
    fraction = radius / radius.max() if radius.max() > 0 else np.zeros_like(radius)
    colors = hsv_to_rgb(
        np.column_stack(((2 / 3) * (1 - fraction), np.full_like(radius, 0.85), np.full_like(radius, 0.95)))
    )

    low = positions.min(axis=(0, 2)) * 1e6
    high = positions.max(axis=(0, 2)) * 1e6
    span = np.maximum(high - low, max(float((high - low).max()) * 0.05, 1e-3))
    center = (low + high) / 2
    fig = Figure(figsize=(8, 7), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    for setter, middle, width in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center, span):
        setter(middle - 0.55 * width, middle + 0.55 * width)
    ax.set_box_aspect(span)
    ax.set(xlabel="x (µm)", ylabel="y (µm)", zlabel="z (µm)")
    ax.view_init(elev=elevation, azim=azimuth)
    scatter = ax.scatter(*(first * 1e6), c=colors, s=marker_size, depthshade=False)
    title = ax.set_title("")
    frame_times = np.linspace(times[0], times[-1], max(2, round(duration * fps)))
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with writer.saving(fig, str(output_path), dpi=dpi):
            for time in frame_times:
                right = np.clip(np.searchsorted(times, time, side="right"), 1, len(times) - 1)
                left = right - 1
                weight = (time - times[left]) / (times[right] - times[left])
                frame = ((1 - weight) * positions[left] + weight * positions[right]) * 1e6
                scatter._offsets3d = tuple(frame)
                title.set_text(f"Filtered positions | elapsed {(time - times[0]) * 1e6:.3f} µs")
                writer.grab_frame()
    finally:
        fig.clear()
    return output_path


def load_num_particles(input_path: Path) -> int:
    """Read the particle count from an HDF5 initial condition or snapshot."""
    with h5py.File(input_path, "r") as data:
        count = data["x"].shape[0]
        for name in ("x", "y", "z", "vx", "vy", "vz", "q", "m"):
            if data[name].shape != (count,) or count == 0:
                raise ValueError("Particle arrays must be nonempty 1D arrays of equal length")
        if "num_particles" in data and int(data["num_particles"][()].item()) != count:
            raise ValueError("num_particles does not match particle array lengths")
        return count


def run_simulation(parameters_path, trap_path, output_path, save_path, log_path):
    """Run the simulation using the specified parameters and paths."""
    import subprocess

    with open(log_path, "w") as log_file:
        subprocess.run(
            [
                "/home/max/Repos/nbody-simulation-cuda/bin/sdl",
                "-c",
                str(parameters_path),
                "-t",
                str(trap_path),
                "-i",
                str(output_path),
                "-o",
                str(save_path),
                "-g",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )

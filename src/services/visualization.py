"""Plotting utilities for comparing estimated drone pose against mocap.

Provides these building blocks:

* :func:`filter_estimate_outliers` - rejects PnP solutions that explode
  numerically by clipping to a robust bounding box derived from the
  mocap trajectory (with a configurable margin).
* :func:`smooth_trajectory` - Savitzky-Golay filter applied to the
  ``x``/``y``/``z`` columns of any trajectory (estimate or mocap).
* :func:`plot_3d_trajectory` - 3D matplotlib figure with both the
  estimated and mocap trajectories.
* :func:`plot_xyz_error_comparison` - four stacked panels comparing X,
  Y, Z (ArUco vs mocap) against the frame index plus the 3D position
  error, with frames above an error threshold excluded.

Savitzky-Golay smoothing is integrated into every plotting helper:
:func:`create_comparison_plots` and :func:`create_mocap_plots` overlay a
Savitzky-Golay-filtered trajectory on top of the raw data by default.
:func:`create_comparison_plots` ties everything together and is the
function intended for typical reuse.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import matplotlib

# Use a non-interactive backend so the script also works headlessly.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must be after backend)
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers projection)
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.services.mocap_loader import interpolate_mocap_to_times
from src.utils.odometry_metrics import compute_odometry_metrics


@dataclass
class ComparisonMetrics:
    """Aggregate error metrics between estimated and mocap trajectories.

    Besides the per-axis RMSE and Euclidean error summary, the standard
    odometry/SLAM metrics are included: ``ate_rmse`` (Absolute Trajectory
    Error) and ``rpe_rmse`` (Relative Pose Error over ``rpe_delta_sec``). Both
    are translation-only, in millimetres (the pipeline estimates position, not
    orientation). ``ate_rmse`` coincides with ``rmse_total`` by definition and
    is reported under its standard name for clarity.
    """

    rmse_x: float
    rmse_y: float
    rmse_z: float
    rmse_total: float
    mean_error: float
    median_error: float
    max_error: float
    valid_samples: int
    ate_rmse: float = float("nan")
    rpe_rmse: float = float("nan")
    rpe_delta_sec: float = float("nan")
    rpe_pairs: int = 0

    def to_text(self) -> str:
        """Render metrics as a multi-line string for plot annotations."""
        return (
            f"RMSE  X: {self.rmse_x:.1f} mm\n"
            f"RMSE  Y: {self.rmse_y:.1f} mm\n"
            f"RMSE  Z: {self.rmse_z:.1f} mm\n"
            f"RMSE 3D: {self.rmse_total:.1f} mm\n"
            f"mean |e|: {self.mean_error:.1f} mm\n"
            f"median |e|: {self.median_error:.1f} mm\n"
            f"max |e|: {self.max_error:.1f} mm\n"
            f"ATE: {self.ate_rmse:.1f} mm\n"
            f"RPE@{self.rpe_delta_sec:.1f}s: {self.rpe_rmse:.1f} mm\n"
            f"samples: {self.valid_samples}"
        )


def filter_estimate_outliers(
    estimate_df: pd.DataFrame,
    mocap_df: pd.DataFrame,
    margin_mm: float = 5000.0,
) -> pd.DataFrame:
    """Drop frames whose estimated XYZ lies outside the mocap bounding box.

    The PnP solver occasionally returns near-degenerate solutions that
    place the camera at extreme distances. Those values dominate the
    plot axes and hide the real trajectory, so they are removed before
    plotting / metric computation.
    """
    bounds = {
        axis: (mocap_df[axis].min() - margin_mm, mocap_df[axis].max() + margin_mm)
        for axis in ("x", "y", "z")
    }
    mask = np.ones(len(estimate_df), dtype=bool)
    for axis, (lo, hi) in bounds.items():
        values = estimate_df[axis].to_numpy()
        mask &= np.isfinite(values) & (values >= lo) & (values <= hi)
    return estimate_df.loc[mask].reset_index(drop=True)


def smooth_trajectory(
    estimate_df: pd.DataFrame,
    window_length: int = 11,
    polyorder: int = 2,
) -> pd.DataFrame:
    """Smooth the estimated X/Y/Z trajectory with a Savitzky-Golay filter.

    A Savitzky-Golay filter fits successive low-degree polynomials to a
    sliding window of samples, which suppresses the high-frequency jitter
    of the per-frame PnP estimate while preserving the shape (and peaks)
    of the trajectory better than a plain moving average.

    Parameters
    ----------
    estimate_df:
        Estimated trajectory with ``x``/``y``/``z`` columns (other columns
        such as ``frame``/``time_sec`` are preserved unchanged).
    window_length:
        Length of the filter window in samples. Must be a positive odd
        integer; it is clamped to the number of available samples (made odd)
        and forced to exceed ``polyorder``.
    polyorder:
        Order of the polynomial fit within each window. Must be less than
        ``window_length``.

    Returns
    -------
    pandas.DataFrame
        A copy of ``estimate_df`` with the ``x``/``y``/``z`` columns replaced
        by their smoothed values. When there are too few samples to filter,
        the input is returned unchanged (as a copy).

    Raises
    ------
    ValueError
        If ``polyorder`` is negative.
    """
    if polyorder < 0:
        raise ValueError("polyorder must be non-negative")

    n_samples = len(estimate_df)
    smoothed = estimate_df.copy()

    # Clamp the window to the data, keep it odd, and ensure it exceeds the
    # polynomial order; otherwise savgol_filter cannot be applied.
    window = min(window_length, n_samples)
    if window % 2 == 0:
        window -= 1
    if window <= polyorder or window < 3:
        return smoothed

    for axis in ("x", "y", "z"):
        smoothed[axis] = savgol_filter(
            estimate_df[axis].to_numpy(), window_length=window, polyorder=polyorder
        )
    return smoothed


def find_time_offset(
    estimate_df: pd.DataFrame,
    mocap_df: pd.DataFrame,
    search_range_sec: float = 15.0,
    coarse_step_sec: float = 0.1,
    min_overlap: int = 50,
) -> float:
    """Find the time shift that best aligns the estimate with the mocap.

    The video recorder and the motion-capture system are not started at the
    same instant, so a constant offset must be removed before the two
    trajectories can be compared. The offset is the value added to the
    estimate timestamps that minimises the 3D RMSE against the interpolated
    mocap, found by a coarse-to-fine search.

    Parameters
    ----------
    estimate_df:
        Estimated trajectory with ``time_sec`` and ``x``/``y``/``z`` columns.
    mocap_df:
        Mocap trajectory with the same columns.
    search_range_sec:
        Half-width of the offset search window in seconds.
    coarse_step_sec:
        Step size for the initial coarse sweep in seconds.
    min_overlap:
        Minimum number of overlapping finite samples required for an offset to
        be considered valid.

    Returns
    -------
    float
        The best time offset in seconds (``0.0`` if none qualifies).
    """
    est_times = estimate_df["time_sec"].to_numpy()
    est_xyz = estimate_df[["x", "y", "z"]].to_numpy()

    def rmse_at(offset: float) -> float:
        """Return the 3D RMSE for a candidate offset (inf if too little overlap)."""
        interp = interpolate_mocap_to_times(mocap_df, est_times + offset)
        diff = est_xyz - interp[["x", "y", "z"]].to_numpy()
        finite = np.isfinite(diff).all(axis=1)
        if int(np.count_nonzero(finite)) < min_overlap:
            return float("inf")
        return float(np.sqrt(np.mean(np.sum(diff[finite] ** 2, axis=1))))

    coarse = np.arange(-search_range_sec, search_range_sec + 1e-9, coarse_step_sec)
    best_offset = 0.0
    best_rmse = float("inf")
    for offset in coarse:
        value = rmse_at(float(offset))
        if value < best_rmse:
            best_rmse, best_offset = value, float(offset)

    if not np.isfinite(best_rmse):
        return 0.0

    # Refine around the coarse optimum at 10x resolution.
    fine = np.arange(
        best_offset - coarse_step_sec,
        best_offset + coarse_step_sec + 1e-9,
        coarse_step_sec / 10.0,
    )
    for offset in fine:
        value = rmse_at(float(offset))
        if value < best_rmse:
            best_rmse, best_offset = value, float(offset)

    return best_offset


def compute_metrics(
    estimate_df: pd.DataFrame, mocap_interp_df: pd.DataFrame
) -> ComparisonMetrics:
    """Compute per-axis RMSE plus aggregate Euclidean error metrics."""
    diff = estimate_df[["x", "y", "z"]].to_numpy() - mocap_interp_df[["x", "y", "z"]].to_numpy()
    finite = np.isfinite(diff).all(axis=1)
    diff = diff[finite]
    if diff.size == 0:
        return ComparisonMetrics(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0)

    rmse_axes = np.sqrt(np.mean(diff ** 2, axis=0))
    euclid = np.linalg.norm(diff, axis=1)
    return ComparisonMetrics(
        rmse_x=float(rmse_axes[0]),
        rmse_y=float(rmse_axes[1]),
        rmse_z=float(rmse_axes[2]),
        rmse_total=float(np.sqrt(np.mean(euclid ** 2))),
        mean_error=float(np.mean(euclid)),
        median_error=float(np.median(euclid)),
        max_error=float(np.max(euclid)),
        valid_samples=int(diff.shape[0]),
    )


def plot_3d_trajectory(
    estimate_df: pd.DataFrame,
    mocap_df: pd.DataFrame,
    output_path: str,
    title: str = "Drone trajectory: estimate vs mocap",
    smoothed_df: Optional[pd.DataFrame] = None,
) -> str:
    """Render a 3D trajectory comparison and save to ``output_path``.

    When ``smoothed_df`` is provided (e.g. the Savitzky-Golay-filtered
    estimate), the raw estimate is drawn faintly and the smoothed
    trajectory is overlaid on top.

    Returns the absolute path of the written file.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        mocap_df["x"], mocap_df["y"], mocap_df["z"],
        color="tab:blue", linewidth=1.5, label="Mocap (ground truth)",
    )
    raw_alpha = 0.35 if smoothed_df is not None else 0.9
    ax.plot(
        estimate_df["x"], estimate_df["y"], estimate_df["z"],
        color="tab:orange", linewidth=1.0, alpha=raw_alpha,
        label="Estimated (ArUco PnP)",
    )
    if smoothed_df is not None:
        ax.plot(
            smoothed_df["x"], smoothed_df["y"], smoothed_df["z"],
            color="tab:red", linewidth=1.5, label="Estimated (Savitzky-Golay)",
        )

    # Highlight start/end of each trajectory to make direction obvious.
    if len(mocap_df) > 0:
        ax.scatter(*mocap_df.iloc[0][["x", "y", "z"]], color="tab:blue", marker="o", s=40)
        ax.scatter(*mocap_df.iloc[-1][["x", "y", "z"]], color="tab:blue", marker="X", s=60)
    if len(estimate_df) > 0:
        ax.scatter(*estimate_df.iloc[0][["x", "y", "z"]], color="tab:orange", marker="o", s=40)
        ax.scatter(*estimate_df.iloc[-1][["x", "y", "z"]], color="tab:orange", marker="X", s=60)

    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")
    ax.set_title(title)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


def plot_xyz_error_comparison(
    estimate_df: pd.DataFrame,
    mocap_interp_df: pd.DataFrame,
    output_path: str,
    metrics: Optional[ComparisonMetrics] = None,
    title: str = "Position comparison",
    error_threshold_mm: float = 500.0,
    smoothed_df: Optional[pd.DataFrame] = None,
) -> str:
    """Render stacked X, Y, Z and 3D-error panels against frame index.

    The figure has four vertically stacked panels sharing the frame
    (sample) index on the x-axis:

    * X, Y and Z each compare the ArUco estimate (solid) against the
      mocap ground truth (dashed). When ``smoothed_df`` is supplied, the
      Savitzky-Golay-filtered estimate is overlaid on each axis panel.
    * the bottom panel shows the per-frame Euclidean (3D) position error.

    Only frames whose 3D error does not exceed ``error_threshold_mm`` are
    drawn, and the kept/total frame counts are reported in the titles.
    """
    # Frame index drives the shared x-axis; fall back to a range when the
    # estimate CSV does not carry an explicit frame column.
    if "frame" in estimate_df.columns:
        frames = estimate_df["frame"].to_numpy()
    else:
        frames = np.arange(len(estimate_df))

    diff = estimate_df[["x", "y", "z"]].to_numpy() - mocap_interp_df[["x", "y", "z"]].to_numpy()
    euclid = np.linalg.norm(diff, axis=1)

    total = int(len(frames))
    keep = np.isfinite(euclid) & (euclid <= error_threshold_mm)
    kept = int(np.count_nonzero(keep))
    mean_error = float(np.mean(euclid[keep])) if kept > 0 else float("nan")

    fk = frames[keep]
    est = estimate_df.loc[keep]
    moc = mocap_interp_df.loc[keep]
    smo = smoothed_df.loc[keep] if smoothed_df is not None else None

    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)

    axis_styles = (
        ("x", "X (mm)", "tab:blue", "tab:orange"),
        ("y", "Y (mm)", "tab:green", "tab:olive"),
        ("z", "Z (mm)", "tab:purple", "tab:brown"),
    )
    raw_alpha = 0.4 if smo is not None else 1.0
    for ax, (axis, ylabel, est_color, moc_color) in zip(axes[:3], axis_styles):
        ax.plot(fk, est[axis], color=est_color, linewidth=1.0, alpha=raw_alpha,
                label=f"ArUco {axis.upper()}")
        if smo is not None:
            ax.plot(fk, smo[axis], color="tab:red", linewidth=1.2,
                    label=f"Savitzky-Golay {axis.upper()}")
        ax.plot(fk, moc[axis], color=moc_color, linewidth=1.0,
                linestyle="--", label=f"Mocap {axis.upper()}")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    err_ax = axes[3]
    err_ax.plot(fk, euclid[keep], color="tab:pink", linewidth=1.0, label="3D error")
    err_ax.set_ylabel("Error (mm)")
    err_ax.set_xlabel("Frame")
    err_ax.grid(True, alpha=0.3)
    err_ax.legend(loc="upper right", fontsize=8)
    err_ax.set_title(
        f"Position error (mean {mean_error:.1f} mm, {kept}/{total} frames)",
        fontsize=10,
    )

    fig.suptitle(
        f"{title}\n{kept}/{total} frames (error \u2264 {error_threshold_mm:.0f} mm)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


def create_comparison_plots(
    estimate_df: pd.DataFrame,
    mocap_df: pd.DataFrame,
    output_dir: str,
    name_prefix: str = "drone",
    outlier_margin_mm: float = 5000.0,
    error_threshold_mm: float = 500.0,
    auto_align: bool = True,
    time_offset_sec: Optional[float] = None,
    smooth: bool = True,
    smooth_window: int = 11,
    smooth_polyorder: int = 2,
    rpe_delta_sec: float = 1.0,
) -> Tuple[str, str, ComparisonMetrics]:
    """High-level helper: filter, time-align, interpolate, plot and report metrics.

    Parameters
    ----------
    estimate_df, mocap_df:
        Estimated and mocap trajectories.
    output_dir:
        Directory for the saved plots.
    name_prefix:
        Filename prefix for the plots.
    outlier_margin_mm:
        Margin around the mocap bounding box for PnP outlier rejection.
    error_threshold_mm:
        Max 3D error for a frame to be drawn in the comparison plot.
    auto_align:
        When ``True`` (and no explicit ``time_offset_sec`` is given) the best
        constant video/mocap time offset is estimated and applied.
    time_offset_sec:
        Explicit time offset (seconds) added to the estimate timestamps; takes
        precedence over ``auto_align``.
    smooth:
        When ``True`` (the default), a Savitzky-Golay-filtered copy of the
        estimate is overlaid on both plots (the raw estimate is still drawn
        faintly).
    smooth_window:
        Savitzky-Golay window length in samples (odd, ``> smooth_polyorder``).
    smooth_polyorder:
        Polynomial order used by the Savitzky-Golay filter.
    rpe_delta_sec:
        Time interval (seconds) over which the Relative Pose Error is measured.

    Returns
    -------
    tuple
        ``(path_3d_plot, path_xyz_plot, metrics)``.
    """
    os.makedirs(output_dir, exist_ok=True)

    filtered = filter_estimate_outliers(
        estimate_df, mocap_df, margin_mm=outlier_margin_mm,
    )
    if len(filtered) == 0:
        raise ValueError(
            "All estimated frames were rejected as outliers; cannot plot. "
            "Increase --outlier-margin or check coordinate-system alignment."
        )

    if time_offset_sec is None and auto_align:
        time_offset_sec = find_time_offset(filtered, mocap_df)
    offset = float(time_offset_sec or 0.0)
    if abs(offset) > 1e-9:
        print(f"Applied video/mocap time offset: {offset:+.2f} s")

    aligned_times = filtered["time_sec"].to_numpy() + offset
    mocap_interp = interpolate_mocap_to_times(mocap_df, aligned_times)
    metrics = compute_metrics(filtered, mocap_interp)

    # Standard odometry metrics (ATE / RPE) on the time-aligned pair.
    ate, rpe = compute_odometry_metrics(
        filtered[["x", "y", "z"]].to_numpy(),
        mocap_interp[["x", "y", "z"]].to_numpy(),
        aligned_times,
        rpe_delta_sec=rpe_delta_sec,
    )
    metrics.ate_rmse = ate.rmse
    metrics.rpe_rmse = rpe.rmse
    metrics.rpe_delta_sec = rpe.delta_sec
    metrics.rpe_pairs = rpe.num_pairs

    smoothed = (
        smooth_trajectory(
            filtered, window_length=smooth_window, polyorder=smooth_polyorder
        )
        if smooth
        else None
    )

    # Always draw the complete mocap ground-truth path in the 3D view, so it
    # matches the mocap-only plot exactly; the estimate is overlaid on top.
    # (Resampling mocap onto the estimate's frames would subsample the ground
    # truth to the sparse, possibly scattered estimate times and connect them
    # with straight segments, producing a 3D path that looks nothing like the
    # real trajectory whenever the estimate is sparse, e.g. GX010290.) The
    # per-axis/error panel below still resamples mocap onto the estimate frames,
    # because that panel compares the two trajectories frame-by-frame.
    path_3d = plot_3d_trajectory(
        filtered, mocap_df,
        output_path=os.path.join(output_dir, f"{name_prefix}_trajectory_3d.png"),
        smoothed_df=smoothed,
    )
    path_xyz = plot_xyz_error_comparison(
        filtered, mocap_interp,
        output_path=os.path.join(output_dir, f"{name_prefix}_xyz_error.png"),
        metrics=metrics,
        title=f"Position comparison \u2014 {name_prefix}_trajectory",
        error_threshold_mm=error_threshold_mm,
        smoothed_df=smoothed,
    )
    return path_3d, path_xyz, metrics


def plot_combined_3d_trajectories(
    flights: "Sequence[Tuple[str, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]]",
    output_path: str,
    title: str = "Drone trajectories: estimate vs mocap (all flights)",
) -> str:
    """Render every flight's 3D estimate-vs-mocap comparison in one figure.

    Each flight gets its own 3D subplot laid out in a single row, drawn with
    the same styling as :func:`plot_3d_trajectory`: the full mocap ground truth
    in blue, the raw estimate in orange (faint when a smoothed overlay exists)
    and the Savitzky-Golay estimate in red.

    Parameters
    ----------
    flights:
        Sequence of ``(name, estimate_df, mocap_df, smoothed_df)`` tuples. The
        ``smoothed_df`` may be ``None`` when smoothing is disabled.
    output_path:
        Destination PNG path.
    title:
        Figure-level title.

    Returns
    -------
    str
        The absolute path of the written file.
    """
    n = len(flights)
    fig = plt.figure(figsize=(7 * max(n, 1), 6))

    for idx, (name, estimate_df, mocap_df, smoothed_df) in enumerate(flights):
        ax = fig.add_subplot(1, max(n, 1), idx + 1, projection="3d")

        ax.plot(
            mocap_df["x"], mocap_df["y"], mocap_df["z"],
            color="tab:blue", linewidth=1.5, label="Mocap (ground truth)",
        )
        raw_alpha = 0.35 if smoothed_df is not None else 0.9
        ax.plot(
            estimate_df["x"], estimate_df["y"], estimate_df["z"],
            color="tab:orange", linewidth=1.0, alpha=raw_alpha,
            label="Estimated (ArUco PnP)",
        )
        if smoothed_df is not None:
            ax.plot(
                smoothed_df["x"], smoothed_df["y"], smoothed_df["z"],
                color="tab:red", linewidth=1.5, label="Estimated (Savitzky-Golay)",
            )

        if len(mocap_df) > 0:
            ax.scatter(*mocap_df.iloc[0][["x", "y", "z"]], color="tab:blue", marker="o", s=40)
            ax.scatter(*mocap_df.iloc[-1][["x", "y", "z"]], color="tab:blue", marker="X", s=60)
        if len(estimate_df) > 0:
            ax.scatter(*estimate_df.iloc[0][["x", "y", "z"]], color="tab:orange", marker="o", s=40)
            ax.scatter(*estimate_df.iloc[-1][["x", "y", "z"]], color="tab:orange", marker="X", s=60)

        ax.set_xlabel("X [mm]")
        ax.set_ylabel("Y [mm]")
        ax.set_zlabel("Z [mm]")
        ax.set_title(name)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


def plot_mocap_3d(
    mocap_df: pd.DataFrame,
    output_path: str,
    title: str = "Mocap drone trajectory",
    smoothed_df: Optional[pd.DataFrame] = None,
) -> str:
    """Render a mocap-only 3D trajectory and save it to ``output_path``.

    Start and end of the trajectory are marked with a green circle and a
    red ``X`` respectively to make the flight direction obvious. When
    ``smoothed_df`` is provided (e.g. the Savitzky-Golay-filtered mocap),
    the raw mocap is drawn faintly and the smoothed trajectory is overlaid.

    Returns the absolute path of the written file.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    raw_alpha = 0.35 if smoothed_df is not None else 1.0
    ax.plot(
        mocap_df["x"], mocap_df["y"], mocap_df["z"],
        color="tab:blue", linewidth=1.5, alpha=raw_alpha,
        label="Mocap (ground truth)",
    )
    if smoothed_df is not None:
        ax.plot(
            smoothed_df["x"], smoothed_df["y"], smoothed_df["z"],
            color="tab:red", linewidth=1.5, label="Mocap (Savitzky-Golay)",
        )

    if len(mocap_df) > 0:
        ax.scatter(
            *mocap_df.iloc[0][["x", "y", "z"]],
            color="tab:green", marker="o", s=50, label="start",
        )
        ax.scatter(
            *mocap_df.iloc[-1][["x", "y", "z"]],
            color="tab:red", marker="X", s=60, label="end",
        )

    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")
    ax.set_title(title)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


def plot_mocap_xyz(
    mocap_df: pd.DataFrame,
    output_path: str,
    title: str = "Mocap position over time",
    smoothed_df: Optional[pd.DataFrame] = None,
) -> str:
    """Render mocap X, Y and Z coordinates against time in stacked panels.

    When ``smoothed_df`` is supplied, the Savitzky-Golay-filtered mocap is
    overlaid on each axis panel (the raw mocap is drawn faintly).

    Returns the absolute path of the written file.
    """
    times = mocap_df["time_sec"].to_numpy()

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axis_styles = (
        ("x", "X (mm)", "tab:blue"),
        ("y", "Y (mm)", "tab:green"),
        ("z", "Z (mm)", "tab:purple"),
    )
    raw_alpha = 0.4 if smoothed_df is not None else 1.0
    for ax, (axis, ylabel, color) in zip(axes, axis_styles):
        ax.plot(
            times, mocap_df[axis], color=color, linewidth=1.0, alpha=raw_alpha,
            label=f"Mocap {axis.upper()}",
        )
        if smoothed_df is not None:
            ax.plot(
                times, smoothed_df[axis], color="tab:red", linewidth=1.2,
                label=f"Savitzky-Golay {axis.upper()}",
            )
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time (s)")

    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    fig.suptitle(f"{title}\n{len(mocap_df)} samples over {duration:.1f} s")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return os.path.abspath(output_path)


def create_mocap_plots(
    mocap_df: pd.DataFrame,
    output_dir: str,
    name_prefix: str = "mocap",
    smooth: bool = True,
    smooth_window: int = 11,
    smooth_polyorder: int = 2,
) -> Tuple[str, str]:
    """High-level helper to render mocap-only 3D and XYZ-over-time plots.

    Parameters
    ----------
    mocap_df:
        Mocap trajectory with ``time_sec`` and ``x``/``y``/``z`` columns.
    output_dir:
        Directory for the saved plots.
    name_prefix:
        Filename prefix for the plots.
    smooth:
        When ``True`` (the default), a Savitzky-Golay-filtered copy of the
        mocap is overlaid on both plots (the raw mocap is still drawn faintly).
    smooth_window:
        Savitzky-Golay window length in samples (odd, ``> smooth_polyorder``).
    smooth_polyorder:
        Polynomial order used by the Savitzky-Golay filter.

    Returns
    -------
    tuple
        ``(path_3d_plot, path_xyz_plot)``.
    """
    os.makedirs(output_dir, exist_ok=True)

    smoothed = (
        smooth_trajectory(
            mocap_df, window_length=smooth_window, polyorder=smooth_polyorder
        )
        if smooth
        else None
    )

    path_3d = plot_mocap_3d(
        mocap_df,
        output_path=os.path.join(output_dir, f"{name_prefix}_trajectory_3d.png"),
        title=f"Mocap drone trajectory: {name_prefix}",
        smoothed_df=smoothed,
    )
    path_xyz = plot_mocap_xyz(
        mocap_df,
        output_path=os.path.join(output_dir, f"{name_prefix}_xyz.png"),
        title=f"Mocap position over time: {name_prefix}",
        smoothed_df=smoothed,
    )
    return path_3d, path_xyz

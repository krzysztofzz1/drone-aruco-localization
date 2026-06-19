"""End-to-end drone-pose pipeline orchestration.

This service ties together every stage of the project into a single
workflow that can be run for one or many flights:

1. **estimate** - run :func:`process_video` to turn each video + the ArUco
   wall-marker world coordinates into a drone-pose CSV (self-calibrating the
   camera unless a saved calibration is reused).
2. **compare** - load the matching mocap CSV, time-align it to the estimate,
   render the 3D + per-axis/error comparison plots and compute
   :class:`ComparisonMetrics`.
3. **mocap** - optionally render mocap-only trajectory plots for each flight.
4. **report** - aggregate the per-flight metrics into a single
   ``analysis_metrics.{csv,json}`` report.

Each stage can be skipped independently via the ``do_*`` flags so callers can,
for example, re-plot from existing CSVs without re-decoding the videos. The
single high-level entry point is :func:`run_pipeline`; the top-level
``run_pipeline.py`` CLI is only argparse glue around it.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

# Raise OpenCV's FFmpeg packet-read limit *before* cv2 is imported below so
# GoPro recordings are not silently truncated to ~11 frames (the value is only
# honoured when present in the environment before cv2 initialises its backend).
from src.utils.ffmpeg_env import configure_ffmpeg_decoding

configure_ffmpeg_decoding()

import cv2  # noqa: E402  (must be after configure_ffmpeg_decoding)
import cv2.aruco as aruco  # noqa: E402
import pandas as pd  # noqa: E402

from src.services.mocap_loader import interpolate_mocap_to_times, load_mocap_drone_position  # noqa: E402
from src.services.video_processor import process_video  # noqa: E402
from src.services.visualization import (  # noqa: E402
    ComparisonMetrics,
    create_comparison_plots,
    create_mocap_plots,
    filter_estimate_outliers,
    find_time_offset,
    plot_combined_3d_trajectories,
    smooth_trajectory,
)
from src.utils.video_io import open_video_capture  # noqa: E402
from src.utils.odometry_metrics import build_odometry_report, format_odometry_report  # noqa: E402

MARKER_XLSX = "data/mocap/ArUco_markers_3D.xlsx"


@dataclass(frozen=True)
class Flight:
    """A single video/mocap pair to run through the pipeline."""

    name: str
    video: str
    mocap: str
    results: str

    @classmethod
    def from_name(
        cls, name: str, video: str, mocap: str, results: Optional[str] = None
    ) -> "Flight":
        """Build a :class:`Flight`, deriving ``results`` from ``name`` if omitted."""
        return cls(
            name=name,
            video=video,
            mocap=mocap,
            results=results or f"drone_coordinates_{name}.csv",
        )


DEFAULT_FLIGHTS: List[Flight] = [
    Flight(
        name="GX010280",
        video="data/video/GX010280.MP4",
        mocap="data/mocap/GX010280_U.csv",
        results="drone_coordinates_GX010280.csv",
    ),
    Flight(
        name="GX010282",
        video="data/video/GX010282.MP4",
        mocap="data/mocap/GX010282_obroty.csv",
        results="drone_coordinates_GX010282.csv",
    ),
    Flight(
        name="GX010290",
        video="data/video/GX010290.MP4",
        mocap="data/mocap/GX010290_z_reki.csv",
        results="drone_coordinates_GX010290.csv",
    ),
]


def _video_duration_sec(video_path: str) -> Optional[float]:
    """Return the true duration of ``video_path`` in seconds, or ``None``.

    Used to infer the mocap sampling rate. The mocap CSV is headerless and
    only carries frame indices, so its real-time scale comes from the matching
    video. Reading the video metadata directly (frame count / fps) is far more
    reliable than the maximum *estimated* timestamp, which collapses to a few
    tenths of a second whenever pose estimation drops the tail of the flight.

    Parameters
    ----------
    video_path:
        Path to the source video.
    """
    cap = open_video_capture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps and fps > 0 and frame_count and frame_count > 0:
        return float(frame_count) / float(fps)
    return None


def _ensure_results(
    flight: Flight,
    *,
    marker_xlsx: str,
    reestimate: bool,
    reuse_calibration: bool,
    dict_type: int,
    horizontal_fov_deg: float,
    reprojection_error_px: float,
    min_inliers: int,
    max_reprojection_error_px: float,
    max_calibration_rms_px: float,
) -> None:
    """Run pose estimation for ``flight`` unless its CSV already exists.

    Parameters
    ----------
    flight:
        Flight whose estimator output should be available on disk.
    marker_xlsx:
        Excel file with the ArUco wall-marker 3D world coordinates.
    reestimate:
        When ``True``, estimation runs even if the results CSV already exists.
    reuse_calibration:
        When ``True``, an existing ``calibration_<name>.json`` is loaded
        instead of self-calibrating from the video.
    dict_type:
        OpenCV ArUco dictionary constant.
    horizontal_fov_deg, reprojection_error_px, min_inliers,
    max_reprojection_error_px:
        Robust PnP / calibration tuning forwarded to :func:`process_video`.
    """
    if os.path.exists(flight.results) and not reestimate:
        print(f"[{flight.name}] using existing results: {flight.results}")
        return

    calibration_file = f"calibration_{flight.name}.json"
    load_path = (
        calibration_file
        if reuse_calibration and os.path.exists(calibration_file)
        else None
    )
    if load_path is not None:
        print(f"[{flight.name}] reusing calibration: {load_path}")

    print(f"[{flight.name}] estimating pose from {flight.video} ...")
    process_video(
        video_path=flight.video,
        excel_path=marker_xlsx,
        output_csv=flight.results,
        dict_type=dict_type,
        calibration_path=load_path,
        save_calibration_path=calibration_file,
        horizontal_fov_deg=horizontal_fov_deg,
        reprojection_error_px=reprojection_error_px,
        min_inliers=min_inliers,
        max_reprojection_error_px=max_reprojection_error_px,
        max_calibration_rms_px=max_calibration_rms_px,
    )


def _metrics_to_record(metrics: ComparisonMetrics) -> Dict[str, float]:
    """Convert :class:`ComparisonMetrics` to a rounded, flat dict."""
    record = asdict(metrics)
    return {
        key: (round(value, 1) if isinstance(value, float) else value)
        for key, value in record.items()
    }


def _analyse_flight(
    flight: Flight,
    *,
    output_dir: str,
    do_compare: bool,
    do_mocap_plots: bool,
    outlier_margin_mm: float,
    error_threshold_mm: float,
    auto_align: bool,
    time_offset_sec: Optional[float],
    smooth: bool,
    smooth_window: int,
    smooth_polyorder: int,
    trajectory_sink: Optional[List[Tuple[str, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]]] = None,
) -> Optional[Dict[str, float]]:
    """Load, plot and score a single flight, returning a flat metrics record.

    Returns ``None`` when there is nothing to report (results CSV missing or
    empty, or every estimated frame is rejected as an outlier). The mocap-only
    plots, when requested, are produced independently of the estimate so they
    are still rendered even if the comparison cannot be computed.

    When ``trajectory_sink`` is provided, a ``(name, filtered_estimate,
    mocap_df, smoothed_estimate)`` tuple is appended to it so callers can build
    a combined cross-flight 3D figure after every flight is processed.
    """
    video_duration = _video_duration_sec(flight.video)

    # Mocap-only plots do not depend on the estimate, so render them first.
    if do_mocap_plots:
        mocap_only = load_mocap_drone_position(
            flight.mocap, video_duration_sec=video_duration,
        )
        stem = os.path.splitext(os.path.basename(flight.mocap))[0]
        m_3d, m_xyz = create_mocap_plots(
            mocap_df=mocap_only,
            output_dir=output_dir,
            name_prefix=f"mocap_{stem}",
        )
        print(f"[{flight.name}] mocap 3D plot : {m_3d}")
        print(f"[{flight.name}] mocap XYZ plot: {m_xyz}")

    if not do_compare:
        return None

    if not os.path.exists(flight.results):
        print(f"[{flight.name}] no results CSV ({flight.results}); skipping compare.")
        return None

    estimate_df = pd.read_csv(flight.results)
    if len(estimate_df) == 0:
        print(f"[{flight.name}] results CSV is empty; skipping.")
        return None

    # Prefer the true video duration for inferring the mocap sampling rate;
    # fall back to the maximum estimated timestamp only when the video metadata
    # is unreadable.
    if video_duration is None and "time_sec" in estimate_df.columns:
        video_duration = float(estimate_df["time_sec"].max())
    mocap_df = load_mocap_drone_position(
        flight.mocap, video_duration_sec=video_duration,
    )

    path_3d, path_xyz, metrics = create_comparison_plots(
        estimate_df=estimate_df,
        mocap_df=mocap_df,
        output_dir=output_dir,
        name_prefix=f"drone_coordinates_{flight.name}",
        outlier_margin_mm=outlier_margin_mm,
        error_threshold_mm=error_threshold_mm,
        auto_align=auto_align,
        time_offset_sec=time_offset_sec,
        smooth=smooth,
        smooth_window=smooth_window,
        smooth_polyorder=smooth_polyorder,
    )

    print(f"[{flight.name}] 3D plot : {path_3d}")
    print(f"[{flight.name}] XYZ plot: {path_xyz}")

    filtered = filter_estimate_outliers(
        estimate_df, mocap_df, margin_mm=outlier_margin_mm,
    )
    if time_offset_sec is not None:
        applied_offset = float(time_offset_sec)
    elif auto_align and len(filtered) > 0:
        applied_offset = find_time_offset(filtered, mocap_df)
    else:
        applied_offset = 0.0

    if trajectory_sink is not None and len(filtered) > 0:
        smoothed = (
            smooth_trajectory(
                filtered, window_length=smooth_window, polyorder=smooth_polyorder
            )
            if smooth
            else None
        )
        trajectory_sink.append((flight.name, filtered, mocap_df, smoothed))

    aligned_times = filtered["time_sec"].to_numpy() + applied_offset
    mocap_interp = interpolate_mocap_to_times(mocap_df, aligned_times)
    odometry_report = build_odometry_report(
        filtered[["x", "y", "z"]].to_numpy(),
        mocap_interp[["x", "y", "z"]].to_numpy(),
        aligned_times,
    )
    odometry_path = os.path.join(output_dir, f"odometry_metrics_{flight.name}.json")
    with open(odometry_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "flight": flight.name,
                "time_offset_sec": round(applied_offset, 3),
                **odometry_report,
            },
            fh,
            indent=2,
        )
    print(f"[{flight.name}] odometry report: {os.path.abspath(odometry_path)}")
    if flight.name in ("GX010282", "GX010290"):
        print(format_odometry_report(flight.name, applied_offset, odometry_report))

    record: Dict[str, float] = {
        "flight": flight.name,
        "estimated_frames": int(len(estimate_df)),
        "time_offset_sec": round(float(applied_offset), 3),
    }
    record.update(_metrics_to_record(metrics))
    return record


def run_pipeline(
    flights: Optional[List[Flight]] = None,
    output_dir: str = "plots",
    marker_xlsx: str = MARKER_XLSX,
    *,
    do_estimate: bool = True,
    reestimate: bool = False,
    reuse_calibration: bool = False,
    dict_type: int = aruco.DICT_4X4_50,
    horizontal_fov_deg: float = 92.0,
    reprojection_error_px: float = 4.0,
    min_inliers: int = 6,
    max_reprojection_error_px: float = 5.0,
    max_calibration_rms_px: float = 4.0,
    do_compare: bool = True,
    outlier_margin_mm: float = 5000.0,
    error_threshold_mm: float = 500.0,
    auto_align: bool = True,
    time_offset_sec: Optional[float] = None,
    do_mocap_plots: bool = False,
    do_report: bool = True,
    smooth: bool = False,
    smooth_window: int = 11,
    smooth_polyorder: int = 2,
) -> pd.DataFrame:
    """Run the full estimate -> compare -> mocap -> report pipeline.

    Parameters
    ----------
    flights:
        Flights to process. Defaults to :data:`DEFAULT_FLIGHTS`.
    output_dir:
        Directory for plots and the combined metrics report.
    marker_xlsx:
        Excel file with the ArUco wall-marker 3D world coordinates.
    do_estimate:
        Run pose estimation for flights whose results CSV is missing (or all
        flights when ``reestimate`` is set). When ``False``, only existing
        CSVs are used.
    reestimate:
        Force re-running pose estimation even if a results CSV already exists.
    reuse_calibration:
        Load an existing ``calibration_<name>.json`` instead of self-calibrating.
    dict_type:
        OpenCV ArUco dictionary constant used during estimation.
    horizontal_fov_deg, reprojection_error_px, min_inliers,
    max_reprojection_error_px, max_calibration_rms_px:
        Robust PnP / calibration tuning forwarded to :func:`process_video`.
    do_compare:
        Render estimate-vs-mocap comparison plots and compute metrics.
    outlier_margin_mm:
        Margin around the mocap bounding box used to reject PnP outliers.
    error_threshold_mm:
        Max 3D error for a frame to be drawn in the comparison plot.
    auto_align:
        Estimate and apply the best constant video/mocap time offset.
    time_offset_sec:
        Explicit time offset (s) added to estimate timestamps; disables
        auto-align when provided.
    do_mocap_plots:
        Also render mocap-only trajectory plots per flight.
    do_report:
        Write the combined ``analysis_metrics.{csv,json}`` report.
    smooth, smooth_window, smooth_polyorder:
        Savitzky-Golay smoothing controls forwarded to the plotting helpers.

    Returns
    -------
    pandas.DataFrame
        The combined per-flight metrics (empty when nothing was scored).
    """
    flights = flights if flights is not None else DEFAULT_FLIGHTS
    os.makedirs(output_dir, exist_ok=True)

    records: List[Dict[str, float]] = []
    trajectories: List[Tuple[str, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]] = []
    for flight in flights:
        if do_estimate:
            _ensure_results(
                flight,
                marker_xlsx=marker_xlsx,
                reestimate=reestimate,
                reuse_calibration=reuse_calibration,
                dict_type=dict_type,
                horizontal_fov_deg=horizontal_fov_deg,
                reprojection_error_px=reprojection_error_px,
                min_inliers=min_inliers,
                max_reprojection_error_px=max_reprojection_error_px,
                max_calibration_rms_px=max_calibration_rms_px,
            )

        record = _analyse_flight(
            flight,
            output_dir=output_dir,
            do_compare=do_compare,
            do_mocap_plots=do_mocap_plots,
            outlier_margin_mm=outlier_margin_mm,
            error_threshold_mm=error_threshold_mm,
            auto_align=auto_align,
            time_offset_sec=time_offset_sec,
            smooth=smooth,
            smooth_window=smooth_window,
            smooth_polyorder=smooth_polyorder,
            trajectory_sink=trajectories,
        )
        if record is not None:
            records.append(record)

    # Combined cross-flight 3D comparison (one subplot per flight).
    if do_compare and len(trajectories) > 1:
        combined_path = plot_combined_3d_trajectories(
            trajectories,
            output_path=os.path.join(output_dir, "combined_trajectory_3d.png"),
        )
        print(f"Combined 3D plot: {combined_path}")

    summary = pd.DataFrame.from_records(records)

    if do_report and not summary.empty:
        csv_path = os.path.join(output_dir, "analysis_metrics.csv")
        json_path = os.path.join(output_dir, "analysis_metrics.json")
        summary.to_csv(csv_path, index=False)
        summary.to_json(json_path, orient="records", indent=2)

        print("\n=== Combined estimate-vs-mocap error metrics (mm) ===")
        print(summary.to_string(index=False))
        print(f"\nSaved metrics table to: {os.path.abspath(csv_path)}")
        print(f"Saved metrics JSON  to: {os.path.abspath(json_path)}")
    elif do_report:
        print("No flights could be scored; no metrics report written.")

    return summary

"""Single flagless entry point for the whole drone-pose pipeline.

Running ``python main.py`` executes every stage for all configured flights
with sensible built-in defaults (no command-line flags required):

1. Estimate the drone's 3D trajectory from each GoPro video using the ArUco
   wall markers, writing one ``drone_coordinates_<name>.csv`` per flight
   (skipped when the CSV already exists).
2. Render the estimate-vs-mocap comparison plots, with a Savitzky-Golay
   smoothed trajectory overlaid on top of the raw estimate.
3. Render the mocap-only plots, also with a Savitzky-Golay overlay.
4. Compute the per-flight error metrics and save a combined report to
   ``plots/analysis_metrics.{csv,json}``.

All paths, the ArUco dictionary, the outlier/error thresholds and the
Savitzky-Golay parameters are configured as module-level constants below;
edit them here instead of passing flags.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import List, Optional

# Raise OpenCV's FFmpeg packet-read limit *before* cv2 is imported below;
# otherwise GoPro clips are silently truncated to ~11 frames (the value is only
# honoured when present in the environment before cv2 initialises its backend).
from src.utils.ffmpeg_env import configure_ffmpeg_decoding

configure_ffmpeg_decoding()

import cv2  # noqa: E402  (must be after configure_ffmpeg_decoding)
import cv2.aruco as aruco  # noqa: E402
import pandas as pd  # noqa: E402

from src.services.mocap_loader import load_mocap_drone_position  # noqa: E402
from src.services.video_processor import process_video  # noqa: E402
from src.services.visualization import (  # noqa: E402
    ComparisonMetrics,
    create_comparison_plots,
    create_mocap_plots,
    filter_estimate_outliers,
    find_time_offset,
)
from src.utils.video_io import open_video_capture  # noqa: E402


# --------------------------------------------------------------------------- #
# Configuration (edit these instead of passing command-line flags).
# --------------------------------------------------------------------------- #
MARKER_XLSX: str = "data/mocap/ArUco_markers_3D.xlsx"
OUTPUT_DIR: str = "plots"
ARUCO_DICT: int = aruco.DICT_4X4_50

# Re-run pose estimation even when a results CSV already exists.
REESTIMATE: bool = False

# Plotting / metric thresholds (millimetres).
OUTLIER_MARGIN_MM: float = 5000.0
ERROR_THRESHOLD_MM: float = 500.0

# Savitzky-Golay smoothing, integrated into every plot.
SMOOTH: bool = True
SMOOTH_WINDOW: int = 11
SMOOTH_POLYORDER: int = 2


@dataclass(frozen=True)
class Flight:
    """A single video/mocap pair to process."""

    name: str
    video: str
    mocap: str
    results: str


FLIGHTS: List[Flight] = [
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


def _ensure_results(flight: Flight) -> bool:
    """Run pose estimation for ``flight`` unless its CSV already exists.

    Returns ``True`` when an estimator CSV is available afterwards (either
    pre-existing or freshly produced), and ``False`` when estimation could
    not run because the source video is missing.
    """
    if os.path.exists(flight.results) and not REESTIMATE:
        print(f"[{flight.name}] using existing results: {flight.results}")
        return True

    if not os.path.exists(flight.video):
        print(
            f"[{flight.name}] video not found ({flight.video}) and no results "
            f"CSV present; skipping estimation."
        )
        return False

    print(f"[{flight.name}] estimating pose from {flight.video} ...")
    process_video(
        video_path=flight.video,
        excel_path=MARKER_XLSX,
        output_csv=flight.results,
        dict_type=ARUCO_DICT,
        save_calibration_path=f"calibration_{flight.name}.json",
    )
    return os.path.exists(flight.results)


def _metrics_to_record(metrics: ComparisonMetrics) -> dict:
    """Convert :class:`ComparisonMetrics` to a rounded, flat dict."""
    record = asdict(metrics)
    return {
        key: (round(value, 1) if isinstance(value, float) else value)
        for key, value in record.items()
    }


def _process_flight(flight: Flight) -> Optional[dict]:
    """Run plotting + metrics for a single flight and return a flat record.

    Renders the estimate-vs-mocap comparison plots (with Savitzky-Golay
    overlay) and the mocap-only plots, then returns the per-flight metrics.
    Returns ``None`` when the flight cannot be analysed (missing/empty
    results or every estimated frame rejected as an outlier).
    """
    video_duration = _video_duration_sec(flight.video)
    mocap_df = load_mocap_drone_position(
        flight.mocap, video_duration_sec=video_duration,
    )

    # Mocap-only plots are always available (no estimator output required).
    moc_3d, moc_xyz = create_mocap_plots(
        mocap_df=mocap_df,
        output_dir=OUTPUT_DIR,
        name_prefix=f"mocap_{flight.name}",
        smooth=SMOOTH,
        smooth_window=SMOOTH_WINDOW,
        smooth_polyorder=SMOOTH_POLYORDER,
    )
    print(f"[{flight.name}] mocap 3D plot : {moc_3d}")
    print(f"[{flight.name}] mocap XYZ plot: {moc_xyz}")

    if not os.path.exists(flight.results):
        return None

    estimate_df = pd.read_csv(flight.results)
    if len(estimate_df) == 0:
        print(f"[{flight.name}] results CSV is empty; skipping comparison.")
        return None

    # Prefer the true video duration for the mocap rate; fall back to the
    # maximum estimated timestamp only when the video cannot be read.
    if video_duration is None and "time_sec" in estimate_df.columns:
        mocap_df = load_mocap_drone_position(
            flight.mocap,
            video_duration_sec=float(estimate_df["time_sec"].max()),
        )

    # Estimate the alignment offset on the same filtered estimate that the
    # plotting routine uses internally, so the reported offset matches the
    # one applied to the metrics.
    filtered = filter_estimate_outliers(
        estimate_df, mocap_df, margin_mm=OUTLIER_MARGIN_MM,
    )
    offset = (
        find_time_offset(filtered, mocap_df) if len(filtered) > 0 else float("nan")
    )

    path_3d, path_xyz, metrics = create_comparison_plots(
        estimate_df=estimate_df,
        mocap_df=mocap_df,
        output_dir=OUTPUT_DIR,
        name_prefix=f"drone_coordinates_{flight.name}",
        outlier_margin_mm=OUTLIER_MARGIN_MM,
        error_threshold_mm=ERROR_THRESHOLD_MM,
        smooth=SMOOTH,
        smooth_window=SMOOTH_WINDOW,
        smooth_polyorder=SMOOTH_POLYORDER,
    )
    print(f"[{flight.name}] compare 3D plot : {path_3d}")
    print(f"[{flight.name}] compare XYZ plot: {path_xyz}")

    record = {
        "flight": flight.name,
        "estimated_frames": int(len(estimate_df)),
        "time_offset_sec": round(float(offset), 3),
    }
    record.update(_metrics_to_record(metrics))
    return record


def main() -> None:
    """Run the entire drone-pose pipeline for every configured flight."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records: List[dict] = []
    for flight in FLIGHTS:
        _ensure_results(flight)
        record = _process_flight(flight)
        if record is not None:
            records.append(record)

    if not records:
        print("No flights could be analysed; only mocap-only plots were produced.")
        return

    summary = pd.DataFrame.from_records(records)
    csv_path = os.path.join(OUTPUT_DIR, "analysis_metrics.csv")
    json_path = os.path.join(OUTPUT_DIR, "analysis_metrics.json")
    summary.to_csv(csv_path, index=False)
    summary.to_json(json_path, orient="records", indent=2)

    print("\n=== Combined estimate-vs-mocap error metrics (mm) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved metrics table to: {os.path.abspath(csv_path)}")
    print(f"Saved metrics JSON  to: {os.path.abspath(json_path)}")


if __name__ == "__main__":
    main()

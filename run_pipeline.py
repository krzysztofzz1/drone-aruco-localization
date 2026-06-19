"""Unified CLI entry point for the drone-pose pipeline.

Runs the whole project as a single workflow for every configured flight:
estimate the drone pose from each video, compare it against the motion-capture
ground truth (with auto time-alignment, plots and metrics), optionally render
mocap-only plots, and emit a combined error-metrics report.

Individual stages can be skipped with the ``--skip-*`` flags, so the same
command re-plots from existing CSVs, re-estimates only when needed, or runs
the full thing end to end.

Examples
--------
Run everything for the default flights::

    python run_pipeline.py

Re-plot from existing CSVs only (no video decoding), with smoothing::

    python run_pipeline.py --skip-estimate --smooth

Force a fresh estimate and also render mocap-only plots::

    python run_pipeline.py --reestimate --mocap-plots

Run a single ad-hoc flight::

    python run_pipeline.py --name GX010280 \
        --video data/video/GX010280.MP4 \
        --mocap data/mocap/GX010280_U.csv
"""
from __future__ import annotations

import argparse
from typing import List, Optional

# Raise OpenCV's FFmpeg packet-read limit *before* cv2 is imported below;
# otherwise GoPro clips are silently truncated to ~11 frames (the value is only
# honoured when present in the environment before cv2 initialises its backend).
from src.utils.ffmpeg_env import configure_ffmpeg_decoding

configure_ffmpeg_decoding()

import cv2.aruco as aruco  # noqa: E402  (must be after configure_ffmpeg_decoding)

from src.services.pipeline import DEFAULT_FLIGHTS, Flight, run_pipeline  # noqa: E402

# Map CLI dictionary names to their cv2.aruco constants.
DICT_MAPPING = {
    "DICT_4X4_50": aruco.DICT_4X4_50,
    "DICT_4X4_100": aruco.DICT_4X4_100,
    "DICT_4X4_250": aruco.DICT_4X4_250,
    "DICT_4X4_1000": aruco.DICT_4X4_1000,
    "DICT_5X5_50": aruco.DICT_5X5_50,
    "DICT_5X5_100": aruco.DICT_5X5_100,
    "DICT_5X5_250": aruco.DICT_5X5_250,
    "DICT_5X5_1000": aruco.DICT_5X5_1000,
    "DICT_6X6_50": aruco.DICT_6X6_50,
    "DICT_6X6_100": aruco.DICT_6X6_100,
    "DICT_6X6_250": aruco.DICT_6X6_250,
    "DICT_6X6_1000": aruco.DICT_6X6_1000,
    "DICT_7X7_50": aruco.DICT_7X7_50,
    "DICT_7X7_100": aruco.DICT_7X7_100,
    "DICT_7X7_250": aruco.DICT_7X7_250,
    "DICT_7X7_1000": aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": aruco.DICT_ARUCO_ORIGINAL,
}


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the unified pipeline entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the full drone-pose pipeline (estimate -> compare -> report, "
            "plus optional mocap-only plots) for one or many flights."
        )
    )

    # --- Flight selection. --------------------------------------------------
    flights = parser.add_argument_group("flight selection")
    flights.add_argument(
        "--only", action="append", default=None, metavar="NAME",
        help=(
            "Restrict the run to the named default flight(s); may be repeated. "
            "Ignored when a custom --video/--mocap flight is given."
        ),
    )
    flights.add_argument(
        "--name", type=str, default=None,
        help="Name for a single ad-hoc flight (used with --video and --mocap).",
    )
    flights.add_argument(
        "--video", type=str, default=None,
        help="Video file for a single ad-hoc flight (requires --mocap).",
    )
    flights.add_argument(
        "--mocap", type=str, default=None,
        help="Mocap CSV for a single ad-hoc flight (requires --video).",
    )
    flights.add_argument(
        "--results", type=str, default=None,
        help="Results CSV path for the ad-hoc flight (defaults to drone_coordinates_<name>.csv).",
    )

    # --- Stage toggles. -----------------------------------------------------
    stages = parser.add_argument_group("stage toggles")
    stages.add_argument(
        "--skip-estimate", dest="do_estimate", action="store_false",
        help="Do not run pose estimation; only use existing results CSVs.",
    )
    stages.add_argument(
        "--reestimate", action="store_true",
        help="Re-run pose estimation even when a results CSV already exists.",
    )
    stages.add_argument(
        "--reuse-calibration", action="store_true",
        help="Load an existing calibration_<name>.json instead of self-calibrating.",
    )
    stages.add_argument(
        "--skip-compare", dest="do_compare", action="store_false",
        help="Skip the estimate-vs-mocap comparison plots and metrics.",
    )
    stages.add_argument(
        "--mocap-plots", dest="do_mocap_plots", action="store_true",
        help="Also render mocap-only trajectory plots for each flight.",
    )
    stages.add_argument(
        "--skip-report", dest="do_report", action="store_false",
        help="Skip writing the combined analysis_metrics.{csv,json} report.",
    )
    parser.set_defaults(
        do_estimate=True, do_compare=True, do_mocap_plots=False, do_report=True,
    )

    # --- Estimation tuning. -------------------------------------------------
    est = parser.add_argument_group("estimation")
    est.add_argument(
        "--excel", type=str, default="data/mocap/ArUco_markers_3D.xlsx",
        help="Excel file with the ArUco marker 3D world coordinates.",
    )
    est.add_argument(
        "--dict", type=str, default="DICT_4X4_50",
        help="ArUco dictionary name (e.g. DICT_4X4_50, DICT_5X5_100).",
    )
    est.add_argument(
        "--fov", type=float, default=92.0,
        help="Approximate horizontal FOV (deg) seeding calibration/fallback intrinsics.",
    )
    est.add_argument(
        "--reproj-error", type=float, default=4.0,
        help="RANSAC inlier reprojection threshold in pixels.",
    )
    est.add_argument(
        "--min-inliers", type=int, default=6,
        help="Minimum inlier correspondences required to keep a frame.",
    )
    est.add_argument(
        "--max-reproj-error", type=float, default=5.0,
        help="Drop frames whose refined mean reprojection error exceeds this (px).",
    )

    # --- Comparison / plotting tuning. --------------------------------------
    cmp = parser.add_argument_group("comparison")
    cmp.add_argument(
        "--output-dir", type=str, default="plots",
        help="Directory where plots and the metrics report are written.",
    )
    cmp.add_argument(
        "--outlier-margin", type=float, default=5000.0,
        help="Margin in mm around the mocap bounding box used to reject PnP outliers.",
    )
    cmp.add_argument(
        "--error-threshold", type=float, default=500.0,
        help="Max 3D error in mm for a frame to be drawn in the comparison plot.",
    )
    cmp.add_argument(
        "--time-offset", type=float, default=None,
        help="Explicit time offset (s) added to estimate timestamps; disables auto-align.",
    )
    cmp.add_argument(
        "--no-auto-align", dest="auto_align", action="store_false",
        help="Disable automatic estimation of the video/mocap time offset.",
    )
    cmp.add_argument(
        "--smooth", action="store_true",
        help="Overlay a Savitzky-Golay-filtered estimate on the plots.",
    )
    cmp.add_argument(
        "--smooth-window", type=int, default=11,
        help="Savitzky-Golay window length in samples (odd, > --smooth-polyorder).",
    )
    cmp.add_argument(
        "--smooth-polyorder", type=int, default=2,
        help="Polynomial order used by the Savitzky-Golay filter.",
    )
    parser.set_defaults(auto_align=True)

    return parser.parse_args()


def _resolve_flights(args: argparse.Namespace) -> List[Flight]:
    """Resolve the flight list from the parsed CLI arguments.

    An ad-hoc flight (``--video`` + ``--mocap``) takes precedence over the
    default flights; otherwise ``--only`` filters the defaults by name.
    """
    if args.video or args.mocap:
        if not (args.video and args.mocap):
            raise SystemExit("--video and --mocap must be supplied together.")
        name = args.name or "custom"
        return [Flight.from_name(name, args.video, args.mocap, args.results)]

    if args.only:
        wanted = set(args.only)
        selected = [f for f in DEFAULT_FLIGHTS if f.name in wanted]
        missing = wanted - {f.name for f in selected}
        if missing:
            raise SystemExit(
                f"Unknown flight name(s): {', '.join(sorted(missing))}. "
                f"Available: {', '.join(f.name for f in DEFAULT_FLIGHTS)}."
            )
        return selected

    return list(DEFAULT_FLIGHTS)


def main() -> None:
    """Run the unified drone-pose pipeline end to end."""
    args = _parse_args()

    dict_type: int = DICT_MAPPING.get(args.dict.upper(), aruco.DICT_4X4_50)
    flights = _resolve_flights(args)

    run_pipeline(
        flights=flights,
        output_dir=args.output_dir,
        marker_xlsx=args.excel,
        do_estimate=args.do_estimate,
        reestimate=args.reestimate,
        reuse_calibration=args.reuse_calibration,
        dict_type=dict_type,
        horizontal_fov_deg=args.fov,
        reprojection_error_px=args.reproj_error,
        min_inliers=args.min_inliers,
        max_reprojection_error_px=args.max_reproj_error,
        do_compare=args.do_compare,
        outlier_margin_mm=args.outlier_margin,
        error_threshold_mm=args.error_threshold,
        auto_align=args.auto_align,
        time_offset_sec=args.time_offset,
        do_mocap_plots=args.do_mocap_plots,
        do_report=args.do_report,
        smooth=args.smooth,
        smooth_window=args.smooth_window,
        smooth_polyorder=args.smooth_polyorder,
    )


if __name__ == "__main__":
    main()

"""Tune GX010290 estimator settings."""
from __future__ import annotations

import pandas as pd
import cv2.aruco as aruco

from src.services.video_processor import process_video
from src.services.mocap_loader import load_mocap_drone_position, interpolate_mocap_to_times
from src.services.visualization import find_time_offset, filter_estimate_outliers, compute_metrics


def score(csv: str) -> tuple[int, float, float]:
    est = pd.read_csv(csv)
    mocap = load_mocap_drone_position(
        "data/mocap/GX010290_z_reki.csv", video_duration_sec=1673 / 25.0,
    )
    filt = filter_estimate_outliers(est, mocap)
    off = find_time_offset(filt, mocap)
    interp = interpolate_mocap_to_times(mocap, est["time_sec"].to_numpy() + off)
    m = compute_metrics(est, interp)
    return len(est), m.rmse_total, m.median_error


configs = [
    ("centers", False, False, 0.0),
    ("centers_speed", False, False, 3500.0),
    ("centers_seq", False, True, 0.0),
    ("centers_seq_speed", False, True, 3500.0),
    ("corners_seq_speed", True, True, 3500.0),
]

for name, corners, seq, speed in configs:
    out = f"_tune_{name}.csv"
    process_video(
        "data/video/GX010290.MP4",
        "data/mocap/ArUco_markers_3D.xlsx",
        out,
        dict_type=aruco.DICT_4X4_50,
        save_calibration_path=None,
        use_marker_corners=corners,
        sequential_pose=seq,
        max_speed_mm_s=speed,
    )
    n, rmse, med = score(out)
    print(f"{name}: n={n} rmse={rmse:.1f} median={med:.1f}")

"""Mocap data loading utilities.

The motion-capture CSV produced for the drone flights has no header and
contains the following columns (zero-indexed):

* ``0``         - mocap frame index
* ``1``         - subframe (always 0 in current dataset)
* ``2..13``     - four drone-attached markers, each with ``X, Y, Z`` (mm)
* ``14..25``    - secondary marker group (usually small/local coordinates)
* ``26..37``    - tertiary marker group

The drone's pose is reconstructed as the centroid of the four primary
markers in columns ``2..13``. The mocap world frame coincides with the
ArUco wall-marker world frame from ``ArUco_markers_3D.xlsx``, so the
estimated camera position can be compared directly.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


DRONE_MARKER_COLUMNS = list(range(2, 14))  # 4 markers x 3 coordinates


def _infer_mocap_fps(num_frames: int, video_duration_sec: Optional[float]) -> float:
    """Infer mocap sampling rate from frame count and video duration.

    Falls back to 100 Hz when no duration is available. Snaps to the
    nearest common mocap rate (50, 100, 120, 200, 240 Hz) when within
    5% of the inferred value.
    """
    if not video_duration_sec or video_duration_sec <= 0:
        return 100.0

    raw_fps = num_frames / video_duration_sec
    for candidate in (50.0, 100.0, 120.0, 200.0, 240.0):
        if abs(raw_fps - candidate) / candidate <= 0.05:
            return candidate
    return raw_fps


def load_mocap_drone_position(
    csv_path: str,
    fps: Optional[float] = None,
    video_duration_sec: Optional[float] = None,
) -> pd.DataFrame:
    """Load the mocap CSV and return the drone's 3D position over time.

    Parameters
    ----------
    csv_path:
        Path to the headerless mocap CSV file.
    fps:
        Sampling rate of the mocap system in Hz. If ``None``, the value
        is inferred from ``video_duration_sec`` or defaults to 100 Hz.
    video_duration_sec:
        Optional total duration of the matching video, used to infer
        ``fps`` when it is not given explicitly.

    Returns
    -------
    pandas.DataFrame
        Columns ``frame``, ``time_sec``, ``x``, ``y``, ``z`` (millimetres),
        sorted by frame and indexed from 0.
    """
    raw = pd.read_csv(csv_path, header=None)
    if raw.shape[1] < max(DRONE_MARKER_COLUMNS) + 1:
        raise ValueError(
            f"Mocap CSV {csv_path} has only {raw.shape[1]} columns; "
            f"expected at least {max(DRONE_MARKER_COLUMNS) + 1}."
        )

    frames = raw.iloc[:, 0].astype(int).to_numpy()
    marker_block = raw.iloc[:, DRONE_MARKER_COLUMNS].to_numpy(dtype=float)
    # Reshape into (n_rows, 4 markers, 3 coords) and average over the
    # four markers to obtain a single drone-body centroid per frame.
    marker_block = marker_block.reshape(marker_block.shape[0], 4, 3)
    centroid = marker_block.mean(axis=1)

    sampling_rate = fps if fps is not None else _infer_mocap_fps(
        num_frames=len(frames), video_duration_sec=video_duration_sec,
    )
    # Use mocap frame numbers (which can start at >0) to keep alignment
    # with the original recording timeline.
    time_sec = (frames - frames[0]) / sampling_rate

    return pd.DataFrame({
        "frame": frames,
        "time_sec": time_sec,
        "x": centroid[:, 0],
        "y": centroid[:, 1],
        "z": centroid[:, 2],
    })


def interpolate_mocap_to_times(
    mocap_df: pd.DataFrame, target_times: np.ndarray
) -> pd.DataFrame:
    """Linearly interpolate mocap XYZ onto the requested time stamps.

    Times outside the mocap range are returned as ``NaN`` so that error
    metrics ignore unaligned frames.
    """
    t_src = mocap_df["time_sec"].to_numpy()
    interp = {"time_sec": np.asarray(target_times, dtype=float)}
    for axis in ("x", "y", "z"):
        values = np.interp(
            target_times, t_src, mocap_df[axis].to_numpy(),
            left=np.nan, right=np.nan,
        )
        interp[axis] = values
    return pd.DataFrame(interp)

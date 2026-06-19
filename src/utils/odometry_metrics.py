"""Standard odometry / SLAM trajectory-error metrics.

Implements the position-based error metrics used in the robotics and SLAM
communities to score an estimated trajectory against a ground-truth one:

* **Absolute Trajectory Error (ATE)** - global consistency. After the two
  trajectories are aligned (here: time-aligned and sampled at the same
  instants), it is the RMSE of the Euclidean distance between corresponding
  points::

      ATE = sqrt( (1/N) * sum_i || p_gt,i - p_est,i ||^2 )

* **Relative Pose Error (RPE)** - local drift over a fixed time interval
  ``delta_sec``. For every sample ``i`` it compares the *relative* motion of
  the estimate and the ground truth between ``t_i`` and ``t_i + delta_sec``,
  which exposes sudden jumps or tracking loss between frames::

      RPE = sqrt( (1/M) * sum_i || dP_gt,i - dP_est,i ||^2 )

Both metrics are **translation only**: this pipeline estimates the camera
position (the mocap target is the centroid of the drone markers) and stores no
orientation, so rotation error cannot be computed from the current outputs.
Translation and rotation are kept as separate concepts on purpose; a rotation
counterpart can be added here once per-frame orientation is persisted.

All coordinates are in millimetres, matching the rest of the project.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Tuple

import numpy as np


@dataclass
class ATEResult:
    """Absolute Trajectory Error statistics (translation, millimetres)."""

    rmse: float
    mean: float
    median: float
    std: float
    min: float
    max: float
    num_samples: int


@dataclass
class RPEResult:
    """Relative Pose Error statistics (translation, millimetres).

    The error is measured over a fixed time interval ``delta_sec``; ``num_pairs``
    is the number of sample pairs that interval could be formed from.
    """

    rmse: float
    mean: float
    median: float
    std: float
    delta_sec: float
    num_pairs: int


def _finite_pair_mask(estimate_xyz: np.ndarray, gt_xyz: np.ndarray) -> np.ndarray:
    """Return a boolean mask of rows where both XYZ triples are finite."""
    finite = np.isfinite(estimate_xyz).all(axis=1) & np.isfinite(gt_xyz).all(axis=1)
    return finite


def absolute_trajectory_error(
    estimate_xyz: np.ndarray, gt_xyz: np.ndarray
) -> ATEResult:
    """Compute the Absolute Trajectory Error between aligned trajectories.

    Parameters
    ----------
    estimate_xyz:
        ``(N, 3)`` estimated positions [mm], already time-aligned and sampled
        at the same instants as ``gt_xyz``.
    gt_xyz:
        ``(N, 3)`` ground-truth positions [mm] corresponding row-for-row to
        ``estimate_xyz``.

    Returns
    -------
    ATEResult
        RMSE plus mean/median/std/min/max of the per-sample Euclidean error.
        All statistics are ``nan`` (and ``num_samples`` is ``0``) when no
        finite corresponding pairs exist.
    """
    estimate_xyz = np.asarray(estimate_xyz, dtype=float).reshape(-1, 3)
    gt_xyz = np.asarray(gt_xyz, dtype=float).reshape(-1, 3)
    if estimate_xyz.shape != gt_xyz.shape:
        raise ValueError(
            f"estimate {estimate_xyz.shape} and ground-truth {gt_xyz.shape} "
            "must have the same shape."
        )

    mask = _finite_pair_mask(estimate_xyz, gt_xyz)
    errors = np.linalg.norm(estimate_xyz[mask] - gt_xyz[mask], axis=1)
    if errors.size == 0:
        nan = float("nan")
        return ATEResult(nan, nan, nan, nan, nan, nan, 0)

    return ATEResult(
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        mean=float(np.mean(errors)),
        median=float(np.median(errors)),
        std=float(np.std(errors)),
        min=float(np.min(errors)),
        max=float(np.max(errors)),
        num_samples=int(errors.size),
    )


def _relative_displacement_errors(
    estimate_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    times: np.ndarray,
    delta_sec: float,
    time_tolerance_sec: float,
) -> np.ndarray:
    """Return per-pair relative-translation errors over the ``delta_sec`` window.

    For each sample ``i`` the nearest later sample ``j`` whose timestamp is
    closest to ``times[i] + delta_sec`` (within ``time_tolerance_sec``) is
    paired with it. The error is the norm of the difference between the
    estimate's and the ground truth's displacement over that pair.
    """
    n = times.shape[0]
    if n < 2:
        return np.empty(0, dtype=float)

    # For each i, locate the first sample at or after the target time, then
    # pick whichever of that sample / its predecessor is closest in time.
    target = times + delta_sec
    j_after = np.searchsorted(times, target, side="left")
    errors = []
    for i in range(n):
        j = j_after[i]
        candidates = []
        if j < n:
            candidates.append(j)
        if j - 1 > i:
            candidates.append(j - 1)
        if not candidates:
            continue
        j_best = min(candidates, key=lambda k: abs(times[k] - target[i]))
        if j_best <= i:
            continue
        if abs(times[j_best] - target[i]) > time_tolerance_sec:
            continue

        d_est = estimate_xyz[j_best] - estimate_xyz[i]
        d_gt = gt_xyz[j_best] - gt_xyz[i]
        if not (np.isfinite(d_est).all() and np.isfinite(d_gt).all()):
            continue
        errors.append(float(np.linalg.norm(d_est - d_gt)))

    return np.asarray(errors, dtype=float)


def relative_pose_error(
    estimate_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    times: np.ndarray,
    delta_sec: float = 1.0,
    time_tolerance_frac: float = 0.5,
) -> RPEResult:
    """Compute the translational Relative Pose Error over a fixed interval.

    Parameters
    ----------
    estimate_xyz:
        ``(N, 3)`` estimated positions [mm], time-aligned with ``gt_xyz``.
    gt_xyz:
        ``(N, 3)`` ground-truth positions [mm] corresponding to ``estimate_xyz``.
    times:
        ``(N,)`` timestamps [s] for each sample (already offset-corrected so the
        estimate and ground truth share the same clock).
    delta_sec:
        Length of the comparison window in seconds.
    time_tolerance_frac:
        A pair is accepted only when the partner sample lands within
        ``time_tolerance_frac * delta_sec`` of the ideal ``t_i + delta_sec``.
        This guards against gaps where frames were dropped.

    Returns
    -------
    RPEResult
        RMSE plus mean/median/std of the per-pair relative-translation error,
        along with the interval used and the number of pairs. All statistics
        are ``nan`` (and ``num_pairs`` is ``0``) when no valid pair exists.
    """
    estimate_xyz = np.asarray(estimate_xyz, dtype=float).reshape(-1, 3)
    gt_xyz = np.asarray(gt_xyz, dtype=float).reshape(-1, 3)
    times = np.asarray(times, dtype=float).ravel()
    if not (estimate_xyz.shape[0] == gt_xyz.shape[0] == times.shape[0]):
        raise ValueError(
            "estimate, ground-truth and times must share the same length."
        )
    if delta_sec <= 0:
        raise ValueError("delta_sec must be positive.")

    # A non-decreasing time axis is required for the searchsorted pairing.
    order = np.argsort(times, kind="stable")
    errors = _relative_displacement_errors(
        estimate_xyz[order],
        gt_xyz[order],
        times[order],
        delta_sec=delta_sec,
        time_tolerance_sec=time_tolerance_frac * delta_sec,
    )
    if errors.size == 0:
        nan = float("nan")
        return RPEResult(nan, nan, nan, nan, float(delta_sec), 0)

    return RPEResult(
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        mean=float(np.mean(errors)),
        median=float(np.median(errors)),
        std=float(np.std(errors)),
        delta_sec=float(delta_sec),
        num_pairs=int(errors.size),
    )


def compute_odometry_metrics(
    estimate_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    times: np.ndarray,
    rpe_delta_sec: float = 1.0,
) -> Tuple[ATEResult, RPEResult]:
    """Convenience wrapper returning both ATE and RPE for aligned trajectories.

    Parameters
    ----------
    estimate_xyz, gt_xyz:
        ``(N, 3)`` aligned estimated and ground-truth positions [mm].
    times:
        ``(N,)`` shared timestamps [s] used by the RPE windowing.
    rpe_delta_sec:
        Time interval used for the Relative Pose Error.

    Returns
    -------
    tuple of (ATEResult, RPEResult)
    """
    ate = absolute_trajectory_error(estimate_xyz, gt_xyz)
    rpe = relative_pose_error(estimate_xyz, gt_xyz, times, delta_sec=rpe_delta_sec)
    return ate, rpe


def build_odometry_report(
    estimate_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    times: np.ndarray,
    *,
    rpe_deltas_sec: Sequence[float] = (0.5, 1.0, 2.0),
) -> Dict[str, object]:
    """Build a structured ATE / multi-window RPE report for one flight.

    Parameters
    ----------
    estimate_xyz, gt_xyz:
        ``(N, 3)`` time-aligned estimated and ground-truth positions [mm].
    times:
        ``(N,)`` shared timestamps [s] (offset-corrected).
    rpe_deltas_sec:
        RPE window lengths in seconds; each produces one entry under
        ``relative_pose_error``.

    Returns
    -------
    dict
        Nested report with ``absolute_trajectory_error`` and
        ``relative_pose_error`` sections, suitable for JSON export.
    """
    ate = absolute_trajectory_error(estimate_xyz, gt_xyz)
    rpe_by_delta = {
        f"{delta:g}s": asdict(relative_pose_error(estimate_xyz, gt_xyz, times, delta))
        for delta in rpe_deltas_sec
    }
    return {
        "units": "mm",
        "absolute_trajectory_error": asdict(ate),
        "relative_pose_error": rpe_by_delta,
    }


def format_odometry_report(flight: str, time_offset_sec: float, report: Dict[str, object]) -> str:
    """Render a human-readable summary of :func:`build_odometry_report` output."""
    ate = report["absolute_trajectory_error"]
    lines = [
        f"[{flight}] time offset: {time_offset_sec:+.3f} s",
        "",
        "=== Absolute Trajectory Error (ATE, translation, mm) ===",
        f"  RMSE   : {ate['rmse']:8.1f}",
        f"  mean   : {ate['mean']:8.1f}",
        f"  median : {ate['median']:8.1f}",
        f"  std    : {ate['std']:8.1f}",
        f"  min    : {ate['min']:8.1f}",
        f"  max    : {ate['max']:8.1f}",
        f"  samples: {ate['num_samples']}",
        "",
        "=== Relative Pose Error (RPE, translation, mm) ===",
    ]
    for label, rpe in report["relative_pose_error"].items():
        lines.append(
            f"  @ {label:>4s} -> RMSE {rpe['rmse']:7.1f} | mean {rpe['mean']:7.1f} | "
            f"median {rpe['median']:7.1f} | std {rpe['std']:7.1f} | pairs {rpe['num_pairs']}"
        )
    return "\n".join(lines)

"""Camera utilities for estimating, calibrating and loading camera matrices.

The drone footage comes from a wide field-of-view GoPro recorded at 4K.
A naive pinhole guess (focal length = image width, zero distortion) is far
too crude for such a lens and is the dominant source of error in the pose
estimate. The helpers here let the pipeline either

* fall back to a sensible wide-FOV guess (:func:`get_default_camera_matrix`),
* calibrate the intrinsics *and* distortion directly from the known 3D
  marker positions seen across many video frames
  (:func:`calibrate_camera_from_correspondences`), or
* persist / reload the resulting calibration as JSON
  (:func:`save_calibration`, :func:`load_calibration`).
"""
from __future__ import annotations

import json
import os
from typing import List, Sequence, Tuple

import cv2
import numpy as np


def get_default_camera_matrix(
    width: int, height: int, horizontal_fov_deg: float = 92.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a default camera matrix when no calibration is available.

    The principal point is assumed to be at the image centre and the focal
    length is derived from an approximate horizontal field of view rather
    than the (very wrong) ``max(width, height)`` heuristic. ``92`` degrees
    roughly matches a GoPro in *Linear* mode; pass the real FOV when known.

    Parameters
    ----------
    width:
        Image width in pixels.
    height:
        Image height in pixels.
    horizontal_fov_deg:
        Approximate horizontal field of view of the lens in degrees.

    Returns
    -------
    tuple of numpy.ndarray
        The ``3x3`` camera matrix and a ``(5, 1)`` zero distortion vector.
    """
    focal_length = (width / 2.0) / np.tan(np.radians(horizontal_fov_deg) / 2.0)
    center_x = width / 2.0
    center_y = height / 2.0
    camera_matrix = np.array(
        [
            [focal_length, 0, center_x],
            [0, focal_length, center_y],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    return camera_matrix, dist_coeffs


def _per_view_reprojection_errors(
    object_points: List[np.ndarray],
    image_points: List[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
) -> np.ndarray:
    """Return the RMS reprojection error (px) of every calibration view.

    Parameters
    ----------
    object_points, image_points:
        The per-view ``(N_i, 1, 3)`` / ``(N_i, 1, 2)`` correspondence arrays
        passed to :func:`cv2.calibrateCamera`.
    camera_matrix, dist_coeffs:
        The calibrated intrinsics / distortion to score the views against.
    rvecs, tvecs:
        Per-view extrinsics returned by :func:`cv2.calibrateCamera`.
    """
    errors = np.empty(len(object_points), dtype=np.float64)
    for idx, (obj, img, rvec, tvec) in enumerate(
        zip(object_points, image_points, rvecs, tvecs)
    ):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        residual = projected.reshape(-1, 2) - img.reshape(-1, 2)
        errors[idx] = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    return errors


def calibrate_camera_from_correspondences(
    object_points_list: List[np.ndarray],
    image_points_list: List[np.ndarray],
    image_size: Tuple[int, int],
    horizontal_fov_deg: float = 92.0,
    *,
    target_rms_px: float = 2.0,
    max_prune_iters: int = 4,
    min_views: int = 8,
    keep_fraction: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Calibrate intrinsics and distortion from known 3D control points.

    Unlike a checkerboard calibration the control points (the ArUco wall
    markers) are *not* planar: their world coordinates are fully 3D and
    identical across every view, only the visible subset changes. This is a
    standard camera-resectioning calibration which OpenCV solves with
    :func:`cv2.calibrateCamera`.

    A single mis-detected view (common with motion-blurred handheld footage)
    can drag the global least-squares fit to a wildly wrong solution -- a high
    focal length, an off-centre principal point and large fake distortion that
    then bias every estimated pose. To stay robust, the calibration is run
    iteratively: after each solve the worst-fitting views are dropped and the
    intrinsics are re-estimated on the survivors until the RMS reprojection
    error is acceptable (``target_rms_px``) or too few views remain.

    Parameters
    ----------
    object_points_list:
        One ``(N_i, 3)`` array of world coordinates (mm) per calibration view.
    image_points_list:
        One ``(N_i, 2)`` array of matching pixel coordinates per view.
    image_size:
        ``(width, height)`` of the frames in pixels.
    horizontal_fov_deg:
        Field of view used to seed the initial focal-length guess.
    target_rms_px:
        Stop pruning once the calibration RMS falls to/below this value.
    max_prune_iters:
        Maximum number of outlier-view pruning rounds.
    min_views:
        Never prune below this many calibration views.
    keep_fraction:
        Fraction of the best-fitting views retained per pruning round.

    Returns
    -------
    tuple
        ``(camera_matrix, dist_coeffs, rms_reprojection_error_px)``.

    Raises
    ------
    ValueError
        If fewer than four calibration views are supplied.
    """
    if len(object_points_list) < 4:
        raise ValueError(
            f"Need at least 4 calibration views, got {len(object_points_list)}."
        )

    width, height = image_size
    object_points = [
        np.ascontiguousarray(pts.reshape(-1, 1, 3), dtype=np.float32)
        for pts in object_points_list
    ]
    image_points = [
        np.ascontiguousarray(pts.reshape(-1, 1, 2), dtype=np.float32)
        for pts in image_points_list
    ]

    camera_matrix_init, _ = get_default_camera_matrix(
        width, height, horizontal_fov_deg
    )
    dist_init = np.zeros((5, 1), dtype=np.float64)

    # Fix the aspect ratio and tangential terms: with non-planar control
    # points these are weakly observed and freeing them tends to overfit.
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    def _calibrate(
        objs: List[np.ndarray], imgs: List[np.ndarray]
    ) -> Tuple[float, np.ndarray, np.ndarray, Sequence[np.ndarray], Sequence[np.ndarray]]:
        """Run a single :func:`cv2.calibrateCamera` pass on the given views."""
        rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            objs,
            imgs,
            (width, height),
            camera_matrix_init.copy(),
            dist_init.copy(),
            flags=flags,
            criteria=criteria,
        )
        return float(rms), mtx, dist, rvecs, tvecs

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = _calibrate(
        object_points, image_points
    )

    # Iteratively discard the worst-fitting views until the fit is clean.
    for _ in range(max_prune_iters):
        if rms <= target_rms_px or len(object_points) <= min_views:
            break
        per_view = _per_view_reprojection_errors(
            object_points, image_points, camera_matrix, dist_coeffs, rvecs, tvecs
        )
        keep_n = max(min_views, int(np.ceil(len(object_points) * keep_fraction)))
        if keep_n >= len(object_points):
            break
        keep_idx = sorted(np.argsort(per_view)[:keep_n].tolist())
        object_points = [object_points[i] for i in keep_idx]
        image_points = [image_points[i] for i in keep_idx]
        rms, camera_matrix, dist_coeffs, rvecs, tvecs = _calibrate(
            object_points, image_points
        )

    return camera_matrix, dist_coeffs, float(rms)


def save_calibration(
    path: str,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    image_size: Tuple[int, int],
    rms: float,
) -> None:
    """Persist a calibration result to a JSON file.

    Parameters
    ----------
    path:
        Destination JSON path.
    camera_matrix:
        The ``3x3`` intrinsic matrix.
    dist_coeffs:
        The distortion coefficient vector.
    image_size:
        ``(width, height)`` the calibration was computed for.
    rms:
        RMS reprojection error in pixels reported by the calibration.
    """
    payload = {
        "camera_matrix": np.asarray(camera_matrix, dtype=float).tolist(),
        "dist_coeffs": np.asarray(dist_coeffs, dtype=float).ravel().tolist(),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "rms_reprojection_error_px": float(rms),
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_calibration(path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Load a calibration previously written by :func:`save_calibration`.

    Parameters
    ----------
    path:
        Path to the JSON calibration file.

    Returns
    -------
    tuple
        ``(camera_matrix, dist_coeffs, (width, height))``.
    """
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    camera_matrix = np.array(payload["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(payload["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
    width, height = payload["image_size"]
    return camera_matrix, dist_coeffs, (int(width), int(height))

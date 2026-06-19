"""Video processor service for drone pose estimation.

Pipeline (single video decode):

1. Detect ArUco markers in every frame and store, per frame, the world/pixel
   correspondences for the markers whose 3D position is known.
2. Calibrate the camera intrinsics and lens distortion directly from a
   well-conditioned subset of those frames (unless a calibration file is
   supplied). A wide-FOV GoPro cannot be modelled by a naive pinhole guess,
   and getting the intrinsics right is by far the biggest accuracy lever.
3. Solve the camera pose per frame with a robust RANSAC PnP, refine it on the
   inliers, and reject frames whose reprojection error or inlier count is poor
   instead of writing numerically exploded garbage.

The estimated camera centre (in the marker/mocap world frame, millimetres) is
written to a CSV alongside per-frame quality diagnostics.
"""
from __future__ import annotations

# Raise OpenCV's FFmpeg packet-read limit *before* cv2 imports/initialises its
# FFmpeg backend so GoPro recordings are not silently truncated to ~11 frames.
# This must run before the ``import cv2`` below to take effect.
from src.utils.ffmpeg_env import configure_ffmpeg_decoding

configure_ffmpeg_decoding()

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import cv2.aruco as aruco
import numpy as np
import pandas as pd

from src.utils.camera_utils import (
    calibrate_camera_from_correspondences,
    get_default_camera_matrix,
    load_calibration,
    save_calibration,
)
from src.utils.marker_utils import (
    load_marker_coordinates,
    load_marker_corner_coordinates,
)
from src.utils.video_io import open_video_capture


@dataclass
class FrameDetection:
    """ArUco correspondences extracted from a single video frame."""

    frame_idx: int
    time_sec: float
    object_points: np.ndarray  # (N, 3) world coordinates [mm]
    image_points: np.ndarray  # (N, 2) pixel coordinates
    markers_detected: int = 0


def _pnp_flags(num_points: int) -> int:
    """Pick a PnP backend suited to the number of correspondences."""
    if num_points >= 6 and hasattr(cv2, "SOLVEPNP_SQPNP"):
        return cv2.SOLVEPNP_SQPNP
    return cv2.SOLVEPNP_EPNP


def _detect_frames(
    cap: "cv2.VideoCapture",
    detector: "aruco.ArucoDetector",
    markers_3d: Dict[int, np.ndarray],
    fps: float,
    total_frames: int,
    *,
    use_corners: bool = False,
) -> List[FrameDetection]:
    """Decode the video once and collect per-frame 2D/3D correspondences.

    When ``use_corners`` is ``False``, each detected marker contributes one
    centre correspondence. When ``True``, all four ArUco corners are paired
    with their known 3D positions (four correspondences per marker), which
    materially improves PnP conditioning on distant / small markers.

    Parameters
    ----------
    cap:
        An opened :class:`cv2.VideoCapture`.
    detector:
        Configured ArUco detector.
    markers_3d:
        Mapping from marker id to either a ``(3,)`` centre or a ``(4, 3)``
        corner array in millimetres.
    fps:
        Video frame rate, used to compute the per-frame timestamp.
    total_frames:
        Total frame count, used only for progress reporting.
    use_corners:
        When ``True``, ``markers_3d`` values are ``(4, 3)`` corner arrays.

    Returns
    -------
    list of FrameDetection
        One entry per frame that contained at least one known marker.
    """
    detections: List[FrameDetection] = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        decoded = frame_idx + 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            object_points: List[np.ndarray] = []
            image_points: List[np.ndarray] = []
            for marker_corners, marker_id in zip(corners, ids.flatten()):
                key = int(marker_id)
                if key not in markers_3d:
                    continue
                if use_corners:
                    object_points.append(markers_3d[key])
                    image_points.append(marker_corners[0])
                else:
                    center_2d = marker_corners[0].mean(axis=0)
                    image_points.append(center_2d)
                    object_points.append(markers_3d[key])

            if object_points:
                marker_count = len(object_points)
                if use_corners:
                    obj_arr = np.vstack(object_points).astype(np.float64)
                    img_arr = np.vstack(image_points).astype(np.float64)
                else:
                    obj_arr = np.asarray(object_points, dtype=np.float64)
                    img_arr = np.asarray(image_points, dtype=np.float64)
                detections.append(
                    FrameDetection(
                        frame_idx=frame_idx,
                        time_sec=frame_idx / fps if fps > 0 else 0.0,
                        object_points=obj_arr,
                        image_points=img_arr,
                        markers_detected=marker_count,
                    )
                )

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Detecting markers: {frame_idx}/{total_frames} frames...")

    # A grab failure long before the reported end almost always means the
    # FFmpeg backend bailed out early (see OPENCV_FFMPEG_READ_ATTEMPTS above).
    # Surface it loudly so this never silently caps the trajectory again.
    decoded = locals().get("decoded", 0)
    if total_frames > 0 and decoded < int(0.95 * total_frames):
        print(
            f"WARNING: only decoded {decoded}/{total_frames} frames. The video "
            "was likely truncated by the decoder; try raising "
            "OPENCV_FFMPEG_READ_ATTEMPTS further or re-muxing the file."
        )

    return detections


def _is_well_conditioned(object_points: np.ndarray, min_axis_ratio: float) -> bool:
    """Return ``True`` when the 3D points are not (near-)coplanar.

    Coplanar control points make the calibration / PnP ill-posed (the classic
    two-fold planar ambiguity). The smallest-to-largest singular-value ratio of
    the centred point cloud measures how far the points deviate from a plane.

    Parameters
    ----------
    object_points:
        ``(N, 3)`` array of world coordinates.
    min_axis_ratio:
        Minimum acceptable ratio of the smallest to the largest singular value.
    """
    if object_points.shape[0] < 6:
        return False
    centered = object_points - object_points.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if singular_values[0] <= 0:
        return False
    return (singular_values[-1] / singular_values[0]) >= min_axis_ratio


def _clean_view(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    reprojection_error_px: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Drop outlier correspondences from a single view via RANSAC PnP.

    Mis-detected or mis-matched markers otherwise contaminate the global
    least-squares calibration. A RANSAC PnP against the seed intrinsics finds
    the consistent inlier set, which is what gets fed to the calibration.

    Parameters
    ----------
    object_points:
        ``(N, 3)`` world coordinates [mm].
    image_points:
        ``(N, 2)`` matching pixel coordinates.
    camera_matrix, dist_coeffs:
        Seed intrinsics used to score correspondences.
    reprojection_error_px:
        RANSAC inlier threshold in pixels.

    Returns
    -------
    tuple or None
        ``(clean_object_points, clean_image_points)`` of inliers, or ``None``
        when no consistent pose is found.
    """
    obj = object_points.reshape(-1, 1, 3).astype(np.float64)
    img = image_points.reshape(-1, 1, 2).astype(np.float64)
    success, _, _, inliers = cv2.solvePnPRansac(
        obj,
        img,
        camera_matrix,
        dist_coeffs,
        reprojectionError=reprojection_error_px,
        iterationsCount=200,
        confidence=0.999,
        flags=_pnp_flags(object_points.shape[0]),
    )
    if not success or inliers is None:
        return None
    idx = inliers.flatten()
    return object_points[idx], image_points[idx]


def _select_calibration_views(
    detections: List[FrameDetection],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    min_points: int = 8,
    min_axis_ratio: float = 0.04,
    max_views: int = 60,
    reprojection_error_px: float = 4.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Pick a clean, well-conditioned, evenly-spaced subset of calibration frames.

    Frames are eligible when they contain enough markers spanning a genuinely
    3D (non-coplanar) volume. Eligible frames are sub-sampled uniformly across
    the timeline, then each view's correspondences are RANSAC-cleaned against
    the seed intrinsics so outliers do not poison the global calibration.

    Parameters
    ----------
    detections:
        All per-frame detections.
    camera_matrix, dist_coeffs:
        Seed intrinsics (e.g. a FOV-based guess) used to clean each view.
    min_points:
        Minimum number of markers a frame must contain to qualify.
    min_axis_ratio:
        Non-coplanarity threshold forwarded to :func:`_is_well_conditioned`.
    max_views:
        Upper bound on the number of views considered.
    reprojection_error_px:
        RANSAC inlier threshold used while cleaning each view.

    Returns
    -------
    tuple of lists
        ``(object_points_list, image_points_list)`` ready for calibration.
    """
    eligible = [
        det
        for det in detections
        if det.object_points.shape[0] >= min_points
        and _is_well_conditioned(det.object_points, min_axis_ratio)
    ]
    if not eligible:
        return [], []

    if len(eligible) > max_views:
        idx = np.linspace(0, len(eligible) - 1, max_views).round().astype(int)
        eligible = [eligible[i] for i in np.unique(idx)]

    object_points_list: List[np.ndarray] = []
    image_points_list: List[np.ndarray] = []
    for det in eligible:
        cleaned = _clean_view(
            det.object_points, det.image_points,
            camera_matrix, dist_coeffs, reprojection_error_px,
        )
        if cleaned is None:
            continue
        obj_clean, img_clean = cleaned
        # Require enough surviving inliers spanning a 3D volume after cleaning.
        if obj_clean.shape[0] >= min_points and _is_well_conditioned(
            obj_clean, min_axis_ratio
        ):
            object_points_list.append(obj_clean)
            image_points_list.append(img_clean)
    return object_points_list, image_points_list


def _estimate_pose(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    reprojection_error_px: float,
    min_inliers: int,
    prev_rvec: Optional[np.ndarray] = None,
    prev_tvec: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]:
    """Robustly estimate the camera centre for one frame.

    A RANSAC PnP rejects outlier correspondences, then the pose is refined on
    the inlier set with a Levenberg-Marquardt iteration. The frame is rejected
    (``None``) when too few inliers survive.

    When ``prev_rvec`` / ``prev_tvec`` are supplied the RANSAC search is
    seeded with the previous frame's pose, which stabilises tracking through
    brief marker drop-outs on fast handheld footage.

    Parameters
    ----------
    object_points:
        ``(N, 3)`` world coordinates [mm].
    image_points:
        ``(N, 2)`` matching pixel coordinates.
    camera_matrix, dist_coeffs:
        Camera intrinsics and distortion.
    reprojection_error_px:
        RANSAC inlier threshold in pixels.
    min_inliers:
        Minimum number of inliers required to accept the frame.
    prev_rvec, prev_tvec:
        Optional previous-frame pose used as an extrinsic guess.

    Returns
    -------
    tuple or None
        ``(camera_position_xyz, rvec, tvec, num_inliers,
        mean_reprojection_error_px)`` on success, otherwise ``None``.
    """
    if object_points.shape[0] < 4:
        return None

    obj = object_points.reshape(-1, 1, 3).astype(np.float64)
    img = image_points.reshape(-1, 1, 2).astype(np.float64)
    flags = _pnp_flags(object_points.shape[0])

    if prev_rvec is not None and prev_tvec is not None:
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            camera_matrix,
            dist_coeffs,
            prev_rvec,
            prev_tvec,
            useExtrinsicGuess=True,
            reprojectionError=reprojection_error_px,
            iterationsCount=200,
            confidence=0.999,
            flags=flags,
        )
    else:
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            camera_matrix,
            dist_coeffs,
            reprojectionError=reprojection_error_px,
            iterationsCount=200,
            confidence=0.999,
            flags=flags,
        )
    if not success or inliers is None or len(inliers) < min_inliers:
        return None

    inlier_idx = inliers.flatten()
    obj_in = obj[inlier_idx]
    img_in = img[inlier_idx]

    # Refine the pose using only the inliers for sub-pixel accuracy.
    rvec, tvec = cv2.solvePnPRefineLM(
        obj_in, img_in, camera_matrix, dist_coeffs, rvec, tvec
    )

    projected, _ = cv2.projectPoints(
        obj_in, rvec, tvec, camera_matrix, dist_coeffs
    )
    mean_error = float(
        np.mean(np.linalg.norm(projected.reshape(-1, 2) - img_in.reshape(-1, 2), axis=1))
    )

    rotation, _ = cv2.Rodrigues(rvec)
    camera_position = (-rotation.T @ tvec).ravel()
    return camera_position, rvec, tvec, int(len(inlier_idx)), mean_error


def _filter_speed_outliers(
    results: List[Dict[str, float]],
    max_speed_mm_s: float,
) -> List[Dict[str, float]]:
    """Drop frames whose implied speed from a neighbour exceeds a physical limit.

    PnP occasionally returns a pose that reprojects well but is metres away
    from both neighbours. Such spikes dominate the trajectory error; when two
    consecutive accepted frames imply an implausible speed, the frame with the
    higher reprojection error is removed and the scan is repeated until stable.
    """
    if len(results) < 2 or max_speed_mm_s <= 0:
        return results

    keep = [True] * len(results)
    changed = True
    while changed:
        changed = False
        for idx in range(1, len(results)):
            if not keep[idx] or not keep[idx - 1]:
                continue
            dt = results[idx]["time_sec"] - results[idx - 1]["time_sec"]
            if dt <= 0:
                continue
            pos_a = np.array([results[idx - 1]["x"], results[idx - 1]["y"], results[idx - 1]["z"]])
            pos_b = np.array([results[idx]["x"], results[idx]["y"], results[idx]["z"]])
            speed = float(np.linalg.norm(pos_b - pos_a) / dt)
            if speed <= max_speed_mm_s:
                continue
            drop = idx if results[idx]["reproj_error_px"] >= results[idx - 1]["reproj_error_px"] else idx - 1
            if keep[drop]:
                keep[drop] = False
                changed = True
    return [row for row, ok in zip(results, keep) if ok]


def process_video(
    video_path: str,
    excel_path: str,
    output_csv: str,
    dict_type: int = aruco.DICT_4X4_50,
    calibration_path: Optional[str] = None,
    save_calibration_path: Optional[str] = None,
    horizontal_fov_deg: float = 92.0,
    reprojection_error_px: float = 4.0,
    min_inliers: int = 6,
    max_reprojection_error_px: float = 5.0,
    max_calibration_rms_px: float = 4.0,
    use_marker_corners: bool = True,
    marker_half_size_mm: float = 100.0,
    sequential_pose: bool = True,
    max_speed_mm_s: float = 3500.0,
) -> None:
    """Estimate the drone's 3D trajectory from a video of ArUco wall markers.

    Parameters
    ----------
    video_path:
        Input video file.
    excel_path:
        Excel file with the markers' 3D world coordinates.
    output_csv:
        Destination CSV for the estimated trajectory.
    dict_type:
        OpenCV ArUco dictionary constant.
    calibration_path:
        Optional JSON calibration to load instead of self-calibrating.
    save_calibration_path:
        Optional path to write the (self-)calibration to for reuse.
    horizontal_fov_deg:
        Approximate lens FOV used to seed calibration / fallback intrinsics.
    reprojection_error_px:
        RANSAC inlier threshold in pixels.
    min_inliers:
        Minimum inlier correspondences required to keep a frame.
    max_reprojection_error_px:
        Frames whose refined mean reprojection error exceeds this are dropped.
    max_calibration_rms_px:
        Reject a self-calibration whose RMS reprojection error exceeds this
        (an unreliable, pose-biasing solution) and fall back to the
        FOV-based intrinsics guess instead.
    use_marker_corners:
        Pair all four ArUco corners per marker with known 3D corner positions
        instead of a single centre correspondence per marker.
    marker_half_size_mm:
        Half the printed marker edge length [mm], used when
        ``use_marker_corners`` is enabled.
    sequential_pose:
        Seed each frame's PnP with the previous accepted pose.
    max_speed_mm_s:
        Reject accepted frames whose implied speed from a neighbour exceeds
        this value [mm/s]. Set to ``0`` to disable.
    """
    print(f"Loading marker coordinates from {excel_path}...")
    if use_marker_corners:
        markers_3d = load_marker_corner_coordinates(
            excel_path, marker_half_size_mm=marker_half_size_mm,
        )
        print(
            f"Using four corner correspondences per marker "
            f"(half-size {marker_half_size_mm:.0f} mm)."
        )
    else:
        markers_3d = load_marker_coordinates(excel_path)

    cap = open_video_capture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sub-pixel corner refinement materially improves the marker centres that
    # drive both calibration and PnP.
    parameters = aruco.DetectorParameters()
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    aruco_dict = aruco.getPredefinedDictionary(dict_type)
    detector = aruco.ArucoDetector(aruco_dict, parameters)

    print(f"Processing video ({width}x{height}, {fps} fps, {total_frames} frames)...")
    detections = _detect_frames(
        cap, detector, markers_3d, fps, total_frames,
        use_corners=use_marker_corners,
    )
    cap.release()
    cv2.destroyAllWindows()

    if not detections:
        print("No known markers were detected. Check the dictionary type.")
        return

    print(f"Detected known markers in {len(detections)}/{total_frames} frames.")

    # --- Intrinsics: load, self-calibrate, or fall back to a FOV guess. -----
    if calibration_path:
        camera_matrix, dist_coeffs, _ = load_calibration(calibration_path)
        print(f"Loaded calibration from {calibration_path}.")
    else:
        seed_matrix, seed_dist = get_default_camera_matrix(
            width, height, horizontal_fov_deg
        )
        obj_views, img_views = _select_calibration_views(
            detections, seed_matrix, seed_dist,
            reprojection_error_px=reprojection_error_px,
        )
        if len(obj_views) >= 4:
            print(f"Self-calibrating camera from {len(obj_views)} views...")
            try:
                camera_matrix, dist_coeffs, rms = calibrate_camera_from_correspondences(
                    obj_views, img_views, (width, height), horizontal_fov_deg
                )
                print(
                    f"Calibration RMS reprojection error: {rms:.3f} px "
                    f"(fx={camera_matrix[0, 0]:.1f}, fy={camera_matrix[1, 1]:.1f}, "
                    f"k1={dist_coeffs.ravel()[0]:.4f}, k2={dist_coeffs.ravel()[1]:.4f})"
                )
                # A high-RMS calibration is unreliable: it usually settles on a
                # wrong focal length / off-centre principal point / fake
                # distortion that systematically biases every estimated pose.
                # The FOV-based guess (near-centred, ~zero distortion) is a far
                # safer starting point than trusting such a fit.
                if rms > max_calibration_rms_px:
                    print(
                        f"Calibration RMS {rms:.2f} px exceeds "
                        f"{max_calibration_rms_px:.2f} px; discarding it and "
                        "using the FOV-based guess instead."
                    )
                    camera_matrix, dist_coeffs = get_default_camera_matrix(
                        width, height, horizontal_fov_deg
                    )
                elif save_calibration_path:
                    save_calibration(
                        save_calibration_path, camera_matrix, dist_coeffs,
                        (width, height), rms,
                    )
                    print(f"Saved calibration to {save_calibration_path}.")
            except (cv2.error, ValueError) as exc:
                print(f"Self-calibration failed ({exc}); using FOV-based guess.")
                camera_matrix, dist_coeffs = get_default_camera_matrix(
                    width, height, horizontal_fov_deg
                )
        else:
            print("Too few well-conditioned views; using FOV-based guess.")
            camera_matrix, dist_coeffs = get_default_camera_matrix(
                width, height, horizontal_fov_deg
            )

    # --- Robust per-frame pose estimation. ----------------------------------
    results: List[Dict[str, float]] = []
    rejected = 0
    prev_rvec: Optional[np.ndarray] = None
    prev_tvec: Optional[np.ndarray] = None
    for det in detections:
        estimate = _estimate_pose(
            det.object_points,
            det.image_points,
            camera_matrix,
            dist_coeffs,
            reprojection_error_px,
            min_inliers,
            prev_rvec if sequential_pose else None,
            prev_tvec if sequential_pose else None,
        )
        if estimate is None:
            rejected += 1
            if sequential_pose:
                prev_rvec = prev_tvec = None
            continue

        position, rvec, tvec, num_inliers, mean_error = estimate
        if mean_error > max_reprojection_error_px:
            rejected += 1
            if sequential_pose:
                prev_rvec = prev_tvec = None
            continue

        if sequential_pose:
            prev_rvec, prev_tvec = rvec, tvec

        results.append(
            {
                "frame": det.frame_idx,
                "time_sec": det.time_sec,
                "x": float(position[0]),
                "y": float(position[1]),
                "z": float(position[2]),
                "markers_detected": int(det.markers_detected or det.object_points.shape[0]),
                "inliers": num_inliers,
                "reproj_error_px": mean_error,
            }
        )

    before_speed = len(results)
    results = _filter_speed_outliers(results, max_speed_mm_s)
    speed_rejected = before_speed - len(results)
    if speed_rejected:
        print(f"Rejected {speed_rejected} frames as implausible speed spikes.")

    if not results:
        print("No reliable poses could be estimated after robust filtering.")
        return

    df_results = pd.DataFrame(results)
    df_results.to_csv(output_csv, index=False)
    accepted = len(results)
    print(
        f"Saved {accepted} poses to {output_csv} "
        f"({rejected} frames rejected by PnP, "
        f"median reproj error {df_results['reproj_error_px'].median():.2f} px)."
    )

"""
Marker utilities for loading and processing ArUco markers.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, Tuple


def load_marker_coordinates(excel_path: str) -> Dict[int, np.ndarray]:
    """
    Load the 3D coordinates of the ArUco markers from the Excel file.
    
    Returns a dictionary mapping marker ID to its (X, Y, Z) tuple.
    """
    df = pd.read_excel(excel_path)
    # Assuming columns are 'Marker_ID', 'X', 'Y', 'Z'
    markers_3d = {}
    for index, row in df.iterrows():
        marker_id = int(row['Marker_ID'])
        x, y, z = row['X'], row['Y'], row['Z']
        markers_3d[marker_id] = np.array([x, y, z], dtype=np.float32)
    return markers_3d


def _wall_basis(centers: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(u, v, normal)`` axes spanning a wall plane.

    The plane is fit with an SVD of the centred marker centres; the smallest
    singular vector is taken as the outward normal. ``u`` and ``v`` span the
    wall surface and are oriented so that ``v`` is as close as possible to
    world +Z (vertical).
    """
    centered = centers - centers.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    if v[2] < 0:
        v = -v
        u = np.cross(v, normal)
        u /= np.linalg.norm(u)
    return u, v, normal


def load_marker_corner_coordinates(
    excel_path: str,
    marker_half_size_mm: float = 100.0,
) -> Dict[int, np.ndarray]:
    """Load each marker's four 3D corner positions in world coordinates [mm].

    The Excel file stores the marker *centre* on a named wall. Markers sharing
    a ``Wall`` id are assumed to lie on a common plane and to be axis-aligned
    squares of side ``2 * marker_half_size_mm``. Corner ordering matches
    OpenCV ArUco: top-left, top-right, bottom-right, bottom-left when viewed
    from in front of the marker (looking along the wall outward normal).

    Parameters
    ----------
    excel_path:
        Excel file with ``Marker_ID``, ``X``, ``Y``, ``Z`` and ``Wall`` columns.
    marker_half_size_mm:
        Half the printed marker edge length in millimetres.

    Returns
    -------
    dict
        Mapping from marker id to a ``(4, 3)`` array of corner coordinates.
    """
    df = pd.read_excel(excel_path)
    corners: Dict[int, np.ndarray] = {}
    for wall_id, group in df.groupby("Wall"):
        centers = group[["X", "Y", "Z"]].to_numpy(dtype=np.float64)
        u, v, _normal = _wall_basis(centers)
        s = float(marker_half_size_mm)
        for _, row in group.iterrows():
            center = np.array([row["X"], row["Y"], row["Z"]], dtype=np.float64)
            # ArUco corner order: TL, TR, BR, BL in marker/image space.
            offsets = (
                (-s, +s),
                (+s, +s),
                (+s, -s),
                (-s, -s),
            )
            corners[int(row["Marker_ID"])] = np.array(
                [center + du * u + dv * v for du, dv in offsets],
                dtype=np.float64,
            )
    return corners

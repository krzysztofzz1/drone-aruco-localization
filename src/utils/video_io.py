"""Robust OpenCV video-capture opening.

OpenCV's default FFmpeg backend silently truncates some GoPro MP4 files to
~11 frames: the audio/GPMF telemetry packets interleaved with the video
exhaust ``OPENCV_FFMPEG_READ_ATTEMPTS``. On Windows, OpenCV (>= 4.13) ignores
that environment variable when it is set from within the running process, so
raising the limit there has no effect. The Media Foundation (MSMF) backend
decodes the same files in full, so this helper opens the most reliable
available backend instead of trusting OpenCV's default pick.
"""
from __future__ import annotations

import sys
from typing import List, Optional

import cv2

from src.utils.ffmpeg_env import configure_ffmpeg_decoding


def _preferred_backends() -> List[Optional[int]]:
    """Return capture backend constants to try, most reliable first.

    On Windows the Media Foundation backend (``CAP_MSMF``) decodes GoPro clips
    that the FFmpeg backend truncates, so it is tried first. On other platforms
    the FFmpeg backend (which honours ``OPENCV_FFMPEG_READ_ATTEMPTS`` when set
    before ``cv2`` is imported) is preferred. ``None`` represents OpenCV's
    automatic backend selection and is always the final fallback.
    """
    if sys.platform.startswith("win"):
        return [cv2.CAP_MSMF, cv2.CAP_FFMPEG, None]
    return [cv2.CAP_FFMPEG, None]


def open_video_capture(video_path: str) -> "cv2.VideoCapture":
    """Open ``video_path`` with the most reliable available backend.

    Tries the platform-preferred backends in order and returns the first one
    that opens the file. Falls back to OpenCV's default backend selection when
    none of the explicit backends can open it (the caller is responsible for
    checking :meth:`cv2.VideoCapture.isOpened`).

    Parameters
    ----------
    video_path:
        Path to the video file to open.

    Returns
    -------
    cv2.VideoCapture
        A capture object (possibly not opened, if every backend failed).
    """
    configure_ffmpeg_decoding()
    for backend in _preferred_backends():
        cap = (
            cv2.VideoCapture(video_path, backend)
            if backend is not None
            else cv2.VideoCapture(video_path)
        )
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(video_path)

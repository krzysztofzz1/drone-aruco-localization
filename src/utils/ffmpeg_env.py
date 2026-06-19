"""FFmpeg decoding environment setup for OpenCV video reads.

GoPro MP4 files interleave audio and GPMF telemetry packets between the
video packets. OpenCV's FFmpeg backend gives up on a stream once it reads
more than ``OPENCV_FFMPEG_READ_ATTEMPTS`` consecutive non-video packets
(default 4096), which silently truncates a 73 s clip to ~11 frames.

Crucially, the value is only honoured when it is present in the environment
*before* ``cv2`` is imported (the FFmpeg backend reads it during module
initialisation). Setting it afterwards has no effect. This module therefore
contains no ``cv2`` import and must be imported/called before ``cv2`` in every
entry point so the whole recording decodes.
"""
from __future__ import annotations

import os

# Default attempt limit large enough to skip long runs of audio/telemetry
# packets without giving up on the video stream.
DEFAULT_READ_ATTEMPTS: str = "1048576"


def configure_ffmpeg_decoding(read_attempts: str = DEFAULT_READ_ATTEMPTS) -> None:
    """Raise OpenCV's FFmpeg packet-read limit before ``cv2`` is imported.

    Uses ``setdefault`` so any user-provided ``OPENCV_FFMPEG_READ_ATTEMPTS``
    value is left untouched. Must be called before the first ``import cv2`` to
    take effect.

    Parameters
    ----------
    read_attempts:
        Value assigned to ``OPENCV_FFMPEG_READ_ATTEMPTS`` when it is unset.
    """
    os.environ.setdefault("OPENCV_FFMPEG_READ_ATTEMPTS", read_attempts)


# Apply on import so that merely importing this module (before cv2) is enough.
configure_ffmpeg_decoding()

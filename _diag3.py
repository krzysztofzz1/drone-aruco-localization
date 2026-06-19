"""Check whether setting the env var in-process (after import cv2) helps."""
from __future__ import annotations

import os

import cv2  # imported FIRST, before the env var is set


def count(video: str) -> int:
    cap = cv2.VideoCapture(video)
    n = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        n += 1
    cap.release()
    return n


VIDEO = "data/video/GX010282.MP4"

print("no env set ->", count(VIDEO))

os.environ["OPENCV_FFMPEG_READ_ATTEMPTS"] = "1048576"
print("env set after import cv2 ->", count(VIDEO))

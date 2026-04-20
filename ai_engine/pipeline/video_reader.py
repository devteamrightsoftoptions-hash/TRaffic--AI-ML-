"""
video_reader.py
---------------
Utility class to parse video streams and metadata from dataset files.
"""

import os
import re
from datetime import datetime, timezone
from typing import Any

import cv2


def _opencv_compatible_path(path: str) -> str:
    normalized = os.fspath(path)
    if os.name != "nt":
        return normalized

    if normalized.startswith("\\\\?\\UNC\\"):
        return "\\" + normalized[7:]
    if normalized.startswith("\\\\?\\"):
        return normalized[4:]
    return normalized


class VideoReader:
    """Wrapper for OpenCV VideoCapture with dataset-specific metadata parsing."""

    def __init__(self, path: str):
        self.path = path
        self.open_path = _opencv_compatible_path(path)
        self.cap = cv2.VideoCapture(self.open_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.open_path}")
        self.meta = self._extract_metadata()

    def _extract_metadata(self) -> dict[str, Any]:
        filename = os.path.basename(self.open_path)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Example filename: cctv052x2004080516x01638.avi -> YYYYMMDDHH token
        match = re.search(r"x(\d{10})x", filename)
        if match:
            token = match.group(1)
            year = int(token[0:4])
            month = int(token[4:6])
            day = int(token[6:8])
            hour = int(token[8:10])
            timestamp = datetime(year, month, day, hour, 0, 0, tzinfo=timezone.utc)
        else:
            file_mtime = os.path.getmtime(self.open_path)
            timestamp = datetime.fromtimestamp(file_mtime, tz=timezone.utc)

        return {
            "filename": filename,
            "path": self.open_path,
            "fps": fps if fps > 0 else 25.0,
            "frame_count": frame_count,
            "resolution": f"{width}x{height}",
            "timestamp": timestamp.isoformat(),
            "camera_id": filename.split("x")[0] if "x" in filename else "cctv_gen",
        }

    def get_metadata(self) -> dict[str, Any]:
        return self.meta

    def __iter__(self):
        self.frame_idx = 0
        return self

    def __next__(self):
        ret, frame = self.cap.read()
        if not ret:
            raise StopIteration
        self.frame_idx += 1
        return frame, self.frame_idx

    def release(self):
        self.cap.release()

"""
near_miss_detector.py
---------------------
Near-miss event detection using overlap and proximity of tracked objects.
"""

import logging

from config.settings import NEAR_MISS_IOU_THRESHOLD
from utils.geometry import compute_iou

logger = logging.getLogger(__name__)


class NearMissDetector:
    """Analyzes temporal conflicts between road users."""

    def __init__(self):
        # Prevent duplicate alerts for the same pair in a short frame window.
        self._flagged_pairs: dict[frozenset[int], int] = {}

    def check(self, tracked: list[dict], frame_idx: int, video_meta: dict) -> list[dict]:
        events: list[dict] = []
        objects = [obj for obj in tracked if obj.get("category") in {"vehicle", "pedestrian"}]

        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                obj_a = objects[i]
                obj_b = objects[j]

                iou = compute_iou(obj_a["bbox"], obj_b["bbox"])
                ca = obj_a.get("cx", 0.0), obj_a.get("cy", 0.0)
                cb = obj_b.get("cx", 0.0), obj_b.get("cy", 0.0)
                distance = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5

                # Either overlap is above threshold or centroids are very close.
                if iou <= NEAR_MISS_IOU_THRESHOLD and distance >= 150:
                    continue

                pair_key = frozenset([obj_a["track_id"], obj_b["track_id"]])
                if pair_key in self._flagged_pairs and (frame_idx - self._flagged_pairs[pair_key]) < 50:
                    continue

                severity_metric = iou if iou > 0 else max(0.0, (100 - distance) / 200)
                events.append(
                    {
                        "track_id_a": obj_a["track_id"],
                        "track_id_b": obj_b["track_id"],
                        "class_a": obj_a["class_name"],
                        "class_b": obj_b["class_name"],
                        "iou_score": round(iou, 4),
                        "frame_index": frame_idx,
                        "timestamp_sec": round(frame_idx / video_meta.get("fps", 25.0), 3),
                        "video_timestamp": video_meta.get("timestamp"),
                        "severity": self._map_severity(severity_metric),
                        "video_filename": video_meta.get("filename"),
                    }
                )
                self._flagged_pairs[pair_key] = frame_idx

        if frame_idx % 100 == 0:
            self._cleanup_flagged(frame_idx)

        return events

    @staticmethod
    def _map_severity(metric: float) -> str:
        if metric > 0.40:
            return "SEVERE"
        if metric > 0.20:
            return "MODERATE"
        return "CAUTION"

    def _cleanup_flagged(self, current_frame: int):
        stale = [key for key, value in self._flagged_pairs.items() if (current_frame - value) > 100]
        for key in stale:
            del self._flagged_pairs[key]

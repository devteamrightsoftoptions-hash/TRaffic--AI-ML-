"""
tracker.py
----------
DeepSORT multi-object tracker wrapper for traffic scene analysis.

Maintains a persistent track_id for each detected object across frames,
enabling:
  - vehicle trajectory history
  - cross-frame speed estimation
  - repeat-offender identification
  - near-miss velocity calculation

Trajectory buffer stores the last N centroid positions per track_id,
which is used by the BehaviourAnalyser and NearMissDetector.
"""

import logging
from collections import defaultdict, deque
from typing import Optional

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config.settings import DEEPSORT_MAX_AGE, DEEPSORT_N_INIT

logger = logging.getLogger(__name__)

# Maximum centroid history stored per track (for trajectory / speed analysis)
TRAJECTORY_BUFFER_SIZE = 60  # frames


class DeepSORTTracker:
    """
    Wraps deep_sort_realtime.DeepSort to integrate with our detection pipeline.

    Input:  list[dict] from YOLOv8Detector
    Output: list[dict] enriched with track_id + trajectory history
    """

    def __init__(self):
        self.tracker = DeepSort(
            max_age=DEEPSORT_MAX_AGE,          # frames before a lost track is deleted
            n_init=DEEPSORT_N_INIT,            # detections before a track is confirmed
            nms_max_overlap=1.0,
            max_cosine_distance=0.4,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",              # lightweight re-ID network
            half=False,
            bgr=True,                          # our frames are BGR (OpenCV default)
            embedder_gpu=False,                # set True if CUDA available
        )

        # Internal trajectory store: track_id → deque of (cx, cy)
        self._trajectories: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=TRAJECTORY_BUFFER_SIZE)
        )

        # class_name memory: track_id → last known class name
        self._class_names: dict[int, str] = {}

        # frame count to detect stale tracks for cleanup
        self._frame_count: int = 0

    # ── Public API ────────────────────────────────────────────────────────

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        """
        Update tracker with current-frame detections.

        Args:
            detections: Output from YOLOv8Detector.detect()
            frame:      Current BGR frame (used by re-ID network)

        Returns:
            List of tracked object dicts:
            {
                "track_id":    int,
                "bbox":        [x1, y1, x2, y2],
                "class_name":  str,
                "category":    str,
                "confidence":  float,
                "cx": float, "cy": float,
                "trajectory":  [(cx, cy), ...],   # last N positions
                "is_new":      bool,               # first time seen
            }
        """
        self._frame_count += 1

        if not detections:
            # Still update tracker with empty list so Kalman filters advance
            self.tracker.update_tracks([], frame=frame)
            return []

        # ── Build raw input for DeepSort ──────────────────────────────────
        # Format: ([left, top, width, height], confidence, class_name)
        raw_dets = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            raw_dets.append((
                [x1, y1, x2 - x1, y2 - y1],   # ltwh for DeepSort
                d["confidence"],
                d["class_name"],
            ))

        # ── Run DeepSort update ───────────────────────────────────────────
        try:
            tracks = self.tracker.update_tracks(raw_dets, frame=frame)
        except Exception as exc:
            logger.warning(f"DeepSORT update failed (frame {self._frame_count}): {exc}")
            return []

        # ── Parse confirmed tracks ────────────────────────────────────────
        tracked: list[dict] = []
        for t in tracks:
            if not t.is_confirmed():
                continue

            track_id = int(t.track_id)

            # Get bounding box in xyxy format
            try:
                ltrb = t.to_ltrb(orig=True)
            except Exception:
                ltrb = t.to_ltrb()

            x1, y1, x2, y2 = ltrb
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Update class_name memory (use last known if current is None)
            det_class = t.get_det_class()
            if det_class:
                self._class_names[track_id] = det_class
            else:
                det_class = self._class_names.get(track_id, "unknown")

            # Determine category
            from pipeline.detection.detector import VEHICLE_CLASSES
            category = (
                "vehicle"    if det_class in VEHICLE_CLASSES else
                "pedestrian" if det_class == "person" else
                "signal"
            )

            # Update trajectory buffer
            is_new = track_id not in self._trajectories or len(self._trajectories[track_id]) == 0
            self._trajectories[track_id].append((cx, cy))

            tracked.append({
                "track_id":   track_id,
                "bbox":       [float(x1), float(y1), float(x2), float(y2)],
                "class_name": det_class,
                "category":   category,
                "confidence": round(t.get_det_conf() or 0.0, 4),
                "cx":         round(cx, 2),
                "cy":         round(cy, 2),
                "trajectory": list(self._trajectories[track_id]),  # snapshot
                "is_new":     is_new,
            })

        logger.debug(
            f"Frame {self._frame_count}: {len(tracked)} confirmed tracks."
        )
        return tracked

    def get_trajectory(self, track_id: int) -> list[tuple]:
        """Return the full stored trajectory for a given track_id."""
        return list(self._trajectories.get(track_id, []))

    def get_speed(self, track_id: int, fps: float = 25.0,
                  px_per_meter: float = 12.5) -> float:
        """
        Estimate instantaneous speed in km/h for the last 2 positions
        of a tracked object.

        Args:
            track_id:     DeepSORT track ID.
            fps:          Frames per second of the video.
            px_per_meter: Pixel-to-meter calibration factor.

        Returns:
            Speed in km/h, or 0.0 if insufficient trajectory.
        """
        traj = list(self._trajectories.get(track_id, []))
        if len(traj) < 2:
            return 0.0
        (x1, y1), (x2, y2) = traj[-2], traj[-1]
        displacement_px = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        displacement_m  = displacement_px / px_per_meter
        speed_mps       = displacement_m * fps
        speed_kmh       = speed_mps * 3.6
        return round(speed_kmh, 2)

    def purge_stale(self, active_ids: set[int]) -> None:
        """Remove trajectory data for tracks no longer active."""
        stale = [tid for tid in self._trajectories if tid not in active_ids]
        for tid in stale:
            del self._trajectories[tid]
            self._class_names.pop(tid, None)

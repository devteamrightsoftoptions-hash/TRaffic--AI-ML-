"""
behaviour_analyser.py
---------------------
Analyzes road user movement patterns for safety scoring.

Features:
  - Instantaneous speed estimation (km/h)
  - Eratic movement detection (lane weaving)
  - Sudden braking / collision-like deceleration
  - Average street flow speed calculation

Requires pixel-to-meter calibration per camera view.
"""

import json
import logging
from collections import defaultdict, deque

from config.settings import CAMERA_ZONES_PATH

logger = logging.getLogger(__name__)

# Load calibration
try:
    with open(CAMERA_ZONES_PATH) as f:
        CAMERA_CONFIG = json.load(f)
except Exception as e:
    logger.error(f"Failed to load camera_zones.json from {CAMERA_ZONES_PATH}: {e}")
    CAMERA_CONFIG = {}


class BehaviourAnalyser:
    """
    Computes high-level movement metrics from track trajectories.

    Args:
        fps: Video frame rate.
        window: History window (frames) to smooth speed calculation.
    """

    def __init__(self, fps: float = 25.0, window: int = 5):
        self.fps = fps
        self.window = window
        self._history = defaultdict(lambda: deque(maxlen=window))

    def analyse(self, tracked: list[dict], video_meta: dict) -> list[dict]:
        """
        Processes current trajectories and computes metrics per road-user.

        Args:
            tracked:    Consolidated track dicts from DeepSORTTracker.
            video_meta: Metadata with camera config.

        Returns:
            List of metrics dict per track_id.
        """
        metrics = []
        camera_id = video_meta.get("camera_id", "cctv052")
        config = CAMERA_CONFIG.get(camera_id, {})
        px_per_m = float(config.get("calibration_px_per_meter", 12.5))
        speed_limit = float(config.get("speed_limit", 0) or 0)

        for obj in tracked:
            tid = obj["track_id"]
            if obj["category"] != "vehicle":
                continue

            traj = obj.get("trajectory", [])
            if len(traj) < 2:
                continue

            # 1. Instantaneous Speed Estimation (km/h)
            speed_kmh = self._compute_instant_speed(traj, px_per_m)

            # 2. Smoothing / Accel History
            self._history[tid].append(speed_kmh)
            avg_speed = sum(self._history[tid]) / len(self._history[tid])

            # 3. Sudden Braking Detection
            is_braking = False
            speed_drop = 0.0
            if len(self._history[tid]) >= 3:
                speed_drop = max(0.0, self._history[tid][-2] - self._history[tid][-1])
                if speed_drop > 15.0:  # > 15 km/h drop in 1 window
                    is_braking = True

            overspeed_ratio = (speed_kmh / speed_limit) if speed_limit > 0 else 0.0

            metrics.append(
                {
                    "track_id": tid,
                    "current_speed": round(speed_kmh, 2),
                    "avg_speed": round(avg_speed, 2),
                    "is_sudden_brake": is_braking,
                    "speed_drop": round(speed_drop, 2),
                    "speed_limit": round(speed_limit, 2),
                    "overspeed_ratio": round(overspeed_ratio, 3),
                    "class_name": obj["class_name"],
                }
            )

        return metrics

    def _compute_instant_speed(self, traj, px_per_m) -> float:
        """
        Formula: v = (d_px / calibration) * fps * 3.6 (m/s to km/h)
        """
        p1, p2 = traj[-2], traj[-1]
        dist_px = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
        dist_m = dist_px / max(px_per_m, 1e-6)
        v_mps = dist_m * self.fps
        v_kmh = v_mps * 3.6
        return v_kmh

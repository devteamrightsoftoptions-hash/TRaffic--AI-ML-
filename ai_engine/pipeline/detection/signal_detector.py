"""
signal_detector.py
------------------
Traffic signal (red/green/yellow) state detector using HSV color analysis
on the bounding box returned by YOLOv8's traffic_light class.

Algorithm:
  1. Crop the traffic-light bounding box from the frame.
  2. Split the crop into top / middle / bottom thirds.
  3. Count HSV-masked pixels for RED, YELLOW, GREEN in each third.
  4. Map the dominant color+region to a signal state.

Why region split?
  Standard traffic lights have: RED top, YELLOW middle, GREEN bottom.
  This prevents misclassification when multiple colors are faintly visible.
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── HSV color ranges ──────────────────────────────────────────────────────
# OpenCV HSV: H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
RED_RANGES = [
    ((0,   120, 100), (10,  255, 255)),   # lower red hue
    ((160, 120, 100), (179, 255, 255)),   # upper red hue (wraps around 179)
]
YELLOW_RANGE = ((18, 100, 100), (35, 255, 255))
GREEN_RANGE  = ((36, 100, 100), (89, 255, 255))

# Minimum pixel count to consider a color "lit"
MIN_LIT_PIXELS = 20

SignalState = str  # "RED" | "GREEN" | "YELLOW" | "UNKNOWN"


class SignalDetector:
    """
    Determines traffic-light state for each `traffic_light` detection.

    Usage:
        sd = SignalDetector()
        state = sd.classify(frame, detection)
    """

    def classify(self, frame: np.ndarray, detection: dict) -> SignalState:
        """
        Args:
            frame:     Full BGR frame from the video reader.
            detection: A single detection dict from YOLOv8Detector; must have
                       class_name == "traffic_light" and "bbox".
        Returns:
            One of: "RED", "GREEN", "YELLOW", "UNKNOWN"
        """
        if detection.get("class_name") != "traffic_light":
            return "UNKNOWN"

        crop = self._crop(frame, detection["bbox"])
        if crop is None or crop.size == 0:
            return "UNKNOWN"

        return self._analyse_crop(crop)

    def classify_all(
        self, frame: np.ndarray, detections: list[dict]
    ) -> list[dict]:
        """
        Run classification on every traffic_light detection and annotate
        each dict in-place with a `signal_state` key.
        Returns only the traffic_light detections annotated.
        """
        signal_dets = [d for d in detections if d["class_name"] == "traffic_light"]
        for det in signal_dets:
            det["signal_state"] = self.classify(frame, det)
        return signal_dets

    def dominant_state(self, signal_dets: list[dict]) -> SignalState:
        """
        Aggregate multiple signal detections per frame to a single state.
        Strategy: RED overrides everything (safety-first).
        """
        states = [d.get("signal_state", "UNKNOWN") for d in signal_dets]
        if "RED" in states:
            return "RED"
        if "YELLOW" in states:
            return "YELLOW"
        if "GREEN" in states:
            return "GREEN"
        return "UNKNOWN"

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _crop(frame: np.ndarray, bbox: list) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _count_mask(hsv_crop: np.ndarray, lower, upper) -> int:
        mask = cv2.inRange(hsv_crop, np.array(lower), np.array(upper))
        return int(np.count_nonzero(mask))

    def _count_red(self, hsv_crop: np.ndarray) -> int:
        total = 0
        for (lo, hi) in RED_RANGES:
            total += self._count_mask(hsv_crop, lo, hi)
        return total

    def _analyse_crop(self, crop: np.ndarray) -> SignalState:
        h = crop.shape[0]
        top    = crop[: h // 3,          :]
        mid    = crop[h // 3: 2 * h // 3, :]
        bottom = crop[2 * h // 3:,        :]

        hsv_top    = cv2.cvtColor(top,    cv2.COLOR_BGR2HSV)
        hsv_mid    = cv2.cvtColor(mid,    cv2.COLOR_BGR2HSV)
        hsv_bottom = cv2.cvtColor(bottom, cv2.COLOR_BGR2HSV)

        red_px    = self._count_red(hsv_top)
        yellow_px = self._count_mask(hsv_mid,    *YELLOW_RANGE)
        green_px  = self._count_mask(hsv_bottom, *GREEN_RANGE)

        logger.debug(
            f"Signal pixels → RED:{red_px} YELLOW:{yellow_px} GREEN:{green_px}"
        )

        scores = {"RED": red_px, "YELLOW": yellow_px, "GREEN": green_px}
        best_state, best_count = max(scores.items(), key=lambda x: x[1])

        if best_count < MIN_LIT_PIXELS:
            return "UNKNOWN"
        return best_state

"""
detector.py
-----------
YOLOv8 object detector for traffic scene analysis.

Detects: vehicles (car, truck, bus, motorcycle, bicycle),
         pedestrians (person), and traffic lights.

Classes are filtered to COCO IDs relevant to traffic safety.
All detections are returned as a structured list of dicts
compatible with the DeepSORT tracker and Django ingest API.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from config.settings import MODEL_PATH, CONFIDENCE_THRESHOLD, IOU_THRESHOLD

logger = logging.getLogger(__name__)

# ── COCO class IDs relevant to traffic safety ─────────────────────────────
TRAFFIC_CLASSES: dict[int, str] = {
    0:  "person",
    1:  "bicycle",
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
    9:  "traffic_light",
}

# Category groupings for downstream logic
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
PEDESTRIAN_CLASSES = {"person"}


class YOLOv8Detector:
    """
    Wraps the Ultralytics YOLOv8 model for traffic scene inference.

    Args:
        model_path: Path to .pt weights file. Defaults to config MODEL_PATH.
        conf:       Detection confidence threshold.
        iou:        NMS IoU threshold.
        device:     'cpu', 'cuda', or None (auto-select).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf: float = CONFIDENCE_THRESHOLD,
        iou: float  = IOU_THRESHOLD,
        device: Optional[str] = None,
    ):
        weights = model_path or MODEL_PATH
        logger.info(f"Loading YOLOv8 model from: {weights}")
        self.model = YOLO(weights)
        self.conf  = conf
        self.iou   = iou
        self.device = device  # None → ultralytics auto-picks GPU/CPU

    # ── Public API ────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame.

        Returns a list of detection dicts:
        {
            "bbox":       [x1, y1, x2, y2],   # absolute pixel coords
            "confidence": float,
            "class_id":   int,
            "class_name": str,
            "category":   "vehicle" | "pedestrian" | "signal",
            "cx": float,  "cy": float,         # centroid
            "width": float, "height": float,
        }
        """
        try:
            results = self.model(
                frame,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
                device=self.device,
            )[0]
        except Exception as exc:
            logger.error(f"YOLOv8 inference failed: {exc}")
            return []

        detections: list[dict] = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in TRAFFIC_CLASSES:
                continue

            x1, y1, x2, y2 = map(float, box.xyxy[0])
            name = TRAFFIC_CLASSES[cls_id]
            detections.append({
                "bbox":       [x1, y1, x2, y2],
                "confidence": round(float(box.conf[0]), 4),
                "class_id":   cls_id,
                "class_name": name,
                "category":   self._category(name),
                "cx":         round((x1 + x2) / 2, 2),
                "cy":         round((y1 + y2) / 2, 2),
                "width":      round(x2 - x1, 2),
                "height":     round(y2 - y1, 2),
            })

        logger.debug(f"Detected {len(detections)} objects.")
        return detections

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[dict]]:
        """Batch inference for multiple frames (more GPU-efficient)."""
        if not frames:
            return []
        try:
            results = self.model(
                frames,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
                device=self.device,
            )
        except Exception as exc:
            logger.error(f"Batch inference failed: {exc}")
            return [[] for _ in frames]

        batch_detections = []
        for result in results:
            frame_dets = []
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in TRAFFIC_CLASSES:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                name = TRAFFIC_CLASSES[cls_id]
                frame_dets.append({
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": round(float(box.conf[0]), 4),
                    "class_id":   cls_id,
                    "class_name": name,
                    "category":   self._category(name),
                    "cx":         round((x1 + x2) / 2, 2),
                    "cy":         round((y1 + y2) / 2, 2),
                    "width":      round(x2 - x1, 2),
                    "height":     round(y2 - y1, 2),
                })
            batch_detections.append(frame_dets)
        return batch_detections

    def annotate_frame(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on a copy of the frame (for debugging)."""
        annotated = frame.copy()
        color_map = {
            "vehicle":    (0, 200, 0),
            "pedestrian": (255, 100, 0),
            "signal":     (0, 100, 255),
        }
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            color = color_map.get(det["category"], (200, 200, 200))
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return annotated

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _category(class_name: str) -> str:
        if class_name in VEHICLE_CLASSES:
            return "vehicle"
        if class_name in PEDESTRIAN_CLASSES:
            return "pedestrian"
        return "signal"

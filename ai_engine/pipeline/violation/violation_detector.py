"""
violation_detector.py
---------------------
Rule-based violation detection using tracked objects, signal state,
and camera geometry loaded from configuration.
"""

import base64
import json
import logging
from typing import Optional

import cv2
import numpy as np

from config.settings import CAMERA_ZONES_PATH
from pipeline.detection.plate_reader import PlateReader
from utils.geometry import movement_vector, point_in_polygon

logger = logging.getLogger(__name__)

try:
    with open(CAMERA_ZONES_PATH, "r", encoding="utf-8") as file_obj:
        CAMERA_CONFIG = json.load(file_obj)
except Exception as exc:
    logger.error("Failed to load camera_zones.json from %s: %s", CAMERA_ZONES_PATH, exc)
    CAMERA_CONFIG = {}


class ViolationDetector:
    """Evaluates tracked objects against situational rules to detect violations."""

    def __init__(self):
        self._history: dict[int, set[str]] = {}
        self._plate_history: dict[int, str] = {}
        self._best_vehicle_crops: dict[int, dict] = {}
        self.plate_reader = PlateReader()

    def detect(
        self,
        tracked: list[dict],
        signal_state: str,
        video_meta: dict,
        frame_idx: int,
        frame: Optional[np.ndarray] = None,
    ) -> list[dict]:
        camera_id = video_meta.get("camera_id", "cctv052")
        config = CAMERA_CONFIG.get(camera_id, {})
        if not config:
            return []

        violations: list[dict] = []
        stop_line = config.get("stop_line")
        zebra_zone = config.get("zebra_zone")
        speed_limit = float(config.get("speed_limit", 0) or 0)
        flow_direction = str(config.get("flow_direction", "")).upper()

        for obj in tracked:
            if obj.get("category") != "vehicle":
                continue

            track_id = obj["track_id"]
            cx, cy = obj["cx"], obj["cy"]
            speed = float(obj.get("estimated_speed", 0.0) or 0.0)
            self._update_best_crop(track_id, obj, frame)

            # 1) Red-light jumping
            if signal_state == "RED" and stop_line and point_in_polygon((cx, cy), stop_line):
                if not self._is_already_flagged(track_id, "RED_LIGHT"):
                    violations.append(
                        self._create_violation(
                            obj=obj,
                            v_type="RED_LIGHT",
                            severity="HIGH",
                            frame_idx=frame_idx,
                            meta=video_meta,
                            frame=frame,
                        )
                    )
                    self._mark_flagged(track_id, "RED_LIGHT")

            # 2) Overspeeding based on camera-specific limit
            if speed_limit > 0 and speed > speed_limit:
                severity = "HIGH" if speed > (speed_limit * 1.3) else "MEDIUM"
                if not self._is_already_flagged(track_id, "SPEEDING"):
                    violations.append(
                        self._create_violation(
                            obj=obj,
                            v_type="SPEEDING",
                            severity=severity,
                            frame_idx=frame_idx,
                            meta=video_meta,
                            frame=frame,
                        )
                    )
                    self._mark_flagged(track_id, "SPEEDING")

            # 3) Zebra obstruction
            if zebra_zone and point_in_polygon((cx, cy), zebra_zone) and speed < 2.0:
                if not self._is_already_flagged(track_id, "ZEBRA_OBSTRUCTION"):
                    violations.append(
                        self._create_violation(
                            obj=obj,
                            v_type="ZEBRA_OBSTRUCTION",
                            severity="MEDIUM",
                            frame_idx=frame_idx,
                            meta=video_meta,
                            frame=frame,
                        )
                    )
                    self._mark_flagged(track_id, "ZEBRA_OBSTRUCTION")

            # 4) Wrong-way motion from trajectory direction
            trajectory = obj.get("trajectory", [])
            if len(trajectory) >= 2 and flow_direction:
                dx, dy = movement_vector(trajectory)
                wrong_way = False
                if flow_direction == "UP" and dy > 0:
                    wrong_way = True
                elif flow_direction == "DOWN" and dy < 0:
                    wrong_way = True
                elif flow_direction == "LEFT" and dx > 0:
                    wrong_way = True
                elif flow_direction == "RIGHT" and dx < 0:
                    wrong_way = True

                if wrong_way and not self._is_already_flagged(track_id, "WRONG_WAY"):
                    violations.append(
                        self._create_violation(
                            obj=obj,
                            v_type="WRONG_WAY",
                            severity="HIGH",
                            frame_idx=frame_idx,
                            meta=video_meta,
                            frame=frame,
                        )
                    )
                    self._mark_flagged(track_id, "WRONG_WAY")

        return violations

    def _create_violation(
        self,
        obj: dict,
        v_type: str,
        severity: str,
        frame_idx: int,
        meta: dict,
        frame: Optional[np.ndarray] = None,
    ) -> dict:
        plate = "UNKNOWN"
        evidence_image_b64 = None

        if frame is not None:
            x1, y1, x2, y2 = [int(v) for v in obj["bbox"]]
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
                plate = self._resolve_plate(track_id=obj["track_id"], current_crop=crop)
                evidence_image_b64 = self._encode_evidence(
                    frame=frame,
                    bbox=(x1, y1, x2, y2),
                    track_id=obj["track_id"],
                    violation_type=v_type,
                    severity=severity,
                    meta=meta,
                    frame_idx=frame_idx,
                )

        return {
            "violation_type": v_type,
            "track_id": obj["track_id"],
            "vehicle_plate": plate,
            "object_class": obj["class_name"],
            "bbox": obj["bbox"],
            "confidence": obj["confidence"],
            "frame_index": frame_idx,
            "timestamp_sec": round(frame_idx / meta.get("fps", 25.0), 3),
            "video_timestamp": meta.get("timestamp"),
            "severity": severity,
            "camera_id": meta.get("camera_id"),
            "video_filename": meta.get("filename"),
            "evidence_image_base64": evidence_image_b64,
        }

    def _update_best_crop(self, track_id: int, obj: dict, frame: Optional[np.ndarray]):
        if frame is None or frame.size == 0:
            return

        x1, y1, x2, y2 = [int(v) for v in obj.get("bbox", [0, 0, 0, 0])]
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(0, min(x2, frame_w))
        y2 = max(0, min(y2, frame_h))
        if x2 <= x1 or y2 <= y1:
            return

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return

        area = (x2 - x1) * (y2 - y1)
        current_best = self._best_vehicle_crops.get(track_id)
        if current_best is None or area > current_best["area"]:
            self._best_vehicle_crops[track_id] = {"area": area, "crop": crop.copy()}

    def _resolve_plate(self, track_id: int, current_crop: np.ndarray) -> str:
        cached_plate = self._plate_history.get(track_id)
        if cached_plate and cached_plate != "UNKNOWN":
            return cached_plate

        candidate_crops = []
        best_entry = self._best_vehicle_crops.get(track_id)
        if best_entry and best_entry.get("crop") is not None:
            candidate_crops.append(best_entry["crop"])
        if current_crop is not None and current_crop.size:
            candidate_crops.append(current_crop)

        for crop in candidate_crops:
            plate = self.plate_reader.read(crop, track_id=track_id)
            if plate != "UNKNOWN":
                self._plate_history[track_id] = plate
                return plate

        return "UNKNOWN"

    @staticmethod
    def _encode_evidence(
        frame: np.ndarray | None,
        bbox: tuple[int, int, int, int],
        track_id: int,
        violation_type: str,
        severity: str,
        meta: dict,
        frame_idx: int,
    ) -> str | None:
        if frame is None or frame.size == 0:
            return None

        annotated = frame.copy()
        frame_h, frame_w = annotated.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = max(int((x2 - x1) * 0.35), 30)
        pad_y = max(int((y2 - y1) * 0.35), 30)
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(frame_w, x2 + pad_x)
        crop_y2 = min(frame_h, y2 + pad_y)
        crop = annotated[crop_y1:crop_y2, crop_x1:crop_x2].copy()

        camera_id = meta.get("camera_id", "cctv052")
        config = CAMERA_CONFIG.get(camera_id, {})

        stop_line = config.get("stop_line")
        zebra_zone = config.get("zebra_zone")
        if stop_line:
            cv2.polylines(
                annotated,
                [np.array(stop_line, dtype=np.int32)],
                isClosed=True,
                color=(0, 0, 255),
                thickness=2,
            )
        if zebra_zone:
            cv2.polylines(
                annotated,
                [np.array(zebra_zone, dtype=np.int32)],
                isClosed=True,
                color=(0, 255, 255),
                thickness=2,
            )

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 40, 255), 3)
        label = f"{violation_type} | Track {track_id} | {severity}"
        cv2.rectangle(
            annotated,
            (x1, max(0, y1 - 32)),
            (min(frame_w - 1, x1 + 340), y1),
            (15, 23, 42),
            thickness=-1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 8, max(18, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        timestamp_sec = round(frame_idx / float(meta.get("fps", 25.0) or 25.0), 2)
        footer = f"Camera {camera_id} | Frame {frame_idx} | T+{timestamp_sec}s"
        cv2.putText(
            annotated,
            footer,
            (16, max(30, frame_h - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        canvas_h = max(frame_h, 520)
        side_w = max(int(frame_w * 0.55), 360)
        canvas = np.zeros((canvas_h, frame_w + side_w, 3), dtype=np.uint8)
        canvas[:, :] = (8, 12, 20)
        canvas[:frame_h, :frame_w] = annotated

        if crop.size:
            target_w = side_w - 32
            target_h = canvas_h - 110
            scale = min(target_w / crop.shape[1], target_h / crop.shape[0])
            resized_crop = cv2.resize(
                crop,
                (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
            )
            offset_x = frame_w + 16 + max(0, (target_w - resized_crop.shape[1]) // 2)
            offset_y = 68 + max(0, (target_h - resized_crop.shape[0]) // 2)
            canvas[offset_y:offset_y + resized_crop.shape[0], offset_x:offset_x + resized_crop.shape[1]] = resized_crop
            cv2.rectangle(
                canvas,
                (offset_x - 2, offset_y - 2),
                (offset_x + resized_crop.shape[1] + 2, offset_y + resized_crop.shape[0] + 2),
                (255, 255, 255),
                2,
            )

        right_x = frame_w + 16
        cv2.putText(
            canvas,
            "Violation Evidence",
            (right_x, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Zoomed vehicle region",
            (right_x, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 190, 205),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Type: {violation_type}",
            (right_x, canvas_h - 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Severity: {severity}",
            (right_x, canvas_h - 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Track: {track_id}",
            (right_x, canvas_h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        success, encoded = cv2.imencode(".png", canvas)
        if not success:
            return None
        return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"

    def _is_already_flagged(self, track_id: int, violation_type: str) -> bool:
        return violation_type in self._history.get(track_id, set())

    def _mark_flagged(self, track_id: int, violation_type: str):
        self._history.setdefault(track_id, set()).add(violation_type)

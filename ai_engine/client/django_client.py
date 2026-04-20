"""
django_client.py
----------------
REST API client for communicating with the Django backend.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from config.settings import AUTH_TOKEN, DJANGO_API_KEY, DJANGO_BASE_URL

logger = logging.getLogger("DjangoClient")


class DjangoClient:
    """Handles posting telemetry and events into the Django database."""

    def __init__(self):
        self.base_url = DJANGO_BASE_URL.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if DJANGO_API_KEY:
            self.headers["X-API-Key"] = DJANGO_API_KEY
        if AUTH_TOKEN:
            self.headers["Authorization"] = f"Bearer {AUTH_TOKEN}"

    def register_video_feed(self, meta: dict[str, Any]):
        url = f"{self.base_url}/api/v1/video-feeds/"
        payload = {
            "name": meta["filename"],
            "camera_id": meta.get("camera_id", "cctv_01"),
            "file_path": meta["path"],
            "fps": meta["fps"],
            "recorded_at": meta.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            response.raise_for_status()
            logger.info("Video source registered: %s", meta["filename"])
        except Exception as exc:
            logger.error("Failed to register video feed: %s", exc)

    def post_frame_stats(self, frame_idx: int, tracked_objs: list[Any], meta: dict[str, Any]):
        """Posts frame-level pedestrian density from real tracked objects."""
        url = f"{self.base_url}/api/v1/pedestrian-density/"
        pedestrian_count = sum(1 for obj in tracked_objs if obj.get("category") == "pedestrian")
        payload = {
            "video_source": meta["filename"],
            "count": pedestrian_count,
            "frame_index": frame_idx,
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            if response.status_code >= 400:
                logger.warning("Pedestrian density rejected (%s): %s", response.status_code, response.text)
        except Exception as exc:
            logger.warning("Failed to post frame stats: %s", exc)

    def post_violation(self, violation: dict[str, Any]):
        url = f"{self.base_url}/api/v1/violations/"
        timestamp = self._resolve_event_timestamp(
            violation.get("video_timestamp"),
            violation.get("timestamp_sec", 0),
        )
        payload = {
            "video_source": violation["video_filename"],
            "violation_type": violation["violation_type"],
            "severity": violation["severity"],
            "track_id": violation["track_id"],
            "timestamp": timestamp,
            "frame_index": violation["frame_index"],
            "vehicle_plate": violation.get("vehicle_plate", "UNKNOWN"),
        }
        if violation.get("evidence_image_base64"):
            payload["evidence_image_base64"] = violation["evidence_image_base64"]

        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            if response.status_code == 201:
                logger.info("Violation stored: %s (track=%s)", violation["violation_type"], violation["track_id"])
            else:
                logger.error("Backend rejected violation (%s): %s", response.status_code, response.text)
        except Exception as exc:
            logger.error("Failed to post violation: %s", exc)

    def post_near_miss(self, near_miss: dict[str, Any]):
        url = f"{self.base_url}/api/v1/near-miss/"
        timestamp = self._resolve_event_timestamp(
            near_miss.get("video_timestamp"),
            near_miss.get("timestamp_sec", 0),
        )
        payload = {
            "video_source": near_miss["video_filename"],
            "track_id_1": near_miss["track_id_a"],
            "track_id_2": near_miss["track_id_b"],
            "class_1": near_miss["class_a"],
            "class_2": near_miss["class_b"],
            "iou": near_miss["iou_score"],
            "timestamp": timestamp,
            "frame_index": near_miss["frame_index"],
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            if response.status_code == 201:
                logger.info(
                    "Near-miss stored for tracks %s and %s",
                    near_miss["track_id_a"],
                    near_miss["track_id_b"],
                )
            else:
                logger.error("Backend rejected near-miss (%s): %s", response.status_code, response.text)
        except Exception as exc:
            logger.error("Failed to post near-miss: %s", exc)

    def post_heatmap(self, data: list[dict[str, Any]], meta: dict[str, Any]):
        url = f"{self.base_url}/api/v1/heatmap/"
        payload = {
            "video_source": meta["filename"],
            "heatmap_json": data,
            "event_type": "TRAFFIC_DENSITY",
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            if response.status_code >= 400:
                logger.warning("Heatmap rejected (%s): %s", response.status_code, response.text)
        except Exception as exc:
            logger.warning("Failed to post heatmap: %s", exc)

    def post_warning(self, warning: dict[str, Any]):
        url = f"{self.base_url}/api/v1/behaviour-warnings/"
        timestamp = self._resolve_event_timestamp(
            warning.get("video_timestamp"),
            warning.get("timestamp_sec", 0),
        )
        payload = {
            "video_source": warning["video_filename"],
            "warning_type": warning["warning_type"],
            "severity": warning.get("severity", "MEDIUM"),
            "message": warning.get("message", ""),
            "track_id": warning["track_id"],
            "frame_index": warning.get("frame_index", 0),
            "timestamp": timestamp,
        }
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=10)
            if response.status_code == 201:
                logger.info("Behaviour warning stored: %s (track=%s)", warning["warning_type"], warning["track_id"])
            else:
                logger.warning("Backend rejected warning (%s): %s", response.status_code, response.text)
        except Exception as exc:
            logger.warning("Failed to post warning: %s", exc)

    @staticmethod
    def _resolve_event_timestamp(base_timestamp: str | None, seconds_offset: float | int) -> str:
        base_dt = DjangoClient._parse_iso_timestamp(base_timestamp)
        try:
            offset = float(seconds_offset)
        except (TypeError, ValueError):
            offset = 0.0
        return (base_dt + timedelta(seconds=offset)).isoformat()

    @staticmethod
    def _parse_iso_timestamp(value: str | None) -> datetime:
        if not value:
            return datetime.now(timezone.utc)

        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"

        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return datetime.now(timezone.utc)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

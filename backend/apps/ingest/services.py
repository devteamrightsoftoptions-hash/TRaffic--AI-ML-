from __future__ import annotations

import base64
import binascii
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone as dt_timezone
from pathlib import Path

from django.core.files.base import ContentFile
from django.db import close_old_connections
from django.utils import timezone

from apps.analytics.models import BehaviourWarning, PedestrianDensity, SignalAdjustment, TrafficSnapshot
from apps.heatmaps.models import TrafficHeatmap
from apps.ingest.models import UploadedVideoJob
from apps.near_miss.models import NearMiss
from apps.video_feeds.models import VideoFeed
from apps.violations.models import Violation


ROOT_DIR = Path(__file__).resolve().parents[3]
AI_ENGINE_DIR = ROOT_DIR / "ai_engine"


def _ensure_ai_engine_path():
    ai_engine_str = str(AI_ENGINE_DIR)
    if ai_engine_str not in sys.path:
        sys.path.insert(0, ai_engine_str)


def _unique_feed_name(base_name: str) -> str:
    candidate = base_name.strip() or f"uploaded-feed-{uuid.uuid4().hex[:8]}"
    suffix = 1
    while VideoFeed.objects.filter(name=candidate).exists():
        suffix += 1
        candidate = f"{base_name}-{suffix}"
    return candidate


def _save_violation_evidence(violation: Violation, evidence_base64: str | None):
    if not evidence_base64:
        return

    try:
        payload = evidence_base64
        extension = "jpg"
        if "," in payload:
            header, payload = payload.split(",", 1)
            if "image/png" in header:
                extension = "png"
            elif "image/webp" in header:
                extension = "webp"
        binary_data = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        return

    file_name = f"violation_{violation.id}_{uuid.uuid4().hex[:8]}.{extension}"
    violation.evidence_image.save(file_name, ContentFile(binary_data), save=True)


def _target_signal_duration(pedestrian_count: int) -> int:
    if pedestrian_count >= 30:
        return 75
    if pedestrian_count >= 20:
        return 60
    if pedestrian_count >= 10:
        return 45
    return 30


def _coerce_datetime(raw_value):
    if raw_value is None:
        return timezone.now()
    if isinstance(raw_value, datetime):
        return raw_value

    text = str(raw_value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return timezone.now()
    if timezone.is_naive(parsed):
        parsed = timezone.make_aware(parsed, dt_timezone.utc)
    return parsed


def _frame_timestamp(meta: dict, frame_idx: int):
    base_timestamp = _coerce_datetime(meta.get("timestamp"))
    fps = float(meta.get("fps", 25.0) or 25.0)
    return base_timestamp + timedelta(seconds=(frame_idx / fps))


def _apply_signal_adjustment(video_feed: VideoFeed, pedestrian_count: int):
    last_adj = SignalAdjustment.objects.filter(video_source=video_feed).order_by("-timestamp").first()
    previous_duration = last_adj.new_duration if last_adj else 30
    target_duration = _target_signal_duration(pedestrian_count)
    if target_duration == previous_duration:
        return None

    return SignalAdjustment.objects.create(
        video_source=video_feed,
        previous_duration=previous_duration,
        new_duration=target_duration,
        reason=(
            f"Pedestrian count {pedestrian_count} adjusted crossing duration "
            f"from {previous_duration}s to {target_duration}s"
        ),
    )


def _normalize_signal_state(raw_value):
    state = str(raw_value or "").strip().upper()
    if state in {"RED", "GREEN", "YELLOW"}:
        return state
    return "UNKNOWN"


def _create_behaviour_warnings(behaviour_metrics: list[dict], tracked: list[dict], frame_idx: int, meta: dict) -> list[dict]:
    warnings: list[dict] = []

    for metric in behaviour_metrics:
        track_id = int(metric.get("track_id", -1))
        if track_id < 0:
            continue

        speed = float(metric.get("current_speed", 0.0) or 0.0)
        speed_limit = float(metric.get("speed_limit", 0.0) or 0.0)
        overspeed_ratio = float(metric.get("overspeed_ratio", 0.0) or 0.0)

        if speed_limit > 0 and overspeed_ratio >= 0.95:
            warnings.append(
                {
                    "warning_type": "OVERSPEED_RISK",
                    "severity": "HIGH" if overspeed_ratio >= 1.3 else "MEDIUM",
                    "message": f"Track {track_id} moving at {speed:.1f} km/h (limit {speed_limit:.1f} km/h).",
                    "track_id": track_id,
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / meta.get("fps", 25.0), 3),
                    "video_timestamp": meta.get("timestamp"),
                }
            )

        if metric.get("is_sudden_brake"):
            speed_drop = float(metric.get("speed_drop", 0.0) or 0.0)
            warnings.append(
                {
                    "warning_type": "HARD_BRAKE",
                    "severity": "CRITICAL" if speed_drop >= 25 else "HIGH",
                    "message": f"Track {track_id} sudden braking detected ({speed_drop:.1f} km/h drop).",
                    "track_id": track_id,
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / meta.get("fps", 25.0), 3),
                    "video_timestamp": meta.get("timestamp"),
                }
            )

    vehicles = [obj for obj in tracked if obj.get("category") == "vehicle"]
    pedestrians = [obj for obj in tracked if obj.get("category") == "pedestrian"]
    for vehicle in vehicles:
        vehicle_speed = float(vehicle.get("estimated_speed", 0.0) or 0.0)
        if vehicle_speed < 8.0:
            continue

        vx, vy = float(vehicle.get("cx", 0.0) or 0.0), float(vehicle.get("cy", 0.0) or 0.0)
        min_dist = None
        for ped in pedestrians:
            px, py = float(ped.get("cx", 0.0) or 0.0), float(ped.get("cy", 0.0) or 0.0)
            dist = ((vx - px) ** 2 + (vy - py) ** 2) ** 0.5
            min_dist = dist if min_dist is None else min(min_dist, dist)

        if min_dist is None or min_dist >= 120:
            continue

        warnings.append(
            {
                "warning_type": "PEDESTRIAN_PROXIMITY",
                "severity": "CRITICAL" if min_dist < 60 and vehicle_speed >= 20 else "HIGH",
                "message": (
                    f"Vehicle track {int(vehicle.get('track_id', 0))} is {min_dist:.1f}px from a "
                    f"pedestrian at {vehicle_speed:.1f} km/h."
                ),
                "track_id": int(vehicle.get("track_id", 0)),
                "frame_index": frame_idx,
                "timestamp_sec": round(frame_idx / meta.get("fps", 25.0), 3),
                "video_timestamp": meta.get("timestamp"),
            }
        )

    return warnings


def start_uploaded_video_job(job_id: int):
    worker = threading.Thread(target=process_uploaded_video_job, args=(job_id,), daemon=True)
    worker.start()
    return worker


def process_uploaded_video_job(job_id: int):
    close_old_connections()
    job = UploadedVideoJob.objects.select_related("submitted_by").get(pk=job_id)
    job.status = "PROCESSING"
    job.started_at = timezone.now()
    job.completed_at = None
    job.error_message = ""
    job.processing_log = ""
    job.save(
        update_fields=[
            "status",
            "started_at",
            "completed_at",
            "error_message",
            "processing_log",
            "updated_at",
        ]
    )

    log_lines: list[str] = []
    started = time.perf_counter()

    try:
        _ensure_ai_engine_path()
        from pipeline.behaviour.behaviour_analyser import BehaviourAnalyser
        from pipeline.detection.detector import YOLOv8Detector
        from pipeline.detection.signal_detector import SignalDetector
        from pipeline.heatmap.heatmap_builder import HeatmapBuilder
        from pipeline.tracking.tracker import DeepSORTTracker
        from pipeline.video_reader import VideoReader
        from pipeline.violation.near_miss_detector import NearMissDetector
        from pipeline.violation.violation_detector import ViolationDetector

        reader = VideoReader(job.uploaded_file.path)
        meta = reader.get_metadata()
        meta["path"] = job.uploaded_file.path
        meta["filename"] = Path(job.uploaded_file.name).name
        if job.camera_id:
            meta["camera_id"] = job.camera_id

        base_feed_name = Path(job.display_name or meta["filename"]).stem
        video_feed = VideoFeed.objects.create(
            name=_unique_feed_name(base_feed_name),
            camera_id=meta.get("camera_id", "cctv_gen"),
            file_path=job.uploaded_file.path,
            fps=meta.get("fps", 25.0),
            recorded_at=_coerce_datetime(meta.get("timestamp")),
        )
        job.video_source = video_feed
        job.frame_count = int(meta.get("frame_count", 0) or 0)
        job.fps = float(meta.get("fps", 0.0) or 0.0)
        job.save(update_fields=["video_source", "frame_count", "fps", "updated_at"])

        detector = YOLOv8Detector()
        signal_detector = SignalDetector()
        tracker = DeepSORTTracker()
        violation_detector = ViolationDetector()
        near_miss_detector = NearMissDetector()
        behaviour_analyser = BehaviourAnalyser()
        heatmap_builder = HeatmapBuilder()

        plate_reader = getattr(violation_detector, "plate_reader", None)
        if getattr(plate_reader, "backend", "") == "easyocr":
            log_lines.append("EasyOCR is active for plate recognition.")
        elif getattr(plate_reader, "backend", "") == "tesseract":
            easyocr_error = getattr(plate_reader, "_easyocr_error", None)
            log_lines.append(
                "EasyOCR is unavailable in the current Django interpreter. Using the local Tesseract OCR fallback for plate recognition."
            )
            if easyocr_error:
                log_lines.append(f"EasyOCR initialization detail: {easyocr_error}")
        elif getattr(plate_reader, "available", True) is False:
            log_lines.append(
                "No OCR engine is available. Plate recognition is unavailable, so detected violations will keep plate as UNKNOWN."
            )

        violation_count = 0
        near_miss_count = 0
        warning_count = 0

        for frame_bgr, idx in reader:
            raw_dets = detector.detect(frame_bgr)
            signal_dets = signal_detector.classify_all(frame_bgr, raw_dets)
            signal_state = signal_detector.dominant_state(signal_dets)
            tracked = tracker.update(raw_dets, frame_bgr)

            behaviour_metrics = behaviour_analyser.analyse(tracked, meta)
            speed_by_track = {
                metric["track_id"]: metric["current_speed"]
                for metric in behaviour_metrics
            }
            for obj in tracked:
                obj["estimated_speed"] = speed_by_track.get(obj["track_id"], 0.0)

            violations = violation_detector.detect(tracked, signal_state, meta, idx, frame_bgr)
            near_misses = near_miss_detector.check(tracked, idx, meta)
            warnings = _create_behaviour_warnings(behaviour_metrics, tracked, idx, meta)
            heatmap_builder.update(tracked)

            vehicle_count = sum(1 for obj in tracked if obj.get("category") == "vehicle")
            pedestrian_count = sum(1 for obj in tracked if obj.get("category") == "pedestrian")
            if idx % 25 == 0:
                frame_timestamp = _frame_timestamp(meta, idx)
                TrafficSnapshot.objects.create(
                    video_source=video_feed,
                    frame_index=idx,
                    timestamp=frame_timestamp,
                    vehicle_count=vehicle_count,
                    pedestrian_count=pedestrian_count,
                    active_violations=len(violations),
                    signal_state=_normalize_signal_state(signal_state),
                )
            if idx % 50 == 0:
                PedestrianDensity.objects.create(
                    video_source=video_feed,
                    count=pedestrian_count,
                    frame_index=idx,
                )
                _apply_signal_adjustment(video_feed, pedestrian_count)

            for violation in violations:
                instance = Violation.objects.create(
                    video_source=video_feed,
                    violation_type=violation["violation_type"],
                    severity=violation["severity"],
                    track_id=violation["track_id"],
                    timestamp=_coerce_datetime(violation["video_timestamp"]),
                    frame_index=violation["frame_index"],
                    vehicle_plate=violation.get("vehicle_plate") or "UNKNOWN",
                    detection_confidence=violation.get("confidence"),
                    review_status="PENDING_REVIEW",
                    processed=False,
                )
                _save_violation_evidence(instance, violation.get("evidence_image_base64"))
                violation_count += 1

            for near_miss in near_misses:
                NearMiss.objects.create(
                    video_source=video_feed,
                    track_id_1=near_miss["track_id_a"],
                    track_id_2=near_miss["track_id_b"],
                    class_1=near_miss["class_a"],
                    class_2=near_miss["class_b"],
                    iou=near_miss["iou_score"],
                    timestamp=_coerce_datetime(near_miss["video_timestamp"]),
                    frame_index=near_miss["frame_index"],
                )
                near_miss_count += 1

            for warning in warnings:
                BehaviourWarning.objects.create(
                    video_source=video_feed,
                    warning_type=warning["warning_type"],
                    severity=warning["severity"],
                    message=warning["message"],
                    track_id=warning["track_id"],
                    frame_index=warning["frame_index"],
                    timestamp=_coerce_datetime(warning["video_timestamp"]),
                )
                warning_count += 1

        heatmap_data = heatmap_builder.export()
        if heatmap_data:
            TrafficHeatmap.objects.create(
                video_source=video_feed,
                heatmap_json=heatmap_data,
                event_type="TRAFFIC_DENSITY",
            )

        elapsed = max(time.perf_counter() - started, 0.001)
        job.status = "COMPLETED"
        job.detected_violations = violation_count
        job.detected_near_misses = near_miss_count
        job.detected_warnings = warning_count
        job.average_processing_fps = round((job.frame_count or 0) / elapsed, 2)
        job.completed_at = timezone.now()
        log_lines.append(
            f"Processed {job.frame_count} frames. Violations={violation_count}, "
            f"NearMisses={near_miss_count}, Warnings={warning_count}."
        )
    except Exception as exc:
        job.status = "FAILED"
        job.error_message = str(exc)
        log_lines.append(f"Processing failed: {exc}")
    finally:
        job.processing_log = "\n".join(log_lines).strip()
        job.save(
            update_fields=[
                "status",
                "detected_violations",
                "detected_near_misses",
                "detected_warnings",
                "average_processing_fps",
                "completed_at",
                "error_message",
                "processing_log",
                "updated_at",
            ]
        )
        close_old_connections()

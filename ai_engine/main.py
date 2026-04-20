"""
main.py
-------
Main entry point for the AI / ML System of the Intelligent Smart Traffic Safety System.

This script coordinates the full video processing pipeline:
  1. Load video files from dataset/video/
  2. Parse temporal metadata from filenames
  3. Run YOLO detection (vehicle, pedestrian, signal)
  4. Classify traffic-signal state
  5. Track objects over time (DeepSORT)
  6. Detect violations and near-miss events
  7. Push structured events to Django REST API
"""

import logging
import sys
from pathlib import Path

from tqdm import tqdm

from client.django_client import DjangoClient
from config.settings import VIDEO_DIR
from pipeline.behaviour.behaviour_analyser import BehaviourAnalyser
from pipeline.detection.detector import YOLOv8Detector
from pipeline.detection.signal_detector import SignalDetector
from pipeline.heatmap.heatmap_builder import HeatmapBuilder
from pipeline.tracking.tracker import DeepSORTTracker
from pipeline.video_reader import VideoReader
from pipeline.violation.near_miss_detector import NearMissDetector
from pipeline.violation.violation_detector import ViolationDetector


# Logging Setup
log_path = Path("logs") / "ai_engine" / "pipeline.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(log_path)),
    ],
)
logger = logging.getLogger("TrafficAI")


class VideoProcessor:
    """Main pipeline orchestrator."""

    def __init__(self):
        self.detector = YOLOv8Detector()
        self.signal_detector = SignalDetector()
        self.tracker = DeepSORTTracker()
        self.vld = ViolationDetector()
        self.nmd = NearMissDetector()
        self.behaviour_analyser = BehaviourAnalyser()
        self.heatmap_builder = HeatmapBuilder()
        self.client = DjangoClient()
        self.warning_cooldown_frames = 50
        self._warning_last_frame: dict[tuple[str, int], int] = {}

    def run_all(self):
        """Processes all .avi files in the dataset folder."""
        video_paths = sorted(Path(VIDEO_DIR).glob("*.avi"))
        if not video_paths:
            logger.error("No .avi files found in %s", VIDEO_DIR)
            return

        logger.info("Found %d videos to process.", len(video_paths))
        for path in video_paths:
            self._process_video(str(path))

    def _process_video(self, path: str):
        """Processes a single video clip."""
        reader = None
        pbar = None
        try:
            reader = VideoReader(path)
            meta = reader.get_metadata()
            logger.info("Starting processing: %s", meta["filename"])

            # Register feed metadata in backend before frame processing starts.
            self.client.register_video_feed(meta)

            pbar = tqdm(total=meta["frame_count"], desc=meta["filename"])
            for frame_bgr, idx in reader:
                # 1. Detection
                raw_dets = self.detector.detect(frame_bgr)

                # 2. Signal-state classification (real inference only, no simulation fallback)
                sig_dets = self.signal_detector.classify_all(frame_bgr, raw_dets)
                signal_state = self.signal_detector.dominant_state(sig_dets)

                # 3. Tracking
                tracked = self.tracker.update(raw_dets, frame_bgr)

                # 4. Behaviour metrics
                behaviour_metrics = self.behaviour_analyser.analyse(tracked, meta)
                speed_by_track = {
                    metric["track_id"]: metric["current_speed"]
                    for metric in behaviour_metrics
                }
                for obj in tracked:
                    obj["estimated_speed"] = speed_by_track.get(obj["track_id"], 0.0)

                # 5. Violations
                violations = self.vld.detect(tracked, signal_state, meta, idx, frame_bgr)

                # 6. Near misses
                near_misses = self.nmd.check(tracked, idx, meta)

                # 7. Behaviour warnings
                warnings = self._build_behaviour_warnings(behaviour_metrics, tracked, idx, meta)

                # 8. Heatmap aggregation
                self.heatmap_builder.update(tracked)

                # 9. Backend posting
                if idx % 50 == 0:
                    self.client.post_frame_stats(idx, tracked, meta)

                for violation in violations:
                    logger.info("VIOLATION DETECTED: %s", violation["violation_type"])
                    self.client.post_violation(violation)

                for near_miss in near_misses:
                    logger.info("NEAR MISS DETECTED: iou=%s", near_miss["iou_score"])
                    self.client.post_near_miss(near_miss)

                for warning in warnings:
                    logger.info(
                        "BEHAVIOUR WARNING: %s (track=%s)",
                        warning["warning_type"],
                        warning["track_id"],
                    )
                    self.client.post_warning(warning)

                pbar.update(1)

            heatmap_data = self.heatmap_builder.export()
            self.client.post_heatmap(heatmap_data, meta)
            logger.info("Completed processing: %s", meta["filename"])

        except Exception as exc:
            logger.exception("Error processing video %s: %s", path, exc)
        finally:
            if pbar is not None:
                pbar.close()
            if reader:
                reader.release()

    def _build_behaviour_warnings(
        self,
        behaviour_metrics: list[dict],
        tracked: list[dict],
        frame_idx: int,
        meta: dict,
    ) -> list[dict]:
        warnings: list[dict] = []

        for metric in behaviour_metrics:
            track_id = int(metric.get("track_id", -1))
            if track_id < 0:
                continue

            speed = float(metric.get("current_speed", 0.0) or 0.0)
            speed_limit = float(metric.get("speed_limit", 0.0) or 0.0)
            overspeed_ratio = float(metric.get("overspeed_ratio", 0.0) or 0.0)

            if speed_limit > 0 and overspeed_ratio >= 0.95:
                severity = "HIGH" if overspeed_ratio >= 1.3 else "MEDIUM"
                message = f"Track {track_id} moving at {speed:.1f} km/h (limit {speed_limit:.1f} km/h)."
                warning = self._create_warning(
                    warning_type="OVERSPEED_RISK",
                    severity=severity,
                    message=message,
                    track_id=track_id,
                    frame_idx=frame_idx,
                    meta=meta,
                )
                if warning:
                    warnings.append(warning)

            if metric.get("is_sudden_brake"):
                speed_drop = float(metric.get("speed_drop", 0.0) or 0.0)
                severity = "CRITICAL" if speed_drop >= 25 else "HIGH"
                message = f"Track {track_id} sudden braking detected ({speed_drop:.1f} km/h drop)."
                warning = self._create_warning(
                    warning_type="HARD_BRAKE",
                    severity=severity,
                    message=message,
                    track_id=track_id,
                    frame_idx=frame_idx,
                    meta=meta,
                )
                if warning:
                    warnings.append(warning)

        vehicles = [obj for obj in tracked if obj.get("category") == "vehicle"]
        pedestrians = [obj for obj in tracked if obj.get("category") == "pedestrian"]
        for vehicle in vehicles:
            v_track = int(vehicle.get("track_id", -1))
            if v_track < 0:
                continue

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

            severity = "CRITICAL" if min_dist < 60 and vehicle_speed >= 20 else "HIGH"
            message = f"Vehicle track {v_track} is {min_dist:.1f}px from a pedestrian at {vehicle_speed:.1f} km/h."
            warning = self._create_warning(
                warning_type="PEDESTRIAN_PROXIMITY",
                severity=severity,
                message=message,
                track_id=v_track,
                frame_idx=frame_idx,
                meta=meta,
            )
            if warning:
                warnings.append(warning)

        return warnings

    def _create_warning(
        self,
        warning_type: str,
        severity: str,
        message: str,
        track_id: int,
        frame_idx: int,
        meta: dict,
    ) -> dict | None:
        key = (warning_type, track_id)
        last_frame = self._warning_last_frame.get(key)
        if last_frame is not None and (frame_idx - last_frame) < self.warning_cooldown_frames:
            return None

        self._warning_last_frame[key] = frame_idx
        return {
            "warning_type": warning_type,
            "severity": severity,
            "message": message,
            "track_id": track_id,
            "frame_index": frame_idx,
            "timestamp_sec": round(frame_idx / meta.get("fps", 25.0), 3),
            "video_timestamp": meta.get("timestamp"),
            "video_filename": meta.get("filename"),
        }


if __name__ == "__main__":
    processor = VideoProcessor()
    processor.run_all()

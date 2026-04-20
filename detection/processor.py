"""
Main video processing pipeline.
Processes uploaded video, runs detection, saves violations to DB.
"""
import cv2
import json
import logging
import os
import time
import traceback
import uuid
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from .detector import TrafficDetector
from .plate_reader import detect_plate_with_confidence as _ocr_plate_with_conf
from .plate_reader import is_available as plate_reader_available
from .violation_logic import ViolationDetector


logger = logging.getLogger(__name__)


def _preview_dir():
    directory = Path(settings.MEDIA_ROOT) / 'previews'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_preview_image_path(upload_id):
    return _preview_dir() / f'preview_{upload_id}.jpg'


def get_preview_state_path(upload_id):
    return _preview_dir() / f'preview_{upload_id}.json'


def get_preview_image_url(upload_id):
    return f"{settings.MEDIA_URL}previews/preview_{upload_id}.jpg"


def load_preview_state(upload_id):
    state_path = get_preview_state_path(upload_id)
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}


def save_preview_state(upload_id, payload):
    state_path = get_preview_state_path(upload_id)
    serialized = json.dumps(payload)
    last_error = None
    for _ in range(3):
        try:
            with open(state_path, 'w', encoding='utf-8') as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.05)
    if last_error:
        raise last_error


def _bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _crop_from_bbox(frame, bbox):
    if frame is None or bbox is None:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
    except (TypeError, ValueError):
        return None
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, min(frame_w, x1))
    x2 = max(0, min(frame_w, x2))
    y1 = max(0, min(frame_h, y1))
    y2 = max(0, min(frame_h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _translate_child_bbox(parent_bbox, child_bbox):
    if not parent_bbox or not child_bbox:
        return None
    try:
        px1, py1, _, _ = [int(round(float(value))) for value in parent_bbox]
        cx1, cy1, cx2, cy2 = [int(round(float(value))) for value in child_bbox]
    except (TypeError, ValueError):
        return None
    return px1 + cx1, py1 + cy1, px1 + cx2, py1 + cy2



# OCR confidence-level multipliers for temporal voting
_CONF_WEIGHT = {'high': 2.0, 'medium': 1.0, 'low': 0.4}


def _register_plate_candidate(track_plate_votes, track_id, plate_number, weight, ocr_confidence='medium'):
    """
    Register a plate candidate for a tracked vehicle.

    weight          — vehicle detection confidence (0–1)
    ocr_confidence  — 'high' | 'medium' | 'low' from the OCR ensemble
    """
    votes = track_plate_votes.setdefault(track_id, {})
    entry = votes.setdefault(plate_number, {'score': 0.0, 'count': 0, 'high_conf_hits': 0})
    ocr_mult = _CONF_WEIGHT.get(ocr_confidence, 1.0)
    entry['score'] += weight * ocr_mult
    entry['count'] += 1
    if ocr_confidence == 'high':
        entry['high_conf_hits'] += 1
    return _best_plate_candidate(track_plate_votes, track_id)


def _best_plate_candidate(track_plate_votes, track_id, min_count=2, min_score=0.75):
    votes = track_plate_votes.get(track_id, {})
    if not votes:
        return None

    plate_number, payload = max(
        votes.items(),
        key=lambda item: (item[1]['high_conf_hits'], item[1]['count'], item[1]['score']),
    )
    # Require more than one observation before trusting a plate.
    if payload['high_conf_hits'] >= 1:
        return plate_number  # any high-confidence read is enough
    if payload['count'] >= min_count and payload['score'] >= min_score:
        return plate_number
    # Accept after a single medium read — OCR already validated the format.
    if payload['count'] >= 1 and payload['score'] >= 0.5:
        return plate_number
    return None


def _build_live_preview_frame(detector, frame, detections, violation_detector, upload, frame_number, total_frames, signal_state, track_plates, current_frame_events):
    annotated = detector.draw_detections(frame, detections)
    annotated = violation_detector.draw_zones(annotated)

    frame_height, frame_width = annotated.shape[:2]
    cv2.rectangle(annotated, (0, 0), (frame_width, 48), (0, 0, 0), -1)
    junction_name = upload.junction.name if upload.junction else 'No Junction'
    cv2.putText(
        annotated,
        f"LIVE | Frame {frame_number}/{total_frames} | Signal: {signal_state.upper()}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 0),
        1,
    )
    cv2.putText(
        annotated,
        junction_name,
        (8, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 0),
        1,
    )

    for vehicle in detections.get('vehicles', []):
        track_id = vehicle.get('track_id')
        plate_number = track_plates.get(track_id, '')
        if plate_number and vehicle.get('bbox'):
            x1, y1, x2, y2 = [int(coord) for coord in vehicle['bbox']]
            label = plate_number
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_x = x1
            label_y = max(0, y2 - 28)
            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_x + text_width + 8, label_y + text_height + 8),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (label_x + 4, label_y + text_height + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

    if current_frame_events:
        panel_width = min(360, frame_width - 20)
        panel_height = min(34 + (len(current_frame_events) * 24), frame_height - 70)
        panel_x = max(10, frame_width - panel_width - 10)
        panel_y = 58
        cv2.rectangle(
            annotated,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            annotated,
            "FRAME EVENTS",
            (panel_x + 10, panel_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        for index, event in enumerate(current_frame_events[:8]):
            line = f"{event['type'].upper()} | {event['plate_number']}"
            cv2.putText(
                annotated,
                line,
                (panel_x + 10, panel_y + 42 + (index * 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

    return annotated


def process_video(video_upload_id):
    """
    Main function to process a video upload.
    Called after video is uploaded - processes every Nth frame.
    """
    from analytics.models import PedestrianDensityLog, SignalAdjustmentLog
    from detection.models import VideoUpload
    from violations.models import NearMissIncident, Vehicle, Violation

    try:
        upload = VideoUpload.objects.get(id=video_upload_id)
    except VideoUpload.DoesNotExist:
        return False

    cap = None
    try:
        upload.status = 'processing'
        upload.processing_notes = 'Video processing started.'
        upload.save(update_fields=['status', 'processing_notes'])

        video_path = upload.video_file.path
        if not os.path.exists(video_path):
            upload.status = 'failed'
            upload.processing_notes = 'Video file not found.'
            upload.save(update_fields=['status', 'processing_notes'])
            return False

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            upload.status = 'failed'
            upload.processing_notes = 'Cannot open video file.'
            upload.save(update_fields=['status', 'processing_notes'])
            return False

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        upload.total_frames = total_frames
        upload.save(update_fields=['total_frames'])

        detector = TrafficDetector()
        frame_skip = max(1, int(getattr(settings, 'VIDEO_PROCESS_FRAME_SKIP', 10)))
        violation_detector = ViolationDetector(frame_width, frame_height, frame_skip=frame_skip)
        detector_status = detector.runtime_status()
        ocr_ready = plate_reader_available()

        # ── Speed settings ───────────────────────────────────────────────────
        # frame_skip already set above when building ViolationDetector.

        # Resize wide frames before YOLO — keeps inference under ~50 ms/frame.
        MAX_YOLO_WIDTH = int(getattr(settings, 'MAX_YOLO_WIDTH', 640))

        # Only run OCR once per track_id after it has been confirmed.
        ocr_resolved_tracks: set = set()
        # Rate-limit OCR per track — gap is in *processed* frame counts.
        ocr_last_processed: dict = {}   # track_id -> last processed_frame_count we ran OCR
        OCR_FRAME_GAP = int(getattr(settings, 'OCR_FRAME_GAP', 1))
        OCR_MIN_AREA = int(getattr(settings, 'OCR_MIN_AREA', 800))

        # Only write preview image/state every N processed frames.
        PREVIEW_EVERY = int(getattr(settings, 'PREVIEW_FRAME_INTERVAL', 5))

        # Only write DB progress update every N processed frames.
        DB_UPDATE_EVERY = int(getattr(settings, 'DB_UPDATE_FRAME_INTERVAL', 60))

        # Pedestrian density: batch and only write if count changed.
        last_ped_count = -1
        frame_number = 0
        violations_count = 0
        max_ped_count = 0
        tracked_vehicle_ids = set()

        evidence_dir = Path(settings.MEDIA_ROOT) / 'evidence'
        evidence_dir.mkdir(parents=True, exist_ok=True)
        preview_path = get_preview_image_path(upload.id)
        preview_state_path = get_preview_state_path(upload.id)
        preview_path.unlink(missing_ok=True)
        preview_state_path.unlink(missing_ok=True)

        track_plates = {}
        track_plate_votes = {}
        last_live_payload = {
            'current_frame': 0,
            'total_frames': total_frames,
            'signal_state': 'unknown',
            'tracked_vehicles': [],
            'current_frame_events': [],
            'updated_at': timezone.now().isoformat(),
        }
        save_preview_state(
            upload.id,
            last_live_payload,
        )
        upload.processing_notes = (
            f"Video processing started. Detector backend: {detector_status['backend']}. "
            f"Plate detection: {detector_status.get('plate_detection_label', 'unknown')}. "
            f"OCR ready: {'yes' if ocr_ready else 'no'}. Processing every {frame_skip} frame(s)."
        )
        upload.save(update_fields=['processing_notes'])

        processed_frame_count = 0  # counts only frames we actually analyse

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1
            if frame_number % frame_skip != 0:
                continue

            processed_frame_count += 1

            # ── Downscale for YOLO to cap inference time ─────────────────────
            h, w = frame.shape[:2]
            if w > MAX_YOLO_WIDTH:
                scale = MAX_YOLO_WIDTH / w
                yolo_frame = cv2.resize(frame, (MAX_YOLO_WIDTH, int(h * scale)))
            else:
                yolo_frame = frame

            detections = detector.detect_frame(yolo_frame)

            # Scale bboxes back to original resolution if we downscaled
            if yolo_frame is not frame:
                scale_x = w / yolo_frame.shape[1]
                scale_y = h / yolo_frame.shape[0]
                for obj in detections.get('vehicles', []) + detections.get('pedestrians', []) + detections.get('traffic_lights', []):
                    if obj.get('bbox'):
                        x1, y1, x2, y2 = obj['bbox']
                        obj['bbox'] = (
                            int(round(x1 * scale_x)),
                            int(round(y1 * scale_y)),
                            int(round(x2 * scale_x)),
                            int(round(y2 * scale_y)),
                        )
                    if obj.get('center'):
                        cx, cy = obj['center']
                        obj['center'] = (
                            int(round(cx * scale_x)),
                            int(round(cy * scale_y)),
                        )

            # ── Write first preview immediately after YOLO so the UI stops
            #    showing "Waiting for first frame" while OCR initialises ────────
            if processed_frame_count == 1:
                early_frame = detector.draw_detections(frame, detections)
                early_frame = violation_detector.draw_zones(early_frame)
                cv2.imwrite(str(preview_path), early_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                save_preview_state(upload.id, {
                    'current_frame': frame_number,
                    'total_frames': total_frames,
                    'signal_state': 'unknown',
                    'tracked_vehicles': [],
                    'current_frame_events': [],
                    'updated_at': timezone.now().isoformat(),
                })

            violations, ped_count, signal_state = violation_detector.update(detections, frame_number)
            max_ped_count = max(max_ped_count, ped_count)
            tracked_vehicle_ids.update(
                v.get('track_id') for v in detections.get('vehicles', []) if v.get('track_id')
            )

            # ── OCR: rate-limited, max attempts per track ─────────────────────
            if ocr_ready:
                for vehicle in detections.get('vehicles', []):
                    track_id = vehicle.get('track_id')
                    bbox = vehicle.get('bbox')
                    if not track_id or not bbox:
                        continue
                    if track_id in ocr_resolved_tracks:
                        continue   # already confirmed — skip
                    last_ocr = ocr_last_processed.get(track_id, -OCR_FRAME_GAP)
                    if processed_frame_count - last_ocr < OCR_FRAME_GAP:
                        continue   # too soon to retry
                    if _bbox_area(bbox) < OCR_MIN_AREA:
                        continue   # vehicle too small to read plate reliably
                    ocr_last_processed[track_id] = processed_frame_count
                    plate_bbox = None
                    vehicle_crop = _crop_from_bbox(frame, bbox)
                    if vehicle_crop is not None:
                        plate_detections = detector.detect_license_plates(vehicle_crop, conf=0.35)
                        if plate_detections:
                            best_plate = max(plate_detections, key=lambda item: item.get('confidence', 0.0))
                            plate_bbox = _translate_child_bbox(bbox, best_plate.get('bbox'))
                    try:
                        candidate_plate, ocr_conf = _ocr_plate_with_conf(frame, bbox, plate_bbox=plate_bbox)
                    except Exception:
                        candidate_plate, ocr_conf = None, 'low'
                    if candidate_plate:
                        weight = max(0.5, float(vehicle.get('confidence') or 0.5))
                        trusted_plate = _register_plate_candidate(
                            track_plate_votes, track_id, candidate_plate, weight, ocr_conf,
                        )
                        if trusted_plate:
                            track_plates[track_id] = trusted_plate
                            ocr_resolved_tracks.add(track_id)

            # ── Pedestrian density: only write DB row when count changes ──────
            if ped_count > 0 and upload.junction and ped_count != last_ped_count:
                last_ped_count = ped_count
                adjustment_time = violation_detector.get_signal_adjustment(ped_count)
                PedestrianDensityLog.objects.create(
                    junction=upload.junction,
                    pedestrian_count=ped_count,
                    signal_adjusted=adjustment_time > 0,
                    original_timing=30,
                    adjusted_timing=30 + adjustment_time,
                )
                if adjustment_time > 0:
                    SignalAdjustmentLog.objects.create(
                        junction=upload.junction,
                        pedestrian_count=ped_count,
                        adjustment_seconds=adjustment_time,
                    )

            current_frame_events = []

            # ── Pre-draw annotated frame once, reuse for all violations ───────
            annotated_for_evidence = None

            for violation_data in violations:
                vehicle_data = violation_data.get('vehicle', {})
                track_id = vehicle_data.get('track_id', 0)
                vehicle_bbox = vehicle_data.get('bbox')

                # Use already-resolved plate; only fall back to OCR if unresolved
                detected_plate = _best_plate_candidate(track_plate_votes, track_id)
                if vehicle_bbox and not detected_plate and ocr_ready and track_id not in ocr_resolved_tracks:
                    plate_bbox = None
                    vehicle_crop = _crop_from_bbox(frame, vehicle_bbox)
                    if vehicle_crop is not None:
                        plate_detections = detector.detect_license_plates(vehicle_crop, conf=0.35)
                        if plate_detections:
                            best_plate = max(plate_detections, key=lambda item: item.get('confidence', 0.0))
                            plate_bbox = _translate_child_bbox(vehicle_bbox, best_plate.get('bbox'))
                    try:
                        detected_plate, ocr_conf = _ocr_plate_with_conf(frame, vehicle_bbox, plate_bbox=plate_bbox)
                    except Exception:
                        detected_plate, ocr_conf = None, 'low'
                    if detected_plate and track_id:
                        trusted_plate = _register_plate_candidate(
                            track_plate_votes, track_id, detected_plate,
                            max(1.0, float(vehicle_data.get('confidence') or 0.0) * 2.0),
                            ocr_conf,
                        )
                        if trusted_plate:
                            track_plates[track_id] = trusted_plate
                            ocr_resolved_tracks.add(track_id)
                            detected_plate = trusted_plate

                plate_number = detected_plate or (
                    f"UNREAD-{upload.id:04d}-V{track_id:03d}" if track_id else f"UNREAD-{upload.id:04d}-DET"
                )
                if track_id and track_id not in track_plates:
                    track_plates[track_id] = plate_number

                current_frame_events.append({
                    'type': violation_data['type'],
                    'plate_number': plate_number,
                    'frame_number': frame_number,
                    'confidence': round(violation_data['confidence'], 2),
                    'description': violation_data['description'],
                })

                # Draw annotated frame once per processed frame (reuse across violations)
                if annotated_for_evidence is None:
                    annotated_for_evidence = detector.draw_detections(frame, detections)
                    annotated_for_evidence = violation_detector.draw_zones(annotated_for_evidence)
                evidence_frame = annotated_for_evidence.copy()

                ev_h, ev_w = evidence_frame.shape[:2]
                cv2.rectangle(evidence_frame, (0, 0), (ev_w, 55), (0, 0, 0), -1)
                cv2.putText(evidence_frame, f"VIOLATION: {violation_data['type'].replace('_',' ').upper()}",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(evidence_frame, f"Frame: {frame_number} | Signal: {signal_state.upper()}",
                            (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

                plate_label = f"PLATE: {plate_number}"
                (pw, ph), _ = cv2.getTextSize(plate_label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                px, py = 8, ev_h - ph - 24
                cv2.rectangle(evidence_frame, (px - 4, py - 8), (px + pw + 8, py + ph + 8), (0, 0, 0), -1)
                cv2.rectangle(evidence_frame, (px - 4, py - 8), (px + pw + 8, py + ph + 8), (0, 255, 255), 2)
                cv2.putText(evidence_frame, plate_label, (px, py + ph),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)

                if vehicle_bbox:
                    x1, y1, x2, y2 = [int(c) for c in vehicle_bbox]
                    crop = frame[max(0, y1):min(ev_h, y2), max(0, x1):min(ev_w, x2)]
                    if crop.size > 0:
                        iw, ih = 220, 160
                        crop_r = cv2.resize(crop, (iw, ih))
                        ix, iy = ev_w - iw - 8, 8
                        evidence_frame[iy:iy + ih, ix:ix + iw] = crop_r
                        cv2.rectangle(evidence_frame, (ix, iy), (ix + iw, iy + ih), (0, 255, 255), 2)
                        cv2.putText(evidence_frame, "Zoomed Vehicle", (ix, iy - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

                evidence_filename = f"evidence_{uuid.uuid4().hex[:8]}.jpg"
                evidence_path = evidence_dir / evidence_filename
                cv2.imwrite(str(evidence_path), evidence_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

                vehicle_obj, created = Vehicle.objects.get_or_create(
                    plate_number=plate_number,
                    defaults={'owner_name': 'Pending Identification', 'vehicle_type': vehicle_data.get('class', 'car')},
                )
                detected_type = vehicle_data.get('class', vehicle_obj.vehicle_type)
                if not created and vehicle_obj.vehicle_type != detected_type:
                    vehicle_obj.vehicle_type = detected_type
                    vehicle_obj.save(update_fields=['vehicle_type'])

                plate_identified = not plate_number.startswith('UNREAD-')
                Violation.objects.create(
                    vehicle=vehicle_obj,
                    junction=upload.junction,
                    source_upload=upload,
                    violation_type=violation_data['type'],
                    status='confirmed' if plate_identified else 'pending',
                    confidence_score=violation_data['confidence'],
                    description=violation_data['description'],
                    frame_number=frame_number,
                    video_evidence=f"evidence/{evidence_filename}",
                )
                violations_count += 1

                if violation_data.get('near_miss') and upload.junction:
                    NearMissIncident.objects.create(
                        junction=upload.junction,
                        source_upload=upload,
                        severity=violation_data.get('severity', 'medium'),
                        pedestrian_count=ped_count,
                        vehicles_involved=plate_number,
                        description=violation_data['description'],
                        image_evidence=f"evidence/{evidence_filename}",
                    )

            # ── Live preview: only rebuild/write every PREVIEW_EVERY frames ───
            if processed_frame_count == 1 or processed_frame_count % PREVIEW_EVERY == 0 or current_frame_events:
                live_frame = _build_live_preview_frame(
                    detector, frame, detections, violation_detector,
                    upload, frame_number, total_frames, signal_state,
                    track_plates, current_frame_events,
                )
                cv2.imwrite(str(preview_path), live_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                save_preview_state(upload.id, {
                    'current_frame': frame_number,
                    'total_frames': total_frames,
                    'signal_state': signal_state,
                    'tracked_vehicles': [
                        {'track_id': v.get('track_id'), 'vehicle_type': v.get('class'),
                         'plate_number': track_plates.get(v.get('track_id'), '')}
                        for v in detections.get('vehicles', [])[:10]
                    ],
                    'current_frame_events': current_frame_events,
                    'updated_at': timezone.now().isoformat(),
                })

            # ── DB progress update: throttled ─────────────────────────────────
            if processed_frame_count % DB_UPDATE_EVERY == 0:
                upload.violations_detected = violations_count
                upload.vehicles_detected = len(tracked_vehicle_ids)
                upload.pedestrians_detected = max_ped_count
                upload.processing_notes = (
                    f"Processed frame {frame_number} of {total_frames}. "
                    f"Tracked {len(tracked_vehicle_ids)} vehicles, "
                    f"max pedestrians {max_ped_count}, "
                    f"violations so far {violations_count}. "
                    f"Detector: {detector_status['backend']}. "
                    f"Plate detection: {detector_status.get('plate_detection_label', 'unknown')}. "
                    f"OCR ready: {'yes' if ocr_ready else 'no'}."
                )
                upload.save(
                    update_fields=[
                        'violations_detected',
                        'vehicles_detected',
                        'pedestrians_detected',
                        'processing_notes',
                    ]
                )

        upload.status = 'completed'
        upload.processed_at = timezone.now()
        upload.violations_detected = violations_count
        upload.vehicles_detected = len(tracked_vehicle_ids)
        upload.pedestrians_detected = max_ped_count
        upload.processing_notes = (
            f"Processed {frame_number} frames. "
            f"Tracked {len(tracked_vehicle_ids)} vehicles, max pedestrians {max_ped_count}, "
            f"and recorded {violations_count} violations."
        )
        upload.save(
            update_fields=[
                'status',
                'processed_at',
                'violations_detected',
                'vehicles_detected',
                'pedestrians_detected',
                'processing_notes',
            ]
        )
        save_preview_state(upload.id, {
            'current_frame': frame_number,
            'total_frames': total_frames,
            'signal_state': 'completed',
            'tracked_vehicles': [],
            'current_frame_events': [],
            'updated_at': timezone.now().isoformat(),
        })
        return True
    except Exception as exc:
        logger.exception("Video processing failed for upload %s", video_upload_id)
        upload.status = 'failed'
        upload.processing_notes = f'Processing failed: {exc.__class__.__name__}: {exc}'
        upload.save(update_fields=['status', 'processing_notes'])
        save_preview_state(
            upload.id,
            {
                'current_frame': 0,
                'total_frames': 0,
                'signal_state': 'failed',
                'tracked_vehicles': [],
                'current_frame_events': [],
                'error': ''.join(traceback.format_exception_only(type(exc), exc)).strip(),
                'updated_at': timezone.now().isoformat(),
            },
        )
        return False
    finally:
        if cap is not None:
            cap.release()

from datetime import timedelta
import csv
import json
import mimetypes
import textwrap
from decimal import Decimal, InvalidOperation
from pathlib import Path

from django.contrib import messages
from django.contrib.auth.decorators import user_passes_test
from django.db.models import Avg, Count, Max, Q, Sum
from django.db.models.functions import ExtractHour, TruncDate
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from apps.analytics.models import BehaviourWarning, PedestrianDensity, SignalAdjustment, TrafficSnapshot
from apps.heatmaps.models import TrafficHeatmap
from apps.ingest.models import UploadedVideoJob
from apps.ingest.services import start_uploaded_video_job
from apps.near_miss.models import NearMiss
from apps.offenders.models import Offender
from apps.public_portal.models import CitizenReport, ViolationDispute, ViolationPayment
from apps.video_feeds.models import VideoFeed
from apps.violations.models import Violation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_STATUS_CHOICES = [
    ("PENDING", "Pending"),
    ("UNDER_REVIEW", "Under Review"),
    ("RESOLVED", "Resolved"),
    ("REJECTED", "Rejected"),
]
REPORT_STATUS_VALUES = {value for value, _ in REPORT_STATUS_CHOICES}


def _is_admin(user):
    return user.is_authenticated and user.is_staff


admin_required = user_passes_test(_is_admin, login_url="/accounts/login")


def _hourly_series(queryset, dt_field: str, value_field: str | None = None):
    labels = [f"{hour:02d}:00" for hour in range(24)]
    values = [0] * 24

    if value_field:
        grouped = (
            queryset.annotate(hour=ExtractHour(dt_field))
            .values("hour")
            .annotate(total=Avg(value_field))
            .order_by("hour")
        )
    else:
        grouped = (
            queryset.annotate(hour=ExtractHour(dt_field))
            .values("hour")
            .annotate(total=Count("id"))
            .order_by("hour")
        )

    for item in grouped:
        hour = item.get("hour")
        if hour is not None and 0 <= hour < 24:
            values[hour] = round(float(item["total"]), 2) if value_field else int(item["total"])
    return labels, values


def _daily_series(queryset, dt_field: str, days: int = 30):
    end_date = timezone.localdate()
    start_date = end_date - timedelta(days=days - 1)

    labels = [(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]
    values = [0] * days

    grouped = (
        queryset.filter(**{f"{dt_field}__date__gte": start_date})
        .annotate(day=TruncDate(dt_field))
        .values("day")
        .annotate(total=Count("id"))
        .order_by("day")
    )

    index_map = {label: idx for idx, label in enumerate(labels)}
    for item in grouped:
        day = item.get("day")
        if not day:
            continue
        key = day.strftime("%Y-%m-%d")
        idx = index_map.get(key)
        if idx is not None:
            values[idx] = int(item["total"])

    return labels, values


def _csv_response(filename: str) -> HttpResponse:
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def _pdf_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _pdf_response(filename: str, title: str, lines: list[str]) -> HttpResponse:
    page_width = 612
    page_height = 792
    left_margin = 48
    top_margin = 742
    line_height = 14
    max_chars = 92
    lines_per_page = 46

    wrapped_lines = [title, ""]
    for line in lines:
        segments = textwrap.wrap(str(line), width=max_chars) or [""]
        wrapped_lines.extend(segments)

    page_sets = [
        wrapped_lines[index:index + lines_per_page]
        for index in range(0, len(wrapped_lines), lines_per_page)
    ] or [[title]]

    objects: list[bytes] = []

    def add_object(body: str | bytes) -> int:
        if isinstance(body, str):
            payload = body.encode("latin-1", "replace")
        else:
            payload = body
        objects.append(payload)
        return len(objects)

    font_id = add_object("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_object_ids: list[int] = []
    content_object_ids: list[int] = []

    for page_index, page_lines in enumerate(page_sets, start=1):
        content_lines = [
            "BT",
            "/F1 11 Tf",
            f"{left_margin} {top_margin} Td",
            f"{line_height} TL",
        ]
        for line_index, line in enumerate(page_lines):
            font_size = 14 if page_index == 1 and line_index == 0 else 11
            if page_index == 1 and line_index == 0:
                content_lines.append(f"/F1 {font_size} Tf")
                content_lines.append(f"({_pdf_escape(line)}) Tj")
                content_lines.append("/F1 11 Tf")
            else:
                content_lines.append("T*")
                content_lines.append(f"({_pdf_escape(line)}) Tj")
        content_lines.append("ET")
        content_stream = "\n".join(content_lines).encode("latin-1", "replace")
        content_id = add_object(
            b"<< /Length " + str(len(content_stream)).encode("ascii") + b" >>\nstream\n" + content_stream + b"\nendstream"
        )
        content_object_ids.append(content_id)
        page_id = add_object("")
        page_object_ids.append(page_id)

    pages_id = add_object("")
    catalog_id = add_object("")

    for idx, page_id in enumerate(page_object_ids):
        content_id = content_object_ids[idx]
        objects[page_id - 1] = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("latin-1", "replace")

    kids = " ".join(f"{page_id} 0 R" for page_id in page_object_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Count {len(page_object_ids)} /Kids [ {kids} ] >>".encode("latin-1", "replace")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1", "replace")

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_id} 0 obj\n".encode("ascii"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF"
        ).encode("ascii")
    )

    response = HttpResponse(bytes(pdf), content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def _parse_decimal(raw_value: str | None):
    text = (raw_value or "").strip()
    if not text:
        return None
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return value if value >= 0 else None


def _current_date_label():
    return timezone.localdate().strftime("%d %b %Y")


def _near_miss_severity(near_miss: NearMiss) -> str:
    if near_miss.iou > 0.4:
        return "CRITICAL"
    if near_miss.iou > 0.1:
        return "WARNING"
    return "CAUTION"


def _latest_snapshot(feed: VideoFeed):
    return TrafficSnapshot.objects.filter(video_source=feed).order_by("-timestamp").first()


def _refresh_offender_profile(vehicle_plate: str):
    plate = (vehicle_plate or "").strip()
    if not plate or plate == "UNKNOWN":
        return None

    approved_qs = Violation.objects.filter(vehicle_plate=plate, review_status="APPROVED").order_by("-timestamp")
    approved_count = approved_qs.count()

    if approved_count == 0:
        Offender.objects.filter(vehicle_plate=plate).delete()
        Violation.objects.filter(vehicle_plate=plate).update(processed=False)
        return None

    high_risk_count = approved_qs.filter(severity__in=["HIGH", "CRITICAL"]).count()
    latest = approved_qs.first()
    behavior_score = max(0.0, 100.0 - (approved_count * 8.0) - (high_risk_count * 4.0))

    offender, _ = Offender.objects.get_or_create(vehicle_plate=plate)
    offender.violation_count = approved_count
    offender.last_violation = latest.timestamp if latest else None
    offender.behavior_score = round(behavior_score, 2)
    offender.is_blacklisted = approved_count >= 4
    offender.save()

    approved_qs.update(processed=True)
    Violation.objects.filter(vehicle_plate=plate).exclude(review_status="APPROVED").update(processed=False)
    return offender


def _feed_last_activity(feed: VideoFeed):
    latest_points = [
        Violation.objects.filter(video_source=feed).aggregate(last=Max("timestamp")).get("last"),
        NearMiss.objects.filter(video_source=feed).aggregate(last=Max("timestamp")).get("last"),
        BehaviourWarning.objects.filter(video_source=feed).aggregate(last=Max("timestamp")).get("last"),
        PedestrianDensity.objects.filter(video_source=feed).aggregate(last=Max("timestamp")).get("last"),
    ]
    return max((item for item in latest_points if item is not None), default=None)


def _is_training_dataset_path(file_path: str | None) -> bool:
    normalized = str(file_path or "").replace("\\", "/").lower()
    dataset_root = str(PROJECT_ROOT / "dataset").replace("\\", "/").lower()
    return "/dataset/" in normalized or normalized.startswith("dataset/") or normalized.startswith(dataset_root)


def _resolve_feed_file_path(file_path: str | None) -> Path | None:
    raw_value = str(file_path or "").strip()
    if not raw_value:
        return None

    raw_path = Path(raw_value)
    candidates = [raw_path]
    if not raw_path.is_absolute():
        candidates.extend(
            [
                PROJECT_ROOT / raw_value,
                PROJECT_ROOT / "backend" / raw_value,
                PROJECT_ROOT / "dataset" / "video" / raw_value,
                PROJECT_ROOT / "backend" / "media" / "ingest" / "uploads" / raw_value,
            ]
        )

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _feed_monitor_rows(include_training=False):
    rows = []
    queryset = VideoFeed.objects.all().order_by("name")
    if not include_training:
        queryset = queryset.exclude(file_path__icontains="dataset")

    for feed in queryset:
        resolved_path = _resolve_feed_file_path(feed.file_path)
        file_exists = resolved_path is not None
        last_activity = _feed_last_activity(feed)
        latest_snapshot = _latest_snapshot(feed)
        avg_confidence = (
            Violation.objects.filter(video_source=feed, detection_confidence__isnull=False)
            .aggregate(value=Avg("detection_confidence"))
            .get("value")
        )
        recent_active_violations = Violation.objects.filter(
            video_source=feed,
            timestamp__gte=timezone.now() - timedelta(minutes=10),
        ).count()
        rows.append(
            {
                "feed": feed,
                "file_exists": file_exists,
                "resolved_file_path": str(resolved_path) if resolved_path else "",
                "status": "ACTIVE" if file_exists else "OFFLINE",
                "last_activity": last_activity,
                "last_activity_display": last_activity.strftime("%Y-%m-%d %H:%M") if last_activity else "No ingested events",
                "violation_count": Violation.objects.filter(video_source=feed).count(),
                "warning_count": BehaviourWarning.objects.filter(video_source=feed).count(),
                "near_miss_count": NearMiss.objects.filter(video_source=feed).count(),
                "avg_confidence": round(float(avg_confidence), 3) if avg_confidence is not None else None,
                "has_coordinates": not (float(feed.latitude) == 0.0 and float(feed.longitude) == 0.0),
                "is_training_source": _is_training_dataset_path(feed.file_path),
                "latest_snapshot": latest_snapshot,
                "vehicle_count": latest_snapshot.vehicle_count if latest_snapshot else 0,
                "pedestrian_count": latest_snapshot.pedestrian_count if latest_snapshot else 0,
                "active_violations": latest_snapshot.active_violations if latest_snapshot else recent_active_violations,
                "signal_state": latest_snapshot.signal_state if latest_snapshot else "UNKNOWN",
                "snapshot_display": (
                    latest_snapshot.timestamp.strftime("%Y-%m-%d %H:%M")
                    if latest_snapshot else "No live snapshot"
                ),
            }
        )
    return rows


def _video_content_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "video/mp4"


def _opencv_compatible_path(path: Path | str) -> str:
    normalized = str(path)
    if os.name != "nt":
        return normalized
    if normalized.startswith("\\\\?\\UNC\\"):
        return "\\" + normalized[7:]
    if normalized.startswith("\\\\?\\"):
        return normalized[4:]
    return normalized


def _report_status_label(status: str) -> str:
    normalized = (status or "PENDING").upper()
    return dict(REPORT_STATUS_CHOICES).get(normalized, normalized.replace("_", " ").title())


def _violation_type_label(violation: Violation) -> str:
    return violation.get_violation_type_display() or violation.violation_type.replace("_", " ").title()


def _job_violation_rows(job: UploadedVideoJob, limit: int = 50):
    if not job.video_source_id:
        return []

    rows = []
    queryset = (
        Violation.objects.filter(video_source=job.video_source)
        .select_related("video_source")
        .order_by("-timestamp")[:limit]
    )
    for violation in queryset:
        rows.append(
            {
                "id": violation.id,
                "type": _violation_type_label(violation),
                "timestamp": violation.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "location": violation.video_source.name if violation.video_source else job.display_name,
                "evidence_url": violation.evidence_image.url if violation.evidence_image else "",
                "fine_amount": str(violation.fine_amount) if violation.fine_amount is not None else "",
                "payment_status": violation.payment_status,
                "review_status": violation.review_status,
                "vehicle_plate": violation.vehicle_plate,
                "severity": violation.severity,
                "review_url": f"{reverse('dashboard:violation_detection')}?q={violation.vehicle_plate}",
            }
        )
    return rows


def _job_preview_frame_index(job: UploadedVideoJob) -> int:
    if job.video_source_id:
        snapshot = TrafficSnapshot.objects.filter(video_source=job.video_source).order_by("-frame_index").first()
        if snapshot:
            return snapshot.frame_index
        violation = Violation.objects.filter(video_source=job.video_source).order_by("-frame_index").first()
        if violation:
            return violation.frame_index
    return 0


def _job_payload(job: UploadedVideoJob):
    return {
        "id": job.id,
        "display_name": job.display_name,
        "camera_id": job.camera_id,
        "status": job.status,
        "frame_count": job.frame_count,
        "fps": job.fps,
        "average_processing_fps": job.average_processing_fps,
        "detected_violations": job.detected_violations,
        "detected_near_misses": job.detected_near_misses,
        "detected_warnings": job.detected_warnings,
        "video_url": job.uploaded_file.url if job.uploaded_file else "",
        "location": job.video_source.name if job.video_source else job.display_name,
        "processing_log": job.processing_log,
        "error_message": job.error_message,
        "preview_url": reverse("dashboard:job_preview_frame", args=[job.id]),
        "created_at": job.created_at.strftime("%Y-%m-%d %H:%M:%S"),
    }


@admin_required
def admin_dashboard(request):
    recent_violations = list(
        Violation.objects.exclude(video_source__file_path__icontains="dataset")
        .select_related("video_source")
        .order_by("-timestamp")[:10]
    )
    for violation in recent_violations:
        violation.type_display = violation.get_violation_type_display() or violation.violation_type

    total_violations = Violation.objects.exclude(video_source__file_path__icontains="dataset").count()
    near_miss_count = NearMiss.objects.exclude(video_source__file_path__icontains="dataset").count()
    total_vehicles = Violation.objects.exclude(video_source__file_path__icontains="dataset").exclude(vehicle_plate="UNKNOWN").values("vehicle_plate").distinct().count()
    feed_rows = _feed_monitor_rows(include_training=False)
    high_risk_junctions = len(
        [row for row in feed_rows if (row["violation_count"] + (row["near_miss_count"] * 2)) >= 15]
    )
    latest_activity = max(
        (row["last_activity"] for row in feed_rows if row["last_activity"] is not None),
        default=None,
    )

    trend_labels, trend_data = _hourly_series(Violation.objects.all(), "timestamp")

    type_distribution = (
        Violation.objects.exclude(video_source__file_path__icontains="dataset")
        .values("violation_type")
        .annotate(count=Count("id"))
        .order_by("-count")
    )
    violation_type_labels = [item["violation_type"] for item in type_distribution]
    violation_type_data = [item["count"] for item in type_distribution]

    stats = {
        "total_vehicles": total_vehicles,
        "total_violations": total_violations,
        "near_misses": near_miss_count,
        "high_risk_junctions": high_risk_junctions,
        "pending_reviews": Violation.objects.filter(review_status="PENDING_REVIEW").count(),
        "open_disputes": ViolationDispute.objects.filter(status__in=["PENDING", "UNDER_REVIEW"]).count(),
        "processing_jobs": UploadedVideoJob.objects.filter(status__in=["UPLOADING", "QUEUED", "PROCESSING"]).count(),
        "latest_activity_display": latest_activity.strftime("%Y-%m-%d %H:%M") if latest_activity else "No ingested events",
        "today_label": _current_date_label(),
        "trend_labels": trend_labels,
        "trend_data": trend_data,
        "violation_type_labels": violation_type_labels,
        "violation_type_data": violation_type_data,
        "junctions_json": json.dumps(
            [
                {
                    "id": row["feed"].id,
                    "name": row["feed"].name,
                    "lat": row["feed"].latitude,
                    "lon": row["feed"].longitude,
                    "violation_count": row["violation_count"],
                    "near_miss_count": row["near_miss_count"],
                }
                for row in feed_rows
                if row["has_coordinates"]
            ]
        ),
        "has_geospatial_data": any(row["has_coordinates"] for row in feed_rows),
    }

    return render(
        request,
        "admin/admin_dashboard.html",
        {
            "recent_violations": recent_violations,
            "stats": stats,
            "profile_name": getattr(request.user, "username", "Admin"),
        },
    )


@admin_required
def live_monitoring(request):
    feed_rows = _feed_monitor_rows(include_training=False)
    feeds = [row["feed"] for row in feed_rows]
    previewable_feed_rows = [row for row in feed_rows if not row["is_training_source"]]
    stream_violations = list(
        Violation.objects.exclude(video_source__file_path__icontains="dataset")
        .select_related("video_source")
        .order_by("-timestamp")[:10]
    )

    for violation in stream_violations:
        violation.type_short = (violation.violation_type or "VIOL")[:12]
        violation.timestamp_str = violation.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        violation.location = violation.video_source.name if violation.video_source else "Unknown Feed"

    latest_snapshot = (
        TrafficSnapshot.objects.exclude(video_source__file_path__icontains="dataset")
        .order_by("-timestamp")
        .first()
    )
    latest_density = (
        PedestrianDensity.objects.exclude(video_source__file_path__icontains="dataset")
        .order_by("-timestamp")
        .first()
    )
    current_vehicle_count = latest_snapshot.vehicle_count if latest_snapshot else 0
    current_pedestrian_count = latest_snapshot.pedestrian_count if latest_snapshot else (latest_density.count if latest_density else 0)
    main_signal_state = latest_snapshot.signal_state if latest_snapshot else "UNKNOWN"
    latest_activity = max((row["last_activity"] for row in feed_rows if row["last_activity"] is not None), default=None)
    active_violation_count = sum(row["active_violations"] for row in feed_rows)

    recent_density_rows = list(
        PedestrianDensity.objects.exclude(video_source__file_path__icontains="dataset")
        .order_by("-timestamp")[:100]
    )
    if len(recent_density_rows) >= 2:
        oldest = recent_density_rows[-1].timestamp
        newest = recent_density_rows[0].timestamp
        seconds = max((newest - oldest).total_seconds(), 1.0)
        detections_per_sec = round(sum(row.count for row in recent_density_rows) / seconds, 2)
    else:
        detections_per_sec = 0.0

    speeding_events_24h = Violation.objects.exclude(video_source__file_path__icontains="dataset").filter(
        violation_type="SPEEDING",
        timestamp__gte=timezone.now() - timedelta(hours=24),
    ).count()

    per_feed_density = (
        PedestrianDensity.objects.exclude(video_source__file_path__icontains="dataset")
        .values("video_source__name")
        .annotate(avg_count=Avg("count"))
        .order_by("video_source__name")
    )
    per_feed_violations = (
        Violation.objects.exclude(video_source__file_path__icontains="dataset")
        .values("video_source__name")
        .annotate(total=Count("id"))
        .order_by("video_source__name")
    )

    feed_names = sorted(
        {
            item["video_source__name"]
            for item in per_feed_density
            if item["video_source__name"]
        }
        | {
            item["video_source__name"]
            for item in per_feed_violations
            if item["video_source__name"]
        }
    )

    density_map = {item["video_source__name"]: round(float(item["avg_count"]), 2) for item in per_feed_density}
    violation_map = {item["video_source__name"]: item["total"] for item in per_feed_violations}
    snapshot_feed_names = [row["feed"].name for row in feed_rows if row["latest_snapshot"]]
    density_labels = snapshot_feed_names[:10] or feed_names[:10]
    density_pedestrians = [
        next((row["pedestrian_count"] for row in feed_rows if row["feed"].name == name), density_map.get(name, 0))
        for name in density_labels
    ]
    density_violations = [
        next((row["active_violations"] for row in feed_rows if row["feed"].name == name), violation_map.get(name, 0))
        for name in density_labels
    ]
    density_vehicles = [
        next((row["vehicle_count"] for row in feed_rows if row["feed"].name == name), 0)
        for name in density_labels
    ]

    return render(
        request,
        "admin/live_monitoring.html",
        {
            "feeds": feeds,
            "feed_rows": feed_rows,
            "previewable_feed_rows": previewable_feed_rows,
            "stream_violations": stream_violations,
            "current_vehicle_count": current_vehicle_count,
            "current_pedestrian_count": current_pedestrian_count,
            "active_violation_count": active_violation_count,
            "detections_per_sec": detections_per_sec,
            "main_signal_state": main_signal_state,
            "speeding_events_24h": speeding_events_24h,
            "active_feed_count": len([row for row in feed_rows if row["status"] == "ACTIVE"]),
            "offline_feed_count": len([row for row in feed_rows if row["status"] == "OFFLINE"]),
            "latest_activity_display": latest_activity.strftime("%Y-%m-%d %H:%M") if latest_activity else "No ingested events",
            "density_labels": density_labels,
            "density_vehicles": density_vehicles,
            "density_vehicles": density_vehicles,
            "density_pedestrians": density_pedestrians,
            "density_violations": density_violations,
            "junctions_json": json.dumps(
                [
                    {
                        "id": row["feed"].id,
                        "name": row["feed"].name,
                        "lat": row["feed"].latitude,
                        "lon": row["feed"].longitude,
                        "violation_count": row["violation_count"],
                        "near_miss_count": row["near_miss_count"],
                    }
                    for row in feed_rows
                    if row["has_coordinates"]
                ]
            ),
            "has_geospatial_data": any(row["has_coordinates"] for row in feed_rows),
        },
    )


@admin_required
def feed_video(request, feed_id: int):
    feed = get_object_or_404(VideoFeed, pk=feed_id)
    file_path = _resolve_feed_file_path(feed.file_path)
    if not file_path:
        raise Http404("Feed video file not found.")
    return FileResponse(file_path.open("rb"), content_type=_video_content_type(file_path))


@admin_required
def job_preview_frame(request, job_id: int):
    job = get_object_or_404(UploadedVideoJob.objects.select_related("video_source"), pk=job_id)
    file_path = Path(job.uploaded_file.path)
    if not file_path.exists() or not file_path.is_file():
        raise Http404("Uploaded video file not found.")

    try:
        import cv2
    except ImportError as exc:
        raise Http404("Preview generation requires OpenCV.") from exc

    capture = cv2.VideoCapture(_opencv_compatible_path(file_path))
    if not capture.isOpened():
        raise Http404("Unable to open the uploaded video.")

    frame_index = _job_preview_frame_index(job)
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(frame_index, 0))
    success, frame = capture.read()
    if not success:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        success, frame = capture.read()
    capture.release()

    if not success:
        raise Http404("Unable to read a preview frame from the uploaded video.")

    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise Http404("Unable to encode preview frame.")

    response = HttpResponse(encoded.tobytes(), content_type="image/png")
    response["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@admin_required
def video_processing_status(request, job_id: int):
    job = get_object_or_404(UploadedVideoJob.objects.select_related("video_source"), pk=job_id)
    return JsonResponse(
        {
            "job": _job_payload(job),
            "violations": _job_violation_rows(job, limit=50),
        }
    )


@admin_required
def violation_detection(request):
    query = (request.GET.get("q") or "").strip()
    review_filter = (request.GET.get("review_status") or "").strip()
    payment_filter = (request.GET.get("payment_status") or "").strip()

    violations_qs = (
        Violation.objects.exclude(video_source__file_path__icontains="dataset")
        .select_related("video_source")
        .order_by("-timestamp")
    )
    if query:
        violations_qs = violations_qs.filter(
            Q(vehicle_plate__icontains=query)
            | Q(video_source__name__icontains=query)
            | Q(violation_type__icontains=query)
        )
    if review_filter:
        violations_qs = violations_qs.filter(review_status=review_filter)
    if payment_filter:
        violations_qs = violations_qs.filter(payment_status=payment_filter)

    violations = list(violations_qs[:250])
    for violation in violations:
        violation.type_display = violation.get_violation_type_display() or violation.violation_type.replace("_", " ").title()
        violation.timestamp_str = violation.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        violation.location = violation.video_source.name if violation.video_source else "Unknown Junction"

    summary = {
        "total": violations_qs.count(),
        "pending_review": violations_qs.filter(review_status="PENDING_REVIEW").count(),
        "approved": violations_qs.filter(review_status="APPROVED").count(),
        "rejected": violations_qs.filter(review_status="REJECTED").count(),
        "pending_payment": violations_qs.filter(payment_status="PENDING").count(),
        "disputed": violations_qs.filter(payment_status="DISPUTED").count(),
        "assessed_total": violations_qs.aggregate(total=Sum("fine_amount")).get("total") or Decimal("0.00"),
    }

    return render(
        request,
        "admin/violation_detection.html",
        {
            "detected_violations": violations,
            "summary": summary,
            "search_query": query,
            "review_filter": review_filter,
            "payment_filter": payment_filter,
        },
    )


@admin_required
def pedestrian_density(request):
    densities = list(
        PedestrianDensity.objects.exclude(video_source__file_path__icontains="dataset")
        .select_related("video_source")
        .order_by("-timestamp")[:300]
    )
    feeds = list(VideoFeed.objects.exclude(file_path__icontains="dataset"))

    crossings = []
    for feed in feeds:
        latest = PedestrianDensity.objects.filter(video_source=feed).order_by("-timestamp").first()
        count = latest.count if latest else 0
        risk = "HIGH" if count > 20 else "MEDIUM" if count > 10 else "LOW"
        crossings.append({"name": feed.name, "density": risk, "count": count})

    total_pedestrians = sum(density.count for density in densities)
    risk_observations = sum(1 for density in densities if density.count > 15)

    cycle_labels, cycle_data = _hourly_series(PedestrianDensity.objects.all(), "timestamp", value_field="count")

    adjustments = list(SignalAdjustment.objects.select_related("video_source").order_by("-timestamp")[:20])

    return render(
        request,
        "admin/pedestrian_density.html",
        {
            "densities": densities,
            "crossings": crossings,
            "total_pedestrians": f"{total_pedestrians:,}",
            "avg_safety_score": max(0.0, round(100 - (risk_observations * 0.35), 2)),
            "risk_observations": risk_observations,
            "adjustments": adjustments,
            "cycle_labels": cycle_labels,
            "cycle_data": cycle_data,
            "high_risk_crossings": sum(1 for cross in crossings if cross["density"] == "HIGH"),
        },
    )


@admin_required
def driver_behavior(request):
    plate_query = (request.GET.get("plate") or "").strip()
    offenders = Offender.objects.all().order_by("-violation_count", "vehicle_plate")
    if plate_query:
        offenders = offenders.filter(vehicle_plate__icontains=plate_query)
    driver_histories = []

    for offender in offenders:
        violations_db = (
            Violation.objects.filter(vehicle_plate=offender.vehicle_plate, review_status="APPROVED")
            .order_by("-timestamp")[:8]
        )
        violation_rows = []
        for violation in violations_db:
            violation_rows.append(
                {
                    "id": violation.id,
                    "date": violation.timestamp.strftime("%Y-%m-%d %H:%M"),
                    "type": violation.get_violation_type_display() or violation.violation_type,
                    "plate": violation.vehicle_plate,
                    "is_paid": violation.payment_status == "PAID",
                    "review_status": violation.review_status,
                }
            )

        if offender.behavior_score >= 80:
            category = "SAFE"
        elif offender.behavior_score >= 50:
            category = "MODERATE"
        else:
            category = "HIGH RISK"

        driver_histories.append(
            {
                "vehicle_plate": offender.vehicle_plate,
                "score": round(offender.behavior_score, 2),
                "category": category,
                "violation_count": offender.violation_count,
                "last_violation": offender.last_violation,
                "is_blacklisted": offender.is_blacklisted,
                "violations": violation_rows,
            }
        )

    return render(
        request,
        "admin/driver_behavior.html",
        {"driver_histories": driver_histories, "plate_query": plate_query},
    )


@admin_required
def blacklist_management(request):
    query = (request.GET.get("plate") or "").strip()
    blacklisted = Offender.objects.filter(is_blacklisted=True).order_by("-violation_count", "vehicle_plate")
    if query:
        blacklisted = blacklisted.filter(vehicle_plate__icontains=query)
    history_preview = {
        offender.vehicle_plate: list(
            Violation.objects.filter(vehicle_plate=offender.vehicle_plate, review_status="APPROVED")
            .order_by("-timestamp")
            .values("id", "violation_type", "timestamp")[:5]
        )
        for offender in blacklisted
    }
    return render(
        request,
        "admin/blacklist_management.html",
        {
            "blacklist": blacklisted,
            "history_preview": history_preview,
            "plate_query": query,
            "blacklisted_count": blacklisted.count(),
            "highest_violation_count": blacklisted.first().violation_count if blacklisted.exists() else 0,
        },
    )


@admin_required
def near_miss_analysis(request):
    near_misses = list(
        NearMiss.objects.exclude(video_source__file_path__icontains="dataset")
        .select_related("video_source")
        .order_by("-timestamp")[:100]
    )

    for near_miss in near_misses:
        near_miss.location = near_miss.video_source.name if near_miss.video_source else "Unknown Junction"
        near_miss.id1 = near_miss.track_id_1
        near_miss.id2 = near_miss.track_id_2
        near_miss.severity = "SEVERE" if near_miss.iou > 0.4 else "MODERATE" if near_miss.iou > 0.1 else "CAUTION"

    severe_count = NearMiss.objects.filter(iou__gt=0.4).count()
    moderate_count = NearMiss.objects.filter(iou__gt=0.1, iou__lte=0.4).count()
    caution_count = NearMiss.objects.filter(iou__lte=0.1).count()

    conflict_distribution = (
        NearMiss.objects.values("video_source__name")
        .annotate(count=Count("id"))
        .order_by("-count")[:8]
    )
    conflict_labels = [item["video_source__name"] or "Unknown" for item in conflict_distribution]
    conflict_values = [item["count"] for item in conflict_distribution]

    return render(
        request,
        "admin/near_miss_analysis.html",
        {
            "near_misses": near_misses,
            "severe_count": severe_count,
            "moderate_count": moderate_count,
            "caution_count": caution_count,
            "conflict_labels": conflict_labels,
            "conflict_values": conflict_values,
            "active_junctions": len(conflict_labels),
        },
    )


@admin_required
def junction_risk_analysis(request):
    feeds = list(VideoFeed.objects.all())
    junctions = []
    scatter_data = []
    safety_labels = []
    safety_scores = []

    for feed in feeds:
        violation_count = Violation.objects.filter(video_source=feed).count()
        near_miss_count = NearMiss.objects.filter(video_source=feed).count()
        risk_score = (violation_count * 1) + (near_miss_count * 5)
        risk_factor = min(100, risk_score * 2)
        safety_score = max(0, 100 - risk_factor)

        junctions.append(
            {
                "id": feed.id,
                "name": feed.name,
                "density_score": violation_count + near_miss_count,
                "risk_factor": risk_factor,
                "status": "HIGH RISK" if risk_factor > 80 else "MODERATE" if risk_factor > 40 else "LOW RISK",
                "violation_count": violation_count,
                "near_miss_count": near_miss_count,
            }
        )
        scatter_data.append({"x": violation_count, "y": near_miss_count})
        safety_labels.append(feed.name)
        safety_scores.append(safety_score)

    junctions.sort(key=lambda item: item["risk_factor"], reverse=True)

    return render(
        request,
        "admin/junction_risk_analysis.html",
        {
            "junctions": junctions,
            "scatter_data": scatter_data,
            "safety_labels": safety_labels,
            "safety_scores": safety_scores,
            "high_risk_count": sum(1 for item in junctions if item["risk_factor"] > 80),
            "moderate_risk_count": sum(1 for item in junctions if 40 < item["risk_factor"] <= 80),
            "top_junction": junctions[0] if junctions else None,
        },
    )


@admin_required
def traffic_heatmap(request):
    feeds = list(VideoFeed.objects.exclude(file_path__icontains="dataset").order_by("name"))
    heat_points = []
    point_stats = []
    junction_points = []

    for feed in feeds:
        violation_count = Violation.objects.filter(video_source=feed).count()
        near_miss_count = NearMiss.objects.filter(video_source=feed).count()
        intensity = (violation_count + near_miss_count) / 10.0 if (violation_count + near_miss_count) > 0 else 0.0

        if feed.latitude and feed.longitude:
            heat_points.append([feed.latitude, feed.longitude, intensity])
            point_stats.append((feed.name, intensity, violation_count))
            junction_points.append(
                {
                    "id": feed.id,
                    "name": feed.name,
                    "lat": feed.latitude,
                    "lon": feed.longitude,
                    "intensity": round(float(intensity), 3),
                    "violation_count": violation_count,
                    "near_miss_count": near_miss_count,
                }
            )

    junction_points.sort(key=lambda item: item["name"])
    max_density_location = "N/A"
    if point_stats:
        point_stats.sort(key=lambda item: item[1], reverse=True)
        max_density_location = point_stats[0][0]

    selected_junction = None
    selected_junction_id = (request.GET.get("junction") or "").strip()
    if selected_junction_id:
        selected_junction = next((point for point in junction_points if str(point["id"]) == selected_junction_id), None)

    total_flow_rate = Violation.objects.exclude(video_source__file_path__icontains="dataset").count()

    return render(
        request,
        "admin/traffic_heatmap.html",
        {
            "heat_points_json": json.dumps(heat_points),
            "junction_points": junction_points,
            "junction_points_json": json.dumps(junction_points),
            "selected_junction": selected_junction,
            "selected_junction_json": json.dumps(selected_junction) if selected_junction else "null",
            "max_density_location": max_density_location,
            "flow_rate": total_flow_rate,
            "heat_point_count": len(heat_points),
            "feeds_without_coordinates": len([feed for feed in feeds if not (feed.latitude and feed.longitude)]),
        },
    )


@admin_required
def citizen_reports(request):
    status_filter = (request.GET.get("status") or "").strip().upper()
    reports_db = CitizenReport.objects.select_related("user").all().order_by("-timestamp")
    if status_filter in REPORT_STATUS_VALUES:
        reports_db = reports_db.filter(status=status_filter)

    citizen_reports_list = []
    for report in reports_db:
        citizen_reports_list.append(
            {
                "id": report.id,
                "type": report.get_report_type_display(),
                "reported_by": report.user.username if report.user else "Anonymous",
                "location": report.location,
                "timestamp": report.timestamp.strftime("%Y-%m-%d %H:%M"),
                "status": (report.status or "PENDING").upper(),
                "status_label": _report_status_label(report.status),
                "description": report.description,
                "image_url": report.image.url if report.image else "",
            }
        )

    all_reports = CitizenReport.objects.all()
    return render(
        request,
        "admin/citizen_reports.html",
        {
            "citizen_reports": citizen_reports_list,
            "report_count": len(citizen_reports_list),
            "pending_report_count": all_reports.filter(status="PENDING").count(),
            "under_review_count": all_reports.filter(status="UNDER_REVIEW").count(),
            "resolved_report_count": all_reports.filter(status="RESOLVED").count(),
            "rejected_report_count": all_reports.filter(status="REJECTED").count(),
            "status_choices": REPORT_STATUS_CHOICES,
            "active_status_filter": status_filter,
        },
    )


@admin_required
@require_POST
def update_citizen_report_status(request, report_id: int):
    report = get_object_or_404(CitizenReport, pk=report_id)
    next_status = (request.POST.get("status") or "").strip().upper()

    if next_status not in REPORT_STATUS_VALUES:
        messages.error(request, f"Choose a valid status for report #{report.id}.")
        return redirect(f"{reverse('dashboard:citizen_reports')}#report-{report.id}")

    report.status = next_status
    report.save(update_fields=["status"])
    messages.success(request, f"Report #{report.id} status updated to {_report_status_label(next_status)}.")
    return redirect(f"{reverse('dashboard:citizen_reports')}#report-{report.id}")


@admin_required
def video_processing(request):
    if request.method == "POST":
        uploaded_file = request.FILES.get("video_file")
        display_name = (request.POST.get("display_name") or "").strip()
        camera_id = (request.POST.get("camera_id") or "").strip()

        if not uploaded_file:
            messages.error(request, "Select a recorded traffic video before submitting.")
            return redirect("dashboard:video_processing")

        extension = Path(uploaded_file.name).suffix.lower()
        if extension not in {".avi", ".mp4", ".mov", ".mkv"}:
            messages.error(request, "Upload a supported real video file (.avi, .mp4, .mov, .mkv).")
            return redirect("dashboard:video_processing")

        job = UploadedVideoJob.objects.create(
            submitted_by=request.user,
            display_name=display_name or Path(uploaded_file.name).stem,
            camera_id=camera_id,
            uploaded_file=uploaded_file,
            status="QUEUED",
        )
        start_uploaded_video_job(job.id)
        messages.success(request, "Video uploaded. AI processing has been queued.")
        return redirect(f"{reverse('dashboard:video_processing')}?job={job.id}")

    jobs = list(UploadedVideoJob.objects.select_related("submitted_by", "video_source").order_by("-created_at")[:30])
    selected_job = None
    selected_job_id = request.GET.get("job")
    if selected_job_id:
        try:
            selected_job = next(job for job in jobs if job.id == int(selected_job_id))
        except (StopIteration, ValueError):
            selected_job = None
    if selected_job is None and jobs:
        selected_job = jobs[0]

    queue_summary = {
        "queued": sum(1 for job in jobs if job.status == "QUEUED"),
        "processing": sum(1 for job in jobs if job.status == "PROCESSING"),
        "completed": sum(1 for job in jobs if job.status == "COMPLETED"),
        "failed": sum(1 for job in jobs if job.status == "FAILED"),
    }
    return render(
        request,
        "admin/video_processing.html",
        {
            "jobs": jobs,
            "queue_summary": queue_summary,
            "selected_job": selected_job,
            "selected_job_payload": _job_payload(selected_job) if selected_job else None,
            "selected_violations": _job_violation_rows(selected_job) if selected_job else [],
        },
    )


@admin_required
def review_violation(request, violation_id: int):
    if request.method != "POST":
        return redirect("dashboard:violation_detection")

    violation = get_object_or_404(Violation, pk=violation_id)
    decision = (request.POST.get("decision") or "").strip().upper()
    fine_amount = _parse_decimal(request.POST.get("fine_amount"))
    review_note = (request.POST.get("review_note") or "").strip()

    if decision not in {"APPROVED", "REJECTED"}:
        messages.error(request, "Choose a valid review action.")
        return redirect("dashboard:violation_detection")

    violation.review_status = decision
    violation.review_note = review_note
    violation.reviewed_at = timezone.now()

    if decision == "APPROVED":
        if fine_amount is not None:
            violation.fine_amount = fine_amount
        if violation.fine_amount is not None and violation.fine_amount > 0:
            if violation.payment_status != "PAID":
                violation.payment_status = "PENDING"
        elif violation.payment_status != "PAID":
            violation.payment_status = "UNASSESSED"
    else:
        violation.fine_amount = None
        if violation.payment_status != "PAID":
            violation.payment_status = "DISPUTED"

    violation.save(
        update_fields=[
            "review_status",
            "review_note",
            "reviewed_at",
            "fine_amount",
            "payment_status",
        ]
    )
    _refresh_offender_profile(violation.vehicle_plate)

    messages.success(request, f"Violation #{violation.id} marked as {decision.lower()}.")
    return redirect("dashboard:violation_detection")


@admin_required
def dispute_management(request):
    status_filter = (request.GET.get("status") or "").strip()
    disputes_qs = ViolationDispute.objects.select_related("user", "violation", "violation__video_source").order_by("-created_at")
    if status_filter:
        disputes_qs = disputes_qs.filter(status=status_filter)

    disputes = list(disputes_qs[:200])
    for dispute in disputes:
        dispute.location = dispute.violation.video_source.name if dispute.violation and dispute.violation.video_source else "Unknown Junction"

    summary = {
        "pending": disputes_qs.filter(status="PENDING").count(),
        "under_review": disputes_qs.filter(status="UNDER_REVIEW").count(),
        "approved": disputes_qs.filter(status="APPROVED").count(),
        "rejected": disputes_qs.filter(status="REJECTED").count(),
    }
    return render(
        request,
        "admin/dispute_management.html",
        {"disputes": disputes, "summary": summary, "status_filter": status_filter},
    )


@admin_required
def resolve_dispute(request, dispute_id: int):
    if request.method != "POST":
        return redirect("dashboard:dispute_management")

    dispute = get_object_or_404(ViolationDispute.objects.select_related("violation"), pk=dispute_id)
    decision = (request.POST.get("decision") or "").strip().upper()
    resolution_note = (request.POST.get("resolution_note") or "").strip()
    if decision not in {"UNDER_REVIEW", "APPROVED", "REJECTED"}:
        messages.error(request, "Choose a valid dispute status.")
        return redirect("dashboard:dispute_management")

    dispute.status = decision
    dispute.resolution_note = resolution_note
    dispute.save(update_fields=["status", "resolution_note", "updated_at"])

    violation = dispute.violation
    if decision == "APPROVED":
        violation.review_status = "REJECTED"
        violation.payment_status = "DISPUTED"
        violation.review_note = resolution_note or violation.review_note
        violation.reviewed_at = timezone.now()
        violation.save(update_fields=["review_status", "payment_status", "review_note", "reviewed_at"])
    elif decision == "REJECTED":
        if violation.review_status != "APPROVED":
            violation.review_status = "APPROVED"
        if violation.fine_amount is not None and violation.fine_amount > 0 and violation.payment_status != "PAID":
            violation.payment_status = "PENDING"
        elif violation.payment_status != "PAID":
            violation.payment_status = "UNASSESSED"
        violation.save(update_fields=["review_status", "payment_status"])

    _refresh_offender_profile(violation.vehicle_plate)
    messages.success(request, f"Dispute #{dispute.id} updated to {decision.replace('_', ' ').title()}.")
    return redirect("dashboard:dispute_management")


@admin_required
def alerts_control(request):
    priority_filter = (request.GET.get("priority") or "").strip().upper()
    show_acknowledged = (request.GET.get("acknowledged") or "").strip().lower()

    warning_rows = []
    warnings_qs = BehaviourWarning.objects.select_related("video_source").order_by("-timestamp")
    if priority_filter:
        warnings_qs = warnings_qs.filter(severity=priority_filter)
    if show_acknowledged == "false":
        warnings_qs = warnings_qs.filter(acknowledged=False)

    for warning in warnings_qs[:150]:
        warning_rows.append(
            {
                "id": warning.id,
                "kind": "warning",
                "title": warning.get_warning_type_display() or warning.warning_type,
                "priority": warning.severity,
                "message": warning.message,
                "location": warning.video_source.name if warning.video_source else "Unknown Junction",
                "timestamp": warning.timestamp,
                "acknowledged": warning.acknowledged,
            }
        )

    near_miss_rows = []
    near_miss_qs = NearMiss.objects.select_related("video_source").order_by("-timestamp")
    for near_miss in near_miss_qs[:150]:
        priority = _near_miss_severity(near_miss)
        if priority_filter and priority_filter != priority:
            continue
        near_miss_rows.append(
            {
                "id": near_miss.id,
                "kind": "near_miss",
                "title": "Near-miss detected",
                "priority": priority,
                "message": f"Tracks {near_miss.track_id_1} and {near_miss.track_id_2} entered a conflict zone.",
                "location": near_miss.video_source.name if near_miss.video_source else "Unknown Junction",
                "timestamp": near_miss.timestamp,
                "acknowledged": False,
            }
        )

    alerts = sorted(warning_rows + near_miss_rows, key=lambda item: item["timestamp"], reverse=True)
    summary = {
        "critical": sum(1 for item in alerts if item["priority"] == "CRITICAL"),
        "warning": sum(1 for item in alerts if item["priority"] in {"HIGH", "WARNING"}),
        "acknowledged": sum(1 for item in alerts if item["kind"] == "warning" and item["acknowledged"]),
    }
    return render(
        request,
        "admin/alerts_control.html",
        {
            "alerts": alerts[:200],
            "summary": summary,
            "priority_filter": priority_filter,
            "show_acknowledged": show_acknowledged,
        },
    )


@admin_required
def acknowledge_warning(request, warning_id: int):
    if request.method != "POST":
        return redirect("dashboard:alerts_control")

    warning = get_object_or_404(BehaviourWarning, pk=warning_id)
    warning.acknowledged = True
    warning.save(update_fields=["acknowledged"])
    messages.success(request, f"Warning #{warning.id} acknowledged.")
    return redirect("dashboard:alerts_control")


@admin_required
def system_monitoring(request):
    feed_rows = _feed_monitor_rows()
    completed_jobs = UploadedVideoJob.objects.filter(status="COMPLETED")
    metrics = {
        "active_feeds": len([row for row in feed_rows if row["status"] == "ACTIVE"]),
        "offline_feeds": len([row for row in feed_rows if row["status"] == "OFFLINE"]),
        "avg_capture_fps": round(
            float(VideoFeed.objects.aggregate(value=Avg("fps")).get("value") or 0.0),
            2,
        ),
        "avg_detection_confidence": round(
            float(Violation.objects.filter(detection_confidence__isnull=False).aggregate(value=Avg("detection_confidence")).get("value") or 0.0),
            3,
        ),
        "avg_processing_fps": round(
            float(completed_jobs.aggregate(value=Avg("average_processing_fps")).get("value") or 0.0),
            2,
        ),
    }
    jobs = list(UploadedVideoJob.objects.select_related("video_source").order_by("-created_at")[:20])
    return render(
        request,
        "admin/system_monitoring.html",
        {"feed_rows": feed_rows, "jobs": jobs, "metrics": metrics},
    )


@admin_required
def data_management(request):
    feed_rows = _feed_monitor_rows()
    return render(request, "admin/data_management.html", {"feed_rows": feed_rows})


@admin_required
def update_feed(request, feed_id: int):
    if request.method != "POST":
        return redirect("dashboard:data_management")

    feed = get_object_or_404(VideoFeed, pk=feed_id)
    name = (request.POST.get("name") or feed.name).strip()
    camera_id = (request.POST.get("camera_id") or feed.camera_id).strip()
    file_path = (request.POST.get("file_path") or feed.file_path).strip()
    latitude = request.POST.get("latitude")
    longitude = request.POST.get("longitude")

    try:
        feed.latitude = float(latitude)
        feed.longitude = float(longitude)
    except (TypeError, ValueError):
        messages.error(request, f"Feed {feed.name} was not updated because latitude/longitude are invalid.")
        return redirect("dashboard:data_management")

    if name != feed.name and VideoFeed.objects.filter(name=name).exclude(pk=feed.id).exists():
        messages.error(request, "Feed name must be unique.")
        return redirect("dashboard:data_management")

    feed.name = name
    feed.camera_id = camera_id
    feed.file_path = file_path
    feed.save(update_fields=["name", "camera_id", "file_path", "latitude", "longitude"])
    messages.success(request, f"Feed {feed.name} metadata updated.")
    return redirect("dashboard:data_management")


@admin_required
def system_reports(request):
    total_violations = Violation.objects.count()
    total_near_misses = NearMiss.objects.count()
    total_reports = CitizenReport.objects.count()
    total_heatmaps = TrafficHeatmap.objects.count()

    throughput_labels, throughput_violations = _daily_series(Violation.objects.all(), "timestamp", days=30)
    _, throughput_near_misses = _daily_series(NearMiss.objects.all(), "timestamp", days=30)
    _, throughput_reports = _daily_series(CitizenReport.objects.all(), "timestamp", days=30)

    return render(
        request,
        "admin/system_reports.html",
        {
            "total_violations": total_violations,
            "total_near_misses": total_near_misses,
            "total_reports": total_reports,
            "total_heatmaps": total_heatmaps,
            "throughput_labels": throughput_labels,
            "throughput_violations": throughput_violations,
            "throughput_near_misses": throughput_near_misses,
            "throughput_reports": throughput_reports,
        },
    )


@admin_required
def report_monthly_csv(request):
    response = _csv_response("monthly_safety_report.csv")
    writer = csv.writer(response)
    writer.writerow(["date", "violations", "near_misses", "citizen_reports", "behaviour_warnings"])

    labels, violations = _daily_series(Violation.objects.all(), "timestamp", days=30)
    _, near_misses = _daily_series(NearMiss.objects.all(), "timestamp", days=30)
    _, reports = _daily_series(CitizenReport.objects.all(), "timestamp", days=30)
    _, warnings = _daily_series(BehaviourWarning.objects.all(), "timestamp", days=30)

    for idx, label in enumerate(labels):
        writer.writerow([label, violations[idx], near_misses[idx], reports[idx], warnings[idx]])

    return response


@admin_required
def report_violations_csv(request):
    response = _csv_response("violations_export.csv")
    writer = csv.writer(response)
    writer.writerow(["id", "timestamp", "junction", "violation_type", "severity", "vehicle_plate", "track_id"])

    for item in Violation.objects.select_related("video_source").order_by("-timestamp"):
        writer.writerow(
            [
                item.id,
                item.timestamp.isoformat(),
                item.video_source.name if item.video_source else "",
                item.violation_type,
                item.severity,
                item.vehicle_plate,
                item.track_id,
            ]
        )

    return response


@admin_required
def report_risk_summary_csv(request):
    response = _csv_response("junction_risk_summary.csv")
    writer = csv.writer(response)
    writer.writerow(["junction", "violation_count", "near_miss_count", "risk_factor", "status"])

    for feed in VideoFeed.objects.all().order_by("name"):
        violation_count = Violation.objects.filter(video_source=feed).count()
        near_miss_count = NearMiss.objects.filter(video_source=feed).count()
        risk_score = (violation_count * 1) + (near_miss_count * 5)
        risk_factor = min(100, risk_score * 2)
        status = "HIGH RISK" if risk_factor > 80 else "MODERATE" if risk_factor > 40 else "LOW RISK"

        writer.writerow([feed.name, violation_count, near_miss_count, risk_factor, status])

    return response


@admin_required
def report_monthly_pdf(request):
    labels, violations = _daily_series(Violation.objects.all(), "timestamp", days=30)
    _, near_misses = _daily_series(NearMiss.objects.all(), "timestamp", days=30)
    _, reports = _daily_series(CitizenReport.objects.all(), "timestamp", days=30)
    _, warnings = _daily_series(BehaviourWarning.objects.all(), "timestamp", days=30)

    lines = ["Date | Violations | Near-misses | Citizen reports | Behaviour warnings", "-" * 88]
    for idx, label in enumerate(labels):
        lines.append(
            f"{label} | {violations[idx]} | {near_misses[idx]} | {reports[idx]} | {warnings[idx]}"
        )

    return _pdf_response("monthly_safety_report.pdf", "Monthly Safety Summary", lines)


@admin_required
def report_violations_pdf(request):
    lines = [
        "ID | Timestamp | Junction | Type | Severity | Plate | Track",
        "-" * 88,
    ]
    for item in Violation.objects.select_related("video_source").order_by("-timestamp"):
        lines.append(
            " | ".join(
                [
                    str(item.id),
                    item.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    item.video_source.name if item.video_source else "",
                    item.violation_type,
                    item.severity,
                    item.vehicle_plate,
                    str(item.track_id),
                ]
            )
        )

    return _pdf_response("violations_export.pdf", "Violation Export", lines)


@admin_required
def report_risk_summary_pdf(request):
    lines = [
        "Junction | Violation count | Near-miss count | Risk factor | Status",
        "-" * 88,
    ]
    for feed in VideoFeed.objects.all().order_by("name"):
        violation_count = Violation.objects.filter(video_source=feed).count()
        near_miss_count = NearMiss.objects.filter(video_source=feed).count()
        risk_score = (violation_count * 1) + (near_miss_count * 5)
        risk_factor = min(100, risk_score * 2)
        status = "HIGH RISK" if risk_factor > 80 else "MODERATE" if risk_factor > 40 else "LOW RISK"
        lines.append(
            f"{feed.name} | {violation_count} | {near_miss_count} | {risk_factor} | {status}"
        )

    return _pdf_response("junction_risk_summary.pdf", "Junction Risk Summary", lines)

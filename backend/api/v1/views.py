import base64
import binascii
import os
import uuid
from datetime import timedelta

from django.core.files.base import ContentFile
from django.db.models import Avg, Count
from django.utils import timezone
from rest_framework import status, viewsets
from rest_framework.decorators import api_view
from rest_framework.response import Response

from apps.analytics.models import BehaviourWarning, PedestrianDensity, SignalAdjustment
from apps.heatmaps.models import TrafficHeatmap
from apps.near_miss.models import NearMiss
from apps.offenders.models import Offender
from apps.video_feeds.models import VideoFeed
from apps.violations.models import Violation
from apps.public_portal.models import UserProfile, SafetyAlert, BehaviorScore

from .serializers import (
    BehaviourWarningSerializer,
    NearMissSerializer,
    PedestrianDensitySerializer,
    TrafficHeatmapSerializer,
    VideoFeedSerializer,
    ViolationSerializer,
)


def _operational_feed_queryset():
    return VideoFeed.objects.exclude(file_path__icontains="dataset")


def _operational_violation_queryset():
    return Violation.objects.exclude(video_source__file_path__icontains="dataset")


def _operational_near_miss_queryset():
    return NearMiss.objects.exclude(video_source__file_path__icontains="dataset")


def _operational_warning_queryset():
    return BehaviourWarning.objects.exclude(video_source__file_path__icontains="dataset")


def _operational_pedestrian_queryset():
    return PedestrianDensity.objects.exclude(video_source__file_path__icontains="dataset")


def _operational_heatmap_queryset():
    return TrafficHeatmap.objects.exclude(video_source__file_path__icontains="dataset")


class VideoFeedViewSet(viewsets.ModelViewSet):
    queryset = VideoFeed.objects.none()
    serializer_class = VideoFeedSerializer
    lookup_field = "name"

    def get_queryset(self):
        return _operational_feed_queryset().order_by("-created_at")


class SourceResolutionMixin:
    """Shared helper for source resolution and ingestion authorization."""

    @staticmethod
    def _pop_value(data: dict, key: str):
        value = data.pop(key, None)
        if isinstance(value, list):
            return value[0] if value else None
        return value

    def _is_ingest_authorized(self, request):
        required_api_key = os.getenv("AI_INGEST_API_KEY", "").strip()
        required_bearer = os.getenv("AI_INGEST_BEARER_TOKEN", "").strip()

        if required_api_key:
            sent_api_key = request.headers.get("X-API-Key", "").strip()
            if sent_api_key != required_api_key:
                return False, "Missing or invalid X-API-Key"

        if required_bearer:
            sent_auth = request.headers.get("Authorization", "").strip()
            if sent_auth != f"Bearer {required_bearer}":
                return False, "Missing or invalid Authorization token"

        return True, ""

    def _reject_unauthorized(self, message: str):
        return Response({"detail": message}, status=status.HTTP_401_UNAUTHORIZED)

    def _resolve_video_feed(self, source_value, payload: dict) -> VideoFeed:
        if source_value is None:
            source_value = payload.get("name")
        if source_value is None:
            source_value = "AUTO_SOURCE"

        if isinstance(source_value, int) or (isinstance(source_value, str) and source_value.isdigit()):
            return VideoFeed.objects.get(pk=int(source_value))

        name = str(source_value)
        defaults = {
            "camera_id": str(payload.get("camera_id") or "AUTO"),
            "file_path": str(payload.get("file_path") or name),
            "fps": float(payload.get("fps") or 25.0),
            "recorded_at": payload.get("recorded_at") or timezone.now(),
            "latitude": float(payload.get("latitude") or 0.0),
            "longitude": float(payload.get("longitude") or 0.0),
        }
        video_feed, _ = VideoFeed.objects.get_or_create(name=name, defaults=defaults)
        return video_feed

    @staticmethod
    def _save_violation_evidence(violation: Violation, evidence_base64: str):
        try:
            payload = evidence_base64 or ""
            if "," in payload:
                payload = payload.split(",", 1)[1]
            binary_data = base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error):
            return False

        file_name = f"violation_{violation.id}_{uuid.uuid4().hex[:8]}.jpg"
        violation.evidence_image.save(file_name, ContentFile(binary_data), save=True)
        return True

    @staticmethod
    def _target_signal_duration(pedestrian_count: int) -> int:
        if pedestrian_count >= 30:
            return 75
        if pedestrian_count >= 20:
            return 60
        if pedestrian_count >= 10:
            return 45
        return 30

    def _apply_signal_adjustment(self, video_feed: VideoFeed, pedestrian_count: int):
        last_adj = SignalAdjustment.objects.filter(video_source=video_feed).order_by("-timestamp").first()
        previous_duration = last_adj.new_duration if last_adj else 30
        target_duration = self._target_signal_duration(pedestrian_count)

        if last_adj and (timezone.now() - last_adj.timestamp) < timedelta(seconds=45) and target_duration == previous_duration:
            return None

        if target_duration == previous_duration:
            return None

        reason = (
            f"Pedestrian count {pedestrian_count} adjusted crossing duration "
            f"from {previous_duration}s to {target_duration}s"
        )
        return SignalAdjustment.objects.create(
            video_source=video_feed,
            previous_duration=previous_duration,
            new_duration=target_duration,
            reason=reason,
        )


class ViolationViewSet(SourceResolutionMixin, viewsets.ModelViewSet):
    queryset = Violation.objects.none()
    serializer_class = ViolationSerializer

    def get_queryset(self):
        return _operational_violation_queryset().order_by("-timestamp")

    def create(self, request, *args, **kwargs):
        ok, message = self._is_ingest_authorized(request)
        if not ok:
            return self._reject_unauthorized(message)

        data = request.data.copy()
        source_value = self._pop_value(data, "video_source")
        evidence_b64 = self._pop_value(data, "evidence_image_base64")
        confidence = self._pop_value(data, "confidence")

        if source_value is not None:
            video_feed = self._resolve_video_feed(source_value, data)
            data["video_source"] = video_feed.id
        if confidence not in (None, ""):
            data["detection_confidence"] = confidence

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)
        instance = serializer.save()

        if evidence_b64:
            self._save_violation_evidence(instance, evidence_b64)

        # LINK USER BASED ON PLATE & UPDATE SCORE
        plate = data.get("vehicle_plate")
        if plate and plate != "UNKNOWN":
            profile = UserProfile.objects.filter(vehicle_number=plate).first()
            if profile:
                instance.user = profile.user
                instance.save(update_fields=["user"])
                
                # Deduct score for violation
                score_obj, _ = BehaviorScore.objects.get_or_create(user=profile.user)
                score_obj.score = max(0, score_obj.score - 5.0)
                score_obj.save()

        return Response(serializer.data, status=status.HTTP_201_CREATED)


class NearMissViewSet(SourceResolutionMixin, viewsets.ModelViewSet):
    queryset = NearMiss.objects.none()
    serializer_class = NearMissSerializer

    def get_queryset(self):
        return _operational_near_miss_queryset().order_by("-timestamp")

    def create(self, request, *args, **kwargs):
        ok, message = self._is_ingest_authorized(request)
        if not ok:
            return self._reject_unauthorized(message)

        data = request.data.copy()
        source_value = self._pop_value(data, "video_source")
        if source_value is not None:
            video_feed = self._resolve_video_feed(source_value, data)
            data["video_source"] = video_feed.id

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class BehaviourWarningViewSet(SourceResolutionMixin, viewsets.ModelViewSet):
    queryset = BehaviourWarning.objects.none()
    serializer_class = BehaviourWarningSerializer

    def get_queryset(self):
        return _operational_warning_queryset().order_by("-timestamp")

    def create(self, request, *args, **kwargs):
        ok, message = self._is_ingest_authorized(request)
        if not ok:
            return self._reject_unauthorized(message)

        data = request.data.copy()
        source_value = self._pop_value(data, "video_source")
        if source_value is not None:
            video_feed = self._resolve_video_feed(source_value, data)
            data["video_source"] = video_feed.id

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class PedestrianDensityViewSet(SourceResolutionMixin, viewsets.ModelViewSet):
    queryset = PedestrianDensity.objects.none()
    serializer_class = PedestrianDensitySerializer

    def get_queryset(self):
        return _operational_pedestrian_queryset().order_by("-timestamp")

    def create(self, request, *args, **kwargs):
        ok, message = self._is_ingest_authorized(request)
        if not ok:
            return self._reject_unauthorized(message)

        data = request.data.copy()
        source_value = self._pop_value(data, "video_source")
        video_feed = None
        if source_value is not None:
            video_feed = self._resolve_video_feed(source_value, data)
            data["video_source"] = video_feed.id

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)
        density = serializer.save()

        if video_feed is None and density.video_source:
            video_feed = density.video_source

        if video_feed is not None:
            self._apply_signal_adjustment(video_feed, density.count)

        return Response(serializer.data, status=status.HTTP_201_CREATED)


class TrafficHeatmapViewSet(SourceResolutionMixin, viewsets.ModelViewSet):
    queryset = TrafficHeatmap.objects.none()
    serializer_class = TrafficHeatmapSerializer

    def get_queryset(self):
        return _operational_heatmap_queryset().order_by("-created_at")

    def create(self, request, *args, **kwargs):
        ok, message = self._is_ingest_authorized(request)
        if not ok:
            return self._reject_unauthorized(message)

        data = request.data.copy()
        source_value = self._pop_value(data, "video_source")
        if source_value is not None:
            video_feed = self._resolve_video_feed(source_value, data)
            data["video_source"] = video_feed.id

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data, status=status.HTTP_201_CREATED)


@api_view(["GET"])
def live_summary(request):
    latest_density = _operational_pedestrian_queryset().order_by("-timestamp").first()
    current_pedestrian_count = latest_density.count if latest_density else 0

    recent_density_rows = list(_operational_pedestrian_queryset().order_by("-timestamp")[:100])
    if len(recent_density_rows) >= 2:
        oldest = recent_density_rows[-1].timestamp
        newest = recent_density_rows[0].timestamp
        elapsed = max((newest - oldest).total_seconds(), 1.0)
        detections_per_sec = round(sum(row.count for row in recent_density_rows) / elapsed, 2)
    else:
        detections_per_sec = 0.0

    latest_violation = _operational_violation_queryset().order_by("-timestamp").first()
    main_signal_state = "RED" if latest_violation and latest_violation.violation_type == "RED_LIGHT" else "UNKNOWN"

    now = timezone.now()
    speeding_events_24h = _operational_violation_queryset().filter(
        violation_type="SPEEDING",
        timestamp__gte=now - timedelta(hours=24),
    ).count()

    recent_violations = []
    for violation in _operational_violation_queryset().select_related("video_source").order_by("-timestamp")[:10]:
        recent_violations.append(
            {
                "timestamp": violation.timestamp.isoformat(),
                "timestamp_display": violation.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "violation_type": violation.violation_type,
                "vehicle_plate": violation.vehicle_plate,
                "track_id": violation.track_id,
                "location": violation.video_source.name if violation.video_source else "Unknown Feed",
            }
        )

    recent_warnings = []
    for warning in _operational_warning_queryset().select_related("video_source").order_by("-timestamp")[:10]:
        recent_warnings.append(
            {
                "timestamp": warning.timestamp.isoformat(),
                "timestamp_display": warning.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "warning_type": warning.warning_type,
                "severity": warning.severity,
                "track_id": warning.track_id,
                "message": warning.message,
                "location": warning.video_source.name if warning.video_source else "Unknown Feed",
            }
        )

    per_feed_density = (
        _operational_pedestrian_queryset().values("video_source__name")
        .annotate(avg_count=Avg("count"))
        .order_by("video_source__name")
    )
    per_feed_violations = (
        _operational_violation_queryset().values("video_source__name")
        .annotate(total=Count("id"))
        .order_by("video_source__name")
    )

    feed_names = sorted(
        {
            row["video_source__name"]
            for row in per_feed_density
            if row["video_source__name"]
        }
        | {
            row["video_source__name"]
            for row in per_feed_violations
            if row["video_source__name"]
        }
    )

    density_map = {row["video_source__name"]: round(float(row["avg_count"]), 2) for row in per_feed_density}
    violation_map = {row["video_source__name"]: row["total"] for row in per_feed_violations}

    labels = feed_names[:10]
    density_values = [density_map.get(name, 0) for name in labels]
    violation_values = [violation_map.get(name, 0) for name in labels]

    return Response(
        {
            "current_pedestrian_count": current_pedestrian_count,
            "detections_per_sec": detections_per_sec,
            "main_signal_state": main_signal_state,
            "speeding_events_24h": speeding_events_24h,
            "recent_violations": recent_violations,
            "recent_warnings": recent_warnings,
            "density_chart": {
                "labels": labels,
                "pedestrian_values": density_values,
                "violation_values": violation_values,
            },
        }
    )


@api_view(["GET"])
def citizen_alerts(request):
    alerts = []

    for warning in _operational_warning_queryset().select_related("video_source").order_by("-timestamp")[:25]:
        feed = warning.video_source
        alerts.append(
            {
                "type": "warning",
                "timestamp": warning.timestamp,
                "title": warning.warning_type.replace("_", " ").title(),
                "message": warning.message,
                "severity": warning.severity,
                "location": feed.name if feed else "Unknown Junction",
                "lat": feed.latitude if feed else None,
                "lon": feed.longitude if feed else None,
            }
        )

    for nm in _operational_near_miss_queryset().select_related("video_source").order_by("-timestamp")[:25]:
        feed = nm.video_source
        alerts.append(
            {
                "type": "near_miss",
                "timestamp": nm.timestamp,
                "title": "Near Miss Detected",
                "message": f"Conflict between {nm.class_1} and {nm.class_2} (IoU {round(nm.iou, 3)}).",
                "severity": "CRITICAL" if nm.iou > 0.35 else "HIGH" if nm.iou > 0.2 else "MEDIUM",
                "location": feed.name if feed else "Unknown Junction",
                "lat": feed.latitude if feed else None,
                "lon": feed.longitude if feed else None,
            }
        )

    alerts.sort(key=lambda item: item["timestamp"], reverse=True)

    normalized = []
    for alert in alerts[:40]:
        timestamp = alert["timestamp"]
        normalized.append(
            {
                "type": alert["type"],
                "title": alert["title"],
                "message": alert["message"],
                "severity": alert["severity"],
                "location": alert["location"],
                "lat": alert["lat"],
                "lon": alert["lon"],
                "timestamp": timestamp.isoformat() if timestamp else None,
                "timestamp_display": timestamp.strftime("%Y-%m-%d %H:%M:%S") if timestamp else "",
            }
        )

    return Response({"alerts": normalized})

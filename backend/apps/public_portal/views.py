from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
from datetime import timedelta
from decimal import Decimal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db.models import Avg, Count, Max, Q, Sum
from django.db.models.functions import ExtractHour
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from apps.analytics.models import BehaviourWarning, PedestrianDensity, SignalAdjustment
from apps.heatmaps.models import TrafficHeatmap
from apps.near_miss.models import NearMiss
from apps.public_portal.models import (
    BehaviorScore,
    CitizenReport,
    CitizenVehicle,
    SafetyAlert,
    UserProfile,
    ViolationDispute,
    ViolationPayment,
)
from apps.video_feeds.models import VideoFeed
from apps.violations.models import Violation

PLATE_PATTERN = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
PAYMENT_CURRENCY = "INR"
LOCAL_PAYMENT_PROVIDER = "LOCAL_SIMULATOR"
PAYMENT_METHOD_VALUES = {value for value, _ in ViolationPayment.METHOD_CHOICES}
LIVE_LOCATION_MATCH_RADIUS_KM = 25


def _landing_context(extra: dict | None = None):
    context = {"show_public_chrome": True}
    if extra:
        context.update(extra)
    return context


def _normalize_plate(raw_value: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (raw_value or "").upper())


def _is_valid_plate(raw_value: str | None) -> bool:
    plate = _normalize_plate(raw_value)
    return bool(plate and PLATE_PATTERN.fullmatch(plate))


def _safe_decimal(value: Decimal | None) -> Decimal:
    return value if value is not None else Decimal("0.00")


def _display_currency(amount: Decimal | None) -> str:
    amount = _safe_decimal(amount)
    return f"INR {amount:,.2f}"


def _local_payment_enabled() -> bool:
    return True


def _payment_method_label(method: str) -> str:
    return dict(ViolationPayment.METHOD_CHOICES).get(method, method or "ONLINE")


def _linked_vehicle_queryset(user):
    if not user.is_authenticated:
        return CitizenVehicle.objects.none()
    return CitizenVehicle.objects.filter(user=user).order_by("vehicle_plate")


def _linked_vehicle_plates(user) -> list[str]:
    return list(_linked_vehicle_queryset(user).values_list("vehicle_plate", flat=True))


def _operational_feed_queryset():
    return VideoFeed.objects.exclude(file_path__icontains="dataset")


def _operational_violation_queryset():
    return Violation.objects.filter(Q(video_source__isnull=True) | ~Q(video_source__file_path__icontains="dataset"))


def _operational_near_miss_queryset():
    return NearMiss.objects.filter(Q(video_source__isnull=True) | ~Q(video_source__file_path__icontains="dataset"))


def _operational_warning_queryset():
    return BehaviourWarning.objects.filter(Q(video_source__isnull=True) | ~Q(video_source__file_path__icontains="dataset"))


def _operational_pedestrian_queryset():
    return PedestrianDensity.objects.filter(Q(video_source__isnull=True) | ~Q(video_source__file_path__icontains="dataset"))


def _operational_heatmap_queryset():
    return TrafficHeatmap.objects.filter(Q(video_source__isnull=True) | ~Q(video_source__file_path__icontains="dataset"))


def _approved_violation_queryset():
    return _operational_violation_queryset().filter(review_status="APPROVED")


def _profile_context(request):
    user = request.user
    if user.is_authenticated:
        full_name = user.get_full_name().strip() or user.username
        email = user.email or ""
    else:
        full_name = "Citizen User"
        email = ""
    return {
        "full_name": full_name,
        "email": email,
        "role": "CITIZEN",
        "username": full_name,
    }


def _serialize_near_miss_alert(alert: NearMiss):
    feed = alert.video_source
    return {
        "id": f"near-miss-{alert.id}",
        "title": "Potential Collision Detected",
        "message": f"Near-miss between {alert.class_1} and {alert.class_2} (IoU {round(alert.iou, 3)}).",
        "location": feed.name if feed else "Unknown Junction",
        "severity": "CRITICAL" if alert.iou > 0.35 else "HIGH" if alert.iou > 0.2 else "MEDIUM",
        "timestamp": alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "lat": feed.latitude if feed else None,
        "lon": feed.longitude if feed else None,
        "_ts": alert.timestamp,
    }


def _serialize_warning_alert(alert: BehaviourWarning):
    feed = alert.video_source
    return {
        "id": f"warning-{alert.id}",
        "title": alert.warning_type.replace("_", " ").title(),
        "message": alert.message,
        "location": feed.name if feed else "Unknown Junction",
        "severity": alert.severity,
        "timestamp": alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "lat": feed.latitude if feed else None,
        "lon": feed.longitude if feed else None,
        "_ts": alert.timestamp,
    }


def _combined_alerts(limit: int = 30, video_source_id: int | None = None):
    near_miss_qs = _operational_near_miss_queryset().select_related("video_source")
    warning_qs = _operational_warning_queryset().select_related("video_source")
    if video_source_id:
        near_miss_qs = near_miss_qs.filter(video_source_id=video_source_id)
        warning_qs = warning_qs.filter(video_source_id=video_source_id)

    near_misses = list(near_miss_qs.order_by("-timestamp")[:limit])
    warnings = list(warning_qs.order_by("-timestamp")[:limit])

    alerts = [_serialize_near_miss_alert(item) for item in near_misses]
    alerts.extend(_serialize_warning_alert(item) for item in warnings)
    alerts.sort(key=lambda row: row.get("_ts") or timezone.now(), reverse=True)

    normalized = []
    for row in alerts[:limit]:
        row.pop("_ts", None)
        normalized.append(row)
    return normalized


def _risk_level(violation_count: int, offender: Offender | None = None) -> str:
    if offender and offender.is_blacklisted:
        return "HIGH"
    if violation_count >= 5:
        return "HIGH"
    if violation_count >= 2:
        return "MODERATE"
    return "LOW"


def _user_notifications(user, limit: int = 12):
    if not user.is_authenticated:
        return []

    linked_plates = _linked_vehicle_plates(user)
    notifications = []

    if linked_plates:
        for violation in _approved_violation_queryset().select_related("video_source").filter(vehicle_plate__in=linked_plates).order_by("-timestamp")[:12]:
            notifications.append(
                {
                    "kind": "violation",
                    "title": f"{violation.get_violation_type_display() or violation.violation_type} detected",
                    "message": f"{violation.vehicle_plate} was flagged at {violation.video_source.name if violation.video_source else 'Unknown Junction'}.",
                    "status": violation.payment_status,
                    "timestamp": violation.timestamp,
                    "link": reverse("public_portal:violation_detail", args=[violation.id]),
                }
            )

    for dispute in ViolationDispute.objects.select_related("violation").filter(user=user).order_by("-updated_at")[:8]:
        notifications.append(
            {
                "kind": "dispute",
                "title": f"Dispute {dispute.get_status_display()}",
                "message": f"Violation #{dispute.violation_id} dispute is now {dispute.get_status_display().lower()}.",
                "status": dispute.status,
                "timestamp": dispute.updated_at,
                "link": reverse("public_portal:violation_detail", args=[dispute.violation_id]),
            }
        )

    for payment in ViolationPayment.objects.select_related("violation").filter(user=user).order_by("-updated_at")[:8]:
        notifications.append(
            {
                "kind": "payment",
                "title": f"Payment {payment.get_status_display()}",
                "message": f"{_display_currency(payment.amount)} for violation #{payment.violation_id}.",
                "status": payment.status,
                "timestamp": payment.updated_at,
                "link": reverse("public_portal:violation_detail", args=[payment.violation_id]),
            }
        )

    for report in CitizenReport.objects.filter(user=user).exclude(status="PENDING").order_by("-timestamp")[:8]:
        notifications.append(
            {
                "kind": "report",
                "title": f"Citizen report {report.status.title()}",
                "message": f"Report #{report.id} at {report.location} changed to {report.status.title()}.",
                "status": report.status,
                "timestamp": report.timestamp,
                "link": reverse("public_portal:report_detail", args=[report.id]),
            }
        )

    notifications.sort(key=lambda row: row["timestamp"], reverse=True)
    return notifications[:limit]


def _base_user_context(request):
    linked_vehicles = list(_linked_vehicle_queryset(request.user))
    notifications = _user_notifications(request.user, limit=6) if request.user.is_authenticated else []
    return {
        "user": _profile_context(request),
        "linked_vehicles": linked_vehicles,
        "linked_vehicle_count": len(linked_vehicles),
        "notifications_preview": notifications,
        "notification_count": len(notifications),
    }


def _render_user_page(request, template_name: str, extra: dict | None = None):
    context = _base_user_context(request)
    if extra:
        context.update(extra)
    return render(request, template_name, context)


def _junction_status_rows():
    now = timezone.now()
    feeds = list(_operational_feed_queryset().order_by("name"))
    rows = []

    for feed in feeds:
        latest_density = _operational_pedestrian_queryset().filter(video_source=feed).order_by("-timestamp").first()
        latest_adjustment = SignalAdjustment.objects.filter(video_source=feed).order_by("-timestamp").first()
        latest_heatmap = _operational_heatmap_queryset().filter(video_source=feed).order_by("-created_at").first()

        recent_violations_qs = _operational_violation_queryset().filter(video_source=feed, timestamp__gte=now - timedelta(hours=1))
        recent_warnings_qs = _operational_warning_queryset().filter(
            video_source=feed,
            timestamp__gte=now - timedelta(minutes=30),
        )
        recent_near_miss_qs = _operational_near_miss_queryset().filter(
            video_source=feed,
            timestamp__gte=now - timedelta(hours=1),
        )

        recent_violations = recent_violations_qs.count()
        recent_warnings = recent_warnings_qs.count()
        recent_near_misses = recent_near_miss_qs.count()
        pedestrian_count = latest_density.count if latest_density else 0
        movement_points = (
            len(latest_heatmap.heatmap_json)
            if latest_heatmap and isinstance(latest_heatmap.heatmap_json, list)
            else 0
        )

        activity_score = movement_points + (recent_violations * 25) + (recent_warnings * 10) + (recent_near_misses * 35) + (pedestrian_count * 4)
        if activity_score >= 320 or pedestrian_count >= 25:
            traffic_density = "HIGH"
            congestion = "SEVERE"
        elif activity_score >= 120 or pedestrian_count >= 10:
            traffic_density = "MEDIUM"
            congestion = "MODERATE"
        else:
            traffic_density = "LOW"
            congestion = "FLOWING"

        ped_warning_count = recent_warnings_qs.filter(
            warning_type="PEDESTRIAN_PROXIMITY",
            severity__in=["HIGH", "CRITICAL"],
        ).count()
        person_near_miss_count = recent_near_miss_qs.filter(Q(class_1="person") | Q(class_2="person")).count()
        crossing_risk_count = recent_violations_qs.filter(
            violation_type__in=["RED_LIGHT", "ZEBRA_OBSTRUCTION", "ZBRA_CROSSING"]
        ).count()

        if person_near_miss_count or ped_warning_count:
            pedestrian_indicator = "DANGER"
            pedestrian_reason = "Recent pedestrian conflict or critical proximity warning detected."
        elif pedestrian_count >= 10 or crossing_risk_count:
            pedestrian_indicator = "WAIT"
            pedestrian_reason = "Crossing zone is active or temporarily unsafe for immediate crossing."
        else:
            pedestrian_indicator = "SAFE"
            pedestrian_reason = "No recent pedestrian hazard detected on this junction feed."

        risk_score = (recent_violations * 10) + (recent_near_misses * 30) + (recent_warnings * 8)
        if risk_score >= 40:
            risk_level = "HIGH"
        elif risk_score >= 15:
            risk_level = "MODERATE"
        else:
            risk_level = "SAFE"

        recent_timestamps = [
            item.timestamp
            for item in [
                latest_density,
                latest_adjustment,
                recent_violations_qs.order_by("-timestamp").first(),
                recent_warnings_qs.order_by("-timestamp").first(),
                recent_near_miss_qs.order_by("-timestamp").first(),
            ]
            if item is not None
        ]
        latest_event_at = max(recent_timestamps) if recent_timestamps else feed.recorded_at

        rows.append(
            {
                "id": feed.id,
                "name": feed.name,
                "camera_id": feed.camera_id,
                "latitude": feed.latitude,
                "longitude": feed.longitude,
                "traffic_density": traffic_density,
                "congestion": congestion,
                "pedestrian_indicator": pedestrian_indicator,
                "pedestrian_reason": pedestrian_reason,
                "pedestrian_count": pedestrian_count,
                "movement_points": movement_points,
                "recent_violations": recent_violations,
                "recent_warnings": recent_warnings,
                "recent_near_misses": recent_near_misses,
                "signal_duration": latest_adjustment.new_duration if latest_adjustment else 30,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "latest_event_at": latest_event_at,
                "latest_event_display": latest_event_at.strftime("%Y-%m-%d %H:%M") if latest_event_at else "No data",
            }
        )

    rows.sort(key=lambda row: (row["risk_score"], row["pedestrian_count"]), reverse=True)
    return rows


def _pedestrian_chart_payload(video_source_id: int | None = None):
    last_24_hours = timezone.now() - timedelta(hours=24)
    pedestrian_qs = _operational_pedestrian_queryset().filter(timestamp__gte=last_24_hours)
    if video_source_id is not None:
        pedestrian_qs = pedestrian_qs.filter(video_source_id=video_source_id)

    pedestrian_hourly = (
        pedestrian_qs.annotate(hour=ExtractHour("timestamp"))
        .values("hour")
        .annotate(avg_count=Avg("count"))
        .order_by("hour")
    )
    labels = [f"{int(item['hour']):02d}:00" for item in pedestrian_hourly if item.get("hour") is not None]
    values = [round(float(item["avg_count"]), 2) for item in pedestrian_hourly if item.get("hour") is not None]
    return {"labels": labels, "values": values}


def _vehicle_lookup_context(user, selected_plate: str | None):
    violations = []
    summary = None

    if selected_plate:
        violations_qs = list(
            _approved_violation_queryset().select_related("video_source")
            .filter(vehicle_plate=selected_plate)
            .order_by("-timestamp")
        )
        user_disputes = {
            dispute.violation_id: dispute
            for dispute in ViolationDispute.objects.filter(user=user, violation__vehicle_plate=selected_plate)
        }
        latest_payments = {}
        for payment in ViolationPayment.objects.filter(user=user, violation__vehicle_plate=selected_plate).order_by("-created_at"):
            latest_payments.setdefault(payment.violation_id, payment)

        violations = [
            {
                "id": violation.id,
                "type_label": violation.get_violation_type_display() or violation.violation_type,
                "severity": violation.severity,
                "location": violation.video_source.name if violation.video_source else "Unknown Junction",
                "timestamp": violation.timestamp,
                "timestamp_display": violation.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "payment_status": violation.payment_status,
                "fine_amount": violation.fine_amount,
                "fine_display": _display_currency(violation.fine_amount) if violation.fine_amount else "Awaiting assessment",
                "evidence_url": violation.evidence_image.url if violation.evidence_image else "",
                "detail_url": reverse("public_portal:violation_detail", args=[violation.id]),
                "user_dispute": user_disputes.get(violation.id),
                "payment": latest_payments.get(violation.id),
            }
            for violation in violations_qs
        ]

        paid_total = sum(
            (_safe_decimal(item.fine_amount) for item in violations_qs if item.payment_status == "PAID"),
            Decimal("0.00"),
        )
        pending_total = sum(
            (_safe_decimal(item.fine_amount) for item in violations_qs if item.payment_status == "PENDING"),
            Decimal("0.00"),
        )
        summary = {
            "selected_plate": selected_plate,
            "violation_count": len(violations_qs),
            "pending_fine_total": pending_total,
            "pending_fine_display": _display_currency(pending_total),
            "paid_fine_total": paid_total,
            "paid_fine_display": _display_currency(paid_total),
            "pending_count": sum(1 for item in violations_qs if item.payment_status == "PENDING"),
            "paid_count": sum(1 for item in violations_qs if item.payment_status == "PAID"),
            "unassessed_count": sum(1 for item in violations_qs if item.payment_status == "UNASSESSED"),
            "risk_level": _risk_level(len(violations_qs)),
            "behavior_score": None,
            "is_blacklisted": False,
            "last_seen": violations_qs[0].timestamp.strftime("%Y-%m-%d %H:%M:%S") if violations_qs else "No recorded violations",
        }

    return {
        "selected_plate": selected_plate,
        "vehicle_summary": summary,
        "vehicle_violations": violations,
    }


def _razorpay_credentials():
    return os.getenv("RAZORPAY_KEY_ID", "").strip(), os.getenv("RAZORPAY_KEY_SECRET", "").strip()


def _razorpay_ready() -> bool:
    key_id, key_secret = _razorpay_credentials()
    return bool(key_id and key_secret)


def _razorpay_create_order(*, amount: Decimal, receipt: str, notes: dict[str, str]):
    key_id, key_secret = _razorpay_credentials()
    if not key_id or not key_secret:
        raise RuntimeError("Razorpay credentials are not configured.")

    auth_header = base64.b64encode(f"{key_id}:{key_secret}".encode("utf-8")).decode("ascii")
    payload = {
        "amount": int((amount * Decimal("100")).quantize(Decimal("1"))),
        "currency": PAYMENT_CURRENCY,
        "receipt": receipt,
        "notes": notes,
    }
    request = Request(
        "https://api.razorpay.com/v1/orders",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Basic {auth_header}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(body or f"HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(str(exc.reason)) from exc


def index(request):
    feed_qs = _operational_feed_queryset()
    violation_qs = _operational_violation_queryset()
    near_miss_qs = _operational_near_miss_queryset()
    stats = {
        "cctv_feeds": feed_qs.count(),
        "total_violations": violation_qs.count(),
        "near_miss_events": near_miss_qs.count(),
        "citizen_reports": CitizenReport.objects.count(),
    }
    return render(request, "landing/home.html", _landing_context({"stats": stats}))


def about(request):
    return render(request, "landing/about.html", _landing_context())


def features(request):
    return render(request, "landing/features.html", _landing_context())


def contact(request):
    return render(request, "landing/contact.html", _landing_context())


@login_required(login_url="/accounts/login")
def user_dashboard(request):
    linked_plates = _linked_vehicle_plates(request.user)
    personal_violations_qs = _approved_violation_queryset().filter(vehicle_plate__in=linked_plates).order_by("-timestamp")
    personal_recent = list(personal_violations_qs.select_related("video_source")[:6]) if linked_plates else []

    pending_assessed_qs = (
        personal_violations_qs.filter(payment_status="PENDING", fine_amount__isnull=False)
        if linked_plates
        else Violation.objects.none()
    )
    pending_fines_total = pending_assessed_qs.aggregate(total=Sum("fine_amount")).get("total") if linked_plates else None
    unassessed_violation_count = (
        personal_violations_qs.filter(Q(payment_status="UNASSESSED") | Q(payment_status="PENDING", fine_amount__isnull=True)).count()
        if linked_plates
        else 0
    )

    personal_metrics = {
        "linked_vehicles": len(linked_plates),
        "tracked_violations": personal_violations_qs.count() if linked_plates else 0,
        "pending_fines": _display_currency(pending_fines_total)
        if pending_fines_total is not None
        else "Awaiting assessment"
        if unassessed_violation_count
        else "No pending fines",
        "notifications": len(_user_notifications(request.user, limit=25)),
    }

    recent_personal_violations = [
        {
            "id": violation.id,
            "type_label": violation.get_violation_type_display() or violation.violation_type,
            "location": violation.video_source.name if violation.video_source else "Unknown Junction",
            "timestamp_display": violation.timestamp.strftime("%Y-%m-%d %H:%M"),
            "payment_status": violation.payment_status,
            "fine_display": _display_currency(violation.fine_amount) if violation.fine_amount else "Awaiting assessment",
            "detail_url": reverse("public_portal:violation_detail", args=[violation.id]),
        }
        for violation in personal_recent
    ]

    status_rows = _junction_status_rows()
    mappable_rows = [
        row
        for row in status_rows
        if row["latitude"] is not None
        and row["longitude"] is not None
        and not (float(row["latitude"]) == 0.0 and float(row["longitude"]) == 0.0)
    ]
    dashboard_junctions = []
    for row in mappable_rows:
        chart_payload = _pedestrian_chart_payload(video_source_id=row["id"])
        dashboard_junctions.append(
            {
                "id": row["id"],
                "name": row["name"],
                "camera_id": row["camera_id"],
                "lat": row["latitude"],
                "lon": row["longitude"],
                "traffic_density": row["traffic_density"],
                "congestion": row["congestion"],
                "pedestrian_indicator": row["pedestrian_indicator"],
                "pedestrian_reason": row["pedestrian_reason"],
                "pedestrian_count": row["pedestrian_count"],
                "recent_violations": row["recent_violations"],
                "recent_warnings": row["recent_warnings"],
                "recent_near_misses": row["recent_near_misses"],
                "signal_duration": row["signal_duration"],
                "risk_level": row["risk_level"],
                "risk_score": row["risk_score"],
                "latest_event_display": row["latest_event_display"],
                "chart_labels": chart_payload["labels"],
                "chart_values": chart_payload["values"],
            }
        )

    local_alerts = [
        alert
        for alert in _combined_alerts(limit=20)
        if alert.get("lat") not in (None, 0, 0.0) and alert.get("lon") not in (None, 0, 0.0)
    ]

    context = {
        "personal_metrics": personal_metrics,
        "recent_personal_violations": recent_personal_violations,
        "dashboard_junctions_json": json.dumps(dashboard_junctions),
        "dashboard_alerts_json": json.dumps(local_alerts),
        "has_dashboard_geospatial_data": bool(dashboard_junctions),
        "live_match_radius_km": LIVE_LOCATION_MATCH_RADIUS_KM,
    }
    return _render_user_page(request, "user/user_dashboard.html", context)


def safety_alerts(request):
    context = {"safety_alerts": _combined_alerts(limit=30), "page_title": "Safety Alerts"}
    return _render_user_page(request, "user/safety_alerts.html", context)


@login_required(login_url="/accounts/login")
def user_safety_alerts(request):
    return safety_alerts(request)


def pedestrian_safety(request):
    ped_near_miss = _operational_near_miss_queryset().select_related("video_source").filter(
        Q(class_1="person") | Q(class_2="person")
    ).order_by("-timestamp")[:20]
    ped_warnings = _operational_warning_queryset().select_related("video_source").filter(
        warning_type="PEDESTRIAN_PROXIMITY"
    ).order_by("-timestamp")[:20]

    alerts = []
    for near_miss in ped_near_miss:
        item = _serialize_near_miss_alert(near_miss)
        item["title"] = "Pedestrian Safety Alert"
        alerts.append(item)

    for warning in ped_warnings:
        item = _serialize_warning_alert(warning)
        item["title"] = "Pedestrian Safety Alert"
        alerts.append(item)

    alerts.sort(key=lambda row: row.get("_ts") or timezone.now(), reverse=True)
    for row in alerts:
        row.pop("_ts", None)

    return _render_user_page(
        request,
        "user/safety_alerts.html",
        {"safety_alerts": alerts, "page_title": "Pedestrian Safety"},
    )


@login_required(login_url="/accounts/login")
def traffic_updates(request):
    status_rows = _junction_status_rows()
    selected_id = request.GET.get("junction", "").strip()
    selected_junction = None
    if selected_id.isdigit():
        selected_junction = next((row for row in status_rows if row["id"] == int(selected_id)), None)

    selected_alerts = (
        _combined_alerts(limit=8, video_source_id=selected_junction["id"])
        if selected_junction
        else []
    )
    mappable_rows = [
        row
        for row in status_rows
        if row["latitude"] is not None
        and row["longitude"] is not None
        and not (float(row["latitude"]) == 0.0 and float(row["longitude"]) == 0.0)
    ]
    junctions_json = json.dumps(
        [
            {
                "id": row["id"],
                "name": row["name"],
                "lat": row["latitude"],
                "lon": row["longitude"],
                "risk_level": row["risk_level"],
                "traffic_density": row["traffic_density"],
                "pedestrian_indicator": row["pedestrian_indicator"],
                "congestion": row["congestion"],
                "latest_event_display": row["latest_event_display"],
            }
            for row in mappable_rows
        ]
    )
    return _render_user_page(
        request,
        "user/traffic_updates.html",
        {
            "junction_status_rows": status_rows,
            "selected_junction": selected_junction,
            "selected_alerts": selected_alerts,
            "junctions_json": junctions_json,
            "has_geospatial_data": bool(mappable_rows),
            "live_match_radius_km": LIVE_LOCATION_MATCH_RADIUS_KM,
            "selected_junction_has_geo": bool(
                selected_junction
                and not (
                    float(selected_junction["latitude"]) == 0.0
                    and float(selected_junction["longitude"]) == 0.0
                )
            ),
        },
    )


@login_required(login_url="/accounts/login")
def vehicle_lookup(request):
    search_raw = (request.GET.get("plate") or "").strip()
    selected_plate = None
    plate_validation_error = ""

    if search_raw:
        if _is_valid_plate(search_raw):
            selected_plate = _normalize_plate(search_raw)
        else:
            plate_validation_error = "Use a valid vehicle number format such as KL07AB1234."
    elif _linked_vehicle_queryset(request.user).exists():
        selected_plate = _linked_vehicle_queryset(request.user).first().vehicle_plate

    context = {
        "search_plate_raw": search_raw,
        "plate_validation_error": plate_validation_error,
        "payment_simulator_enabled": _local_payment_enabled(),
    }
    context.update(_vehicle_lookup_context(request.user, selected_plate))
    return _render_user_page(request, "user/vehicle_lookup.html", context)


@login_required(login_url="/accounts/login")
def violation_detail(request, violation_id: int):
    violation = get_object_or_404(
        _approved_violation_queryset().select_related("video_source"),
        pk=violation_id,
        vehicle_plate__in=_linked_vehicle_plates(request.user),
    )
    dispute = ViolationDispute.objects.filter(user=request.user, violation=violation).first()
    payments = list(ViolationPayment.objects.filter(user=request.user, violation=violation).order_by("-created_at"))
    return _render_user_page(
        request,
        "user/violation_detail.html",
        {
            "violation": violation,
            "dispute": dispute,
            "payments": payments,
            "can_pay": bool(violation.fine_amount) and violation.payment_status != "PAID",
            "payment_simulator_enabled": _local_payment_enabled(),
            "payment_methods": ViolationPayment.METHOD_CHOICES,
            "plate_lookup_url": f"{reverse('public_portal:vehicle_lookup')}?plate={violation.vehicle_plate}",
        },
    )


@login_required(login_url="/accounts/login")
def notifications(request):
    items = _user_notifications(request.user, limit=40)
    return _render_user_page(request, "user/notifications.html", {"notifications": items})


@login_required(login_url="/accounts/login")
def awareness_dashboard(request):
    status_rows = _junction_status_rows()
    top_zones = status_rows[:6]
    daily_cutoff = timezone.now() - timedelta(days=7)
    operational_feed_qs = _operational_feed_queryset()
    operational_violation_qs = _operational_violation_queryset()
    operational_near_miss_qs = _operational_near_miss_queryset()
    operational_warning_qs = _operational_warning_queryset()
    daily_violations = operational_violation_qs.filter(timestamp__gte=daily_cutoff)
    awareness_stats = {
        "active_feeds": operational_feed_qs.count(),
        "city_violations": operational_violation_qs.count(),
        "near_miss_events": operational_near_miss_qs.count(),
        "behaviour_warnings": operational_warning_qs.count(),
        "reports_logged": CitizenReport.objects.count(),
    }
    day_labels = []
    violation_series = []
    for offset in range(6, -1, -1):
        day = timezone.localdate() - timedelta(days=offset)
        day_labels.append(day.strftime("%d %b"))
        violation_series.append(daily_violations.filter(timestamp__date=day).count())

    safety_tips = [
        "Slow down before zebra crossings and wait for pedestrians to clear the lane.",
        "Treat repeated hard-brake alerts as an indicator of unsafe following distance.",
        "Avoid junctions marked high-risk during dense evening traffic when possible.",
        "Use linked vehicle tracking to review violations early before fines accumulate.",
    ]
    return _render_user_page(
        request,
        "user/awareness_dashboard.html",
        {
            "awareness_stats": awareness_stats,
            "top_zones": top_zones,
            "alert_preview": _combined_alerts(limit=6),
            "day_labels": day_labels,
            "violation_series": violation_series,
            "safety_tips": safety_tips,
        },
    )


@login_required(login_url="/accounts/login")
def report_incident(request):
    if request.method == "POST":
        report_type = request.POST.get("incident_type") or "OTHER"
        if report_type == "BEHAVIOUR":
            report_type = "VIOLATION"
        elif report_type in {"SIGNAL", "PEDESTRIAN"}:
            report_type = "HAZARD"
        elif report_type != "ACCIDENT":
            report_type = "OTHER"

        CitizenReport.objects.create(
            user=request.user,
            report_type=report_type,
            location=request.POST.get("location", "").strip(),
            description=request.POST.get("description", "").strip(),
            image=request.FILES.get("attachment"),
            status="PENDING",
        )
        messages.success(request, "Incident report submitted successfully.")
        return redirect("public_portal:my_reports")

    return _render_user_page(request, "user/report_incident.html")


@login_required(login_url="/accounts/login")
def my_reports(request):
    reports = CitizenReport.objects.filter(user=request.user).order_by("-timestamp")[:100]
    return _render_user_page(request, "user/my_reports.html", {"my_reports": reports})


@login_required(login_url="/accounts/login")
def report_detail(request, report_id: int):
    report = get_object_or_404(CitizenReport, pk=report_id, user=request.user)
    return _render_user_page(request, "user/report_detail.html", {"report": report})


@login_required(login_url="/accounts/login")
def profile(request):
    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()
        if full_name:
            parts = full_name.split(" ", 1)
            request.user.first_name = parts[0]
            request.user.last_name = parts[1] if len(parts) > 1 else ""
            request.user.save(update_fields=["first_name", "last_name"])
            messages.success(request, "Account profile updated.")
        return redirect("public_portal:profile")

    recent_payments = ViolationPayment.objects.filter(user=request.user).order_by("-created_at")[:5]
    recent_disputes = ViolationDispute.objects.filter(user=request.user).order_by("-created_at")[:5]
    return _render_user_page(
        request,
        "user/profile.html",
        {"recent_payments": recent_payments, "recent_disputes": recent_disputes},
    )


@login_required(login_url="/accounts/login")
@require_POST
def link_vehicle(request):
    raw_plate = request.POST.get("vehicle_plate", "")
    nickname = (request.POST.get("nickname") or "").strip()
    normalized = _normalize_plate(raw_plate)

    if not _is_valid_plate(raw_plate):
        messages.error(request, "Enter a valid vehicle number before linking it to your account.")
        return redirect("public_portal:vehicle_lookup")

    vehicle, created = CitizenVehicle.objects.get_or_create(
        user=request.user,
        vehicle_plate=normalized,
        defaults={"nickname": nickname},
    )
    if not created and nickname and vehicle.nickname != nickname:
        vehicle.nickname = nickname
        vehicle.save(update_fields=["nickname", "updated_at"])

    if created:
        messages.success(request, f"{normalized} linked to your citizen account.")
    else:
        messages.info(request, f"{normalized} is already linked to your account.")
    return redirect(f"{reverse('public_portal:vehicle_lookup')}?plate={normalized}")


@login_required(login_url="/accounts/login")
@require_POST
def unlink_vehicle(request, vehicle_id: int):
    vehicle = get_object_or_404(CitizenVehicle, pk=vehicle_id, user=request.user)
    plate = vehicle.vehicle_plate
    vehicle.delete()
    messages.info(request, f"{plate} was removed from your linked vehicles.")
    return redirect("public_portal:vehicle_lookup")


@login_required(login_url="/accounts/login")
@require_POST
def raise_violation_dispute(request, violation_id: int):
    violation = get_object_or_404(Violation, pk=violation_id)
    reason = (request.POST.get("reason") or "").strip()
    proof = request.FILES.get("proof")

    if len(reason) < 15:
        messages.error(request, "Provide a clear dispute reason with at least 15 characters.")
        return redirect("public_portal:violation_detail", violation_id=violation.id)

    dispute, created = ViolationDispute.objects.get_or_create(
        user=request.user,
        violation=violation,
        defaults={"reason": reason, "proof": proof},
    )
    if not created:
        messages.info(request, "A dispute has already been raised for this violation from your account.")
        return redirect("public_portal:violation_detail", violation_id=violation.id)

    if violation.payment_status != "PAID":
        violation.payment_status = "DISPUTED"
        violation.save(update_fields=["payment_status"])

    messages.success(request, "Dispute submitted. Traffic authority review is pending.")
    return redirect("public_portal:violation_detail", violation_id=violation.id)


@login_required(login_url="/accounts/login")
@require_POST
def create_violation_payment_order(request, violation_id: int):
    violation = get_object_or_404(
        _approved_violation_queryset(),
        pk=violation_id,
        vehicle_plate__in=_linked_vehicle_plates(request.user),
    )

    if not violation.fine_amount or violation.fine_amount <= 0:
        return JsonResponse({"error": "Fine has not been assessed for this violation yet."}, status=400)

    if ViolationDispute.objects.filter(
        user=request.user,
        violation=violation,
        status__in=["PENDING", "UNDER_REVIEW"],
    ).exists():
        return JsonResponse({"error": "This violation is under dispute and cannot be paid right now."}, status=400)

    if violation.payment_status == "PAID":
        return JsonResponse({"error": "This violation is already marked as paid."}, status=400)
    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else {}
    except json.JSONDecodeError:
        payload = {}

    method = (payload.get("method") or request.POST.get("method") or "UPI").strip().upper()
    if method not in PAYMENT_METHOD_VALUES:
        return JsonResponse({"error": "Choose a valid payment method."}, status=400)

    order_id = f"LOCAL-ORD-{violation.id}-{timezone.now().strftime('%Y%m%d%H%M%S')}"

    payment = ViolationPayment.objects.create(
        user=request.user,
        violation=violation,
        amount=violation.fine_amount,
        method=method,
        gateway_provider=LOCAL_PAYMENT_PROVIDER,
        gateway_order_id=order_id,
        status="PENDING_GATEWAY",
    )

    if violation.payment_status != "PAID":
        violation.payment_status = "PENDING"
        violation.save(update_fields=["payment_status"])

    return JsonResponse(
        {
            "mode": "DUMMY",
            "amount": str(violation.fine_amount),
            "amount_display": _display_currency(violation.fine_amount),
            "currency": PAYMENT_CURRENCY,
            "order_id": order_id,
            "payment_record_id": payment.id,
            "method": method,
            "method_label": _payment_method_label(method),
            "name": "Traffic Safety AI Local Payment",
            "description": f"Violation #{violation.id} dummy payment",
        }
    )


@login_required(login_url="/accounts/login")
@require_POST
def complete_violation_payment(request, violation_id: int):
    violation = get_object_or_404(
        _approved_violation_queryset(),
        pk=violation_id,
        vehicle_plate__in=_linked_vehicle_plates(request.user),
    )
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid payment payload."}, status=400)

    order_id = (payload.get("order_id") or "").strip()
    payment_id = (payload.get("payment_id") or "").strip()
    signature = (payload.get("signature") or "").strip()
    payment_record_id = payload.get("payment_record_id")
    method = (payload.get("method") or "").strip().upper()

    if not payment_record_id:
        return JsonResponse({"error": "Missing payment confirmation details."}, status=400)

    payment = get_object_or_404(
        ViolationPayment,
        pk=payment_record_id,
        violation=violation,
        user=request.user,
    )

    if payment.gateway_provider == LOCAL_PAYMENT_PROVIDER:
        if payment.status == "COMPLETED":
            return JsonResponse({"ok": True, "mode": "DUMMY", "already_paid": True})

        if method and method in PAYMENT_METHOD_VALUES:
            payment.method = method
        payment.gateway_order_id = order_id or payment.gateway_order_id or f"LOCAL-ORD-{violation.id}"
        payment.gateway_payment_id = payment_id or f"LOCAL-PAY-{violation.id}-{timezone.now().strftime('%Y%m%d%H%M%S')}"
        payment.gateway_signature = signature
        payment.status = "COMPLETED"
        payment.paid_at = timezone.now()
        payment.save(
            update_fields=[
                "method",
                "gateway_order_id",
                "gateway_payment_id",
                "gateway_signature",
                "status",
                "paid_at",
                "updated_at",
            ]
        )

        violation.payment_status = "PAID"
        violation.payment_recorded_at = timezone.now()
        violation.save(update_fields=["payment_status", "payment_recorded_at"])
        return JsonResponse({"ok": True, "mode": "DUMMY"})

    _, key_secret = _razorpay_credentials()
    if not key_secret:
        return JsonResponse({"error": "Razorpay secret is not configured."}, status=503)

    if not all([order_id, payment_id, signature]):
        return JsonResponse({"error": "Missing payment confirmation details."}, status=400)

    expected_signature = hmac.new(
        key_secret.encode("utf-8"),
        f"{order_id}|{payment_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected_signature, signature):
        payment.status = "FAILED"
        payment.save(update_fields=["status", "updated_at"])
        return JsonResponse({"error": "Payment signature verification failed."}, status=400)

    payment.gateway_order_id = order_id
    payment.gateway_payment_id = payment_id
    payment.gateway_signature = signature
    payment.status = "COMPLETED"
    payment.paid_at = timezone.now()
    payment.save(
        update_fields=[
            "gateway_order_id",
            "gateway_payment_id",
            "gateway_signature",
            "status",
            "paid_at",
            "updated_at",
        ]
    )

    violation.payment_status = "PAID"
    violation.payment_recorded_at = timezone.now()
    violation.save(update_fields=["payment_status", "payment_recorded_at"])

    return JsonResponse({"ok": True})


# --- NEW DASHBOARD VIEWS ---

@login_required(login_url="/accounts/login")
def user_dashboard_home(request):
    """🔹 1. Dashboard Home"""
    profile, _ = UserProfile.objects.get_or_create(user=request.user)
    violations = Violation.objects.filter(user=request.user).order_by("-timestamp")
    alerts = SafetyAlert.objects.filter(user=request.user).order_by("-timestamp")
    score_obj = BehaviorScore.objects.filter(user=request.user).last()
    
    total_violations = violations.count()
    safety_score = score_obj.score if score_obj else 100.0
    
    # Today's status
    today = timezone.now().date()
    today_violations = violations.filter(timestamp__date=today).count()
    today_alerts = alerts.filter(timestamp__date=today).count()
    status = "Safe" if (today_violations == 0 and today_alerts == 0) else "Warning"
    
    last_event = violations.first() or alerts.first()
    last_activity = last_event.timestamp if last_event else None

    from django.core.serializers import serialize
    import json
    junctions = VideoFeed.objects.all()
    junctions_json = json.dumps([
        {
            "id": j.id,
            "name": j.name,
            "lat": float(j.latitude) if j.latitude else None,
            "lon": float(j.longitude) if j.longitude else None,
        } for j in junctions if j.latitude and j.longitude
    ])

    context = {
        "profile": profile,
        "status": status,
        "violation_count": total_violations,
        "last_activity": last_activity,
        "safety_score": safety_score,
        "recent_violations": violations[:5],
        "recent_alerts": alerts[:5],
        "junctions_json": junctions_json,
        "page_title": "Dashboard Home"
    }
    return _render_user_page(request, "user/dashboard_home.html", context)

@login_required(login_url="/accounts/login")
def driving_activity(request):
    """🔹 2. Driving Activity Page"""
    alerts = SafetyAlert.objects.filter(user=request.user).order_by("-timestamp")
    violations = Violation.objects.filter(user=request.user).order_by("-timestamp")
    
    events = []
    for a in alerts:
        events.append({
            'type': 'Alert', 
            'event_type': a.alert_type, 
            'severity': a.severity, 
            'timestamp': a.timestamp, 
            'location': a.location or "Detected by Camera"
        })
    for v in violations:
        events.append({
            'type': 'Violation', 
            'event_type': v.get_violation_type_display(), 
            'severity': v.severity, 
            'timestamp': v.timestamp, 
            'location': v.video_source.name if v.video_source else "Unknown Junction"
        })
    
    events.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return _render_user_page(request, "user/driving_activity.html", {
        "events": events,
        "page_title": "Driving Activity"
    })

@login_required(login_url="/accounts/login")
def violation_history(request):
    """🔹 3. Violation History Page"""
    violations = Violation.objects.filter(user=request.user).order_by("-timestamp")
    
    # Filtering logic
    v_type = request.GET.get('type')
    if v_type:
        violations = violations.filter(violation_type=v_type)
        
    return _render_user_page(request, "user/violation_history.html", {
        "violations": violations,
        "violation_types": Violation.VIOLATION_TYPES,
        "page_title": "Violation History"
    })

@login_required(login_url="/accounts/login")
def behavior_analysis(request):
    """🔹 5. Behavior Analysis Page"""
    violations = Violation.objects.filter(user=request.user)
    alerts = SafetyAlert.objects.filter(user=request.user)
    
    # Aggregate data for Chart.js
    labels = ["Safe Driving", "Warning Events", "Violations"]
    # Mock aggregation for visual excellence
    data = [100 - (violations.count() + alerts.count()), alerts.count(), violations.count()]
    
    score_history = BehaviorScore.objects.filter(user=request.user).order_by("updated_at")
    
    chart_data = {
        "labels": labels,
        "values": data
    }
    
    return _render_user_page(request, "user/behavior_analysis.html", {
        "chart_data_json": json.dumps(chart_data),
        "score_history": score_history,
        "page_title": "Behavior Analysis"
    })

@login_required(login_url="/accounts/login")
def blacklist_status(request):
    """🔹 6. Blacklist / Warning Status Page"""
    violation_count = Violation.objects.filter(user=request.user).count()
    
    status = "Normal"
    message = "Your driving record is within safe limits. Keep up the good work!"
    color = "emerald"
    
    if violation_count >= 10:
        status = "High Risk"
        message = "Critical: You have exceeded the violation limit. Your license may be suspended."
        color = "rose"
    elif violation_count >= 5:
        status = "Under Observation"
        message = "Warning: Several violations recorded recently. Please drive cautiously."
        color = "amber"
        
    return _render_user_page(request, "user/blacklist_status.html", {
        "status": status,
        "message": message,
        "color": color,
        "violation_count": violation_count,
        "page_title": "Status & Warnings"
    })

@login_required(login_url="/accounts/login")
def profile_page(request):
    """🔹 8. Profile Page"""
    profile, _ = UserProfile.objects.get_or_create(user=request.user)
    violation_count = Violation.objects.filter(user=request.user).count()
    
    return _render_user_page(request, "user/profile_page.html", {
        "profile": profile,
        "violation_count": violation_count,
        "page_title": "User Profile"
    })

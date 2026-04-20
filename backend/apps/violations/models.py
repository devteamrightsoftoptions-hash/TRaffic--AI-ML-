from django.db import models
from django.conf import settings

from apps.video_feeds.models import VideoFeed


class Violation(models.Model):
    VIOLATION_TYPES = [
        ("RED_LIGHT", "Red Light Jumping"),
        ("SPEEDING", "Overspeeding"),
        ("ZEBRA_OBSTRUCTION", "Unsafe Zebra Crossing"),
        ("ZBRA_CROSSING", "Unsafe Zebra Crossing (Legacy)"),
        ("WRONG_WAY", "Wrong Way Driving"),
    ]
    SEVERITY_LEVELS = [
        ("LOW", "Low"),
        ("MEDIUM", "Medium"),
        ("HIGH", "High"),
        ("CRITICAL", "Critical"),
    ]
    PAYMENT_STATUSES = [
        ("UNASSESSED", "Unassessed"),
        ("PENDING", "Pending Payment"),
        ("PAID", "Paid"),
        ("DISPUTED", "Under Dispute"),
    ]
    REVIEW_STATUSES = [
        ("PENDING_REVIEW", "Pending Review"),
        ("APPROVED", "Approved"),
        ("REJECTED", "Rejected"),
    ]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="violations", null=True, blank=True)
    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name="violations", null=True)
    violation_type = models.CharField(max_length=50, choices=VIOLATION_TYPES)
    severity = models.CharField(max_length=20, choices=SEVERITY_LEVELS)
    track_id = models.IntegerField()
    timestamp = models.DateTimeField()
    frame_index = models.IntegerField()
    evidence_image = models.ImageField(upload_to="violations/", null=True, blank=True)
    vehicle_plate = models.CharField(max_length=20, default="UNKNOWN")
    detection_confidence = models.FloatField(null=True, blank=True)
    fine_amount = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    payment_status = models.CharField(max_length=20, choices=PAYMENT_STATUSES, default="UNASSESSED")
    review_status = models.CharField(max_length=20, choices=REVIEW_STATUSES, default="PENDING_REVIEW")
    review_note = models.TextField(blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    payment_recorded_at = models.DateTimeField(null=True, blank=True)
    processed = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.violation_type} - {self.timestamp}"

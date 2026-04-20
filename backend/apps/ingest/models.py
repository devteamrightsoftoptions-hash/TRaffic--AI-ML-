from django.conf import settings
from django.db import models

from apps.video_feeds.models import VideoFeed


class UploadedVideoJob(models.Model):
    STATUS_CHOICES = [
        ("UPLOADING", "Uploading"),
        ("QUEUED", "Queued"),
        ("PROCESSING", "Processing"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    ]

    submitted_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="uploaded_video_jobs",
    )
    video_source = models.ForeignKey(
        VideoFeed,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="upload_jobs",
    )
    display_name = models.CharField(max_length=255)
    camera_id = models.CharField(max_length=50, blank=True)
    uploaded_file = models.FileField(upload_to="ingest/uploads/")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="UPLOADING")
    frame_count = models.IntegerField(default=0)
    fps = models.FloatField(default=0.0)
    average_processing_fps = models.FloatField(default=0.0)
    detected_violations = models.IntegerField(default=0)
    detected_near_misses = models.IntegerField(default=0)
    detected_warnings = models.IntegerField(default=0)
    error_message = models.TextField(blank=True)
    processing_log = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.display_name} ({self.status})"

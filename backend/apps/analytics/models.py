from django.db import models
from django.utils import timezone

from apps.video_feeds.models import VideoFeed


class PedestrianDensity(models.Model):
    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name="densities", null=True)
    count = models.IntegerField()
    frame_index = models.IntegerField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Density {self.count} at {self.timestamp}"


class SignalAdjustment(models.Model):
    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name="signal_adjustments", null=True)
    previous_duration = models.IntegerField(default=30)
    new_duration = models.IntegerField(default=45)
    reason = models.CharField(max_length=255)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Signal adjustment at {self.timestamp}: {self.reason}"


class BehaviourWarning(models.Model):
    WARNING_TYPES = [
        ("OVERSPEED_RISK", "Overspeed Risk"),
        ("HARD_BRAKE", "Sudden Hard Brake"),
        ("PEDESTRIAN_PROXIMITY", "Pedestrian Proximity"),
    ]
    SEVERITY_LEVELS = [
        ("LOW", "Low"),
        ("MEDIUM", "Medium"),
        ("HIGH", "High"),
        ("CRITICAL", "Critical"),
    ]

    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name="behaviour_warnings", null=True)
    warning_type = models.CharField(max_length=50, choices=WARNING_TYPES)
    severity = models.CharField(max_length=20, choices=SEVERITY_LEVELS, default="MEDIUM")
    message = models.CharField(max_length=255)
    track_id = models.IntegerField()
    frame_index = models.IntegerField(default=0)
    timestamp = models.DateTimeField(default=timezone.now)
    acknowledged = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.warning_type} (track {self.track_id}) @ {self.timestamp}"


class TrafficSnapshot(models.Model):
    SIGNAL_STATES = [
        ("RED", "Red"),
        ("GREEN", "Green"),
        ("YELLOW", "Yellow"),
        ("UNKNOWN", "Unknown"),
    ]

    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name="traffic_snapshots", null=True)
    frame_index = models.IntegerField(default=0)
    timestamp = models.DateTimeField(default=timezone.now)
    vehicle_count = models.IntegerField(default=0)
    pedestrian_count = models.IntegerField(default=0)
    active_violations = models.IntegerField(default=0)
    signal_state = models.CharField(max_length=20, choices=SIGNAL_STATES, default="UNKNOWN")

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return (
            f"Snapshot {self.video_source} @ {self.timestamp}: "
            f"vehicles={self.vehicle_count}, pedestrians={self.pedestrian_count}"
        )

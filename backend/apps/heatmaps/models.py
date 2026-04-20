from django.db import models
from apps.video_feeds.models import VideoFeed

class TrafficHeatmap(models.Model):
    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name='heatmaps', null=True)
    heatmap_json = models.JSONField()
    event_type = models.CharField(max_length=50, default='TRAFFIC_DENSITY')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Heatmap for {self.video_source} at {self.created_at}"

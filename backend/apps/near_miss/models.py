from django.db import models
from apps.video_feeds.models import VideoFeed

class NearMiss(models.Model):
    video_source = models.ForeignKey(VideoFeed, on_delete=models.CASCADE, related_name='near_misses', null=True)
    track_id_1 = models.IntegerField()
    track_id_2 = models.IntegerField()
    class_1 = models.CharField(max_length=20, default='unknown')
    class_2 = models.CharField(max_length=20, default='unknown')
    iou = models.FloatField()
    timestamp = models.DateTimeField()
    frame_index = models.IntegerField()
    
    def __str__(self):
        return f"Near Miss {self.track_id_1} & {self.track_id_2} at {self.timestamp}"

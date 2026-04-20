from django.db import models

class VideoFeed(models.Model):
    name = models.CharField(max_length=255, unique=True)
    camera_id = models.CharField(max_length=50)
    file_path = models.CharField(max_length=500)
    fps = models.FloatField()
    recorded_at = models.DateTimeField()
    latitude = models.FloatField(default=0.0)
    longitude = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

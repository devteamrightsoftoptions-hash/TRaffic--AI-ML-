from django.db import models
from django.contrib.auth.models import User


class Junction(models.Model):
    RISK_LEVELS = [
        ('low', 'Low Risk'),
        ('medium', 'Medium Risk'),
        ('high', 'High Risk'),
    ]
    name = models.CharField(max_length=100)
    location = models.CharField(max_length=200)
    camera_id = models.CharField(max_length=50, blank=True)
    risk_level = models.CharField(max_length=10, choices=RISK_LEVELS, default='low')
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class VideoUpload(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE)
    junction = models.ForeignKey(Junction, on_delete=models.SET_NULL, null=True)
    video_file = models.FileField(upload_to='videos/')
    upload_date = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    processed_at = models.DateTimeField(null=True, blank=True)
    total_frames = models.IntegerField(default=0)
    violations_detected = models.IntegerField(default=0)
    pedestrians_detected = models.IntegerField(default=0)
    vehicles_detected = models.IntegerField(default=0)
    processing_notes = models.TextField(blank=True)

    def __str__(self):
        return f"Video by {self.uploaded_by.username} - {self.junction} ({self.status})"

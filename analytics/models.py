from django.db import models


class PedestrianDensityLog(models.Model):
    junction = models.ForeignKey('detection.Junction', on_delete=models.CASCADE)
    timestamp = models.DateTimeField(auto_now_add=True)
    pedestrian_count = models.IntegerField(default=0)
    signal_adjusted = models.BooleanField(default=False)
    original_timing = models.IntegerField(default=30)
    adjusted_timing = models.IntegerField(default=30)

    def __str__(self):
        return f"{self.junction} - {self.pedestrian_count} pedestrians at {self.timestamp}"


class SignalAdjustmentLog(models.Model):
    junction = models.ForeignKey('detection.Junction', on_delete=models.CASCADE)
    timestamp = models.DateTimeField(auto_now_add=True)
    pedestrian_count = models.IntegerField(default=0)
    adjustment_seconds = models.IntegerField(default=0)

    def __str__(self):
        return f"{self.junction} signal adjusted by {self.adjustment_seconds}s"

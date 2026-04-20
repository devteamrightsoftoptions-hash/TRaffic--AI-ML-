from django.db import models

class Offender(models.Model):
    vehicle_plate = models.CharField(max_length=20, unique=True)
    violation_count = models.IntegerField(default=0)
    is_blacklisted = models.BooleanField(default=False)
    last_violation = models.DateTimeField(null=True, blank=True)
    behavior_score = models.FloatField(default=100.0)

    def __str__(self):
        return self.vehicle_plate

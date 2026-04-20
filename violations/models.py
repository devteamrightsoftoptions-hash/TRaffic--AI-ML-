from django.db import models
from django.contrib.auth.models import User


class Vehicle(models.Model):
    VEHICLE_TYPES = [
        ('car', 'Car'),
        ('bike', 'Motorcycle'),
        ('truck', 'Truck'),
        ('bus', 'Bus'),
        ('auto', 'Auto Rickshaw'),
        ('other', 'Other'),
    ]
    plate_number = models.CharField(max_length=20, unique=True)
    owner_name = models.CharField(max_length=100)
    owner_email = models.EmailField(blank=True)
    owner_phone = models.CharField(max_length=15, blank=True)
    vehicle_type = models.CharField(max_length=20, choices=VEHICLE_TYPES, default='car')
    registered_date = models.DateField(null=True, blank=True)
    violation_count = models.IntegerField(default=0)

    def __str__(self):
        return f"{self.plate_number} ({self.owner_name})"

    def update_violation_count(self):
        self.violation_count = self.violations.count()
        self.save()
        # Check for blacklist threshold
        from django.conf import settings
        threshold = getattr(settings, 'BLACKLIST_THRESHOLD', 5)
        if self.violation_count >= threshold:
            BlacklistEntry.objects.get_or_create(
                vehicle=self,
                defaults={
                    'reason': f'Exceeded {threshold} violations',
                    'is_active': True
                }
            )


class Violation(models.Model):
    VIOLATION_TYPES = [
        ('red_light', 'Red Light Jumping'),
        ('overspeeding', 'Overspeeding near Crossing'),
        ('unsafe_behavior', 'Unsafe Behavior near Pedestrian'),
        ('wrong_side', 'Wrong Side Driving'),
        ('no_helmet', 'No Helmet'),
        ('no_seatbelt', 'No Seatbelt'),
        ('mobile_phone', 'Mobile Phone Use While Driving'),
        ('near_miss', 'Near Miss Incident'),
    ]
    STATUS_CHOICES = [
        ('pending', 'Pending Review'),
        ('confirmed', 'Confirmed'),
        ('disputed', 'Disputed'),
        ('dismissed', 'Dismissed'),
    ]
    vehicle = models.ForeignKey(Vehicle, on_delete=models.CASCADE, related_name='violations')
    junction = models.ForeignKey('detection.Junction', on_delete=models.SET_NULL, null=True, related_name='violations')
    source_upload = models.ForeignKey(
        'detection.VideoUpload',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='violations',
    )
    violation_type = models.CharField(max_length=30, choices=VIOLATION_TYPES)
    timestamp = models.DateTimeField(auto_now_add=True)
    video_evidence = models.ImageField(upload_to='evidence/', null=True, blank=True)
    confidence_score = models.FloatField(default=0.0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='confirmed')
    description = models.TextField(blank=True)
    frame_number = models.IntegerField(default=0)

    def __str__(self):
        return f"{self.vehicle.plate_number} - {self.violation_type} at {self.timestamp.strftime('%Y-%m-%d %H:%M')}"

    def _calculate_fine_amount(self):
        from django.conf import settings

        fine_amounts = getattr(settings, 'FINE_AMOUNTS', {})
        fine = fine_amounts.get(self.violation_type, 500)
        if BlacklistEntry.objects.filter(vehicle=self.vehicle, is_active=True).exists():
            fine *= 2
        return fine

    def _sync_challan_for_status(self):
        from challans.models import Challan
        from datetime import timedelta
        from django.utils import timezone

        challan = getattr(self, 'challan', None)

        if self.status == 'confirmed':
            if challan:
                if challan.status in {'waived', 'disputed'}:
                    challan.status = 'pending'
                    challan.save(update_fields=['status'])
                return

            Challan.objects.create(
                violation=self,
                fine_amount=self._calculate_fine_amount(),
                due_date=timezone.now().date() + timedelta(days=30),
            )
            return

        if not challan or challan.status == 'paid':
            return

        status_map = {
            'pending': 'pending',
            'disputed': 'disputed',
            'dismissed': 'waived',
        }
        mapped_status = status_map.get(self.status)
        if mapped_status and challan.status != mapped_status:
            challan.status = mapped_status
            challan.save(update_fields=['status'])

    def save(self, *args, **kwargs):
        is_new = self.pk is None
        super().save(*args, **kwargs)
        if is_new:
            self.vehicle.update_violation_count()
        self._sync_challan_for_status()


class NearMissIncident(models.Model):
    SEVERITY_CHOICES = [
        ('low', 'Low'),
        ('medium', 'Medium'),
        ('high', 'High'),
    ]
    junction = models.ForeignKey('detection.Junction', on_delete=models.SET_NULL, null=True)
    source_upload = models.ForeignKey(
        'detection.VideoUpload',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='near_miss_incidents',
    )
    timestamp = models.DateTimeField(auto_now_add=True)
    vehicles_involved = models.CharField(max_length=200, blank=True)
    pedestrian_count = models.IntegerField(default=0)
    severity = models.CharField(max_length=10, choices=SEVERITY_CHOICES, default='medium')
    image_evidence = models.ImageField(upload_to='near_miss/', null=True, blank=True)
    description = models.TextField(blank=True)

    def __str__(self):
        return f"Near Miss at {self.junction} - {self.severity} - {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


class BlacklistEntry(models.Model):
    vehicle = models.OneToOneField(Vehicle, on_delete=models.CASCADE, related_name='blacklist')
    reason = models.TextField()
    date_added = models.DateTimeField(auto_now_add=True)
    added_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    is_active = models.BooleanField(default=True)

    def __str__(self):
        return f"Blacklisted: {self.vehicle.plate_number}"


class UserViolationReport(models.Model):
    REPORT_STATUS_CHOICES = [
        ('submitted', 'Submitted'),
        ('under_review', 'Under Review'),
        ('actioned', 'Actioned'),
        ('rejected', 'Rejected'),
    ]
    REPORT_TYPE_CHOICES = Violation.VIOLATION_TYPES + [
        ('other', 'Other'),
    ]

    reported_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name='violation_reports')
    report_type = models.CharField(max_length=30, choices=REPORT_TYPE_CHOICES)
    plate_number = models.CharField(max_length=20, blank=True)
    location = models.CharField(max_length=200)
    junction = models.ForeignKey(
        'detection.Junction',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='user_reports',
    )
    incident_time = models.DateTimeField()
    description = models.TextField()
    proof_file = models.FileField(upload_to='user_reports/', blank=True, null=True)
    contact_phone = models.CharField(max_length=15, blank=True)
    status = models.CharField(max_length=20, choices=REPORT_STATUS_CHOICES, default='submitted')
    admin_notes = models.TextField(blank=True)
    reward_points = models.PositiveIntegerField(default=0)
    resolved_at = models.DateTimeField(null=True, blank=True)
    resolved_by = models.ForeignKey(
        User, null=True, blank=True,
        on_delete=models.SET_NULL,
        related_name='resolved_reports',
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        plate = self.plate_number or 'Unknown Vehicle'
        return f"User report {self.id} - {plate} ({self.status})"

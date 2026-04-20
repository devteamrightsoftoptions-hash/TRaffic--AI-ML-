from django.conf import settings
from django.db import models
from django.contrib.auth.models import User

from apps.violations.models import Violation

# Extracted from user requirements
class UserProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    vehicle_number = models.CharField(max_length=20)
    profile_image = models.ImageField(upload_to='profiles/', null=True, blank=True)
    phone = models.CharField(max_length=15, blank=True)

    def __str__(self):
        return f"Profile for {self.user.username} ({self.vehicle_number})"

class BehaviorScore(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="behavior_scores")
    score = models.FloatField(default=100.0)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username} - {self.score}"

class SafetyAlert(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="safety_alerts")
    alert_type = models.CharField(max_length=100)
    severity = models.CharField(max_length=20) # Low, Medium, High
    timestamp = models.DateTimeField(auto_now_add=True)
    location = models.CharField(max_length=255, blank=True)
    message = models.TextField(blank=True)

    def __str__(self):
        return f"{self.alert_type} for {self.user.username} at {self.timestamp}"

class CitizenReport(models.Model):
    REPORT_TYPES = [
        ('ACCIDENT', 'Traffic Accident'),
        ('VIOLATION', 'Traffic Violation'),
        ('HAZARD', 'Road Hazard'),
        ('OTHER', 'Other'),
    ]
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True)
    report_type = models.CharField(max_length=20, choices=REPORT_TYPES)
    location = models.CharField(max_length=255)
    description = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, default='PENDING')
    image = models.ImageField(upload_to='reports/', null=True, blank=True)

    def __str__(self):
        return f"Report {self.id} - {self.report_type}"


class CitizenVehicle(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="citizen_vehicles")
    vehicle_plate = models.CharField(max_length=20)
    nickname = models.CharField(max_length=80, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("user", "vehicle_plate")
        ordering = ["vehicle_plate"]

    def __str__(self):
        return f"{self.vehicle_plate} ({self.user})"


class ViolationDispute(models.Model):
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("UNDER_REVIEW", "Under Review"),
        ("APPROVED", "Approved"),
        ("REJECTED", "Rejected"),
    ]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="violation_disputes")
    violation = models.ForeignKey(Violation, on_delete=models.CASCADE, related_name="disputes")
    reason = models.TextField()
    proof = models.ImageField(upload_to="disputes/", null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="PENDING")
    resolution_note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("user", "violation")
        ordering = ["-created_at"]

    def __str__(self):
        return f"Dispute {self.id} for violation {self.violation_id}"


class ViolationPayment(models.Model):
    METHOD_CHOICES = [
        ("UPI", "UPI"),
        ("CARD", "Card"),
        ("NETBANKING", "Net Banking"),
        ("ONLINE", "Online Gateway"),
    ]
    STATUS_CHOICES = [
        ("PENDING_GATEWAY", "Pending Gateway"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
        ("CANCELLED", "Cancelled"),
    ]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="violation_payments")
    violation = models.ForeignKey(Violation, on_delete=models.CASCADE, related_name="payments")
    amount = models.DecimalField(max_digits=10, decimal_places=2)
    method = models.CharField(max_length=20, choices=METHOD_CHOICES, default="ONLINE")
    gateway_provider = models.CharField(max_length=40, default="RAZORPAY")
    gateway_order_id = models.CharField(max_length=120, blank=True)
    gateway_payment_id = models.CharField(max_length=120, blank=True)
    gateway_signature = models.CharField(max_length=255, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="PENDING_GATEWAY")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    paid_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Payment {self.id} for violation {self.violation_id}"

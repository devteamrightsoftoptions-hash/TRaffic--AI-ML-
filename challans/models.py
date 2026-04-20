from django.db import models
import uuid


class Challan(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('paid', 'Paid'),
        ('overdue', 'Overdue'),
        ('disputed', 'Disputed'),
        ('waived', 'Waived'),
    ]
    challan_number = models.CharField(max_length=20, unique=True, blank=True)
    violation = models.OneToOneField('violations.Violation', on_delete=models.CASCADE, related_name='challan')
    fine_amount = models.DecimalField(max_digits=10, decimal_places=2)
    issued_date = models.DateTimeField(auto_now_add=True)
    due_date = models.DateField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    notes = models.TextField(blank=True)

    def save(self, *args, **kwargs):
        if not self.challan_number:
            self.challan_number = f"CH{uuid.uuid4().hex[:8].upper()}"
        super().save(*args, **kwargs)

    def __str__(self):
        return f"Challan {self.challan_number} - Rs. {self.fine_amount} ({self.status})"

    def is_overdue(self):
        from django.utils import timezone
        return self.status == 'pending' and self.due_date < timezone.now().date()


class Payment(models.Model):
    PAYMENT_METHODS = [
        ('upi', 'UPI'),
        ('card', 'Credit/Debit Card'),
        ('netbanking', 'Net Banking'),
        ('cash', 'Cash'),
    ]
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
        ('refunded', 'Refunded'),
    ]
    challan = models.OneToOneField(Challan, on_delete=models.CASCADE, related_name='payment')
    payment_date = models.DateTimeField(auto_now_add=True)
    amount_paid = models.DecimalField(max_digits=10, decimal_places=2)
    payment_method = models.CharField(max_length=20, choices=PAYMENT_METHODS)
    transaction_id = models.CharField(max_length=50, unique=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    receipt_number = models.CharField(max_length=20, blank=True)

    def save(self, *args, **kwargs):
        if not self.transaction_id:
            self.transaction_id = f"TXN{uuid.uuid4().hex[:10].upper()}"
        if not self.receipt_number:
            self.receipt_number = f"RCP{uuid.uuid4().hex[:8].upper()}"
        super().save(*args, **kwargs)
        if self.status == 'completed':
            self.challan.status = 'paid'
            self.challan.save(update_fields=['status'])

    def __str__(self):
        return f"Payment {self.transaction_id} for {self.challan.challan_number}"

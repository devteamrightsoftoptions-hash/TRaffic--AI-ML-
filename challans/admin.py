from django.contrib import admin
from .models import Challan, Payment

@admin.register(Challan)
class ChallanAdmin(admin.ModelAdmin):
    list_display = ['challan_number', 'violation', 'fine_amount', 'status', 'due_date']
    list_filter = ['status']

@admin.register(Payment)
class PaymentAdmin(admin.ModelAdmin):
    list_display = ['transaction_id', 'challan', 'amount_paid', 'payment_method', 'status']

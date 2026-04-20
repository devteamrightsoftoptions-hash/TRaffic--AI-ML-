from django.contrib import admin

from .models import CitizenReport, CitizenVehicle, ViolationDispute, ViolationPayment


@admin.register(CitizenReport)
class CitizenReportAdmin(admin.ModelAdmin):
    list_display = ("id", "report_type", "location", "status", "timestamp", "user")
    list_filter = ("report_type", "status")
    search_fields = ("location", "description", "user__username", "user__email")


@admin.register(CitizenVehicle)
class CitizenVehicleAdmin(admin.ModelAdmin):
    list_display = ("vehicle_plate", "nickname", "user", "created_at")
    search_fields = ("vehicle_plate", "nickname", "user__username", "user__email")


@admin.register(ViolationDispute)
class ViolationDisputeAdmin(admin.ModelAdmin):
    list_display = ("id", "violation", "user", "status", "created_at")
    list_filter = ("status",)
    search_fields = ("violation__vehicle_plate", "user__username", "user__email", "reason")


@admin.register(ViolationPayment)
class ViolationPaymentAdmin(admin.ModelAdmin):
    list_display = ("id", "violation", "user", "amount", "status", "gateway_provider", "created_at")
    list_filter = ("status", "gateway_provider", "method")
    search_fields = ("violation__vehicle_plate", "user__username", "user__email", "gateway_order_id", "gateway_payment_id")

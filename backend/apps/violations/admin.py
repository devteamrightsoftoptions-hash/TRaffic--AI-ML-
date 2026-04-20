from django.contrib import admin

from .models import Violation


@admin.register(Violation)
class ViolationAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "timestamp",
        "violation_type",
        "vehicle_plate",
        "severity",
        "fine_amount",
        "payment_status",
        "video_source",
    )
    list_filter = ("violation_type", "severity", "payment_status", "video_source")
    search_fields = ("vehicle_plate", "track_id")
    readonly_fields = ("timestamp", "frame_index", "track_id", "evidence_image")

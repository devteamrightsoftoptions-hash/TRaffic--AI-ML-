from django.contrib import admin
from .models import Vehicle, Violation, NearMissIncident, BlacklistEntry, UserViolationReport


@admin.register(Vehicle)
class VehicleAdmin(admin.ModelAdmin):
    list_display = ['plate_number', 'owner_name', 'vehicle_type', 'violation_count']
    search_fields = ['plate_number', 'owner_name']


@admin.register(Violation)
class ViolationAdmin(admin.ModelAdmin):
    list_display = ['vehicle', 'violation_type', 'junction', 'timestamp', 'status']
    list_filter = ['violation_type', 'status']
    search_fields = ['vehicle__plate_number']


@admin.register(BlacklistEntry)
class BlacklistAdmin(admin.ModelAdmin):
    list_display = ['vehicle', 'reason', 'date_added', 'is_active']


@admin.register(NearMissIncident)
class NearMissAdmin(admin.ModelAdmin):
    list_display = ['junction', 'severity', 'timestamp']


@admin.register(UserViolationReport)
class UserViolationReportAdmin(admin.ModelAdmin):
    list_display = ['reported_by', 'plate_number', 'report_type', 'status', 'incident_time', 'created_at']
    list_filter = ['status', 'report_type', 'incident_time']
    search_fields = ['reported_by__username', 'reported_by__email', 'plate_number', 'location']

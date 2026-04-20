from django.contrib import admin
from .models import PedestrianDensityLog, SignalAdjustmentLog

@admin.register(PedestrianDensityLog)
class PedestrianDensityAdmin(admin.ModelAdmin):
    list_display = ['junction', 'pedestrian_count', 'signal_adjusted', 'timestamp']

@admin.register(SignalAdjustmentLog)
class SignalAdjustmentAdmin(admin.ModelAdmin):
    list_display = ['junction', 'pedestrian_count', 'adjustment_seconds', 'timestamp']

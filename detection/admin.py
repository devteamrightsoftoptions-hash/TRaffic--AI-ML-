from django.contrib import admin
from .models import Junction, VideoUpload

@admin.register(Junction)
class JunctionAdmin(admin.ModelAdmin):
    list_display = ['name', 'location', 'risk_level']
    list_filter = ['risk_level']

@admin.register(VideoUpload)
class VideoUploadAdmin(admin.ModelAdmin):
    list_display = ['uploaded_by', 'junction', 'status', 'upload_date', 'violations_detected']
    list_filter = ['status']

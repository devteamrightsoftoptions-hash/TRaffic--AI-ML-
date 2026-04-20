from django.urls import path
from . import views

app_name = 'detection'

urlpatterns = [
    path('upload/', views.upload_video, name='upload'),
    path('status/<int:upload_id>/', views.processing_status, name='status'),
    path('api/status/<int:upload_id>/', views.api_status, name='api_status'),
    path('api/preview/<int:upload_id>/', views.api_preview_frame, name='api_preview'),
    path('results/', views.results_overview, name='results_index'),
    path('results/live/', views.results_overview_live_api, name='results_overview_live'),
    path('results/<int:upload_id>/', views.processing_results, name='results'),
    path('results/<int:upload_id>/live/', views.processing_results_live_api, name='results_live'),
    path('junctions/', views.manage_junctions, name='junctions'),
    path('junctions/live/', views.junctions_live_api, name='junctions_live'),
]

from django.urls import path
from . import views

app_name = 'analytics'

urlpatterns = [
    path('', views.analytics_dashboard, name='dashboard'),
    path('api/heatmap/', views.api_heatmap_data, name='api_heatmap'),
    path('api/trends/', views.api_violation_trends, name='api_trends'),
]

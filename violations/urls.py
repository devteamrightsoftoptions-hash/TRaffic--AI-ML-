from django.urls import path
from . import views

app_name = 'violations'

urlpatterns = [
    path('<int:pk>/', views.violation_detail, name='detail'),
    path('<int:pk>/dispute/', views.dispute_violation, name='dispute'),
    path('api/<str:plate_number>/', views.api_vehicle_violations, name='api_vehicle'),
]

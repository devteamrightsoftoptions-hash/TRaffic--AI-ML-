from django.urls import path
from . import views

urlpatterns = [
    path('', views.user_dashboard, name='home'),
    path('dashboard/', views.user_dashboard, name='dashboard'),
    path('api/live-state/', views.user_live_state_api, name='live_state'),
    path('violations/', views.my_violations, name='violations'),
    path('violation/<int:pk>/', views.user_violation_detail, name='violation_detail'),
    path('challans/', views.my_challans, name='challans'),
    path('pay/', views.user_pay_fine_home, name='pay_home'),
    path('pay/<str:challan_number>/', views.user_pay_fine, name='pay'),
    path('payment-success/<str:transaction_id>/', views.user_payment_success, name='payment_success'),
    path('challan/<str:challan_number>/', views.user_download_challan, name='download_challan'),
    path('alerts/', views.user_alerts, name='alerts'),
    path('report-violation/', views.user_report_violation, name='report_violation'),
    path('profile/', views.profile_view, name='profile'),
]

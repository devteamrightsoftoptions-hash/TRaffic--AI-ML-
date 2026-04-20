from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.admin_dashboard, name='admin_dashboard'),
    path('live-monitoring/', views.live_monitoring, name='live_monitoring'),
    path('feeds/<int:feed_id>/video/', views.feed_video, name='feed_video'),
    path('video-processing/<int:job_id>/status/', views.video_processing_status, name='video_processing_status'),
    path('video-processing/<int:job_id>/preview/', views.job_preview_frame, name='job_preview_frame'),
    path('violation-detection/', views.violation_detection, name='violation_detection'),
    path('violation-detection/<int:violation_id>/review/', views.review_violation, name='review_violation'),
    path('video-processing/', views.video_processing, name='video_processing'),
    path('near-miss-analysis/', views.near_miss_analysis, name='near_miss_analysis'),
    path('pedestrian-density/', views.pedestrian_density, name='pedestrian_density'),
    path('driver-behavior/', views.driver_behavior, name='driver_behavior'),
    path('blacklist-management/', views.blacklist_management, name='blacklist'),
    path('dispute-management/', views.dispute_management, name='dispute_management'),
    path('disputes/<int:dispute_id>/resolve/', views.resolve_dispute, name='resolve_dispute'),
    path('alerts-control/', views.alerts_control, name='alerts_control'),
    path('alerts/<int:warning_id>/acknowledge/', views.acknowledge_warning, name='acknowledge_warning'),
    path('junction-risk/', views.junction_risk_analysis, name='junction_risk'),
    path('traffic-heatmap/', views.traffic_heatmap, name='traffic_heatmap'),
    path('citizen-reports/', views.citizen_reports, name='citizen_reports'),
    path('citizen-reports/<int:report_id>/status/', views.update_citizen_report_status, name='update_citizen_report_status'),
    path('system-monitoring/', views.system_monitoring, name='system_monitoring'),
    path('data-management/', views.data_management, name='data_management'),
    path('feeds/<int:feed_id>/update/', views.update_feed, name='update_feed'),
    path('system-reports/', views.system_reports, name='system_reports'),
    path('reports/monthly.csv', views.report_monthly_csv, name='report_monthly_csv'),
    path('reports/monthly.pdf', views.report_monthly_pdf, name='report_monthly_pdf'),
    path('reports/violations.csv', views.report_violations_csv, name='report_violations_csv'),
    path('reports/violations.pdf', views.report_violations_pdf, name='report_violations_pdf'),
    path('reports/risk-summary.csv', views.report_risk_summary_csv, name='report_risk_summary_csv'),
    path('reports/risk-summary.pdf', views.report_risk_summary_pdf, name='report_risk_summary_pdf'),
]

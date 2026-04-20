from django.urls import path

from . import views

app_name = "public_portal"

urlpatterns = [
    path("", views.index, name="index"),
    path("about", views.about, name="about"),
    path("features", views.features, name="features"),
    path("contact", views.contact, name="contact"),
    path("safety-alerts/", views.safety_alerts, name="safety_alerts"),
    path("pedestrian-safety/", views.pedestrian_safety, name="pedestrian_safety"),
    path("user/dashboard", views.user_dashboard_home, name="user_dashboard"),
    path("user/dashboard-home", views.user_dashboard_home, name="dashboard_home"),
    path("user/driving-activity", views.driving_activity, name="driving_activity"),
    path("user/violation-history", views.violation_history, name="violation_history"),
    path("user/behavior-analysis", views.behavior_analysis, name="behavior_analysis"),
    path("user/blacklist-status", views.blacklist_status, name="blacklist_status"),
    path("user/safety-alerts", views.user_safety_alerts, name="user_safety_alerts"),
    path("user/traffic-updates", views.traffic_updates, name="traffic_updates"),
    path("user/vehicle-lookup", views.vehicle_lookup, name="vehicle_lookup"),
    path("user/violation/<int:violation_id>", views.violation_detail, name="violation_detail"),
    path("user/violation/<int:violation_id>/dispute", views.raise_violation_dispute, name="raise_violation_dispute"),
    path("user/violation/<int:violation_id>/payment-order", views.create_violation_payment_order, name="create_violation_payment_order"),
    path("user/violation/<int:violation_id>/payment-complete", views.complete_violation_payment, name="complete_violation_payment"),
    path("user/notifications", views.notifications, name="notifications"),
    path("user/awareness", views.awareness_dashboard, name="awareness_dashboard"),
    path("user/report-incident", views.report_incident, name="report_incident"),
    path("user/my-reports", views.my_reports, name="my_reports"),
    path("user/report-detail/<int:report_id>", views.report_detail, name="report_detail"),
    path("user/vehicle-link", views.link_vehicle, name="link_vehicle"),
    path("user/vehicle-unlink/<int:vehicle_id>", views.unlink_vehicle, name="unlink_vehicle"),
    path("user/profile", views.profile, name="profile"),
]

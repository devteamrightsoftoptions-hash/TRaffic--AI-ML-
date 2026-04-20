from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    BehaviourWarningViewSet,
    NearMissViewSet,
    PedestrianDensityViewSet,
    TrafficHeatmapViewSet,
    VideoFeedViewSet,
    ViolationViewSet,
    citizen_alerts,
    live_summary,
)

router = DefaultRouter()
router.register(r"video-feeds", VideoFeedViewSet)
router.register(r"violations", ViolationViewSet)
router.register(r"near-miss", NearMissViewSet)
router.register(r"pedestrian-density", PedestrianDensityViewSet)
router.register(r"heatmap", TrafficHeatmapViewSet)
router.register(r"behaviour-warnings", BehaviourWarningViewSet)

urlpatterns = [
    path("", include(router.urls)),
    path("live-summary/", live_summary, name="live_summary"),
    path("citizen-alerts/", citizen_alerts, name="citizen_alerts"),
]

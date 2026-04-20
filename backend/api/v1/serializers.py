from rest_framework import serializers

from apps.analytics.models import BehaviourWarning, PedestrianDensity
from apps.heatmaps.models import TrafficHeatmap
from apps.near_miss.models import NearMiss
from apps.offenders.models import Offender
from apps.video_feeds.models import VideoFeed
from apps.violations.models import Violation


class VideoFeedSerializer(serializers.ModelSerializer):
    class Meta:
        model = VideoFeed
        fields = "__all__"


class ViolationSerializer(serializers.ModelSerializer):
    video_source_name = serializers.CharField(source="video_source.name", read_only=True)

    class Meta:
        model = Violation
        fields = "__all__"


class NearMissSerializer(serializers.ModelSerializer):
    class Meta:
        model = NearMiss
        fields = "__all__"


class PedestrianDensitySerializer(serializers.ModelSerializer):
    class Meta:
        model = PedestrianDensity
        fields = "__all__"


class TrafficHeatmapSerializer(serializers.ModelSerializer):
    class Meta:
        model = TrafficHeatmap
        fields = "__all__"


class BehaviourWarningSerializer(serializers.ModelSerializer):
    video_source_name = serializers.CharField(source="video_source.name", read_only=True)

    class Meta:
        model = BehaviourWarning
        fields = "__all__"


class OffenderSerializer(serializers.ModelSerializer):
    class Meta:
        model = Offender
        fields = "__all__"

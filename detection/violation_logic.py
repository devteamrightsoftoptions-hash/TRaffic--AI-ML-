"""
Violation detection logic for recorded traffic footage.
"""
from collections import defaultdict

import cv2
import numpy as np
from django.conf import settings


class ViolationDetector:
    def __init__(self, frame_width, frame_height, frame_skip=1):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_skip = max(1, frame_skip)

        self.crossing_zone = (
            int(frame_width * 0.12),
            int(frame_height * 0.42),
            int(frame_width * 0.88),
            int(frame_height * 0.94),
        )

        lane_vector = np.array(getattr(settings, "LANE_DIRECTION_VECTOR", (0, 1)), dtype=float)
        if np.linalg.norm(lane_vector) == 0:
            lane_vector = np.array((0, 1), dtype=float)
        self.lane_vector = lane_vector / np.linalg.norm(lane_vector)
        self.primary_axis = "y" if abs(self.lane_vector[1]) >= abs(self.lane_vector[0]) else "x"
        self.direction_sign = 1 if (self.lane_vector[1] if self.primary_axis == "y" else self.lane_vector[0]) >= 0 else -1

        stop_ratio = float(getattr(settings, "STOP_LINE_POSITION_RATIO", 0.58))
        self.stop_line_position = int((frame_height if self.primary_axis == "y" else frame_width) * stop_ratio)
        self.stop_line_band = max(14, int(min(frame_width, frame_height) * 0.015))
        self.stop_line_span = (
            int(frame_width * 0.18),
            int(frame_width * 0.82),
        ) if self.primary_axis == "y" else (
            int(frame_height * 0.18),
            int(frame_height * 0.82),
        )

        self.vehicle_tracks = defaultdict(list)
        self.vehicle_speed_history = defaultdict(list)
        self.vehicle_states = {}
        self.active_tracks = {}
        self.next_track_id = 1
        self.last_reported = {}
        self.high_speed_streak = defaultdict(int)
        self.close_call_streak = defaultdict(int)
        self.reverse_direction_streak = defaultdict(int)
        self.attribute_streaks = defaultdict(int)
        self.frame_count = 0
        self.priority_override_active = False

        self.ped_density_history = []
        self.near_miss_threshold = max(36, int(min(frame_width, frame_height) * 0.035))
        base_overspeed = max(80, int(frame_height * 0.12))
        self.overspeed_threshold = base_overspeed * self.frame_skip
        base_tracking = max(100, int(frame_width * 0.14))
        self.max_tracking_distance = base_tracking * self.frame_skip
        self.min_unsafe_speed = max(6, int(frame_height * 0.008))

    def update(self, detections, frame_number):
        self.frame_count = frame_number
        violations = []

        vehicles = self._assign_track_ids(detections.get("vehicles", []))
        pedestrians = detections.get("pedestrians", [])
        traffic_lights = detections.get("traffic_lights", [])
        attributes = detections.get("attributes", [])
        ambulances = detections.get("ambulances", [])

        signal_state = self._get_dominant_signal(traffic_lights)
        self.priority_override_active = any(self._is_in_priority_zone(item["center"]) for item in ambulances)

        pedestrians_in_zone = [
            pedestrian for pedestrian in pedestrians if self._is_in_crossing_zone(pedestrian["center"])
        ]
        ped_count = len(pedestrians_in_zone)
        self.ped_density_history.append(ped_count)

        for vehicle in vehicles:
            track_id = vehicle["track_id"]
            in_zone = self._is_in_crossing_zone(vehicle["center"])
            track_long_enough = len(self.vehicle_tracks.get(track_id, [])) >= 2
            avg_speed = self._get_average_speed(track_id)

            if (
                signal_state == "red"
                and track_long_enough
                and self._crossed_stop_line(track_id)
                and self._should_report(track_id, "red_light", cooldown_frames=60)
            ):
                violations.append({
                    "type": "red_light",
                    "vehicle": vehicle,
                    "confidence": min(0.99, vehicle["confidence"] + 0.04),
                    "description": "Vehicle crossed the stop line while the traffic signal was RED",
                    "frame": frame_number,
                })

            track_points = self.vehicle_tracks.get(track_id, [])
            if in_zone and len(track_points) >= 3 and avg_speed >= self.overspeed_threshold:
                self.high_speed_streak[track_id] += 1
            else:
                self.high_speed_streak[track_id] = 0

            if (
                self.high_speed_streak[track_id] >= 2
                and self._should_report(track_id, "overspeeding", cooldown_frames=45)
            ):
                violations.append({
                    "type": "overspeeding",
                    "vehicle": vehicle,
                    "confidence": min(0.99, 0.62 + (avg_speed / max(self.overspeed_threshold, 1)) * 0.08),
                    "description": (
                        f"High-speed vehicle movement detected near active pedestrian crossing "
                        f"({int(avg_speed)} px average movement)"
                    ),
                    "frame": frame_number,
                })

            min_dist = None
            if pedestrians_in_zone:
                min_dist = min(
                    self._distance(vehicle["center"], pedestrian["center"])
                    for pedestrian in pedestrians_in_zone
                )

            if in_zone and min_dist is not None and min_dist < self.near_miss_threshold:
                self.close_call_streak[track_id] += 1
            else:
                self.close_call_streak[track_id] = 0

            if (
                self.close_call_streak[track_id] >= 2
                and min_dist is not None
                and avg_speed >= self.min_unsafe_speed
                and self._should_report(track_id, "unsafe_behavior", cooldown_frames=35)
            ):
                severity = "high" if min_dist < (self.near_miss_threshold * 0.55) else "medium"
                violations.append({
                    "type": "unsafe_behavior",
                    "vehicle": vehicle,
                    "confidence": 0.80,
                    "description": (
                        f"Vehicle moved dangerously close to pedestrian in crossing zone "
                        f"({int(min_dist)}px distance)"
                    ),
                    "near_miss": True,
                    "severity": severity,
                    "frame": frame_number,
                })

            reverse_motion = self._is_wrong_direction(track_id)
            if in_zone and reverse_motion:
                self.reverse_direction_streak[track_id] += 1
            else:
                self.reverse_direction_streak[track_id] = 0

            if (
                self.reverse_direction_streak[track_id] >= 2
                and self._should_report(track_id, "wrong_side", cooldown_frames=75)
            ):
                violations.append({
                    "type": "wrong_side",
                    "vehicle": vehicle,
                    "confidence": 0.78,
                    "description": "Vehicle trajectory is opposite to the configured lane flow",
                    "frame": frame_number,
                })

            violations.extend(self._attribute_violations_for_vehicle(vehicle, attributes, frame_number))

            self.vehicle_states[track_id] = {
                "in_zone": in_zone,
                "avg_speed": avg_speed,
                "signal_was_red": (signal_state == "red"),
            }

        return violations, ped_count, signal_state

    def get_signal_adjustment(self, ped_count):
        threshold = getattr(settings, "PEDESTRIAN_DENSITY_THRESHOLD", 5)
        extra_per_ped = getattr(settings, "SIGNAL_EXTENSION_PER_PEDESTRIAN", 2)

        if ped_count > threshold:
            extra_time = (ped_count - threshold) * extra_per_ped
            return min(extra_time, 30)
        return 0

    def _get_dominant_signal(self, traffic_lights):
        if not traffic_lights:
            return "unknown"
        colors = [t["color"] for t in traffic_lights if t["color"] != "unknown"]
        if not colors:
            return "unknown"
        return colors[0]

    def _is_in_crossing_zone(self, center):
        x, y = center
        x1, y1, x2, y2 = self.crossing_zone
        return x1 <= x <= x2 and y1 <= y <= y2

    def _is_in_priority_zone(self, center):
        x, y = center
        x1, y1, x2, y2 = self.crossing_zone
        expand_x = int((x2 - x1) * 0.08)
        expand_y = int((y2 - y1) * 0.18)
        return (x1 - expand_x) <= x <= (x2 + expand_x) and (y1 - expand_y) <= y <= (y2 + expand_y)

    def _axis_value(self, point):
        return point[1] if self.primary_axis == "y" else point[0]

    def _within_stop_line_span(self, point):
        cross_value = point[0] if self.primary_axis == "y" else point[1]
        span_min, span_max = self.stop_line_span
        return span_min <= cross_value <= span_max

    def _crossed_stop_line(self, track_id):
        points = self.vehicle_tracks.get(track_id, [])
        if len(points) < 2:
            return False
        previous = points[-2]
        current = points[-1]
        if not self._within_stop_line_span(current):
            return False
        previous_axis = self._axis_value(previous)
        current_axis = self._axis_value(current)
        if self.direction_sign >= 0:
            return previous_axis < self.stop_line_position <= current_axis
        return previous_axis > self.stop_line_position >= current_axis

    def _vehicle_region(self, vehicle, region):
        x1, y1, x2, y2 = vehicle["bbox"]
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)

        if region == "rider_head":
            return (
                x1 + int(width * 0.12),
                y1,
                x2 - int(width * 0.12),
                y1 + int(height * 0.38),
            )
        if region == "windshield":
            return (
                x1 + int(width * 0.15),
                y1 + int(height * 0.05),
                x2 - int(width * 0.15),
                y1 + int(height * 0.55),
            )
        return vehicle["bbox"]

    def _point_in_bbox(self, point, bbox):
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def _attribute_violations_for_vehicle(self, vehicle, attributes, frame_number):
        track_id = vehicle["track_id"]
        vehicle_class = vehicle.get("class")
        matched_negative = set()
        matched_positive = set()
        violations = []

        for attribute in attributes:
            attr_type = attribute.get("attribute")
            attr_center = attribute.get("center")
            if not attr_type or not attr_center:
                continue

            if vehicle_class == "motorcycle":
                if self._point_in_bbox(attr_center, self._vehicle_region(vehicle, "rider_head")):
                    if attr_type == "no_helmet":
                        matched_negative.add("no_helmet")
                    if attr_type == "helmet":
                        matched_positive.add("no_helmet")
            else:
                windshield = self._vehicle_region(vehicle, "windshield")
                if self._point_in_bbox(attr_center, windshield):
                    if attr_type == "mobile_phone":
                        matched_negative.add("mobile_phone")
                    if attr_type == "no_seatbelt":
                        matched_negative.add("no_seatbelt")
                    if attr_type == "seatbelt":
                        matched_positive.add("no_seatbelt")

        violation_specs = {
            "no_helmet": {
                "description": "Motorcycle rider detected without a helmet",
                "min_streak": 2,
            },
            "mobile_phone": {
                "description": "Driver appears to be using a mobile phone while driving",
                "min_streak": 2,
            },
            "no_seatbelt": {
                "description": "Driver appears to be without a seatbelt",
                "min_streak": 2,
            },
        }

        for violation_type, spec in violation_specs.items():
            streak_key = (track_id, violation_type)
            if violation_type in matched_positive:
                self.attribute_streaks[streak_key] = 0
                continue
            if violation_type in matched_negative:
                self.attribute_streaks[streak_key] += 1
            else:
                self.attribute_streaks[streak_key] = 0

            if (
                self.attribute_streaks[streak_key] >= spec["min_streak"]
                and self._should_report(track_id, violation_type, cooldown_frames=90)
            ):
                violations.append({
                    "type": violation_type,
                    "vehicle": vehicle,
                    "confidence": max(0.72, float(vehicle.get("confidence") or 0.0)),
                    "description": spec["description"],
                    "frame": frame_number,
                })

        return violations

    def _distance(self, p1, p2):
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _iou(self, bbox_a, bbox_b):
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0

        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter_area / float(area_a + area_b - inter_area)

    def _predict_center(self, track_id):
        points = self.vehicle_tracks.get(track_id, [])
        if len(points) >= 2:
            dx = points[-1][0] - points[-2][0]
            dy = points[-1][1] - points[-2][1]
            return (points[-1][0] + dx, points[-1][1] + dy)
        if points:
            return points[-1]
        return None

    def _assign_track_ids(self, vehicles):
        previous_tracks = self.active_tracks.copy()
        current_tracks = {}
        unmatched_previous = set(previous_tracks.keys())
        sorted_vehicles = sorted(vehicles, key=lambda v: v.get("confidence", 0), reverse=True)

        for vehicle in sorted_vehicles:
            center = vehicle["center"]
            bbox = vehicle["bbox"]
            best_track_id = None
            best_score = None

            for track_id in list(unmatched_previous):
                previous = previous_tracks[track_id]
                if previous.get("class") and previous.get("class") != vehicle.get("class"):
                    continue

                predicted = self._predict_center(track_id) or previous["center"]
                distance = self._distance(center, predicted)
                iou = self._iou(bbox, previous["bbox"])
                if distance > self.max_tracking_distance and iou < 0.08:
                    continue

                score = (iou * 200.0) - distance
                if best_score is None or score > best_score:
                    best_track_id = track_id
                    best_score = score

            if best_track_id is None:
                best_track_id = self.next_track_id
                self.next_track_id += 1
            else:
                unmatched_previous.discard(best_track_id)

            vehicle["track_id"] = best_track_id
            self.vehicle_tracks[best_track_id].append(center)
            self.vehicle_tracks[best_track_id] = self.vehicle_tracks[best_track_id][-8:]
            speed = self._get_recent_speed(best_track_id)
            if speed:
                self.vehicle_speed_history[best_track_id].append(speed)
                self.vehicle_speed_history[best_track_id] = self.vehicle_speed_history[best_track_id][-8:]
            current_tracks[best_track_id] = {
                "center": center,
                "bbox": bbox,
                "class": vehicle.get("class"),
            }

        self.active_tracks = current_tracks
        return vehicles

    def _get_recent_speed(self, track_id):
        points = self.vehicle_tracks.get(track_id, [])
        if len(points) < 2:
            return 0
        return self._distance(points[-1], points[-2])

    def _get_average_speed(self, track_id, window=3):
        speeds = self.vehicle_speed_history.get(track_id, [])
        if not speeds:
            return 0
        return sum(speeds[-window:]) / len(speeds[-window:])

    def _is_wrong_direction(self, track_id):
        points = self.vehicle_tracks.get(track_id, [])
        if len(points) < 4:
            return False
        start = np.array(points[-4], dtype=float)
        end = np.array(points[-1], dtype=float)
        movement = end - start
        magnitude = np.linalg.norm(movement)
        if magnitude < (self.min_unsafe_speed * 2):
            return False
        movement = movement / magnitude
        return float(np.dot(movement, self.lane_vector)) < -0.45

    def _should_report(self, track_id, violation_type, cooldown_frames=20):
        key = (track_id, violation_type)
        last_frame = self.last_reported.get(key)
        if last_frame is not None and self.frame_count - last_frame < cooldown_frames:
            return False
        self.last_reported[key] = self.frame_count
        return True

    def draw_zones(self, frame):
        annotated = frame.copy()
        x1, y1, x2, y2 = self.crossing_zone
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            annotated,
            "CROSSING ZONE",
            (x1 + 5, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
        )

        if self.primary_axis == "y":
            line_start = (self.stop_line_span[0], self.stop_line_position)
            line_end = (self.stop_line_span[1], self.stop_line_position)
        else:
            line_start = (self.stop_line_position, self.stop_line_span[0])
            line_end = (self.stop_line_position, self.stop_line_span[1])
        cv2.line(annotated, line_start, line_end, (0, 0, 255), 2)
        cv2.putText(
            annotated,
            "STOP LINE",
            (line_start[0] + 5, max(20, line_start[1] - 8) if self.primary_axis == "y" else line_start[1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )

        if self.priority_override_active:
            cv2.putText(
                annotated,
                "AMBULANCE PRIORITY ACTIVE",
                (x1 + 5, min(self.frame_height - 10, y2 + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
        return annotated

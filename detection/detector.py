"""
Traffic detector with a preferred YOLOv8 backend and a real OpenCV fallback.
"""
import cv2
import numpy as np
import os
from pathlib import Path
from django.conf import settings

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("WARNING: ultralytics not installed. Using mock detector.")


VEHICLE_LABEL_ALIASES = {
    'car': 'car',
    'vehicle': 'car',
    'motorcycle': 'motorcycle',
    'motorbike': 'motorcycle',
    'bike': 'motorcycle',
    'bus': 'bus',
    'truck': 'truck',
    'lorry': 'truck',
    'ambulance': 'ambulance',
    'auto': 'auto',
    'auto_rickshaw': 'auto',
    'autorickshaw': 'auto',
    'rickshaw': 'auto',
}
PEDESTRIAN_LABELS = {'person', 'pedestrian'}
TRAFFIC_LIGHT_LABELS = {'traffic_light', 'trafficlight'}
PLATE_LABELS = {'license_plate', 'licence_plate', 'number_plate', 'plate'}
ATTRIBUTE_LABEL_ALIASES = {
    'helmet': 'helmet',
    'no_helmet': 'no_helmet',
    'without_helmet': 'no_helmet',
    'seatbelt': 'seatbelt',
    'seat_belt': 'seatbelt',
    'no_seatbelt': 'no_seatbelt',
    'no_seat_belt': 'no_seatbelt',
    'without_seatbelt': 'no_seatbelt',
    'cell_phone': 'mobile_phone',
    'cellphone': 'mobile_phone',
    'mobile_phone': 'mobile_phone',
    'phone': 'mobile_phone',
    'mobile': 'mobile_phone',
}


class TrafficDetector:
    def __init__(self, model_path=None):
        self.model = None
        self.plate_model = None
        self.model_path = model_path or self._resolve_vehicle_model_path()
        self.plate_model_path = self._resolve_plate_model_path()
        self.backend = 'opencv-fallback'
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=400,
            varThreshold=32,
            detectShadows=True,
        )
        if YOLO_AVAILABLE:
            self._load_model()
            self._load_plate_model()

    def _candidate_model_paths(self, names):
        models_dir = getattr(settings, 'ML_MODELS_DIR', Path('.'))
        base_dir = Path(getattr(settings, 'BASE_DIR', Path('.')))
        cwd = Path.cwd()
        candidates = []
        for name in names:
            candidates.extend([
                models_dir / name,
                base_dir / name,
                cwd / name,
            ])
        return candidates

    def _resolve_vehicle_model_path(self):
        """Prefer the best local traffic model available before falling back."""
        candidate_names = [
            'traffic_detector_best.pt',
            'yolo11m.pt',
            'yolov11m.pt',
            'yolo11l.pt',
            'yolov11l.pt',
            'yolov8l.pt',
            'yolov8m.pt',
            'yolov8s.pt',
            'yolov8n.pt',
        ]
        for candidate in self._candidate_model_paths(candidate_names):
            if candidate.exists():
                return str(candidate)
        return 'yolov8n.pt'

    def _resolve_plate_model_path(self):
        """Use a dedicated local plate detector when available."""
        candidate_names = [
            'traffic_plate_best.pt',
            'plate_detector.pt',
            'license_plate_detector.pt',
            'license_plate_best.pt',
            'license_plate.pt',
            'license-plate.pt',
            'indian_license_plate.pt',
            'indian_plate_detector.pt',
            'lp_detector.pt',
        ]
        explicit_candidates = self._candidate_model_paths(candidate_names)
        seen = set()
        for candidate in explicit_candidates:
            resolved = str(candidate)
            if resolved in seen:
                continue
            seen.add(resolved)
            if candidate.exists():
                return str(candidate)
        search_roots = {
            Path(getattr(settings, 'ML_MODELS_DIR', Path('.'))),
            Path(getattr(settings, 'BASE_DIR', Path('.'))),
            Path.cwd(),
        }
        keywords = ('plate', 'license', 'licence', 'lpr')
        for root in search_roots:
            if not root.exists():
                continue
            for candidate in root.glob('*.pt'):
                name = candidate.name.lower()
                if any(keyword in name for keyword in keywords):
                    return str(candidate)
        return None

    def _resolve_model_path(self):
        """Backward-compatible alias for older callers/tests."""
        return self._resolve_vehicle_model_path()

    def _load_model(self):
        """Load the YOLO model."""
        try:
            self.model = self._instantiate_yolo_model(self.model_path if self.model_path and os.path.exists(self.model_path) else 'yolov8n.pt')
            self.backend = 'yolov8'
            print(f"YOLO model loaded successfully from {self.model_path}.")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.model = None
            self.backend = 'opencv-fallback'

    def _instantiate_yolo_model(self, model_path):
        try:
            return YOLO(model_path)
        except Exception as exc:
            message = str(exc)
            if 'Weights only load failed' not in message:
                raise
            try:
                import torch
            except Exception:
                raise

            original_torch_load = torch.load

            def _trusted_local_load(*args, **kwargs):
                kwargs.setdefault('weights_only', False)
                return original_torch_load(*args, **kwargs)

            torch.load = _trusted_local_load
            try:
                return YOLO(model_path)
            finally:
                torch.load = original_torch_load

    def _load_plate_model(self):
        if not self.plate_model_path:
            return
        try:
            if os.path.exists(self.plate_model_path):
                self.plate_model = self._instantiate_yolo_model(self.plate_model_path)
                print(f"Plate detector loaded successfully from {self.plate_model_path}.")
        except Exception as exc:
            print(f"Error loading plate detector: {exc}")
            self.plate_model = None

    def runtime_status(self):
        embedded_plate_labels = self._model_has_any_label(self.model, PLATE_LABELS)
        if self.plate_model is not None:
            plate_detection_mode = 'dedicated'
            plate_detection_label = 'Dedicated YOLO plate detector'
        elif embedded_plate_labels:
            plate_detection_mode = 'embedded'
            plate_detection_label = 'Plate labels embedded in main detector'
        elif self.model is not None and YOLO_AVAILABLE:
            plate_detection_mode = 'heuristic'
            plate_detection_label = 'Heuristic plate-region search with OCR'
        else:
            plate_detection_mode = 'disabled'
            plate_detection_label = 'Plate detection unavailable'
        return {
            'backend': self.backend,
            'model_path': self.model_path,
            'plate_model_path': self.plate_model_path,
            'yolo_available': YOLO_AVAILABLE,
            'model_loaded': self.model is not None,
            'plate_model_loaded': self.plate_model is not None,
            'embedded_plate_labels': embedded_plate_labels,
            'embedded_attribute_labels': self._model_has_any_label(self.model, ATTRIBUTE_LABEL_ALIASES.keys()),
            'plate_detection_mode': plate_detection_mode,
            'plate_detection_label': plate_detection_label,
            'plate_detection_ready': plate_detection_mode != 'disabled',
        }

    def _coerce_bbox(self, bbox):
        if not bbox or len(bbox) != 4:
            return None
        try:
            x1, y1, x2, y2 = [int(round(float(coord))) for coord in bbox]
        except (TypeError, ValueError):
            return None
        return x1, y1, x2, y2

    def _normalize_label(self, label):
        if label is None:
            return ''
        normalized = str(label).strip().lower().replace('-', '_').replace(' ', '_')
        return normalized

    def _get_model_names(self, model):
        if model is None:
            return {}
        names = getattr(model, 'names', None)
        if isinstance(names, dict):
            return names
        if isinstance(names, list):
            return {idx: name for idx, name in enumerate(names)}
        return {}

    def _model_has_any_label(self, model, label_pool):
        names = self._get_model_names(model)
        normalized_labels = {self._normalize_label(name) for name in names.values()}
        return any(label in normalized_labels for label in label_pool)

    def detect_frame(self, frame):
        """
        Run detection on a single frame.
        Returns: dict with 'vehicles', 'pedestrians', 'traffic_lights'
        """
        if not YOLO_AVAILABLE or self.model is None:
            return self._fallback_detect(frame)

        try:
            results = self.model(frame, conf=0.18, verbose=False)[0]
        except Exception:
            return self._fallback_detect(frame)

        vehicles = []
        pedestrians = []
        traffic_lights = []
        plates = []
        attributes = []
        ambulances = []

        names = getattr(results, 'names', None)
        if not names:
            names = self._get_model_names(self.model)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox = (x1, y1, x2, y2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            raw_label = names.get(cls_id, cls_id) if isinstance(names, dict) else cls_id
            label = self._normalize_label(raw_label)

            if label in VEHICLE_LABEL_ALIASES:
                vehicle_class = VEHICLE_LABEL_ALIASES[label]
                vehicles.append({
                    'bbox': bbox,
                    'center': (cx, cy),
                    'class': vehicle_class,
                    'raw_label': str(raw_label),
                    'confidence': conf,
                })
                if vehicle_class == 'ambulance':
                    ambulances.append({
                        'bbox': bbox,
                        'center': (cx, cy),
                        'confidence': conf,
                    })
            elif label in PEDESTRIAN_LABELS:
                pedestrians.append({
                    'bbox': bbox,
                    'center': (cx, cy),
                    'raw_label': str(raw_label),
                    'confidence': conf,
                })
            elif label in TRAFFIC_LIGHT_LABELS:
                roi = frame[y1:y2, x1:x2]
                color = self._detect_light_color(roi)
                traffic_lights.append({
                    'bbox': bbox,
                    'center': (cx, cy),
                    'color': color,
                    'raw_label': str(raw_label),
                    'confidence': conf,
                })
            elif label in PLATE_LABELS:
                plates.append({
                    'bbox': bbox,
                    'center': (cx, cy),
                    'raw_label': str(raw_label),
                    'confidence': conf,
                })
            elif label in ATTRIBUTE_LABEL_ALIASES:
                attributes.append({
                    'bbox': bbox,
                    'center': (cx, cy),
                    'attribute': ATTRIBUTE_LABEL_ALIASES[label],
                    'raw_label': str(raw_label),
                    'confidence': conf,
                })

        return {
            'vehicles': vehicles,
            'pedestrians': pedestrians,
            'traffic_lights': traffic_lights,
            'plates': plates,
            'attributes': attributes,
            'ambulances': ambulances,
        }

    def detect_license_plates(self, image, conf=0.20):
        """Detect licence plate regions inside a vehicle crop when a plate model is available."""
        if image is None or getattr(image, 'size', 0) == 0:
            return []
        if not YOLO_AVAILABLE:
            return []

        model = self.plate_model
        if model is None:
            if not self._model_has_any_label(self.model, PLATE_LABELS):
                return []
            model = self.model

        try:
            results = model(image, conf=conf, verbose=False)[0]
        except Exception:
            return []

        detections = []
        names = getattr(results, 'names', None)
        if not names:
            names = self._get_model_names(model)
        for box in getattr(results, 'boxes', []):
            try:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf_score = float(box.conf[0])
                cls_id = int(box.cls[0])
            except Exception:
                continue
            raw_label = names.get(cls_id, cls_id) if isinstance(names, dict) else cls_id
            label = self._normalize_label(raw_label)
            if model is self.model and label not in PLATE_LABELS:
                continue
            bbox = (x1, y1, x2, y2)
            detections.append({
                'bbox': bbox,
                'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                'raw_label': str(raw_label),
                'confidence': conf_score,
            })
        return detections

    def _detect_light_color(self, roi):
        """Detect traffic light color from ROI."""
        if roi is None or roi.size == 0:
            return 'unknown'

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        red_lower1 = np.array([0, 120, 70])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 120, 70])
        red_upper2 = np.array([180, 255, 255])
        green_lower = np.array([40, 50, 50])
        green_upper = np.array([90, 255, 255])
        yellow_lower = np.array([15, 100, 100])
        yellow_upper = np.array([35, 255, 255])

        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = red_mask1 + red_mask2
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

        red_pixels = np.sum(red_mask > 0)
        green_pixels = np.sum(green_mask > 0)
        yellow_pixels = np.sum(yellow_mask > 0)

        max_pixels = max(red_pixels, green_pixels, yellow_pixels)
        if max_pixels < 10:
            return 'unknown'

        if max_pixels == red_pixels:
            return 'red'
        if max_pixels == green_pixels:
            return 'green'
        return 'yellow'

    def _fallback_detect(self, frame):
        """
        Real OpenCV fallback detection based on foreground motion.
        This avoids synthetic demo detections when YOLO is unavailable.
        """
        fg_mask = self.background_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 210, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vehicles = []
        pedestrians = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 700:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < 20 or h < 20:
                continue

            bbox = (x, y, x + w, y + h)
            center = (x + (w // 2), y + (h // 2))
            confidence = min(0.95, max(0.35, area / 30000.0))
            aspect_ratio = h / max(w, 1)

            if aspect_ratio > 1.45 and area < 12000:
                pedestrians.append({
                    'bbox': bbox,
                    'center': center,
                    'confidence': confidence,
                })
                continue

            vehicle_class = 'car'
            if w < 95 and h < 110:
                vehicle_class = 'motorcycle'
            elif w > 170 or h > 170:
                vehicle_class = 'bus'

            vehicles.append({
                'bbox': bbox,
                'center': center,
                'class': vehicle_class,
                'confidence': confidence,
            })

        return {
            'vehicles': vehicles,
            'pedestrians': pedestrians,
            'traffic_lights': [],
            'plates': [],
            'attributes': [],
            'ambulances': [],
        }

    def draw_detections(self, frame, detections):
        """Draw bounding boxes on frame."""
        annotated = frame.copy()

        for v in detections.get('vehicles', []):
            bbox = self._coerce_bbox(v.get('bbox'))
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 100, 0), 2)
            track_label = f"#{v['track_id']} " if v.get('track_id') else ''
            label = f"{track_label}{v['class']} {v['confidence']:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)

        for p in detections.get('pedestrians', []):
            bbox = self._coerce_bbox(p.get('bbox'))
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"person {p['confidence']:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        for t in detections.get('traffic_lights', []):
            bbox = self._coerce_bbox(t.get('bbox'))
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            color_map = {'red': (0, 0, 255), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}
            box_color = color_map.get(t['color'], (128, 128, 128))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(
                annotated,
                f"light:{t['color']}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                1,
            )

        for plate in detections.get('plates', []):
            bbox = self._coerce_bbox(plate.get('bbox'))
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                annotated,
                f"plate {plate['confidence']:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

        for attribute in detections.get('attributes', []):
            bbox = self._coerce_bbox(attribute.get('bbox'))
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 255), 1)
            cv2.putText(
                annotated,
                attribute.get('attribute', 'attr'),
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 255),
                1,
            )

        return annotated

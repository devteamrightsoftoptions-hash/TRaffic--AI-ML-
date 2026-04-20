from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import detection.plate_reader as plate_reader
from detection.detector import TrafficDetector
from detection.models import Junction, VideoUpload
from detection.plate_reader import _parse_plate, _run_paddleocr, detect_plate_number
from detection.processor import (
    _best_plate_candidate,
    _register_plate_candidate,
    get_preview_image_path,
    get_preview_state_path,
)
from detection.violation_logic import ViolationDetector
from violations.models import Vehicle, Violation


class ProcessingResultsViewTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_user(
            username='trafficadmin',
            email='admin@example.com',
            password='ComplexPass123',
        )
        self.admin.profile.role = 'admin'
        self.admin.profile.save()
        self.client.login(username='trafficadmin', password='ComplexPass123')

        self.junction = Junction.objects.create(name='Signal 1', location='North Road')
        upload_file_one = SimpleUploadedFile('video1.mp4', b'video-one', content_type='video/mp4')
        upload_file_two = SimpleUploadedFile('video2.mp4', b'video-two', content_type='video/mp4')
        self.upload_one = VideoUpload.objects.create(
            uploaded_by=self.admin,
            junction=self.junction,
            video_file=upload_file_one,
            status='completed',
        )
        self.upload_two = VideoUpload.objects.create(
            uploaded_by=self.admin,
            junction=self.junction,
            video_file=upload_file_two,
            status='completed',
        )

        vehicle_one = Vehicle.objects.create(
            plate_number='UP0001-V001',
            owner_name='Pending Identification',
            vehicle_type='car',
        )
        vehicle_two = Vehicle.objects.create(
            plate_number='UP0002-V001',
            owner_name='Pending Identification',
            vehicle_type='car',
        )

        self.violation_one = Violation.objects.create(
            vehicle=vehicle_one,
            junction=self.junction,
            source_upload=self.upload_one,
            violation_type='red_light',
            confidence_score=0.81,
            description='Upload one violation',
            frame_number=10,
        )
        self.violation_two = Violation.objects.create(
            vehicle=vehicle_two,
            junction=self.junction,
            source_upload=self.upload_two,
            violation_type='unsafe_behavior',
            confidence_score=0.78,
            description='Upload two violation',
            frame_number=16,
        )

    def test_results_only_show_selected_upload_violations(self):
        response = self.client.get(reverse('detection:results', args=[self.upload_one.id]))

        self.assertContains(response, self.violation_one.vehicle.plate_number)
        self.assertNotContains(response, self.violation_two.vehicle.plate_number)


class PlateReaderTests(TestCase):
    def test_parse_plate_accepts_valid_indian_plate(self):
        self.assertEqual(_parse_plate('TN10AB1234'), 'TN10AB1234')

    def test_parse_plate_corrects_common_ocr_confusions(self):
        self.assertEqual(_parse_plate('TNIOABI234'), 'TN10AB1234')

    def test_parse_plate_accepts_complete_two_line_old_format(self):
        self.assertEqual(_parse_plate('MH 02 4567'), 'MH024567')

    def test_parse_plate_rejects_loose_alphanumeric_noise(self):
        self.assertIsNone(_parse_plate('ABCD123'))
        self.assertIsNone(_parse_plate('XYZ12345'))
        self.assertIsNone(_parse_plate('MH4567'))

    def test_detect_plate_number_uses_plate_like_subregions(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        base_roi = np.zeros((50, 90, 3), dtype=np.uint8)
        plate_roi = np.zeros((24, 96, 3), dtype=np.uint8)

        def fake_ocr_ensemble(image):
            if getattr(image, 'shape', None) == plate_roi.shape:
                return 'TN10AB1234', 'high'
            return None, 'low'

        with mock.patch('detection.plate_reader._get_rois', return_value=[base_roi]), \
             mock.patch('detection.plate_reader._find_plate_like_regions', return_value=[plate_roi]), \
             mock.patch('detection.plate_reader._ocr_ensemble', side_effect=fake_ocr_ensemble), \
             mock.patch('detection.plate_reader._preprocessing_variants', return_value=[plate_roi]):
            self.assertEqual(detect_plate_number(frame, (0, 0, 50, 50)), 'TN10AB1234')

    def test_get_paddleocr_uses_cpu_safe_config(self):
        class FakePaddleOCR:
            last_kwargs = None

            def __init__(self, **kwargs):
                FakePaddleOCR.last_kwargs = kwargs

            def ocr(self, image):
                return [[(((0, 0), (1, 0), (1, 1), (0, 1)), ('MH02AB1234', 0.93))]]

        with mock.patch.object(plate_reader, 'PaddleOCR', FakePaddleOCR), \
             mock.patch.object(plate_reader, 'PADDLEOCR_AVAILABLE', True), \
             mock.patch.object(plate_reader, '_paddleocr_instance', None), \
             mock.patch.object(plate_reader, '_paddleocr_init_failed', False):
            instance = plate_reader._get_paddleocr()

        self.assertIsNotNone(instance)
        self.assertEqual(FakePaddleOCR.last_kwargs['lang'], 'en')
        self.assertEqual(FakePaddleOCR.last_kwargs['device'], 'cpu')
        self.assertFalse(FakePaddleOCR.last_kwargs['enable_mkldnn'])
        self.assertFalse(FakePaddleOCR.last_kwargs['use_doc_orientation_classify'])
        self.assertFalse(FakePaddleOCR.last_kwargs['use_doc_unwarping'])
        self.assertFalse(FakePaddleOCR.last_kwargs['use_textline_orientation'])

    def test_run_paddleocr_supports_predict_api_results(self):
        fake_result = [{
            'res': {
                'rec_texts': ['MH02AB1234'],
                'rec_scores': [0.94],
            }
        }]
        image = np.zeros((40, 120, 3), dtype=np.uint8)

        with mock.patch('detection.plate_reader._get_paddleocr', return_value=object()), \
             mock.patch('detection.plate_reader._run_paddle_raw', return_value=('predict', fake_result)):
            text, confidence = _run_paddleocr(image)

        self.assertEqual(text, 'MH02AB1234')
        self.assertAlmostEqual(confidence, 0.94)


class PlateCandidateVoteTests(TestCase):
    def test_track_plate_single_high_confidence_hit_is_not_trusted(self):
        votes = {}
        trusted = _register_plate_candidate(votes, 1, 'TN10AB1234', 1.4, 'high')
        self.assertIsNone(trusted)
        self.assertIsNone(_best_plate_candidate(votes, 1))

    def test_track_plate_requires_repeated_votes_before_trusting(self):
        votes = {}
        self.assertIsNone(_register_plate_candidate(votes, 1, 'TN10AB1234', 1.4))
        trusted = _register_plate_candidate(votes, 1, 'TN10AB1234', 1.7)
        self.assertEqual(trusted, 'TN10AB1234')
        self.assertEqual(_best_plate_candidate(votes, 1), 'TN10AB1234')


class DetectorDrawingTests(TestCase):
    def test_draw_detections_handles_float_bboxes(self):
        detector = TrafficDetector()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        output = detector.draw_detections(
            frame,
            {
                'vehicles': [{
                    'bbox': [10.4, 15.7, 60.2, 80.9],
                    'track_id': 1,
                    'class': 'car',
                    'confidence': 0.92,
                }],
                'pedestrians': [],
                'traffic_lights': [],
            },
        )
        self.assertEqual(output.shape, frame.shape)


class DetectorModelResolutionTests(TestCase):
    def test_detector_picks_local_plate_model_if_present(self):
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            (temp_path / 'plate_detector.pt').write_bytes(b'placeholder')
            with override_settings(ML_MODELS_DIR=temp_path, BASE_DIR=temp_path):
                with mock.patch.object(TrafficDetector, '_load_model', return_value=None), \
                     mock.patch.object(TrafficDetector, '_load_plate_model', return_value=None):
                    detector = TrafficDetector()
            self.assertEqual(Path(detector.plate_model_path), temp_path / 'plate_detector.pt')

    def test_detector_discovers_plate_model_by_keyword_filename(self):
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            (temp_path / 'my_indian_plate_yolo.pt').write_bytes(b'placeholder')
            with override_settings(ML_MODELS_DIR=temp_path, BASE_DIR=temp_path):
                with mock.patch.object(TrafficDetector, '_load_model', return_value=None), \
                     mock.patch.object(TrafficDetector, '_load_plate_model', return_value=None):
                    detector = TrafficDetector()
            self.assertEqual(Path(detector.plate_model_path), temp_path / 'my_indian_plate_yolo.pt')

    def test_runtime_status_reports_heuristic_plate_mode_without_dedicated_model(self):
        with mock.patch.object(TrafficDetector, '_load_model', return_value=None), \
             mock.patch.object(TrafficDetector, '_load_plate_model', return_value=None):
            detector = TrafficDetector()
        detector.model = object()
        detector.plate_model = None
        with mock.patch.object(TrafficDetector, '_model_has_any_label', return_value=False):
            status = detector.runtime_status()
        self.assertEqual(status['plate_detection_mode'], 'heuristic')
        self.assertTrue(status['plate_detection_ready'])


class PreviewApiTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_user(
            username='previewadmin',
            email='preview@example.com',
            password='ComplexPass123',
        )
        self.admin.profile.role = 'admin'
        self.admin.profile.save()
        self.client.login(username='previewadmin', password='ComplexPass123')
        self.junction = Junction.objects.create(name='Signal 2', location='East Road')
        self.upload = VideoUpload.objects.create(
            uploaded_by=self.admin,
            junction=self.junction,
            video_file=SimpleUploadedFile('video.mp4', b'video', content_type='video/mp4'),
            status='processing',
        )

    def test_preview_api_returns_empty_response_when_preview_not_ready(self):
        get_preview_image_path(self.upload.id).unlink(missing_ok=True)
        get_preview_state_path(self.upload.id).unlink(missing_ok=True)
        response = self.client.get(reverse('detection:api_preview', args=[self.upload.id]))
        self.assertEqual(response.status_code, 204)


class ViolationLogicTests(TestCase):
    def test_unknown_signal_does_not_trigger_red_light(self):
        detector = ViolationDetector(frame_width=1000, frame_height=1000, frame_skip=1)

        detector.update(
            {
                'vehicles': [{
                    'bbox': (440, 360, 520, 430),
                    'center': (480, 395),
                    'class': 'car',
                    'confidence': 0.92,
                }],
                'pedestrians': [],
                'traffic_lights': [],
            },
            frame_number=1,
        )

        violations, _, signal_state = detector.update(
            {
                'vehicles': [{
                    'bbox': (450, 520, 540, 620),
                    'center': (495, 570),
                    'class': 'car',
                    'confidence': 0.94,
                }],
                'pedestrians': [],
                'traffic_lights': [],
            },
            frame_number=2,
        )

        self.assertEqual(signal_state, 'unknown')
        self.assertFalse(any(item['type'] == 'red_light' for item in violations))

    def test_red_light_requires_stop_line_crossing_on_red(self):
        detector = ViolationDetector(frame_width=1000, frame_height=1000, frame_skip=1)

        detector.update(
            {
                'vehicles': [{
                    'bbox': (430, 420, 520, 500),
                    'center': (475, 460),
                    'class': 'car',
                    'confidence': 0.93,
                }],
                'pedestrians': [],
                'traffic_lights': [{
                    'bbox': (50, 50, 80, 120),
                    'center': (65, 85),
                    'color': 'red',
                    'confidence': 0.90,
                }],
            },
            frame_number=1,
        )

        violations, _, _ = detector.update(
            {
                'vehicles': [{
                    'bbox': (435, 555, 525, 640),
                    'center': (480, 598),
                    'class': 'car',
                    'confidence': 0.95,
                }],
                'pedestrians': [],
                'traffic_lights': [{
                    'bbox': (50, 50, 80, 120),
                    'center': (65, 85),
                    'color': 'red',
                    'confidence': 0.90,
                }],
            },
            frame_number=2,
        )

        self.assertTrue(any(item['type'] == 'red_light' for item in violations))

    def test_wrong_direction_reports_against_lane_vector(self):
        detector = ViolationDetector(frame_width=1000, frame_height=1000, frame_skip=1)

        frames = [
            (510, 700),
            (510, 650),
            (510, 600),
            (510, 550),
            (510, 500),
        ]
        reported = []
        for idx, center in enumerate(frames, start=1):
            violations, _, _ = detector.update(
                {
                    'vehicles': [{
                        'bbox': (center[0] - 35, center[1] - 30, center[0] + 35, center[1] + 30),
                        'center': center,
                        'class': 'car',
                        'confidence': 0.89,
                    }],
                    'pedestrians': [],
                    'traffic_lights': [],
                },
                frame_number=idx,
            )
            reported.extend(violations)

        self.assertTrue(any(item['type'] == 'wrong_side' for item in reported))

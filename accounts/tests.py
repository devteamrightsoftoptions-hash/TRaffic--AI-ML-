from django.contrib.auth.models import User
from django.core.management import call_command
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone
from io import StringIO

from accounts.models import UserProfile
from analytics.models import PedestrianDensityLog, SignalAdjustmentLog
from challans.models import Challan, Payment
from detection.models import Junction, VideoUpload
from detection.processor import get_preview_image_path, save_preview_state
from violations.models import NearMissIncident, UserViolationReport, Vehicle, Violation


class RegistrationFlowTests(TestCase):
    def test_register_creates_single_profile(self):
        response = self.client.post(
            reverse('accounts:register'),
            {
                'username': 'citizen1',
                'first_name': 'Test',
                'last_name': 'Citizen',
                'email': 'citizen@example.com',
                'phone': '9999999999',
                'license_number': 'LIC1234',
                'role': 'citizen',
                'password1': 'ComplexPass123',
                'password2': 'ComplexPass123',
            },
        )

        self.assertRedirects(response, reverse('user:dashboard'))
        user = User.objects.get(username='citizen1')
        self.assertEqual(UserProfile.objects.filter(user=user).count(), 1)
        self.assertEqual(user.profile.phone, '9999999999')
        self.assertEqual(user.profile.role, 'citizen')

    def test_login_accepts_email_for_admin_user(self):
        admin = User.objects.create_user(
            username='adminmail',
            email='adminmail@example.com',
            password='ComplexPass123',
        )
        admin.profile.role = 'admin'
        admin.profile.save()

        response = self.client.post(
            reverse('accounts:login'),
            {
                'username': 'adminmail@example.com',
                'password': 'ComplexPass123',
            },
        )

        self.assertRedirects(response, reverse('admin_panel:dashboard'))


class RouteAliasTests(TestCase):
    def setUp(self):
        self.citizen = User.objects.create_user(
            username='citizen',
            email='citizen@example.com',
            password='ComplexPass123',
        )
        self.admin = User.objects.create_user(
            username='adminuser',
            email='admin@example.com',
            password='ComplexPass123',
        )
        self.citizen.profile.role = 'citizen'
        self.citizen.profile.save()
        self.admin.profile.role = 'admin'
        self.admin.profile.save()
        Vehicle.objects.create(
            plate_number='TN01AA0001',
            owner_name='Citizen Demo',
            owner_email=self.citizen.email,
            vehicle_type='car',
        )
        self.junction = Junction.objects.create(name='Alias Junction', location='City Center')
        self.upload = VideoUpload.objects.create(
            uploaded_by=self.admin,
            junction=self.junction,
            video_file=SimpleUploadedFile('alias.mp4', b'alias-video', content_type='video/mp4'),
            status='pending',
        )

    def test_user_home_and_alerts_alias_routes_work(self):
        self.client.login(username='citizen', password='ComplexPass123')
        home_response = self.client.get(reverse('user:home'))
        alerts_response = self.client.get(reverse('user:alerts'))
        live_state_response = self.client.get(reverse('user:live_state'))

        self.assertEqual(home_response.status_code, 200)
        self.assertEqual(alerts_response.status_code, 200)
        self.assertEqual(live_state_response.status_code, 200)
        self.assertIn('version', live_state_response.json())

    def test_admin_upload_and_reports_routes_work(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        dashboard_response = self.client.get(reverse('admin_panel:dashboard'))
        dashboard_live_response = self.client.get(reverse('admin_panel:dashboard_live'))
        upload_response = self.client.get(reverse('admin_panel:upload'))
        upload_live_response = self.client.get(reverse('admin_panel:upload_live'))
        violations_response = self.client.get(reverse('admin_panel:violations'))
        violations_live_response = self.client.get(reverse('admin_panel:violations_live'))
        drivers_response = self.client.get(reverse('admin_panel:drivers'))
        drivers_live_response = self.client.get(reverse('admin_panel:drivers_live'))
        blacklist_response = self.client.get(reverse('admin_panel:blacklist'))
        blacklist_live_response = self.client.get(reverse('admin_panel:blacklist_live'))
        challans_response = self.client.get(reverse('admin_panel:challans'))
        challans_live_response = self.client.get(reverse('admin_panel:challans_live'))
        heatmap_response = self.client.get(reverse('admin_panel:heatmap'))
        heatmap_live_response = self.client.get(reverse('admin_panel:heatmap_live'))
        reports_response = self.client.get(reverse('admin_panel:reports'))
        reports_live_response = self.client.get(reverse('admin_panel:reports_live'))
        processing_response = self.client.get(reverse('admin_panel:processing', args=[self.upload.id]))
        results_index_response = self.client.get(reverse('detection:results_index'))
        results_index_live_response = self.client.get(reverse('detection:results_overview_live'))
        results_detail_response = self.client.get(reverse('detection:results', args=[self.upload.id]))
        junctions_response = self.client.get(reverse('admin_panel:junctions'))
        junctions_live_response = self.client.get(reverse('admin_panel:junctions_live'))

        self.assertEqual(dashboard_response.status_code, 200)
        self.assertEqual(dashboard_live_response.status_code, 200)
        self.assertEqual(upload_response.status_code, 200)
        self.assertEqual(upload_live_response.status_code, 200)
        self.assertEqual(violations_response.status_code, 200)
        self.assertEqual(violations_live_response.status_code, 200)
        self.assertEqual(drivers_response.status_code, 200)
        self.assertEqual(drivers_live_response.status_code, 200)
        self.assertEqual(blacklist_response.status_code, 200)
        self.assertEqual(blacklist_live_response.status_code, 200)
        self.assertEqual(challans_response.status_code, 200)
        self.assertEqual(challans_live_response.status_code, 200)
        self.assertEqual(heatmap_response.status_code, 200)
        self.assertEqual(heatmap_live_response.status_code, 200)
        self.assertEqual(reports_response.status_code, 200)
        self.assertEqual(reports_live_response.status_code, 200)
        self.assertEqual(processing_response.status_code, 200)
        self.assertEqual(results_index_response.status_code, 200)
        self.assertEqual(results_index_live_response.status_code, 200)
        self.assertEqual(results_detail_response.status_code, 200)
        self.assertEqual(junctions_response.status_code, 200)
        self.assertEqual(junctions_live_response.status_code, 200)
        self.assertContains(dashboard_response, 'Admin Dashboard')
        self.assertContains(dashboard_response, 'Authority Command Dashboard')
        self.assertNotContains(dashboard_response, 'Peak Traffic Logic')
        self.assertEqual(dashboard_live_response.json()['total_violations'], 0)
        self.assertEqual(upload_live_response.json()['stats']['junction_count'], 1)
        self.assertEqual(violations_live_response.json()['summary']['total'], 0)
        self.assertEqual(drivers_live_response.json()['summary']['total'], 1)
        self.assertEqual(blacklist_live_response.json()['summary']['total'], 0)
        self.assertEqual(challans_live_response.json()['summary']['total'], 0)
        self.assertEqual(heatmap_live_response.json()['summary']['total_junctions'], 1)
        self.assertEqual(heatmap_live_response.json()['summary']['mapped_junctions'], 0)
        self.assertEqual(reports_live_response.json()['summary']['total_violations'], 0)
        self.assertEqual(reports_live_response.json()['summary']['total_videos'], 1)
        self.assertEqual(results_index_live_response.json()['summary']['total_uploads'], 1)
        self.assertEqual(junctions_live_response.json()['summary']['total_junctions'], 1)
        self.assertEqual(junctions_live_response.json()['summary']['mapped_junctions'], 0)
        self.assertContains(upload_response, 'name="junction_id"', html=False)
        self.assertContains(upload_response, 'Recent Upload Activity')
        self.assertContains(violations_response, 'Updates every 5 seconds')
        self.assertContains(drivers_response, 'Updates every 5 seconds')
        self.assertContains(blacklist_response, 'Updates every 5 seconds')
        self.assertContains(challans_response, 'Updates every 5 seconds')
        self.assertContains(heatmap_response, 'Updates every 5 seconds')
        self.assertContains(reports_response, 'Updates every 5 seconds')
        self.assertContains(results_index_response, 'Updates every 5 seconds')
        self.assertContains(results_detail_response, 'Recorded Video Results')
        self.assertContains(junctions_response, 'Use Live Location')
        self.assertContains(junctions_response, 'OpenStreetMap Live And Manual Selection')
        self.assertNotContains(junctions_response, 'Google Maps is not active')
        self.assertContains(processing_response, reverse('detection:api_status', args=[self.upload.id]))

    def test_admin_upload_requires_valid_junction(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        response = self.client.post(
            reverse('admin_panel:upload'),
            {
                'video_file': SimpleUploadedFile('sample.mp4', b'video-content', content_type='video/mp4'),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Please select a junction before uploading a video.')

    def test_admin_can_create_junction_with_manual_coordinates(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        response = self.client.post(
            reverse('admin_panel:junctions'),
            {
                'name': 'Manual Junction',
                'location': 'Manual Entry Road',
                'camera_id': 'CAM-22',
                'risk_level': 'high',
                'latitude': '12.9716',
                'longitude': '77.5946',
            },
        )

        self.assertRedirects(response, reverse('admin_panel:junctions'))
        junction = Junction.objects.get(name='Manual Junction')
        self.assertEqual(junction.camera_id, 'CAM-22')
        self.assertEqual(junction.latitude, 12.9716)
        self.assertEqual(junction.longitude, 77.5946)
        live_payload = self.client.get(reverse('admin_panel:junctions_live')).json()
        self.assertEqual(live_payload['summary']['total_junctions'], 2)
        self.assertEqual(live_payload['summary']['mapped_junctions'], 1)

    def test_user_live_state_version_changes_after_admin_updates_records(self):
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='pending',
            confidence_score=0.88,
            description='Pending review before admin confirmation.',
            frame_number=22,
        )

        self.client.login(username='citizen', password='ComplexPass123')
        before_payload = self.client.get(reverse('user:live_state')).json()
        self.assertEqual(before_payload['pending_challans_count'], 0)
        self.client.logout()

        self.client.login(username='adminuser', password='ComplexPass123')
        confirm_response = self.client.post(
            reverse('admin_panel:violation_update_status', args=[violation.id]),
            {'status': 'confirmed'},
        )
        self.assertEqual(confirm_response.status_code, 302)
        self.client.logout()

        self.client.login(username='citizen', password='ComplexPass123')
        after_payload = self.client.get(reverse('user:live_state')).json()
        self.assertEqual(after_payload['pending_challans_count'], 1)
        self.assertEqual(after_payload['alerts_count'], 1)
        self.assertNotEqual(before_payload['version'], after_payload['version'])

    def test_claimed_profile_plate_grants_user_access_to_existing_violation_and_challan(self):
        vehicle = Vehicle.objects.create(
            plate_number='DL5CO390',
            owner_name='Unlinked Driver',
            owner_email='',
            vehicle_type='car',
        )
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='confirmed',
            confidence_score=0.93,
            description='Existing admin-side detection.',
            frame_number=78,
        )
        challan = Challan.objects.get(violation=violation)

        self.citizen.profile.license_number = 'DL5CO390'
        self.citizen.profile.save(update_fields=['license_number'])

        self.client.login(username='citizen', password='ComplexPass123')

        violations_response = self.client.get(reverse('user:violations'))
        challans_response = self.client.get(reverse('user:challans'))
        violation_detail_response = self.client.get(reverse('user:violation_detail', args=[violation.id]))
        challan_detail_response = self.client.get(reverse('challans:detail', args=[challan.challan_number]))
        live_payload = self.client.get(reverse('user:live_state')).json()

        self.assertContains(violations_response, 'DL5CO390')
        self.assertContains(challans_response, challan.challan_number)
        self.assertEqual(violation_detail_response.status_code, 200)
        self.assertEqual(challan_detail_response.status_code, 200)
        self.assertEqual(live_payload['pending_challans_count'], 1)
        self.assertEqual(live_payload['total_violations'], 1)

    def test_profile_update_links_existing_vehicle_to_user_email(self):
        vehicle = Vehicle.objects.create(
            plate_number='DL5CO390',
            owner_name='Pending Identification',
            owner_email='',
            vehicle_type='car',
        )

        self.client.login(username='citizen', password='ComplexPass123')
        response = self.client.post(
            reverse('user:profile'),
            {
                'first_name': 'Citizen',
                'last_name': 'User',
                'email': self.citizen.email,
                'phone': '9999999999',
                'address': '',
                'license_number': 'DL5CO390',
            },
        )

        self.assertRedirects(response, reverse('user:profile'))
        vehicle.refresh_from_db()
        self.assertEqual(vehicle.owner_email, self.citizen.email)

    def test_admin_violations_live_api_and_confirm_workflow(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='pending',
            confidence_score=0.91,
            description='Detected from recorded upload.',
            frame_number=25,
        )

        self.assertFalse(hasattr(violation, 'challan'))

        live_response = self.client.get(
            reverse('admin_panel:violations_live'),
            {'upload_id': str(self.upload.id), 'status': 'pending'},
        )
        self.assertEqual(live_response.status_code, 200)
        payload = live_response.json()
        self.assertEqual(payload['summary']['pending'], 1)
        self.assertEqual(payload['violations'][0]['id'], violation.id)

        confirm_response = self.client.post(
            reverse('admin_panel:violation_update_status', args=[violation.id]),
            {'status': 'confirmed', 'next': reverse('admin_panel:violations')},
        )
        self.assertRedirects(confirm_response, reverse('admin_panel:violations'))

        violation.refresh_from_db()
        self.assertEqual(violation.status, 'confirmed')
        self.assertTrue(Challan.objects.filter(violation=violation).exists())

    def test_admin_cannot_confirm_unread_plate_without_resolution(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        unread_vehicle = Vehicle.objects.create(
            plate_number='UNREAD-0001-V001',
            owner_name='Pending Identification',
            vehicle_type='car',
        )
        violation = Violation.objects.create(
            vehicle=unread_vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='pending',
            confidence_score=0.82,
            description='Unread plate should require manual confirmation.',
            frame_number=41,
        )

        response = self.client.post(
            reverse('admin_panel:violation_update_status', args=[violation.id]),
            {'status': 'confirmed'},
            follow=True,
        )

        violation.refresh_from_db()
        self.assertEqual(violation.status, 'pending')
        self.assertFalse(Challan.objects.filter(violation=violation).exists())
        self.assertContains(response, 'Enter the real plate number before confirming')

    def test_admin_can_resolve_unread_plate_and_generate_challan(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        unread_vehicle = Vehicle.objects.create(
            plate_number='UNREAD-0002-V002',
            owner_name='Pending Identification',
            vehicle_type='car',
        )
        violation = Violation.objects.create(
            vehicle=unread_vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='pending',
            confidence_score=0.86,
            description='Manual resolution should move challan onto the real vehicle.',
            frame_number=54,
        )

        response = self.client.post(
            reverse('admin_panel:violation_update_status', args=[violation.id]),
            {
                'status': 'confirmed',
                'plate_number': 'TN09AB1234',
                'owner_name': 'Resolved Owner',
                'owner_email': 'resolved@example.com',
                'owner_phone': '9999999998',
                'vehicle_type': 'car',
            },
        )

        self.assertEqual(response.status_code, 302)
        violation.refresh_from_db()
        self.assertEqual(violation.status, 'confirmed')
        self.assertEqual(violation.vehicle.plate_number, 'TN09AB1234')
        self.assertEqual(violation.vehicle.owner_name, 'Resolved Owner')
        self.assertTrue(Challan.objects.filter(violation=violation).exists())

    def test_admin_challans_live_api_reflects_generated_challan_workflow(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='confirmed',
            confidence_score=0.94,
            description='Confirmed violation should create challan automatically.',
            frame_number=31,
        )

        challan = Challan.objects.get(violation=violation)

        page_response = self.client.get(reverse('admin_panel:challans'))
        self.assertEqual(page_response.status_code, 200)
        self.assertContains(page_response, challan.challan_number)

        live_response = self.client.get(
            reverse('admin_panel:challans_live'),
            {'q': vehicle.plate_number, 'status': 'pending'},
        )
        self.assertEqual(live_response.status_code, 200)

        payload = live_response.json()
        self.assertEqual(payload['summary']['total'], 1)
        self.assertEqual(payload['summary']['pending'], 1)
        self.assertEqual(payload['summary']['paid'], 0)
        self.assertEqual(payload['challans'][0]['challan_number'], challan.challan_number)
        self.assertEqual(payload['challans'][0]['vehicle'], vehicle.plate_number)
        self.assertEqual(payload['challans'][0]['status'], 'pending')

    def test_admin_reports_live_api_reflects_real_analytics(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='wrong_side',
            status='confirmed',
            confidence_score=0.9,
            description='Confirmed report analytics sample.',
            frame_number=44,
        )
        challan = Challan.objects.get(violation=violation)
        Payment.objects.create(
            challan=challan,
            amount_paid=challan.fine_amount,
            payment_method='upi',
            status='completed',
        )

        response = self.client.get(reverse('admin_panel:reports_live'), {'window': '30'})
        self.assertEqual(response.status_code, 200)

        payload = response.json()
        self.assertEqual(payload['summary']['total_violations'], 1)
        self.assertEqual(payload['summary']['total_challans'], 1)
        self.assertEqual(payload['summary']['total_payments'], 1)
        self.assertEqual(payload['summary']['paid_challans'], 1)
        self.assertEqual(payload['summary']['total_videos'], 1)
        self.assertEqual(payload['top_vehicles'][0]['plate_number'], vehicle.plate_number)
        self.assertEqual(payload['junction_summary'][0]['name'], self.junction.name)
        self.assertEqual(payload['recent_challans'][0]['challan_number'], challan.challan_number)

    def test_admin_heatmap_live_api_reflects_real_hotspots(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        self.junction.latitude = 12.9716
        self.junction.longitude = 77.5946
        self.junction.save(update_fields=['latitude', 'longitude'])

        Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='near_miss',
            status='pending',
            confidence_score=0.83,
            description='Heatmap violation sample.',
            frame_number=12,
        )
        NearMissIncident.objects.create(
            junction=self.junction,
            source_upload=self.upload,
            severity='high',
            description='Heatmap near miss sample.',
        )

        live_response = self.client.get(reverse('admin_panel:heatmap_live'))
        self.assertEqual(live_response.status_code, 200)
        payload = live_response.json()
        self.assertEqual(payload['summary']['mapped_junctions'], 1)
        self.assertEqual(payload['summary']['total_violations'], 1)
        self.assertEqual(payload['summary']['total_near_misses'], 1)
        self.assertEqual(payload['highest_risk']['name'], self.junction.name)
        self.assertEqual(payload['junctions'][0]['risk_score'], 5)

        map_response = self.client.get(reverse('analytics:api_heatmap'))
        self.assertEqual(map_response.status_code, 200)
        heatmap_points = map_response.json()['heatmap']
        self.assertEqual(len(heatmap_points), 1)
        self.assertEqual(heatmap_points[0]['name'], self.junction.name)
        self.assertEqual(heatmap_points[0]['risk_score'], 5)

    def test_detection_results_live_api_reflects_real_upload_data(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        self.upload.status = 'completed'
        self.upload.total_frames = 240
        self.upload.vehicles_detected = 12
        self.upload.pedestrians_detected = 5
        self.upload.violations_detected = 1
        self.upload.processing_notes = 'Processing finished successfully.'
        self.upload.save(update_fields=['status', 'total_frames', 'vehicles_detected', 'pedestrians_detected', 'violations_detected', 'processing_notes'])

        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='confirmed',
            confidence_score=0.92,
            description='Stored results sample.',
            frame_number=87,
        )
        NearMissIncident.objects.create(
            junction=self.junction,
            source_upload=self.upload,
            severity='medium',
            vehicles_involved='TN01AA0001',
            description='Near miss example.',
        )
        SignalAdjustmentLog.objects.create(
            junction=self.junction,
            pedestrian_count=8,
            adjustment_seconds=12,
        )
        PedestrianDensityLog.objects.create(
            junction=self.junction,
            pedestrian_count=8,
            signal_adjusted=True,
            original_timing=30,
            adjusted_timing=42,
        )

        overview_payload = self.client.get(reverse('detection:results_overview_live')).json()
        self.assertEqual(overview_payload['summary']['total_uploads'], 1)
        self.assertEqual(overview_payload['summary']['completed'], 1)
        self.assertEqual(overview_payload['uploads'][0]['id'], self.upload.id)

        detail_response = self.client.get(reverse('detection:results_live', args=[self.upload.id]))
        self.assertEqual(detail_response.status_code, 200)
        payload = detail_response.json()
        self.assertEqual(payload['summary']['total_frames'], 240)
        self.assertEqual(payload['summary']['violations_detected'], 1)
        self.assertEqual(payload['summary']['near_miss_count'], 1)
        self.assertEqual(payload['summary']['signal_adjustments'], 1)
        self.assertEqual(payload['upload']['status'], 'completed')
        self.assertEqual(payload['violations'][0]['id'], violation.id)
        self.assertEqual(payload['near_misses'][0]['severity'], 'Medium')
        self.assertEqual(payload['signal_logs'][0]['adjustment_seconds'], 12)
        self.assertEqual(payload['density_logs'][0]['adjusted_timing'], 42)

    def test_processing_status_api_exposes_live_frame_payload(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        self.upload.status = 'processing'
        self.upload.total_frames = 240
        self.upload.save(update_fields=['status', 'total_frames'])

        preview_path = get_preview_image_path(self.upload.id)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview_path.write_bytes(b'preview-bytes')
        save_preview_state(
            self.upload.id,
            {
                'current_frame': 120,
                'total_frames': 240,
                'signal_state': 'red',
                'tracked_vehicles': [{'track_id': 1, 'vehicle_type': 'car', 'plate_number': 'TN01AA0001'}],
                'current_frame_events': [{
                    'type': 'red_light',
                    'plate_number': 'TN01AA0001',
                    'frame_number': 120,
                    'confidence': 0.91,
                    'description': 'Vehicle crossed during red signal.',
                }],
                'updated_at': '2026-03-29T10:00:00+05:30',
            },
        )

        response = self.client.get(reverse('detection:api_status', args=[self.upload.id]))
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['current_frame'], 120)
        self.assertEqual(payload['progress_percent'], 50)
        self.assertEqual(payload['signal_state'], 'red')
        self.assertIn(f'/media/previews/preview_{self.upload.id}.jpg', payload['preview_image_url'])
        self.assertEqual(payload['current_frame_events'][0]['plate_number'], 'TN01AA0001')

    def test_admin_drivers_live_api_reflects_vehicle_risk_data(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')
        violation = Violation.objects.create(
            vehicle=vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='overspeeding',
            status='confirmed',
            confidence_score=0.88,
            description='Stored in driver history.',
            frame_number=18,
        )

        live_response = self.client.get(reverse('admin_panel:drivers_live'), {'q': 'TN01AA0001'})
        self.assertEqual(live_response.status_code, 200)
        payload = live_response.json()
        self.assertEqual(payload['summary']['with_violations'], 1)
        self.assertEqual(payload['drivers'][0]['id'], vehicle.id)
        self.assertEqual(payload['drivers'][0]['violation_count'], 1)
        self.assertEqual(payload['drivers'][0]['pending_challans'], 1)
        self.assertEqual(payload['drivers'][0]['latest_violation_type'], violation.get_violation_type_display())

    def test_admin_blacklist_live_api_and_manual_remove_workflow(self):
        self.client.login(username='adminuser', password='ComplexPass123')
        vehicle = Vehicle.objects.get(plate_number='TN01AA0001')

        add_response = self.client.post(
            reverse('admin_panel:blacklist'),
            {
                'action': 'add',
                'vehicle_id': str(vehicle.id),
                'reason': 'Manual safety escalation',
            },
        )
        self.assertRedirects(add_response, reverse('admin_panel:blacklist'))

        live_response = self.client.get(reverse('admin_panel:blacklist_live'), {'q': 'TN01AA0001'})
        self.assertEqual(live_response.status_code, 200)
        payload = live_response.json()
        self.assertEqual(payload['summary']['total'], 1)
        self.assertEqual(payload['summary']['manual'], 1)
        self.assertEqual(payload['entries'][0]['plate_number'], 'TN01AA0001')

        entry_id = payload['entries'][0]['id']
        remove_response = self.client.post(
            reverse('admin_panel:blacklist'),
            {
                'action': 'remove',
                'entry_id': str(entry_id),
            },
        )
        self.assertRedirects(remove_response, reverse('admin_panel:blacklist'))
        self.assertEqual(self.client.get(reverse('admin_panel:blacklist_live')).json()['summary']['total'], 0)

    def test_user_can_submit_report_violation_with_proof(self):
        self.client.login(username='citizen', password='ComplexPass123')

        response = self.client.post(
            reverse('user:report_violation'),
            {
                'report_type': 'wrong_side',
                'plate_number': 'DL5CO390',
                'junction': str(self.junction.id),
                'location': 'Central flyover',
                'incident_time': '2026-03-29T10:30',
                'description': 'Vehicle was driving on the wrong side near the divider.',
                'contact_phone': '9999999999',
                'proof_file': SimpleUploadedFile('proof.jpg', b'proof-bytes', content_type='image/jpeg'),
            },
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Your violation report has been submitted successfully.')
        self.assertEqual(UserViolationReport.objects.count(), 1)

        report = UserViolationReport.objects.get()
        self.assertEqual(report.reported_by, self.citizen)
        self.assertEqual(report.plate_number, 'DL5CO390')
        self.assertIn('proof', report.proof_file.name)

    def test_report_violation_page_is_visible_from_dashboard_and_renders(self):
        self.client.login(username='citizen', password='ComplexPass123')

        dashboard_response = self.client.get(reverse('user:dashboard'))
        self.assertEqual(dashboard_response.status_code, 200)
        self.assertContains(dashboard_response, reverse('user:report_violation'))
        self.assertContains(dashboard_response, 'Report Violation')

        report_page_response = self.client.get(reverse('user:report_violation'))
        self.assertEqual(report_page_response.status_code, 200)
        self.assertContains(report_page_response, 'Public Safety Reporting')


class ResetProjectDataCommandTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_user(
            username='resetadmin',
            email='resetadmin@example.com',
            password='ComplexPass123',
        )
        self.admin.profile.role = 'admin'
        self.admin.profile.save()

        self.junction = Junction.objects.create(name='Reset Junction', location='Main Road')
        self.upload = VideoUpload.objects.create(
            uploaded_by=self.admin,
            junction=self.junction,
            video_file=SimpleUploadedFile('reset.mp4', b'video-data', content_type='video/mp4'),
            status='completed',
        )
        self.vehicle = Vehicle.objects.create(
            plate_number='KA01AB1234',
            owner_name='Reset Driver',
            owner_email='driver@example.com',
            vehicle_type='car',
        )
        self.violation = Violation.objects.create(
            vehicle=self.vehicle,
            junction=self.junction,
            source_upload=self.upload,
            violation_type='red_light',
            status='confirmed',
            confidence_score=0.91,
            description='Reset command sample.',
            frame_number=12,
        )
        self.challan = Challan.objects.get(violation=self.violation)
        Payment.objects.create(
            challan=self.challan,
            amount_paid=self.challan.fine_amount,
            payment_method='upi',
            status='completed',
        )
        NearMissIncident.objects.create(
            junction=self.junction,
            source_upload=self.upload,
            severity='medium',
            description='Near miss before reset.',
        )
        PedestrianDensityLog.objects.create(
            junction=self.junction,
            pedestrian_count=5,
            signal_adjusted=True,
            original_timing=30,
            adjusted_timing=36,
        )
        SignalAdjustmentLog.objects.create(
            junction=self.junction,
            pedestrian_count=5,
            adjustment_seconds=6,
        )
        UserViolationReport.objects.create(
            reported_by=self.admin,
            report_type='wrong_side',
            plate_number='KA01AB1234',
            location='Reset Street',
            junction=self.junction,
            incident_time=timezone.now(),
            description='Citizen report before reset.',
        )

    def test_reset_project_data_keeps_admin_and_junction_by_default(self):
        call_command('reset_project_data', '--no-input', stdout=StringIO())

        self.assertTrue(User.objects.filter(username='resetadmin').exists())
        self.assertTrue(User.objects.get(username='resetadmin').profile.is_admin())
        self.assertEqual(Junction.objects.count(), 1)
        self.assertEqual(VideoUpload.objects.count(), 0)
        self.assertEqual(Vehicle.objects.count(), 0)
        self.assertEqual(Violation.objects.count(), 0)
        self.assertEqual(Challan.objects.count(), 0)
        self.assertEqual(Payment.objects.count(), 0)
        self.assertEqual(NearMissIncident.objects.count(), 0)
        self.assertEqual(PedestrianDensityLog.objects.count(), 0)
        self.assertEqual(SignalAdjustmentLog.objects.count(), 0)
        self.assertEqual(UserViolationReport.objects.count(), 0)

    def test_reset_project_data_can_remove_junctions_when_requested(self):
        call_command('reset_project_data', '--no-input', '--include-junctions', stdout=StringIO())

        self.assertTrue(User.objects.filter(username='resetadmin').exists())
        self.assertTrue(User.objects.get(username='resetadmin').profile.is_admin())
        self.assertEqual(Junction.objects.count(), 0)

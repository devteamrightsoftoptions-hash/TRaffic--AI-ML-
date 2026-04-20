from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from accounts.models import UserProfile
from challans.models import Challan, Payment
from detection.models import Junction
from violations.models import Vehicle, Violation


class ChallanWorkflowTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(
            username='owner',
            email='owner@example.com',
            password='ComplexPass123',
        )
        self.other_user = User.objects.create_user(
            username='other',
            email='other@example.com',
            password='ComplexPass123',
        )
        self.admin = User.objects.create_user(
            username='adminuser',
            email='admin@example.com',
            password='ComplexPass123',
        )
        self.owner.profile.role = 'citizen'
        self.owner.profile.save()
        self.other_user.profile.role = 'citizen'
        self.other_user.profile.save()
        self.admin.profile.role = 'admin'
        self.admin.profile.save()

        self.junction = Junction.objects.create(name='Main Junction', location='Downtown')
        self.vehicle = Vehicle.objects.create(
            plate_number='KA01AB1234',
            owner_name='Citizen Owner',
            owner_email=self.owner.email,
            vehicle_type='car',
        )
        self.violation = Violation.objects.create(
            vehicle=self.vehicle,
            junction=self.junction,
            violation_type='red_light',
            confidence_score=0.91,
            description='Vehicle crossed the stop line during red signal.',
            frame_number=24,
        )
        self.challan = self.violation.challan

    def test_violation_auto_generates_challan(self):
        self.assertTrue(Challan.objects.filter(violation=self.violation).exists())
        self.assertEqual(self.challan.fine_amount, 1000)
        self.assertEqual(self.vehicle.violation_count, 1)

    def test_owner_can_pay_challan(self):
        self.client.login(username='owner', password='ComplexPass123')
        response = self.client.post(
            reverse('challans:pay', args=[self.challan.challan_number]),
            {'payment_method': 'upi', 'upi_id': 'owner@upi'},
            follow=True,
        )

        self.challan.refresh_from_db()
        self.assertEqual(self.challan.status, 'paid')
        self.assertTrue(Payment.objects.filter(challan=self.challan, status='completed').exists())
        self.assertContains(response, 'Payment Successful')

    def test_user_pay_home_redirects_to_pending_challan(self):
        self.client.login(username='owner', password='ComplexPass123')

        response = self.client.get(reverse('user:pay_home'))

        self.assertRedirects(response, reverse('user:pay', args=[self.challan.challan_number]))

    def test_payment_page_preserves_selected_method_after_validation_error(self):
        self.client.login(username='owner', password='ComplexPass123')

        response = self.client.post(
            reverse('challans:pay', args=[self.challan.challan_number]),
            {'payment_method': 'card', 'card_number': '1234'},
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Please enter a valid card number.')
        self.assertContains(response, 'value="card" checked', html=False)
        self.assertContains(response, 'value="1234"')

    def test_other_user_cannot_view_challan(self):
        self.client.login(username='other', password='ComplexPass123')
        response = self.client.get(reverse('challans:detail', args=[self.challan.challan_number]), follow=True)

        self.assertRedirects(response, reverse('user:challans'))

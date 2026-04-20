import csv
import hashlib
import json
from datetime import timedelta
from django.conf import settings
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.contrib.auth.forms import AuthenticationForm
from django.db.models import Count, Q, Sum
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme

from .access import normalize_plate_value, sync_claimed_vehicle, user_vehicle_query
from .forms import UserRegistrationForm, ProfileUpdateForm
from .models import UserProfile
from violations.forms import UserViolationReportForm
from violations.models import Violation, Vehicle, BlacklistEntry, UserViolationReport
from violations.models import NearMissIncident
from challans.models import Challan, Payment


def _safe_get_challan_number(violation):
    try:
        return violation.challan.challan_number
    except Exception:
        return ''


def _safe_get_challan_amount(violation):
    try:
        return str(violation.challan.fine_amount)
    except Exception:
        return ''

def _resolve_violation_vehicle(violation, request):
    plate_number = normalize_plate_value(request.POST.get('plate_number', '').strip())
    owner_name = request.POST.get('owner_name', '').strip()
    owner_email = request.POST.get('owner_email', '').strip().lower()
    owner_phone = request.POST.get('owner_phone', '').strip()
    vehicle_type = request.POST.get('vehicle_type', '').strip() or violation.vehicle.vehicle_type

    if not plate_number:
        return violation.vehicle, False

    valid_vehicle_types = {choice[0] for choice in Vehicle.VEHICLE_TYPES}
    if vehicle_type not in valid_vehicle_types:
        vehicle_type = violation.vehicle.vehicle_type

    vehicle, created = Vehicle.objects.get_or_create(
        plate_number=plate_number,
        defaults={
            'owner_name': owner_name or violation.vehicle.owner_name or 'Pending Identification',
            'owner_email': owner_email or violation.vehicle.owner_email,
            'owner_phone': owner_phone or violation.vehicle.owner_phone,
            'vehicle_type': vehicle_type,
        },
    )

    updated_fields = []
    if owner_name and vehicle.owner_name != owner_name:
        vehicle.owner_name = owner_name
        updated_fields.append('owner_name')
    if owner_email and vehicle.owner_email != owner_email:
        vehicle.owner_email = owner_email
        updated_fields.append('owner_email')
    if owner_phone and vehicle.owner_phone != owner_phone:
        vehicle.owner_phone = owner_phone
        updated_fields.append('owner_phone')
    if vehicle.vehicle_type != vehicle_type:
        vehicle.vehicle_type = vehicle_type
        updated_fields.append('vehicle_type')
    if updated_fields:
        vehicle.save(update_fields=updated_fields)

    if violation.vehicle_id != vehicle.id:
        violation.vehicle = vehicle
        return vehicle, True
    return vehicle, created


def _get_or_create_profile(user):
    profile, _ = UserProfile.objects.get_or_create(user=user)
    return profile


def _is_admin(user):
    return hasattr(user, 'profile') and user.profile.is_admin()


def _admin_guard(request):
    if not _is_admin(request.user):
        messages.error(request, 'Access denied.')
        return redirect('user:dashboard')
    return None


def landing_view(request):
    if request.user.is_authenticated:
        if _is_admin(request.user):
            return redirect('admin_panel:dashboard')
        return redirect('user:dashboard')
    return render(request, 'accounts/landing.html')


def register_view(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            # If a vehicle plate number was provided, register vehicle linked to this user
            plate = form.cleaned_data.get('license_number', '').strip().upper()
            if plate:
                sync_claimed_vehicle(
                    user,
                    plate,
                    owner_name=user.get_full_name() or user.username,
                    phone=form.cleaned_data.get('phone', ''),
                )
            login(request, user)
            messages.success(request, 'Registration successful! Your account is ready to use.')
            if _is_admin(user):
                return redirect('admin_panel:dashboard')
            return redirect('user:dashboard')
    else:
        form = UserRegistrationForm()
    return render(request, 'accounts/register.html', {'form': form})


def login_view(request):
    if request.user.is_authenticated:
        if _is_admin(request.user):
            return redirect('admin_panel:dashboard')
        return redirect('user:dashboard')

    if request.method == 'POST':
        login_data = request.POST.copy()
        submitted_username = login_data.get('username', '').strip()
        if submitted_username and '@' in submitted_username:
            matched_user = UserProfile.objects.filter(
                user__email__iexact=submitted_username
            ).select_related('user').first()
            if matched_user:
                login_data['username'] = matched_user.user.username

        form = AuthenticationForm(data=login_data)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            if _is_admin(user):
                return redirect('admin_panel:dashboard')
            return redirect('user:dashboard')
    else:
        form = AuthenticationForm()
    return render(request, 'accounts/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('accounts:login')


@login_required
def user_dashboard(request):
    profile = _get_or_create_profile(request.user)

    # Ensure any vehicle registered under the user's license plate is linked
    # to their email — handles the case where AI created the vehicle first and
    # the user registered later (owner_email was empty).
    if profile.license_number:
        sync_claimed_vehicle(
            request.user,
            profile.license_number,
            owner_name=request.user.get_full_name() or request.user.username,
        )

    vehicle_filter = user_vehicle_query(request.user)
    violation_filter = user_vehicle_query(request.user, prefix='vehicle__')
    challan_filter = user_vehicle_query(request.user, prefix='violation__vehicle__')

    vehicles = Vehicle.objects.filter(vehicle_filter).order_by('plate_number').distinct()
    recent_violations = Violation.objects.filter(
        violation_filter
    ).order_by('-timestamp')[:5]
    recent_reports = UserViolationReport.objects.filter(
        reported_by=request.user
    ).order_by('-created_at')[:3]
    pending_challans_qs = Challan.objects.filter(
        challan_filter,
        status='pending',
    )
    paid_challans_count = Challan.objects.filter(
        challan_filter,
        status='paid',
    ).count()
    total_violations = Violation.objects.filter(
        violation_filter
    ).count()
    total_reports = UserViolationReport.objects.filter(
        reported_by=request.user
    ).count()
    open_reports_count = UserViolationReport.objects.filter(
        reported_by=request.user,
        status__in=['submitted', 'under_review'],
    ).count()
    total_fine_amount = pending_challans_qs.aggregate(total=Sum('fine_amount'))['total'] or 0

    # Safety Alerts Count (Same logic as user_alerts)
    active_blacklist = BlacklistEntry.objects.filter(
        user_vehicle_query(request.user, prefix='vehicle__'),
        is_active=True
    ).count()
    alerts_count = pending_challans_qs.count() + active_blacklist

    lookup_plate = request.GET.get('plate_number', '').strip().upper()
    lookup_vehicle = None
    lookup_challans = []
    lookup_not_found = False
    if lookup_plate:
        lookup_vehicle = vehicles.filter(plate_number__iexact=lookup_plate).first()
        if lookup_vehicle:
            lookup_challans = list(
                Challan.objects.filter(violation__vehicle=lookup_vehicle).order_by('-issued_date')[:5]
            )
        else:
            lookup_not_found = True

    context = {
        'profile': profile,
        'vehicles': vehicles,
        'recent_violations': recent_violations,
        'recent_reports': recent_reports,
        'pending_challans_count': pending_challans_qs.count(),
        'paid_challans_count': paid_challans_count,
        'total_violations': total_violations,
        'total_reports': total_reports,
        'open_reports_count': open_reports_count,
        'alerts_count': alerts_count,
        'total_fine_amount': total_fine_amount,
        'lookup_plate': lookup_plate,
        'lookup_vehicle': lookup_vehicle,
        'lookup_challans': lookup_challans,
        'lookup_not_found': lookup_not_found,
        'live_user_version': _user_live_version(request.user),
    }
    return render(request, 'user/dashboard.html', context)


def _alerts_count(user):
    """Return active alerts count for a user."""
    pending_count = Challan.objects.filter(
        user_vehicle_query(user, prefix='violation__vehicle__'),
        status='pending',
    ).count()
    blacklist_count = BlacklistEntry.objects.filter(
        user_vehicle_query(user, prefix='vehicle__'),
        is_active=True,
    ).count()
    return pending_count + blacklist_count


def _safe_payment(challan):
    try:
        return challan.payment
    except Payment.DoesNotExist:
        return None


def _user_live_state_payload(user):
    vehicles = list(
        Vehicle.objects.filter(user_vehicle_query(user)).order_by('plate_number').distinct()
    )
    vehicle_ids = [vehicle.id for vehicle in vehicles]
    blacklist_entries = {
        entry.vehicle_id: entry
        for entry in BlacklistEntry.objects.filter(vehicle_id__in=vehicle_ids, is_active=True)
    }

    violations = list(
        Violation.objects.filter(user_vehicle_query(user, prefix='vehicle__'))
        .select_related('vehicle', 'junction')
        .order_by('id')
    )
    challans = list(
        Challan.objects.filter(user_vehicle_query(user, prefix='violation__vehicle__'))
        .select_related('violation', 'violation__vehicle', 'violation__junction', 'payment')
        .order_by('challan_number')
    )
    challan_by_violation_id = {challan.violation_id: challan for challan in challans}
    payment_by_challan_id = {
        challan.id: _safe_payment(challan)
        for challan in challans
    }

    pending_challans_count = sum(1 for challan in challans if challan.status == 'pending')
    paid_challans_count = sum(1 for challan in challans if challan.status == 'paid')
    pending_balance = sum(
        float(challan.fine_amount) for challan in challans if challan.status == 'pending'
    )
    alerts_count = _alerts_count(user)

    snapshot = {
        'counts': {
            'total_violations': len(violations),
            'pending_challans_count': pending_challans_count,
            'paid_challans_count': paid_challans_count,
            'alerts_count': alerts_count,
            'pending_balance': pending_balance,
        },
        'vehicles': [
            {
                'plate_number': vehicle.plate_number,
                'vehicle_type': vehicle.vehicle_type,
                'violation_count': vehicle.violation_count,
                'owner_email': vehicle.owner_email,
                'blacklisted': vehicle.id in blacklist_entries,
                'blacklist_reason': blacklist_entries[vehicle.id].reason if vehicle.id in blacklist_entries else '',
            }
            for vehicle in vehicles
        ],
        'violations': [
            {
                'id': violation.id,
                'status': violation.status,
                'type': violation.violation_type,
                'plate_number': violation.vehicle.plate_number,
                'junction_id': violation.junction_id,
                'frame_number': violation.frame_number,
                'confidence_score': round(violation.confidence_score or 0, 3),
                'description': violation.description,
                'evidence_name': violation.video_evidence.name if violation.video_evidence else '',
                'challan_number': challan_by_violation_id[violation.id].challan_number if violation.id in challan_by_violation_id else '',
                'challan_status': challan_by_violation_id[violation.id].status if violation.id in challan_by_violation_id else '',
            }
            for violation in violations
        ],
        'challans': [
            {
                'challan_number': challan.challan_number,
                'status': challan.status,
                'fine_amount': str(challan.fine_amount),
                'due_date': challan.due_date.isoformat(),
                'payment_status': payment_by_challan_id[challan.id].status if payment_by_challan_id[challan.id] else '',
                'transaction_id': payment_by_challan_id[challan.id].transaction_id if payment_by_challan_id[challan.id] else '',
                'violation_id': challan.violation_id,
            }
            for challan in challans
        ],
        'user_reports': [
            {
                'id': report.id,
                'status': report.status,
                'report_type': report.report_type,
                'plate_number': report.plate_number,
                'location': report.location,
                'incident_time': report.incident_time.isoformat(),
                'proof_name': report.proof_file.name if report.proof_file else '',
                'admin_notes': report.admin_notes,
            }
            for report in UserViolationReport.objects.filter(reported_by=user).order_by('id')
        ],
    }
    version = hashlib.sha1(
        json.dumps(snapshot, sort_keys=True, default=str).encode('utf-8')
    ).hexdigest()

    return {
        'version': version,
        'alerts_count': alerts_count,
        'pending_challans_count': pending_challans_count,
        'paid_challans_count': paid_challans_count,
        'total_violations': len(violations),
        'pending_balance': pending_balance,
    }


def _user_live_version(user):
    return _user_live_state_payload(user)['version']


@login_required
def my_violations(request):
    profile = _get_or_create_profile(request.user)
    if profile.license_number:
        sync_claimed_vehicle(
            request.user,
            profile.license_number,
            owner_name=request.user.get_full_name() or request.user.username,
        )
    violations = Violation.objects.filter(
        user_vehicle_query(request.user, prefix='vehicle__')
    ).order_by('-timestamp')
    return render(request, 'user/violations.html', {
        'violations': violations,
        'alerts_count': _alerts_count(request.user),
        'live_user_version': _user_live_version(request.user),
    })


@login_required
def my_challans(request):
    profile = _get_or_create_profile(request.user)
    if profile.license_number:
        sync_claimed_vehicle(
            request.user,
            profile.license_number,
            owner_name=request.user.get_full_name() or request.user.username,
        )
    challans = Challan.objects.filter(
        user_vehicle_query(request.user, prefix='violation__vehicle__')
    ).order_by('-issued_date')
    pending_qs = challans.filter(status='pending')
    paid_count = challans.filter(status='paid').count()
    total_fine = pending_qs.aggregate(total=Sum('fine_amount'))['total'] or 0
    return render(request, 'user/challans.html', {
        'challans': challans,
        'pending_challans_count': pending_qs.count(),
        'paid_challans_count': paid_count,
        'total_fine_amount': total_fine,
        'alerts_count': _alerts_count(request.user),
        'live_user_version': _user_live_version(request.user),
    })


@login_required
def user_alerts(request):
    vehicle_filter = user_vehicle_query(request.user)
    owned_vehicles = Vehicle.objects.filter(vehicle_filter).distinct()
    pending_challans = Challan.objects.filter(
        user_vehicle_query(request.user, prefix='violation__vehicle__'),
        status='pending',
    ).select_related('violation', 'violation__vehicle')
    recent_violations = Violation.objects.filter(
        user_vehicle_query(request.user, prefix='vehicle__')
    ).order_by('-timestamp')[:10]
    blacklisted_vehicles = BlacklistEntry.objects.filter(
        user_vehicle_query(request.user, prefix='vehicle__'),
        is_active=True,
    ).select_related('vehicle')

    alerts = []
    for challan in pending_challans[:5]:
        alerts.append({
            'title': f'Pending challan for {challan.violation.vehicle.plate_number}',
            'body': f'Pay {challan.challan_number} before {challan.due_date:%d %b %Y}.',
            'level': 'warning',
        })
    for violation in recent_violations[:5]:
        alerts.append({
            'title': f'{violation.get_violation_type_display()} detected',
            'body': f'{violation.vehicle.plate_number} at {violation.timestamp:%d %b %Y %H:%M}.',
            'level': 'danger' if violation.status == 'confirmed' else 'secondary',
        })
    for entry in blacklisted_vehicles:
        alerts.append({
            'title': f'{entry.vehicle.plate_number} is on the blacklist',
            'body': entry.reason,
            'level': 'dark',
        })

    context = {
        'alerts': alerts,
        'owned_vehicles': owned_vehicles,
        'pending_challans': pending_challans,
        'alerts_count': _alerts_count(request.user),
        'live_user_version': _user_live_version(request.user),
    }
    return render(request, 'user/alerts.html', context)


@login_required
def user_violation_detail(request, pk):
    from violations.views import violation_detail
    return violation_detail(request, pk)


@login_required
def user_pay_fine(request, challan_number):
    from challans.views import pay_challan
    return pay_challan(request, challan_number)


@login_required
def user_pay_fine_home(request):
    next_challan = Challan.objects.filter(
        user_vehicle_query(request.user, prefix='violation__vehicle__'),
        status='pending',
    ).order_by('due_date', 'issued_date').first()

    if next_challan:
        return redirect('user:pay', next_challan.challan_number)

    messages.info(request, 'There are no pending challans available for payment right now.')
    return redirect('user:challans')


@login_required
def user_payment_success(request, transaction_id):
    from challans.views import payment_receipt
    return payment_receipt(request, transaction_id)


@login_required
def user_download_challan(request, challan_number):
    from challans.views import download_challan_pdf
    return download_challan_pdf(request, challan_number)


@login_required
def profile_view(request):
    profile = _get_or_create_profile(request.user)

    if request.method == 'POST':
        previous_email = request.user.email
        form = ProfileUpdateForm(request.POST, request.FILES, instance=profile)
        if form.is_valid():
            profile_obj = form.save(commit=False)
            profile_obj.user.first_name = form.cleaned_data['first_name']
            profile_obj.user.last_name = form.cleaned_data['last_name']
            profile_obj.user.email = form.cleaned_data['email']
            profile_obj.user.save()
            profile_obj.save()

            if previous_email and previous_email.lower() != profile_obj.user.email.lower():
                Vehicle.objects.filter(owner_email__iexact=previous_email).update(owner_email=profile_obj.user.email)

            if profile_obj.license_number:
                sync_claimed_vehicle(
                    profile_obj.user,
                    profile_obj.license_number,
                    owner_name=profile_obj.user.get_full_name() or profile_obj.user.username,
                    phone=profile_obj.phone,
                )
            messages.success(request, 'Profile updated successfully!')
            return redirect('user:profile')
    else:
        form = ProfileUpdateForm(instance=profile)
    return render(request, 'user/profile.html', {
        'form': form,
        'profile': profile,
        'alerts_count': _alerts_count(request.user),
        'live_user_version': _user_live_version(request.user),
    })


@login_required
def user_live_state_api(request):
    return JsonResponse(_user_live_state_payload(request.user))


@login_required
def user_report_violation(request):
    profile = _get_or_create_profile(request.user)

    if request.method == 'POST':
        form = UserViolationReportForm(request.POST, request.FILES)
        if form.is_valid():
            report = form.save(commit=False)
            report.reported_by = request.user
            if not report.contact_phone:
                report.contact_phone = profile.phone
            report.save()
            messages.success(request, 'Your violation report has been submitted successfully.')
            return redirect('user:report_violation')
    else:
        form = UserViolationReportForm(initial={'contact_phone': profile.phone})

    reports = UserViolationReport.objects.filter(reported_by=request.user).order_by('-created_at')
    return render(request, 'user/report_violation.html', {
        'form': form,
        'reports': reports,
        'profile': profile,
        'alerts_count': _alerts_count(request.user),
        'live_user_version': _user_live_version(request.user),
    })


# ===== ADMIN VIEWS =====
def _dashboard_metrics():
    from detection.models import Junction, VideoUpload

    latest_upload = VideoUpload.objects.select_related('junction').order_by('-upload_date').first()
    processing_count = VideoUpload.objects.filter(status__in=['pending', 'processing']).count()
    high_risk_qs = Junction.objects.filter(risk_level='high').order_by('name')
    recent_violations = Violation.objects.select_related('vehicle', 'junction').order_by('-timestamp')[:10]
    violation_types = list(
        Violation.objects.values('violation_type').annotate(count=Count('id')).order_by('-count')
    )

    return {
        'total_vehicles_detected': VideoUpload.objects.aggregate(total=Sum('vehicles_detected'))['total'] or 0,
        'tracked_vehicles': Vehicle.objects.count(),
        'total_violations': Violation.objects.count(),
        'near_miss_count': NearMissIncident.objects.count(),
        'high_risk_junction_count': high_risk_qs.count(),
        'high_risk_junction': high_risk_qs.first(),
        'system_live': processing_count > 0,
        'live_status_label': 'Live processing active' if processing_count > 0 else 'System ready',
        'processing_uploads': processing_count,
        'total_challans': Challan.objects.count(),
        'pending_challans': Challan.objects.filter(status='pending').count(),
        'paid_challans': Challan.objects.filter(status='paid').count(),
        'total_revenue': Payment.objects.filter(status='completed').aggregate(
            total=Sum('amount_paid')
        )['total'] or 0,
        'blacklisted': BlacklistEntry.objects.filter(is_active=True).count(),
        'total_videos': VideoUpload.objects.count(),
        'videos_processed': VideoUpload.objects.filter(status='completed').count(),
        'junctions': Junction.objects.order_by('name')[:6],
        'latest_upload': latest_upload,
        'recent_violations': recent_violations,
        'violation_types': violation_types,
        'pending_citizen_reports_count': UserViolationReport.objects.filter(status='submitted').count(),
    }


@login_required
def admin_dashboard(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(request, 'admin/dashboard.html', _dashboard_metrics())


@login_required
def admin_live_monitor(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    from detection.models import VideoUpload
    from analytics.models import PedestrianDensityLog
    # Most recent processing or completed upload for live frame preview
    active_upload = (
        VideoUpload.objects.filter(status='processing').order_by('-upload_date').first()
        or VideoUpload.objects.filter(status='completed').order_by('-upload_date').first()
    )
    recent_violations = Violation.objects.select_related('vehicle', 'junction').order_by('-timestamp')[:20]
    metrics = _dashboard_metrics()
    return render(request, 'admin/monitor.html', {
        'active_upload': active_upload,
        'recent_violations': recent_violations,
        'metrics': metrics,
    })


@login_required
def admin_live_monitor_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)
    from detection.models import VideoUpload
    from analytics.models import PedestrianDensityLog

    active_upload = (
        VideoUpload.objects.filter(status='processing').order_by('-upload_date').first()
        or VideoUpload.objects.filter(status='completed').order_by('-upload_date').first()
    )

    recent_violations = list(
        Violation.objects.select_related('vehicle', 'junction').order_by('-timestamp')[:20]
    )

    metrics = _dashboard_metrics()

    # Latest pedestrian density log for signal state hint
    latest_density = PedestrianDensityLog.objects.order_by('-timestamp').first()

    return JsonResponse({
        'active_upload_id': active_upload.id if active_upload else None,
        'active_upload_status': active_upload.status if active_upload else None,
        'active_upload_junction': active_upload.junction.name if active_upload and active_upload.junction else None,
        'total_violations': metrics['total_violations'],
        'total_vehicles': metrics['total_vehicles_detected'],
        'near_miss_count': metrics['near_miss_count'],
        'processing_uploads': metrics['processing_uploads'],
        'signal_adjusted': bool(latest_density and latest_density.signal_adjusted),
        'violations': [
            {
                'id': v.id,
                'plate': v.vehicle.plate_number,
                'type': v.get_violation_type_display(),
                'type_key': v.violation_type,
                'junction': v.junction.name if v.junction else '—',
                'status': v.status,
                'status_label': v.get_status_display(),
                'confidence': round(v.confidence_score or 0, 2),
                'timestamp': v.timestamp.strftime('%H:%M:%S'),
                'evidence_url': v.video_evidence.url if v.video_evidence else '',
                'challan': _safe_get_challan_number(v),
            }
            for v in recent_violations
        ],
    })


@login_required
def admin_dashboard_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    metrics = _dashboard_metrics()
    latest_upload = metrics['latest_upload']
    high_risk_junction = metrics['high_risk_junction']
    recent_violations = [
        {
            'id': violation.id,
            'vehicle': violation.vehicle.plate_number,
            'type': violation.get_violation_type_display(),
            'junction': violation.junction.name if violation.junction else 'Not assigned',
            'timestamp': violation.timestamp.strftime('%d %b %Y %H:%M'),
            'status': violation.get_status_display(),
            'confidence': round(violation.confidence_score or 0, 2),
        }
        for violation in metrics['recent_violations'][:5]
    ]
    return JsonResponse({
        'total_vehicles_detected': metrics['total_vehicles_detected'],
        'tracked_vehicles': metrics['tracked_vehicles'],
        'total_violations': metrics['total_violations'],
        'near_miss_count': metrics['near_miss_count'],
        'high_risk_junction_count': metrics['high_risk_junction_count'],
        'system_live': metrics['system_live'],
        'live_status_label': metrics['live_status_label'],
        'processing_uploads': metrics['processing_uploads'],
        'pending_challans': metrics['pending_challans'],
        'paid_challans': metrics['paid_challans'],
        'total_revenue': float(metrics['total_revenue']),
        'total_videos': metrics['total_videos'],
        'videos_processed': metrics['videos_processed'],
        'high_risk_junction': {
            'name': high_risk_junction.name,
            'location': high_risk_junction.location,
        } if high_risk_junction else None,
        'latest_upload': {
            'id': latest_upload.id,
            'status': latest_upload.get_status_display(),
            'junction': latest_upload.junction.name if latest_upload.junction else 'Not assigned',
        } if latest_upload else None,
        'recent_violations': recent_violations,
        'blacklisted': metrics['blacklisted'],
        'violation_types': [
            {
                'label': item['violation_type'],
                'count': item['count'],
            }
            for item in metrics['violation_types']
        ],
    })


def _violation_list_context(upload_id='', status_filter='', query=''):
    from detection.models import VideoUpload

    violations_qs = Violation.objects.select_related('vehicle', 'junction', 'source_upload').order_by('-timestamp')

    if upload_id:
        violations_qs = violations_qs.filter(source_upload_id=upload_id)
    if status_filter:
        violations_qs = violations_qs.filter(status=status_filter)
    if query:
        violations_qs = violations_qs.filter(
            Q(vehicle__plate_number__icontains=query)
            | Q(vehicle__owner_name__icontains=query)
            | Q(violation_type__icontains=query)
            | Q(junction__name__icontains=query)
        )

    summary = {
        'total': violations_qs.count(),
        'pending': violations_qs.filter(status='pending').count(),
        'confirmed': violations_qs.filter(status='confirmed').count(),
        'disputed': violations_qs.filter(status='disputed').count(),
        'dismissed': violations_qs.filter(status='dismissed').count(),
    }

    return {
        'violations': violations_qs[:100],
        'uploads': VideoUpload.objects.select_related('junction').order_by('-upload_date')[:50],
        'selected_upload_id': upload_id,
        'selected_status': status_filter,
        'query': query,
        'summary': summary,
    }


def _driver_list_context(query='', state_filter=''):
    threshold = getattr(settings, 'BLACKLIST_THRESHOLD', 5)
    vehicles = Vehicle.objects.all().order_by('-violation_count', 'plate_number')

    if query:
        vehicles = vehicles.filter(
            Q(plate_number__icontains=query)
            | Q(owner_name__icontains=query)
            | Q(owner_email__icontains=query)
            | Q(owner_phone__icontains=query)
        )

    active_blacklist_qs = BlacklistEntry.objects.filter(is_active=True)
    blacklist_ids = set(active_blacklist_qs.values_list('vehicle_id', flat=True))

    if state_filter == 'blacklisted':
        vehicles = vehicles.filter(id__in=blacklist_ids)
    elif state_filter == 'repeat':
        vehicles = vehicles.filter(violation_count__gte=threshold)
    elif state_filter == 'with_violations':
        vehicles = vehicles.filter(violation_count__gt=0)
    elif state_filter == 'clear':
        vehicles = vehicles.exclude(id__in=blacklist_ids)

    total = vehicles.count()
    vehicle_ids = list(vehicles.values_list('id', flat=True)[:100])
    pending_challan_counts = {
        row['violation__vehicle']: row['count']
        for row in Challan.objects.filter(
            violation__vehicle_id__in=vehicle_ids,
            status='pending',
        ).values('violation__vehicle').annotate(count=Count('id'))
    }

    driver_rows = []
    for vehicle in vehicles[:100]:
        driver_rows.append({
            'vehicle': vehicle,
            'latest_violation': vehicle.violations.order_by('-timestamp').first(),
            'is_blacklisted': vehicle.id in blacklist_ids,
            'pending_challans': pending_challan_counts.get(vehicle.id, 0),
        })

    return {
        'driver_rows': driver_rows,
        'query': query,
        'selected_state': state_filter,
        'summary': {
            'total': total,
            'with_violations': vehicles.filter(violation_count__gt=0).count(),
            'repeat_offenders': vehicles.filter(violation_count__gte=threshold).count(),
            'blacklisted': vehicles.filter(id__in=blacklist_ids).count(),
            'clear': vehicles.exclude(id__in=blacklist_ids).count(),
        },
    }


def _blacklist_context(query=''):
    active_entries = BlacklistEntry.objects.filter(is_active=True).select_related('vehicle').order_by('-date_added')

    if query:
        active_entries = active_entries.filter(
            Q(vehicle__plate_number__icontains=query)
            | Q(vehicle__owner_name__icontains=query)
            | Q(reason__icontains=query)
        )

    auto_entries = active_entries.filter(reason__startswith='Exceeded ')
    manual_entries = active_entries.exclude(reason__startswith='Exceeded ')
    blacklisted_vehicle_ids = list(active_entries.values_list('vehicle_id', flat=True))
    pending_challan_counts = {
        row['violation__vehicle']: row['count']
        for row in Challan.objects.filter(
            violation__vehicle_id__in=blacklisted_vehicle_ids,
            status='pending',
        ).values('violation__vehicle').annotate(count=Count('id'))
    }

    rows = []
    for entry in active_entries[:100]:
        rows.append({
            'entry': entry,
            'pending_challans': pending_challan_counts.get(entry.vehicle_id, 0),
            'violation_count': entry.vehicle.violation_count,
        })

    return {
        'blacklist_rows': rows,
        'vehicles': Vehicle.objects.all().order_by('plate_number'),
        'query': query,
        'summary': {
            'total': active_entries.count(),
            'manual': manual_entries.count(),
            'auto': auto_entries.count(),
            'pending_challans': Challan.objects.filter(
                violation__vehicle_id__in=blacklisted_vehicle_ids,
                status='pending',
            ).count(),
            'repeat_offenders': Vehicle.objects.filter(id__in=blacklisted_vehicle_ids, violation_count__gt=0).count(),
        },
    }


def _challan_list_context(query='', status_filter=''):
    today = timezone.now().date()
    challans = Challan.objects.select_related(
        'violation',
        'violation__vehicle',
        'violation__junction',
        'payment',
    ).order_by('-issued_date')

    if query:
        challans = challans.filter(
            Q(challan_number__icontains=query)
            | Q(violation__vehicle__plate_number__icontains=query)
            | Q(violation__vehicle__owner_name__icontains=query)
            | Q(violation__violation_type__icontains=query)
            | Q(violation__junction__name__icontains=query)
        )

    if status_filter:
        if status_filter == 'overdue':
            challans = challans.filter(status='pending', due_date__lt=today)
        else:
            challans = challans.filter(status=status_filter)

    return {
        'challans': challans[:100],
        'query': query,
        'selected_status': status_filter,
        'summary': {
            'total': challans.count(),
            'pending': challans.filter(status='pending', due_date__gte=today).count(),
            'paid': challans.filter(status='paid').count(),
            'overdue': challans.filter(status='pending', due_date__lt=today).count(),
            'disputed': challans.filter(status='disputed').count(),
            'waived': challans.filter(status='waived').count(),
            'revenue': Payment.objects.filter(challan__in=challans, status='completed').aggregate(
                total=Sum('amount_paid')
            )['total'] or 0,
        },
    }


@login_required
def admin_violations(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(
        request,
        'admin/violations.html',
        _violation_list_context(
            request.GET.get('upload_id', '').strip(),
            request.GET.get('status', '').strip(),
            request.GET.get('q', '').strip(),
        ),
    )


@login_required
def admin_violations_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _violation_list_context(
        request.GET.get('upload_id', '').strip(),
        request.GET.get('status', '').strip(),
        request.GET.get('q', '').strip(),
    )

    return JsonResponse({
        'summary': context['summary'],
        'violations': [
            {
                'id': violation.id,
                'vehicle': violation.vehicle.plate_number,
                'owner': violation.vehicle.owner_name,
                'type': violation.get_violation_type_display(),
                'junction': violation.junction.name if violation.junction else 'Not assigned',
                'upload_id': violation.source_upload.id if violation.source_upload else None,
                'confidence': round(violation.confidence_score or 0, 2),
                'status': violation.status,
                'status_label': violation.get_status_display(),
                'timestamp': violation.timestamp.strftime('%d %b %Y %H:%M'),
                'challan_number': _safe_get_challan_number(violation),
            }
            for violation in context['violations']
        ],
    })


@login_required
def admin_drivers_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _driver_list_context(
        request.GET.get('q', '').strip(),
        request.GET.get('state', '').strip(),
    )

    return JsonResponse({
        'summary': context['summary'],
        'drivers': [
            {
                'id': row['vehicle'].id,
                'plate_number': row['vehicle'].plate_number,
                'owner_name': row['vehicle'].owner_name,
                'owner_email': row['vehicle'].owner_email or 'Not available',
                'owner_phone': row['vehicle'].owner_phone or 'Not available',
                'vehicle_type': row['vehicle'].get_vehicle_type_display(),
                'violation_count': row['vehicle'].violation_count,
                'pending_challans': row['pending_challans'],
                'is_blacklisted': row['is_blacklisted'],
                'latest_violation_type': row['latest_violation'].get_violation_type_display() if row['latest_violation'] else '',
                'latest_violation_time': row['latest_violation'].timestamp.strftime('%d %b %Y %H:%M') if row['latest_violation'] else '',
            }
            for row in context['driver_rows']
        ],
    })


@login_required
def admin_blacklist_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _blacklist_context(request.GET.get('q', '').strip())
    return JsonResponse({
        'summary': context['summary'],
        'entries': [
            {
                'id': row['entry'].id,
                'vehicle_id': row['entry'].vehicle.id,
                'plate_number': row['entry'].vehicle.plate_number,
                'owner_name': row['entry'].vehicle.owner_name,
                'vehicle_type': row['entry'].vehicle.get_vehicle_type_display(),
                'reason': row['entry'].reason,
                'date_added': row['entry'].date_added.strftime('%d %b %Y %H:%M'),
                'pending_challans': row['pending_challans'],
                'violation_count': row['violation_count'],
                'is_auto': row['entry'].reason.startswith('Exceeded '),
            }
            for row in context['blacklist_rows']
        ],
    })


@login_required
def admin_challans_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    today = timezone.now().date()
    context = _challan_list_context(
        request.GET.get('q', '').strip(),
        request.GET.get('status', '').strip(),
    )

    return JsonResponse({
        'summary': {
            **context['summary'],
            'revenue': float(context['summary']['revenue']),
        },
        'challans': [
            {
                'challan_number': challan.challan_number,
                'vehicle': challan.violation.vehicle.plate_number,
                'owner': challan.violation.vehicle.owner_name,
                'violation_type': challan.violation.get_violation_type_display(),
                'junction': challan.violation.junction.name if challan.violation.junction else 'Not assigned',
                'fine_amount': float(challan.fine_amount),
                'due_date': challan.due_date.strftime('%d %b %Y'),
                'issued_date': challan.issued_date.strftime('%d %b %Y %H:%M'),
                'status': 'overdue' if challan.status == 'pending' and challan.due_date < today else challan.status,
                'status_label': 'Overdue' if challan.status == 'pending' and challan.due_date < today else challan.get_status_display(),
                'payment_status': challan.payment.get_status_display() if hasattr(challan, 'payment') else 'Unpaid',
            }
            for challan in context['challans']
        ],
    })


@login_required
def admin_blacklist(request):
    guard = _admin_guard(request)
    if guard:
        return guard

    if request.method == 'POST':
        action = request.POST.get('action', 'add')
        if action == 'remove':
            entry_id = request.POST.get('entry_id')
            entry = BlacklistEntry.objects.filter(id=entry_id).first()
            if entry:
                entry.is_active = False
                entry.save(update_fields=['is_active'])
                messages.success(request, f'Vehicle {entry.vehicle.plate_number} removed from blacklist.')
                return redirect('admin_panel:blacklist')
            else:
                messages.error(request, 'Blacklist entry not found.')
        else:
            vehicle_id = request.POST.get('vehicle_id')
            reason = request.POST.get('reason', '').strip()
            vehicle = Vehicle.objects.filter(id=vehicle_id).first()
            if not vehicle:
                messages.error(request, 'Please select a valid vehicle.')
                return redirect('admin_panel:blacklist')
            if not reason:
                messages.error(request, 'Please provide a reason for blacklisting the vehicle.')
                return redirect('admin_panel:blacklist')
            entry, created = BlacklistEntry.objects.get_or_create(
                vehicle=vehicle,
                defaults={'reason': reason, 'added_by': request.user, 'is_active': True},
            )
            if not created:
                entry.reason = reason
                entry.added_by = request.user
                entry.is_active = True
                entry.save(update_fields=['reason', 'added_by', 'is_active'])
            messages.success(request, f'Vehicle {vehicle.plate_number} added to blacklist.')
            return redirect('admin_panel:blacklist')

    return render(
        request,
        'admin/blacklist.html',
        _blacklist_context(request.GET.get('q', '').strip()),
    )


@login_required
def admin_challans(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(
        request,
        'admin/challans.html',
        _challan_list_context(
            request.GET.get('q', '').strip(),
            request.GET.get('status', '').strip(),
        ),
    )


@login_required
def admin_upload_video(request):
    from detection.views import upload_video
    return upload_video(request)


@login_required
def admin_upload_live_api(request):
    from detection.views import upload_live_api
    return upload_live_api(request)


@login_required
def admin_processing_status(request, upload_id):
    from detection.views import processing_status
    return processing_status(request, upload_id)


@login_required
def admin_violation_detail(request, pk):
    from violations.views import violation_detail
    return violation_detail(request, pk)


@login_required
def admin_violation_update_status(request, pk):
    guard = _admin_guard(request)
    if guard:
        return guard
    if request.method == 'POST':
        violation = get_object_or_404(Violation, pk=pk)
        new_status = request.POST.get('status', '').strip()
        valid_statuses = [s[0] for s in Violation.STATUS_CHOICES]
        if new_status in valid_statuses:
            resolved_vehicle = violation.vehicle
            if request.POST.get('plate_number', '').strip():
                resolved_vehicle, _ = _resolve_violation_vehicle(violation, request)

            if (
                new_status == 'confirmed'
                and resolved_vehicle.plate_number.startswith('UNREAD-')
            ):
                messages.error(
                    request,
                    'This violation still has an unread plate. Enter the real plate number before confirming so the challan is linked to the correct vehicle.',
                )
                next_url = request.POST.get('next', '').strip()
                if next_url and url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}):
                    return redirect(next_url)
                return redirect('admin_panel:violation_detail', pk=pk)

            violation.status = new_status
            violation.save()
            messages.success(request, f'Violation #{pk} status updated to {violation.get_status_display()}.')
        else:
            messages.error(request, 'Invalid status value.')
    next_url = request.POST.get('next', '').strip()
    if next_url and url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}):
        return redirect(next_url)
    return redirect('admin_panel:violation_detail', pk=pk)


@login_required
def admin_drivers(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(
        request,
        'admin/drivers.html',
        _driver_list_context(
            request.GET.get('q', '').strip(),
            request.GET.get('state', '').strip(),
        ),
    )


@login_required
def admin_driver_detail(request, pk):
    guard = _admin_guard(request)
    if guard:
        return guard

    vehicle = get_object_or_404(Vehicle, pk=pk)
    violations = vehicle.violations.select_related('junction').order_by('-timestamp')
    is_blacklisted = BlacklistEntry.objects.filter(vehicle=vehicle, is_active=True).exists()
    
    context = {
        'vehicle': vehicle,
        'violations': violations,
        'is_blacklisted': is_blacklisted,
    }
    return render(request, 'admin/driver_detail.html', context)


@login_required
def admin_junctions(request):
    from detection.views import manage_junctions
    return manage_junctions(request)


@login_required
def admin_junctions_live_api(request):
    from detection.views import junctions_live_api
    return junctions_live_api(request)


def _heatmap_context():
    from detection.models import Junction, VideoUpload

    junctions = list(Junction.objects.all().order_by('name'))
    junction_ids = [junction.id for junction in junctions]

    violation_counts = {
        row['junction']: row['count']
        for row in Violation.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }
    upload_counts = {
        row['junction']: row['count']
        for row in VideoUpload.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }
    near_miss_counts = {
        row['junction']: row['count']
        for row in NearMissIncident.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }

    rows = []
    for junction in junctions:
        violations = violation_counts.get(junction.id, 0)
        uploads = upload_counts.get(junction.id, 0)
        near_misses = near_miss_counts.get(junction.id, 0)
        risk_score = (violations * 2) + (near_misses * 3)
        if risk_score >= 15:
            computed_risk = 'High'
        elif risk_score >= 6:
            computed_risk = 'Medium'
        else:
            computed_risk = 'Low'

        rows.append({
            'junction': junction,
            'violations': violations,
            'uploads': uploads,
            'near_misses': near_misses,
            'risk_score': risk_score,
            'computed_risk': computed_risk,
            'has_coordinates': junction.latitude is not None and junction.longitude is not None,
        })

    rows.sort(key=lambda row: (row['risk_score'], row['violations'], row['uploads']), reverse=True)
    mapped_rows = [row for row in rows if row['has_coordinates']]

    return {
        'junction_rows': rows,
        'junctions_with_coords': len(mapped_rows),
        'summary': {
            'total_junctions': len(rows),
            'mapped_junctions': len(mapped_rows),
            'hotspots': sum(1 for row in rows if row['risk_score'] > 0),
            'total_violations': sum(row['violations'] for row in rows),
            'total_near_misses': sum(row['near_misses'] for row in rows),
        },
        'highest_risk': rows[0] if rows and rows[0]['risk_score'] > 0 else None,
        'google_maps_api_key': settings.GOOGLE_MAPS_API_KEY,
    }


@login_required
def admin_heatmap(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(request, 'admin/heatmap.html', _heatmap_context())


@login_required
def admin_heatmap_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _heatmap_context()
    highest_risk = context['highest_risk']
    return JsonResponse({
        'summary': context['summary'],
        'highest_risk': {
            'name': highest_risk['junction'].name,
            'location': highest_risk['junction'].location,
            'risk_score': highest_risk['risk_score'],
            'risk_level': highest_risk['computed_risk'],
        } if highest_risk else None,
        'junctions': [
            {
                'id': row['junction'].id,
                'name': row['junction'].name,
                'location': row['junction'].location,
                'risk_level': row['computed_risk'],
                'configured_risk': row['junction'].get_risk_level_display(),
                'risk_score': row['risk_score'],
                'violations': row['violations'],
                'uploads': row['uploads'],
                'near_misses': row['near_misses'],
                'lat': row['junction'].latitude,
                'lng': row['junction'].longitude,
                'has_coordinates': row['has_coordinates'],
            }
            for row in context['junction_rows']
        ],
    })


def _resolve_reports_window(window_value):
    window_map = {
        '7': 7,
        '30': 30,
        '90': 90,
        'all': None,
    }
    selected_window = window_value if window_value in window_map else '30'
    days = window_map[selected_window]
    since = timezone.now() - timedelta(days=days) if days is not None else None
    period_label_map = {
        '7': 'Last 7 days',
        '30': 'Last 30 days',
        '90': 'Last 90 days',
        'all': 'All time',
    }
    return selected_window, since, period_label_map[selected_window]


def _reports_context(window_value='30'):
    from detection.models import Junction, VideoUpload

    selected_window, since, period_label = _resolve_reports_window(window_value)

    violations = Violation.objects.select_related('vehicle', 'junction').order_by('-timestamp')
    challans = Challan.objects.select_related(
        'violation',
        'violation__vehicle',
        'violation__junction',
        'payment',
    ).order_by('-issued_date')
    payments = Payment.objects.select_related(
        'challan',
        'challan__violation',
        'challan__violation__vehicle',
    ).filter(status='completed').order_by('-payment_date')
    uploads = VideoUpload.objects.select_related('junction').order_by('-upload_date')
    near_misses = NearMissIncident.objects.select_related('junction').order_by('-timestamp')

    if since is not None:
        violations = violations.filter(timestamp__gte=since)
        challans = challans.filter(issued_date__gte=since)
        payments = payments.filter(payment_date__gte=since)
        uploads = uploads.filter(upload_date__gte=since)
        near_misses = near_misses.filter(timestamp__gte=since)

    top_vehicle_rows = list(
        violations.values(
            'vehicle__plate_number',
            'vehicle__owner_name',
        ).annotate(
            violation_count=Count('id'),
        ).order_by('-violation_count', 'vehicle__plate_number')[:10]
    )
    top_vehicles = [
        {
            'plate_number': row['vehicle__plate_number'],
            'owner_name': row['vehicle__owner_name'],
            'violation_count': row['violation_count'],
        }
        for row in top_vehicle_rows
    ]

    violation_type_rows = list(
        violations.values('violation_type').annotate(
            count=Count('id'),
        ).order_by('-count', 'violation_type')
    )
    violation_types = [
        {
            'label': dict(Violation.VIOLATION_TYPES).get(item['violation_type'], item['violation_type']),
            'count': item['count'],
        }
        for item in violation_type_rows
    ]

    junction_violation_counts = {
        row['junction']: row['count']
        for row in violations.values('junction').annotate(count=Count('id'))
    }
    junction_upload_counts = {
        row['junction']: row['count']
        for row in uploads.values('junction').annotate(count=Count('id'))
    }
    junction_near_miss_counts = {
        row['junction']: row['count']
        for row in near_misses.values('junction').annotate(count=Count('id'))
    }

    junction_summary = []
    for junction in Junction.objects.all().order_by('name'):
        violation_count = junction_violation_counts.get(junction.id, 0)
        upload_count = junction_upload_counts.get(junction.id, 0)
        near_miss_count = junction_near_miss_counts.get(junction.id, 0)
        risk_score = (violation_count * 2) + (near_miss_count * 3)
        if not (violation_count or upload_count or near_miss_count):
            continue
        junction_summary.append({
            'junction': junction,
            'violations': violation_count,
            'uploads': upload_count,
            'near_misses': near_miss_count,
            'risk_score': risk_score,
            'risk_level': 'High' if risk_score >= 15 else ('Medium' if risk_score >= 6 else 'Low'),
        })
    junction_summary.sort(key=lambda item: (item['risk_score'], item['violations']), reverse=True)

    chart_days = 30 if selected_window == 'all' else int(selected_window)
    today = timezone.now().date()
    daily_trends = []
    for index in range(chart_days):
        day = today - timedelta(days=(chart_days - index - 1))
        daily_trends.append({
            'date': day.strftime('%d %b'),
            'count': violations.filter(timestamp__date=day).count(),
        })

    trend_peak = max((item['count'] for item in daily_trends), default=0)
    revenue_total = payments.aggregate(total=Sum('amount_paid'))['total'] or 0

    return {
        'selected_window': selected_window,
        'period_label': period_label,
        'chart_period_label': 'Last 30 days' if selected_window == 'all' else period_label,
        'summary': {
            'total_violations': violations.count(),
            'total_challans': challans.count(),
            'total_payments': payments.count(),
            'total_revenue': revenue_total,
            'total_videos': uploads.count(),
            'paid_challans': challans.filter(status='paid').count(),
            'pending_challans': challans.filter(status='pending').count(),
            'blacklisted': BlacklistEntry.objects.filter(is_active=True).count(),
            'near_misses': near_misses.count(),
        },
        'top_vehicles': top_vehicles,
        'junction_summary': junction_summary[:10],
        'recent_challans': challans[:10],
        'violation_types': violation_types,
        'daily_trends': daily_trends,
        'trend_peak': trend_peak,
    }


@login_required
def admin_citizen_reports(request):
    guard = _admin_guard(request)
    if guard:
        return guard

    status_filter = request.GET.get('status', '').strip()
    reports = UserViolationReport.objects.select_related(
        'reported_by', 'reported_by__profile', 'junction', 'resolved_by'
    ).order_by('-created_at')
    if status_filter:
        reports = reports.filter(status=status_filter)

    counts = {
        'total': UserViolationReport.objects.count(),
        'submitted': UserViolationReport.objects.filter(status='submitted').count(),
        'under_review': UserViolationReport.objects.filter(status='under_review').count(),
        'actioned': UserViolationReport.objects.filter(status='actioned').count(),
        'rejected': UserViolationReport.objects.filter(status='rejected').count(),
    }
    return render(request, 'admin/citizen_reports.html', {
        'reports': reports,
        'counts': counts,
        'status_filter': status_filter,
    })


@login_required
def admin_citizen_report_detail(request, pk):
    guard = _admin_guard(request)
    if guard:
        return guard

    report = get_object_or_404(
        UserViolationReport.objects.select_related('reported_by', 'reported_by__profile', 'junction'),
        pk=pk,
    )

    if request.method == 'POST':
        new_status = request.POST.get('status', '').strip()
        admin_notes = request.POST.get('admin_notes', '').strip()
        reward_pts = int(request.POST.get('reward_points', 0) or 0)

        valid_statuses = [s[0] for s in UserViolationReport.REPORT_STATUS_CHOICES]
        if new_status not in valid_statuses:
            messages.error(request, 'Invalid status.')
            return redirect('admin_panel:citizen_report_detail', pk=pk)

        old_status = report.status
        report.status = new_status
        report.admin_notes = admin_notes

        # Grant reward only when actioning for the first time
        if new_status == 'actioned' and old_status != 'actioned':
            if reward_pts > 0:
                report.reward_points = reward_pts
                profile = _get_or_create_profile(report.reported_by)
                profile.reward_points += reward_pts
                profile.save(update_fields=['reward_points'])
            report.resolved_at = timezone.now()
            report.resolved_by = request.user
        elif new_status == 'rejected' and old_status != 'rejected':
            report.resolved_at = timezone.now()
            report.resolved_by = request.user

        report.save()
        messages.success(request, f'Report #{pk} updated to {report.get_status_display()}.')
        return redirect('admin_panel:citizen_reports')

    return render(request, 'admin/citizen_report_detail.html', {'report': report})


@login_required
def admin_reports(request):
    guard = _admin_guard(request)
    if guard:
        return guard
    return render(
        request,
        'admin/reports.html',
        _reports_context(request.GET.get('window', '').strip()),
    )


@login_required
def admin_reports_live_api(request):
    guard = _admin_guard(request)
    if guard:
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _reports_context(request.GET.get('window', '').strip())
    return JsonResponse({
        'selected_window': context['selected_window'],
        'period_label': context['period_label'],
        'chart_period_label': context['chart_period_label'],
        'summary': {
            **context['summary'],
            'total_revenue': float(context['summary']['total_revenue']),
        },
        'top_vehicles': context['top_vehicles'],
        'junction_summary': [
            {
                'name': row['junction'].name,
                'location': row['junction'].location,
                'violations': row['violations'],
                'uploads': row['uploads'],
                'near_misses': row['near_misses'],
                'risk_score': row['risk_score'],
                'risk_level': row['risk_level'],
            }
            for row in context['junction_summary']
        ],
        'recent_challans': [
            {
                'challan_number': challan.challan_number,
                'vehicle': challan.violation.vehicle.plate_number,
                'fine_amount': float(challan.fine_amount),
                'status': challan.status,
                'status_label': 'Overdue' if challan.is_overdue() else challan.get_status_display(),
                'issued_date': challan.issued_date.strftime('%d %b %Y %H:%M'),
            }
            for challan in context['recent_challans']
        ],
        'violation_types': context['violation_types'],
        'daily_trends': context['daily_trends'],
        'trend_peak': context['trend_peak'],
    })


@login_required
def admin_reports_export(request):
    guard = _admin_guard(request)
    if guard:
        return guard

    selected_window, since, _ = _resolve_reports_window(request.GET.get('window', '').strip())
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="traffic_reports_{selected_window}.csv"'
    writer = csv.writer(response)
    writer.writerow([
        'Violation ID',
        'Vehicle Plate',
        'Violation Type',
        'Status',
        'Junction',
        'Timestamp',
        'Challan Number',
        'Fine Amount',
        'Payment Status',
    ])
    violations = Violation.objects.select_related('vehicle', 'junction').order_by('-timestamp')
    if since is not None:
        violations = violations.filter(timestamp__gte=since)
    for violation in violations:
        challan = getattr(violation, 'challan', None)
        payment = Payment.objects.filter(challan=challan).first() if challan else None
        payment_status = payment.status if payment else 'unpaid'
        writer.writerow([
            violation.id,
            violation.vehicle.plate_number,
            violation.get_violation_type_display(),
            violation.get_status_display(),
            violation.junction.name if violation.junction else 'N/A',
            violation.timestamp.strftime('%Y-%m-%d %H:%M'),
            challan.challan_number if challan else '',
            challan.fine_amount if challan else '',
            payment_status,
        ])
    return response

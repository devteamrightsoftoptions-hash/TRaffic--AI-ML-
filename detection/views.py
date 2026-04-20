import threading
from pathlib import Path
from django.conf import settings
from django.db.models import Count, Sum
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from .models import VideoUpload, Junction
from .processor import get_preview_image_path, get_preview_image_url, load_preview_state, process_video


def _safe_challan_number(violation):
    try:
        return violation.challan.challan_number
    except Exception:
        return ''


def _can_access_upload(user, upload):
    if not user.is_authenticated:
        return False
    if upload.uploaded_by_id == user.id:
        return True
    return hasattr(user, 'profile') and user.profile.is_admin()


def _status_route_name(request):
    if request.resolver_match and request.resolver_match.namespace == 'admin_panel':
        return 'admin_panel:processing'
    return 'detection:status'


def _junction_route_name(request):
    if request.resolver_match and request.resolver_match.namespace == 'admin_panel':
        return 'admin_panel:junctions'
    return 'detection:junctions'


def _template_name(request, default_template, admin_template):
    if request.resolver_match and request.resolver_match.namespace == 'admin_panel':
        return admin_template
    return default_template


def _upload_page_context(selected_junction_id=''):
    junctions = Junction.objects.all().order_by('name')
    recent_uploads = list(
        VideoUpload.objects.select_related('junction', 'uploaded_by').order_by('-upload_date')[:8]
    )
    pending_count = VideoUpload.objects.filter(status='pending').count()
    processing_count = VideoUpload.objects.filter(status='processing').count()
    completed_count = VideoUpload.objects.filter(status='completed').count()
    failed_count = VideoUpload.objects.filter(status='failed').count()

    return {
        'junctions': junctions,
        'selected_junction_id': str(selected_junction_id or ''),
        'upload_stats': {
            'junction_count': junctions.count(),
            'pending_count': pending_count,
            'processing_count': processing_count,
            'active_count': pending_count + processing_count,
            'completed_count': completed_count,
            'failed_count': failed_count,
            'total_uploads': pending_count + processing_count + completed_count + failed_count,
        },
        'recent_uploads': recent_uploads,
        'google_maps_api_key': settings.GOOGLE_MAPS_API_KEY,
    }


def _upload_live_context(upload):
    from violations.models import Violation

    preview_path = get_preview_image_path(upload.id)
    preview_state = load_preview_state(upload.id)
    preview_url = ''
    if preview_path.exists():
        preview_url = f"{get_preview_image_url(upload.id)}?t={preview_path.stat().st_mtime_ns}"

    current_frame = int(preview_state.get('current_frame') or 0)
    total_frames = upload.total_frames or int(preview_state.get('total_frames') or 0)
    progress_percent = 0
    if total_frames:
        progress_percent = min(100, int((current_frame / total_frames) * 100))

    recent_violations = list(
        Violation.objects.filter(source_upload=upload).select_related('vehicle').order_by('-frame_number', '-timestamp')[:8]
    )

    return {
        'preview_image_url': preview_url,
        'current_frame': current_frame,
        'progress_percent': progress_percent,
        'signal_state': preview_state.get('signal_state', 'unknown'),
        'tracked_vehicles': preview_state.get('tracked_vehicles', []),
        'current_frame_events': preview_state.get('current_frame_events', []),
        'recent_violations': [
            {
                'id': violation.id,
                'vehicle': violation.vehicle.plate_number,
                'type': violation.get_violation_type_display(),
                'status': violation.status,
                'status_label': violation.get_status_display(),
                'frame_number': violation.frame_number,
                'challan_number': _safe_challan_number(violation),
                'confidence': round(violation.confidence_score or 0, 2),
            }
            for violation in recent_violations
        ],
    }


@login_required
def upload_video(request):
    """Admin uploads traffic video for processing."""
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        messages.error(request, 'Only admins can upload videos.')
        return redirect('user:dashboard')

    template_name = _template_name(request, 'detection/upload.html', 'admin/upload.html')

    if request.method == 'POST':
        video_file = request.FILES.get('video_file')
        junction_id = request.POST.get('junction_id', '').strip()

        if not video_file:
            messages.error(request, 'Please select a video file.')
            return render(request, template_name, _upload_page_context(junction_id))

        # Check file type
        allowed_types = {'video/mp4', 'video/avi', 'video/mov', 'video/mkv', 'video/x-msvideo'}
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        file_extension = Path(video_file.name).suffix.lower()
        if video_file.content_type not in allowed_types and file_extension not in allowed_extensions:
            messages.error(request, 'Invalid file type. Please upload MP4, AVI, or MOV.')
            return render(request, template_name, _upload_page_context(junction_id))

        if not junction_id:
            messages.error(request, 'Please select a junction before uploading a video.')
            return render(request, template_name, _upload_page_context(junction_id))

        try:
            junction = Junction.objects.get(id=junction_id)
        except Junction.DoesNotExist:
            messages.error(request, 'Selected junction was not found. Please choose a valid junction.')
            return render(request, template_name, _upload_page_context(junction_id))

        upload = VideoUpload.objects.create(
            uploaded_by=request.user,
            junction=junction,
            video_file=video_file,
        )

        # Process video in background thread
        thread = threading.Thread(target=process_video, args=(upload.id,))
        thread.daemon = True
        thread.start()

        messages.success(request, f'Video uploaded successfully! Processing started (ID: {upload.id}).')
        return redirect(_status_route_name(request), upload.id)

    return render(request, template_name, _upload_page_context())


@login_required
def processing_status(request, upload_id):
    upload = get_object_or_404(VideoUpload, id=upload_id)
    if not _can_access_upload(request.user, upload):
        messages.error(request, 'You do not have permission to view this upload.')
        return redirect('user:dashboard')
    template_name = _template_name(request, 'detection/status.html', 'admin/processing.html')
    context = {'upload': upload, **_upload_live_context(upload)}
    return render(request, template_name, context)


@login_required
def api_status(request, upload_id):
    upload = get_object_or_404(VideoUpload, id=upload_id)
    if not _can_access_upload(request.user, upload):
        return JsonResponse({'detail': 'Forbidden'}, status=403)
    live_context = _upload_live_context(upload)
    return JsonResponse({
        'status': upload.status,
        'status_label': upload.get_status_display(),
        'violations_detected': upload.violations_detected,
        'vehicles_detected': upload.vehicles_detected,
        'pedestrians_detected': upload.pedestrians_detected,
        'total_frames': upload.total_frames,
        'notes': upload.processing_notes,
        'processed_at': upload.processed_at.isoformat() if upload.processed_at else None,
        'current_frame': live_context['current_frame'],
        'progress_percent': live_context['progress_percent'],
        'signal_state': live_context['signal_state'],
        'preview_image_url': live_context['preview_image_url'],
        'tracked_vehicles': live_context['tracked_vehicles'],
        'current_frame_events': live_context['current_frame_events'],
        'recent_violations': live_context['recent_violations'],
    })


@login_required
def api_preview_frame(request, upload_id):
    """Return the latest live preview frame as JPEG during processing."""
    from django.http import HttpResponse
    upload = get_object_or_404(VideoUpload, id=upload_id)
    if not _can_access_upload(request.user, upload):
        return JsonResponse({'detail': 'Forbidden'}, status=403)
    preview_path = Path(settings.MEDIA_ROOT) / 'previews' / f'preview_{upload_id}.jpg'
    if not preview_path.exists():
        return HttpResponse(status=204)
    with open(preview_path, 'rb') as f:
        response = HttpResponse(f.read(), content_type='image/jpeg')
        response['Cache-Control'] = 'no-store, max-age=0'
        return response


@login_required
def upload_live_api(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _upload_page_context()
    return JsonResponse({
        'stats': context['upload_stats'],
        'recent_uploads': [
            {
                'id': upload.id,
                'junction': upload.junction.name if upload.junction else 'Not assigned',
                'status': upload.status,
                'status_label': upload.get_status_display(),
                'uploaded_by': upload.uploaded_by.username,
                'uploaded_at': upload.upload_date.strftime('%d %b %Y %H:%M'),
                'violations_detected': upload.violations_detected,
                'vehicles_detected': upload.vehicles_detected,
            }
            for upload in context['recent_uploads']
        ],
    })


def _results_overview_context():
    uploads_qs = VideoUpload.objects.select_related('junction', 'uploaded_by').order_by('-upload_date')
    uploads = list(uploads_qs[:20])
    status_counts = {
        row['status']: row['count']
        for row in uploads_qs.values('status').annotate(count=Count('id'))
    }
    return {
        'uploads': uploads,
        'summary': {
            'total_uploads': uploads_qs.count(),
            'completed': status_counts.get('completed', 0),
            'processing': status_counts.get('processing', 0),
            'failed': status_counts.get('failed', 0),
            'pending': status_counts.get('pending', 0),
            'total_violations': uploads_qs.aggregate(total=Sum('violations_detected'))['total'] or 0,
            'total_vehicles': uploads_qs.aggregate(total=Sum('vehicles_detected'))['total'] or 0,
        },
    }


def _results_detail_context(upload):
    from analytics.models import PedestrianDensityLog, SignalAdjustmentLog
    from violations.models import NearMissIncident, Violation

    violations = list(
        Violation.objects.filter(source_upload=upload).select_related('vehicle', 'junction').order_by('-timestamp')
    )
    near_misses = list(NearMissIncident.objects.filter(source_upload=upload).order_by('-timestamp'))
    density_logs = list(PedestrianDensityLog.objects.filter(junction=upload.junction).order_by('-timestamp')[:10])
    signal_logs = list(SignalAdjustmentLog.objects.filter(junction=upload.junction).order_by('-timestamp')[:10])

    return {
        'upload': upload,
        'violations': violations,
        'near_misses': near_misses,
        'density_logs': density_logs,
        'signal_logs': signal_logs,
        'summary': {
            'total_frames': upload.total_frames,
            'vehicles_detected': upload.vehicles_detected,
            'pedestrians_detected': upload.pedestrians_detected,
            'violations_detected': upload.violations_detected,
            'near_miss_count': len(near_misses),
            'signal_adjustments': len(signal_logs),
        },
    }


@login_required
def results_overview(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        messages.error(request, 'Only admins can review video results.')
        return redirect('user:dashboard')
    return render(request, 'detection/results_index.html', _results_overview_context())


@login_required
def results_overview_live_api(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _results_overview_context()
    return JsonResponse({
        'summary': context['summary'],
        'uploads': [
            {
                'id': upload.id,
                'junction': upload.junction.name if upload.junction else 'Not assigned',
                'location': upload.junction.location if upload.junction else 'Not available',
                'status': upload.status,
                'status_label': upload.get_status_display(),
                'uploaded_by': upload.uploaded_by.username,
                'uploaded_at': upload.upload_date.strftime('%d %b %Y %H:%M'),
                'violations_detected': upload.violations_detected,
                'vehicles_detected': upload.vehicles_detected,
                'pedestrians_detected': upload.pedestrians_detected,
            }
            for upload in context['uploads']
        ],
    })


@login_required
def processing_results(request, upload_id):
    upload = get_object_or_404(VideoUpload, id=upload_id)
    if not _can_access_upload(request.user, upload):
        messages.error(request, 'You do not have permission to view these results.')
        return redirect('user:dashboard')
    context = _results_detail_context(upload)
    context.update(_upload_live_context(upload))
    return render(request, 'detection/results.html', context)


@login_required
def processing_results_live_api(request, upload_id):
    upload = get_object_or_404(VideoUpload, id=upload_id)
    if not _can_access_upload(request.user, upload):
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _results_detail_context(upload)
    live_context = _upload_live_context(upload)
    return JsonResponse({
        'summary': context['summary'],
        'upload': {
            'id': upload.id,
            'status': upload.status,
            'status_label': upload.get_status_display(),
            'junction': upload.junction.name if upload.junction else 'Not assigned',
            'location': upload.junction.location if upload.junction else 'Not available',
            'uploaded_by': upload.uploaded_by.username,
            'uploaded_at': upload.upload_date.strftime('%d %b %Y %H:%M'),
            'notes': upload.processing_notes or '',
        },
        'preview_image_url': live_context['preview_image_url'],
        'current_frame': live_context['current_frame'],
        'progress_percent': live_context['progress_percent'],
        'signal_state': live_context['signal_state'],
        'tracked_vehicles': live_context['tracked_vehicles'],
        'current_frame_events': live_context['current_frame_events'],
        'recent_violations': live_context['recent_violations'],
        'violations': [
            {
                'id': violation.id,
                'vehicle': violation.vehicle.plate_number,
                'type': violation.get_violation_type_display(),
                'confidence': round(violation.confidence_score or 0, 2),
                'frame_number': violation.frame_number,
                'status': violation.status,
                'status_label': violation.get_status_display(),
                'evidence_url': violation.video_evidence.url if violation.video_evidence else '',
                'challan_number': _safe_challan_number(violation),
            }
            for violation in context['violations']
        ],
        'near_misses': [
            {
                'severity': item.get_severity_display(),
                'timestamp': item.timestamp.strftime('%d %b %Y %H:%M'),
                'vehicles_involved': item.vehicles_involved,
                'description': item.description,
            }
            for item in context['near_misses']
        ],
        'signal_logs': [
            {
                'pedestrian_count': log.pedestrian_count,
                'adjustment_seconds': log.adjustment_seconds,
                'timestamp': log.timestamp.strftime('%d %b %Y %H:%M'),
            }
            for log in context['signal_logs']
        ],
        'density_logs': [
            {
                'timestamp': log.timestamp.strftime('%d %b %Y %H:%M'),
                'pedestrian_count': log.pedestrian_count,
                'signal_adjusted': log.signal_adjusted,
                'original_timing': log.original_timing,
                'adjusted_timing': log.adjusted_timing,
            }
            for log in context['density_logs']
        ],
    })


def _junction_page_context():
    from violations.models import NearMissIncident, Violation

    junctions = list(Junction.objects.all().order_by('name'))
    junction_ids = [junction.id for junction in junctions]

    upload_counts = {
        row['junction']: row['count']
        for row in VideoUpload.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }
    violation_counts = {
        row['junction']: row['count']
        for row in Violation.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }
    near_miss_counts = {
        row['junction']: row['count']
        for row in NearMissIncident.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }

    rows = []
    for junction in junctions:
        uploads = upload_counts.get(junction.id, 0)
        violations = violation_counts.get(junction.id, 0)
        near_misses = near_miss_counts.get(junction.id, 0)
        rows.append({
            'junction': junction,
            'uploads': uploads,
            'violations': violations,
            'near_misses': near_misses,
            'has_coordinates': junction.latitude is not None and junction.longitude is not None,
        })

    return {
        'junctions': junctions,
        'junction_rows': rows,
        'summary': {
            'total_junctions': len(rows),
            'mapped_junctions': sum(1 for row in rows if row['has_coordinates']),
            'camera_configured': sum(1 for row in rows if row['junction'].camera_id),
            'high_risk': sum(1 for row in rows if row['junction'].risk_level == 'high'),
            'total_uploads': sum(row['uploads'] for row in rows),
            'total_violations': sum(row['violations'] for row in rows),
        },
    }


@login_required
def manage_junctions(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        return redirect('user:dashboard')

    if request.method == 'POST':
        name = request.POST.get('name', '').strip()
        location = request.POST.get('location', '').strip()
        camera_id = request.POST.get('camera_id', '').strip()
        risk_level = request.POST.get('risk_level', 'low')
        latitude_value = request.POST.get('latitude', '').strip()
        longitude_value = request.POST.get('longitude', '').strip()

        latitude = None
        longitude = None
        if latitude_value:
            try:
                latitude = float(latitude_value)
            except ValueError:
                messages.error(request, 'Latitude must be a valid number.')
                return redirect(_junction_route_name(request))
        if longitude_value:
            try:
                longitude = float(longitude_value)
            except ValueError:
                messages.error(request, 'Longitude must be a valid number.')
                return redirect(_junction_route_name(request))

        if not name:
            messages.error(request, 'Please provide a junction name.')
            return redirect(_junction_route_name(request))

        if not location and latitude is not None and longitude is not None:
            location = f'Lat {latitude:.5f}, Lng {longitude:.5f}'

        if not location:
            messages.error(request, 'Please provide a location name or capture coordinates.')
            return redirect(_junction_route_name(request))

        Junction.objects.create(
            name=name,
            location=location,
            camera_id=camera_id,
            risk_level=risk_level,
            latitude=latitude,
            longitude=longitude,
        )
        messages.success(request, f'Junction "{name}" added successfully.')
        return redirect(_junction_route_name(request))

    template = _template_name(request, 'detection/junctions.html', 'admin/junctions.html')
    return render(request, template, _junction_page_context())


@login_required
def junctions_live_api(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        return JsonResponse({'detail': 'Forbidden'}, status=403)

    context = _junction_page_context()
    return JsonResponse({
        'summary': context['summary'],
        'junctions': [
            {
                'id': row['junction'].id,
                'name': row['junction'].name,
                'location': row['junction'].location,
                'camera_id': row['junction'].camera_id or '',
                'risk_level': row['junction'].get_risk_level_display(),
                'risk_level_value': row['junction'].risk_level,
                'latitude': row['junction'].latitude,
                'longitude': row['junction'].longitude,
                'has_coordinates': row['has_coordinates'],
                'uploads': row['uploads'],
                'violations': row['violations'],
                'near_misses': row['near_misses'],
            }
            for row in context['junction_rows']
        ],
    })

from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.db.models import Avg, Count, Sum
from django.utils import timezone
from datetime import timedelta
from violations.models import Violation, NearMissIncident
from challans.models import Challan, Payment
from detection.models import Junction
from .models import PedestrianDensityLog, SignalAdjustmentLog


@login_required
def analytics_dashboard(request):
    if not hasattr(request.user, 'profile') or not request.user.profile.is_admin():
        from django.shortcuts import redirect
        return redirect('user:dashboard')

    # Time range
    now = timezone.now()
    last_30_days = now - timedelta(days=30)

    # Violation trends (last 30 days)
    daily_violations = []
    for i in range(30):
        day = (now - timedelta(days=29-i)).date()
        count = Violation.objects.filter(timestamp__date=day).count()
        daily_violations.append({'date': day.strftime('%d/%m'), 'count': count})

    # Violation by type
    violation_types = Violation.objects.values('violation_type').annotate(
        count=Count('id')
    ).order_by('-count')

    # Junction risk analysis
    junction_data = []
    for junction in Junction.objects.all():
        v_count = Violation.objects.filter(junction=junction).count()
        nm_count = NearMissIncident.objects.filter(junction=junction).count()
        risk_score = v_count * 2 + nm_count * 3
        junction_data.append({
            'name': junction.name,
            'location': junction.location,
            'violations': v_count,
            'near_misses': nm_count,
            'risk_score': risk_score,
            'risk_level': 'high' if risk_score > 20 else ('medium' if risk_score > 10 else 'low'),
        })
    junction_data.sort(key=lambda x: x['risk_score'], reverse=True)

    # Payment statistics
    total_revenue = Payment.objects.filter(status='completed').aggregate(
        total=Sum('amount_paid'))['total'] or 0

    # Pedestrian signal adjustments
    total_adjustments = SignalAdjustmentLog.objects.count()
    avg_adjustment = SignalAdjustmentLog.objects.aggregate(
        avg=Avg('adjustment_seconds')
    )['avg'] or 0

    # Near miss incidents
    near_misses = NearMissIncident.objects.order_by('-timestamp')[:10]
    near_miss_severity = NearMissIncident.objects.values('severity').annotate(count=Count('id'))

    context = {
        'daily_violations': daily_violations,
        'violation_types': list(violation_types),
        'junction_data': junction_data[:10],
        'total_revenue': total_revenue,
        'total_adjustments': total_adjustments,
        'avg_adjustment': avg_adjustment,
        'near_misses': near_misses,
        'near_miss_severity': list(near_miss_severity),
    }
    return render(request, 'analytics/dashboard.html', context)


@login_required
def api_heatmap_data(request):
    """Return heatmap data for junctions."""
    junctions = list(Junction.objects.exclude(latitude__isnull=True).exclude(longitude__isnull=True))
    junction_ids = [junction.id for junction in junctions]

    violation_counts = {
        row['junction']: row['count']
        for row in Violation.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }
    near_miss_counts = {
        row['junction']: row['count']
        for row in NearMissIncident.objects.filter(junction_id__in=junction_ids).values('junction').annotate(count=Count('id'))
    }

    data = []
    for junction in junctions:
        violations = violation_counts.get(junction.id, 0)
        near_misses = near_miss_counts.get(junction.id, 0)
        risk_score = (violations * 2) + (near_misses * 3)
        if risk_score >= 15:
            risk_label = 'High'
        elif risk_score >= 6:
            risk_label = 'Medium'
        else:
            risk_label = 'Low'

        data.append({
            'lat': junction.latitude,
            'lng': junction.longitude,
            'name': junction.name,
            'location': junction.location,
            'violations': violations,
            'near_misses': near_misses,
            'risk_score': risk_score,
            'risk_level': risk_label,
            'configured_risk': junction.get_risk_level_display(),
        })
    return JsonResponse({'heatmap': data})


@login_required
def api_violation_trends(request):
    now = timezone.now()
    trends = []
    for i in range(30):
        day = (now - timedelta(days=29-i)).date()
        count = Violation.objects.filter(timestamp__date=day).count()
        trends.append({'date': day.strftime('%Y-%m-%d'), 'count': count})
    return JsonResponse({'trends': trends})

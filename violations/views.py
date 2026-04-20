from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.contrib import messages
from accounts.access import user_can_access_vehicle
from .models import Violation, Vehicle


def _can_access_violation(user, violation):
    if not user.is_authenticated:
        return False
    return user_can_access_vehicle(user, violation.vehicle)


@login_required
def violation_detail(request, pk):
    violation = get_object_or_404(Violation, pk=pk)
    if not _can_access_violation(request.user, violation):
        messages.error(request, 'You do not have permission to view this violation.')
        return redirect('user:violations')
    is_admin = hasattr(request.user, 'profile') and request.user.profile.is_admin()
    template = 'violations/detail_admin.html' if is_admin else 'violations/detail_user.html'
    context = {
        'violation': violation,
        'vehicle_types': Vehicle.VEHICLE_TYPES,
    }
    if not is_admin:
        from accounts.views import _alerts_count, _user_live_version

        context['alerts_count'] = _alerts_count(request.user)
        context['live_user_version'] = _user_live_version(request.user)
    return render(request, template, context)


@login_required
def dispute_violation(request, pk):
    violation = get_object_or_404(Violation, pk=pk)
    if hasattr(request.user, 'profile') and request.user.profile.is_admin():
        messages.error(request, 'Admins cannot dispute citizen violations from this screen.')
        return redirect('admin_panel:violations')
    if not _can_access_violation(request.user, violation):
        messages.error(request, 'You do not have permission to dispute this violation.')
        return redirect('user:violations')
    if request.method == 'POST':
        reason = request.POST.get('reason', '')
        violation.status = 'disputed'
        base_description = violation.description.strip()
        violation.description = (
            f"{base_description}\n\nDisputed by owner: {reason}".strip()
            if base_description else f"Disputed by owner: {reason}"
        )
        violation.save()
        messages.success(request, 'Violation disputed successfully. Admin will review.')
        return redirect('user:violations')
    return render(request, 'violations/dispute.html', {'violation': violation})


@login_required
def api_vehicle_violations(request, plate_number):
    vehicle = get_object_or_404(Vehicle, plate_number=plate_number)
    if not (
        hasattr(request.user, 'profile') and request.user.profile.is_admin()
    ) and vehicle.owner_email != request.user.email:
        return JsonResponse({'detail': 'Forbidden'}, status=403)
    violations = list(vehicle.violations.values(
        'id', 'violation_type', 'timestamp', 'status', 'confidence_score'
    ))
    return JsonResponse({'vehicle': vehicle.plate_number, 'violations': violations})

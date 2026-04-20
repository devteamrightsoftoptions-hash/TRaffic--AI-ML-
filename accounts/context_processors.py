from violations.models import UserViolationReport

def admin_context(request):
    """
    Context processor to provide global data for admin templates.
    """
    if request.user.is_authenticated and hasattr(request.user, 'profile') and request.user.profile.is_admin():
        return {
            'pending_citizen_reports_count': UserViolationReport.objects.filter(status='submitted').count(),
        }
    return {}

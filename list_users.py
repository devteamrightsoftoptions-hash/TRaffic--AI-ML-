from django.contrib.auth.models import User
from accounts.models import UserProfile

for u in User.objects.all():
    role = "N/A"
    try:
        role = u.profile.role
    except:
        pass
    print(f"Username: {u.username}, IsStaff: {u.is_staff}, Role: {role}")

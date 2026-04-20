from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from accounts.views import landing_view

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', landing_view, name='landing'),
    path('accounts/', include('accounts.urls')),
    path('user/', include(('accounts.user_urls', 'user'), namespace='user')),
    path('detection/', include('detection.urls')),
    path('violations/', include('violations.urls')),
    path('challans/', include('challans.urls')),
    path('analytics/', include('analytics.urls')),
    path('admin-panel/', include(('accounts.admin_urls', 'admin_panel'), namespace='admin_panel')),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

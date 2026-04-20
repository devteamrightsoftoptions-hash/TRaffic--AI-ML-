import os

from django.apps import AppConfig
from django.conf import settings


_ocr_prewarm_started = False


class DetectionConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'detection'

    def ready(self):
        global _ocr_prewarm_started

        if _ocr_prewarm_started:
            return

        # Django's StatReloader starts a watcher process before the real server
        # process. Only prewarm OCR in the serving process to avoid duplicate
        # downloads, duplicate warmups, and noisy startup logs.
        if settings.DEBUG and os.environ.get('RUN_MAIN') != 'true':
            return

        # Pre-warm OCR engines in a background thread so the first video
        # processed after server start doesn't wait 30-40s for model loading.
        try:
            from .plate_reader import prewarm_ocr

            _ocr_prewarm_started = True
            prewarm_ocr()
        except Exception:
            pass  # non-fatal - OCR will still lazy-init on first use

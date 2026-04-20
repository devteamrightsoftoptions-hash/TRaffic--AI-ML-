import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-traffic-system-secret-key-change-in-production-2024'

DEBUG = True

ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'crispy_forms',
    'crispy_bootstrap5',
    'accounts',
    'detection',
    'violations',
    'challans',
    'analytics',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'traffic_system.middleware.NoCacheDynamicPagesMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'traffic_system.urls'

# OCR rate-limiting: only retry a track after this many *processed* frames.
# At frame_skip=5, gap=6 → OCR retried at most once every 30 raw frames (~1s at 30fps).
# Increase gap to reduce CPU usage; plate is still read because temporal voting
# accumulates candidates across multiple attempts.
OCR_FRAME_GAP = 3     # run OCR at most once every 3 processed frames per vehicle
OCR_MIN_AREA = 600    # skip very small vehicles (too small to OCR reliably)

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'accounts.context_processors.admin_context',
            ],
        },
    },
]

WSGI_APPLICATION = 'traffic_system.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'console': {'class': 'logging.StreamHandler'},
    },
    'loggers': {
        'detection.plate_reader': {
            'handlers': ['console'],
            'level': 'DEBUG',
            'propagate': False,
        },
    },
}

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Kolkata'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'
if DEBUG:
    STATICFILES_STORAGE = 'django.contrib.staticfiles.storage.StaticFilesStorage'
else:
    STATICFILES_STORAGE = 'whitenoise.storage.CompressedManifestStaticFilesStorage'

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

CRISPY_ALLOWED_TEMPLATE_PACKS = 'bootstrap5'
CRISPY_TEMPLATE_PACK = 'bootstrap5'

LOGIN_URL = '/accounts/login/'
LOGIN_REDIRECT_URL = '/user/dashboard/'
LOGOUT_REDIRECT_URL = '/accounts/login/'

# ML Model paths
ML_MODELS_DIR = BASE_DIR / 'ml_models'
YOLO_MODEL_PATH = BASE_DIR / 'yolov8m.pt'

# Fine amounts (in INR)
FINE_AMOUNTS = {
    'red_light': 1000,
    'overspeeding': 2000,
    'unsafe_behavior': 500,
    'wrong_side': 1500,
    'no_helmet': 300,
    'no_seatbelt': 1000,
    'mobile_phone': 1000,
}

# Pedestrian density threshold for signal adjustment
PEDESTRIAN_DENSITY_THRESHOLD = 5
SIGNAL_EXTENSION_PER_PEDESTRIAN = 2  # seconds

# Default lane-flow vector for ROI crossing logic.
# Adjust per deployment if the monitored lane moves left/up instead.
LANE_DIRECTION_VECTOR = (0, 1)
STOP_LINE_POSITION_RATIO = 0.58

# Blacklist threshold (violations count)
BLACKLIST_THRESHOLD = 5

# ── Video processing speed tuning ────────────────────────────────────────────
# Analyze 1 in every N raw frames.
# 15 → ~2 fps analysis at 30fps source — good balance of speed vs coverage.
# Set lower (e.g. 10) for higher detection coverage; set higher (e.g. 20) for speed.
VIDEO_PROCESS_FRAME_SKIP = 3   # analyze 1 in 3 raw frames (~10fps analysis at 30fps)

# Resize frames to this width before YOLO inference.
# 640 is the native YOLOv8 input size — fastest, no quality loss vs larger.
MAX_YOLO_WIDTH = 640

# Write the live preview image/JSON state every N *processed* frames.
# 3 = preview updates ~6× per second at skip=15/30fps — smooth enough.
PREVIEW_FRAME_INTERVAL = 3

# Write DB progress update every N *processed* frames.
DB_UPDATE_FRAME_INTERVAL = 30

# Google Maps
GOOGLE_MAPS_API_KEY = os.environ.get('GOOGLE_MAPS_API_KEY', '')

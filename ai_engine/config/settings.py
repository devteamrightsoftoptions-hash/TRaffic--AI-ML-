"""
settings.py
-----------
Global configuration settings for the AI Engine.
"""

import os
from pathlib import Path

# PATHS
BASE_DIR = str(Path(__file__).resolve().parents[2])
VIDEO_DIR = os.path.join(BASE_DIR, "dataset", "video")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "ai_engine", "models", "yolov8n.pt")
TRAINED_MODEL_PATH = os.path.join(BASE_DIR, "ai_engine", "models", "final_traffic_model.pt")
MODEL_PATH = TRAINED_MODEL_PATH if os.path.exists(TRAINED_MODEL_PATH) else DEFAULT_MODEL_PATH
OUTPUT_DIR = os.path.join(BASE_DIR, "ai_engine", "output")
CAMERA_ZONES_PATH = os.path.join(BASE_DIR, "ai_engine", "config", "camera_zones.json")

# BACKEND API
DJANGO_BASE_URL = os.getenv("DJANGO_BASE_URL", "http://127.0.0.1:8000")
DJANGO_API_KEY = os.getenv("DJANGO_API_KEY", "")
AUTH_TOKEN = os.getenv("DJANGO_AUTH_TOKEN", "")

# AI PARAMS
DETECTION_THRESHOLD = 0.5
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
DEEPSORT_MAX_AGE = 30
DEEPSORT_N_INIT = 3
NEAR_MISS_IOU_THRESHOLD = 0.01
NEAR_MISS_SPEED_THRESHOLD = 15.0

# CAMERA GEOMETRY (Standardized for cctv052)
STOP_LINE_Y = 320  # Pixel Y for Red-Light boundary
ZEBRA_ZONE = [(100, 350), (540, 350), (580, 480), (60, 480)]  # Polygon ROI

# PROCESSING
BATCH_SIZE = 1
DEVICE = "cpu"  # Use 'cuda' or '0' for GPU
SHOW_VISUALS = False  # Set True to display CV2 window (disable for server mode)

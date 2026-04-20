# Intelligent Smart Traffic Safety and Violation Detection System

This project is a Django-based full-stack AI/ML application for recorded traffic video analysis. It detects vehicles, pedestrians, red-light jumping, overspeeding near crossings, unsafe pedestrian interactions, near-miss incidents, auto-generated challans, fine payment, blacklist tracking, and admin analytics.

## Tech Stack

- Backend: Django 4.2
- AI/ML: Ultralytics YOLOv8/YOLO11, OpenCV, NumPy, EasyOCR, PaddleOCR fallback support
- Frontend: HTML, CSS, Bootstrap, JavaScript, Chart.js
- Database: SQLite
- Reports: ReportLab PDF challans and payment receipts

## Project Modules

- Citizen/User module
  - Registration and login
  - View violations
  - View challans
  - Pay fines
  - Dispute violations
- Traffic Admin module
  - Upload recorded traffic videos
  - Manage junctions
  - Review violations
  - Monitor blacklist
  - View challans and payment status
  - View analytics dashboard
- AI/ML processing module
  - Prefer larger local YOLO models automatically (`traffic_detector_best`, `yolov11m`, `yolov8m`, then smaller fallbacks)
  - Detect vehicles, pedestrians, traffic lights, and optional custom classes such as ambulance, license plate, helmet, seatbelt, and mobile phone
  - Track vehicles across frames with motion-aware ID assignment
  - Detect stop-line red-light crossings, overspeeding, wrong-direction movement, unsafe pedestrian behavior, and near misses
  - Run two-stage ANPR with optional dedicated plate detector plus OCR ensemble
  - Log pedestrian signal adjustment suggestions

## Recorded-Video Workflow

1. Admin logs in.
2. Admin uploads a recorded traffic video for a selected junction.
3. Django stores the upload and starts background processing.
4. The AI/ML pipeline reads every configured processing frame and uses a larger YOLO model when available.
5. YOLO detects vehicles, pedestrians, traffic lights, and optional custom traffic classes.
6. Violation logic tracks vehicles and identifies:
   - red-light jumping
   - overspeeding near crossing
   - wrong-direction driving
   - unsafe behavior near pedestrians
   - optional no-helmet / no-seatbelt / mobile-phone events when supported by the trained model
   - near-miss incidents
7. For violations, the system crops the vehicle, searches for plate-like regions, and runs OCR.
8. Evidence snapshots are saved in `media/evidence/`.
9. Violations are stored in the database.
10. Each confirmed violation auto-generates a challan.
10. Citizens can view and pay fines from the frontend.
11. Admins can review risk trends, blacklist repeat offenders, and inspect analytics.

## Model Training And Loading

The backend automatically prefers models in this order:

1. `ml_models/traffic_detector_best.pt`
2. `yolov11m.pt` / `yolo11m.pt`
3. `yolov8l.pt`
4. `yolov8m.pt`
5. `yolov8s.pt`
6. `yolov8n.pt`

If a dedicated local plate detector exists, it is also used automatically:

- `ml_models/traffic_plate_best.pt`
- `ml_models/plate_detector.pt`
- `plate_detector.pt`

### Download base model

```powershell
py -3.10 ml_models\train.py
```

### Fine-tune on a custom dataset

Prepare a YOLO dataset with:

- `dataset/images/train`
- `dataset/images/val`
- `dataset/labels/train`
- `dataset/labels/val`
- `dataset/data.yaml`

Example command:

```powershell
py -3.10 ml_models\train.py --fine-tune --data dataset\data.yaml --epochs 50
```

The best trained model is copied to:

```text
ml_models/traffic_detector_best.pt
```

## Setup Steps

1. Install Python 3.10.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Run migrations.
5. Create an admin user.
6. Start the server.

### Install dependencies

```powershell
pip install -r requirements.txt
```

### Apply migrations

```powershell
py -3.10 manage.py makemigrations accounts detection violations analytics challans
py -3.10 manage.py migrate
```

### Create superuser

```powershell
py -3.10 manage.py createsuperuser
```

### Run the project

```powershell
py -3.10 manage.py runserver
```

Open:

- Citizen login: `http://127.0.0.1:8000/accounts/login/`
- Django admin: `http://127.0.0.1:8000/admin/`
- Admin panel after login: `http://127.0.0.1:8000/admin-panel/dashboard/`

## Database Design Summary

- `accounts.UserProfile`
  - role, phone, address, license number
- `detection.Junction`
  - junction metadata and risk level
- `detection.VideoUpload`
  - uploaded recorded video and processing status
- `violations.Vehicle`
  - vehicle identity and violation count
- `violations.Violation`
  - detected violation, evidence, confidence, source upload
- `violations.NearMissIncident`
  - near-miss analytics per upload
- `violations.BlacklistEntry`
  - repeat offender tracking
- `challans.Challan`
  - auto-generated fine record
- `challans.Payment`
  - payment receipt and transaction log
- `analytics.PedestrianDensityLog`
  - pedestrian count history
- `analytics.SignalAdjustmentLog`
  - adaptive signal timing suggestions

## Challan And Payment Flow

1. A violation is stored.
2. The system reads the fine amount from `settings.FINE_AMOUNTS`.
3. A challan is created automatically.
4. If the vehicle is blacklisted, the fine is doubled.
5. The user opens the challan page.
6. The user pays through the simulated payment form.
7. The challan status becomes `paid`.
8. A PDF receipt can be downloaded.

## Verification Commands

Use these commands to verify the project:

```powershell
py -3.10 manage.py check
py -3.10 manage.py test
```

## What Was Completed In This Version

- Fixed broken registration/profile creation logic
- Fixed local/test static files configuration
- Added missing templates for detection, analytics, blacklist, and violation screens
- Added recorded-video processing status and results pages
- Added per-upload result tracing using `source_upload`
- Added stable pseudo vehicle tracking across frames
- Added overspeeding detection heuristic near crossings
- Added permission checks around violations, challans, receipts, and payments
- Added tests for registration, challan generation/payment, and upload result isolation
- Added initial migrations for all project apps

## Suggested Next Improvements

- Add OCR/ANPR for real plate detection
- Replace simulated payment with a real payment gateway
- Add Celery or Django Q instead of background threads
- Add real heatmap visualization on maps
- Add dataset-specific fine-tuned traffic model
- Add WebSocket progress updates for long video processing jobs

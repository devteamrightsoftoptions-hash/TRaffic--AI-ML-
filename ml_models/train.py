"""
ML model training script for traffic detection.

For recorded-video analysis, the backend will try to load:
1. ml_models/traffic_detector_best.pt
2. ml_models/yolov8n.pt
3. YOLO's default yolov8n.pt download
"""
import argparse
import shutil
import sys
from pathlib import Path


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def download_base_model():
    """Download or prepare the YOLOv8n pretrained model locally."""
    try:
        from ultralytics import YOLO

        print("Downloading YOLOv8n model (COCO pretrained)...")
        model = YOLO('yolov8n.pt')

        models_dir = Path(__file__).parent
        target_path = models_dir / 'yolov8n.pt'
        cwd_weight = Path('yolov8n.pt')

        if cwd_weight.exists():
            if cwd_weight.resolve() != target_path.resolve():
                shutil.copy2(cwd_weight, target_path)
        print(f"Base model ready at {target_path}")
        return model
    except Exception as exc:
        print(f"Error downloading model: {exc}")
        return None


def test_model(model, test_image_path=None):
    """Run a small inference test."""
    import cv2
    import numpy as np

    if test_image_path and Path(test_image_path).exists():
        img = cv2.imread(test_image_path)
    else:
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        print("No test image provided, using a blank image.")

    results = model(img, verbose=False)[0]
    print(f"Detected {len(results.boxes)} objects")
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls]
        print(f"  - {name}: {conf:.2f}")


def fine_tune_model(data_yaml_path, epochs=50):
    """
    Fine-tune YOLOv8 on a custom traffic dataset in YOLO format.
    """
    from ultralytics import YOLO

    print(f"Fine-tuning model on dataset: {data_yaml_path}")
    model = YOLO('yolov8n.pt')

    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=640,
        batch=16,
        name='traffic_detector',
        project='ml_models/runs',
        patience=20,
        save=True,
    )

    best_model_path = Path('ml_models/runs/traffic_detector/weights/best.pt')
    if best_model_path.exists():
        shutil.copy2(best_model_path, 'ml_models/traffic_detector_best.pt')
        print("Best model saved as ml_models/traffic_detector_best.pt")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare or fine-tune the traffic detection model.')
    parser.add_argument('--fine-tune', action='store_true', help='Fine-tune YOLOv8 on a custom dataset.')
    parser.add_argument('--data', help='Path to YOLO data.yaml for fine-tuning.')
    parser.add_argument('--epochs', type=int, default=50, help='Epoch count for fine-tuning.')
    parser.add_argument('--test-image', help='Optional image for a quick inference test.')
    args = parser.parse_args()

    print("=" * 60)
    print("Traffic Detection Model Setup")
    print("=" * 60)

    if args.fine_tune:
        if not args.data:
            raise SystemExit('Please provide --data path/to/data.yaml with --fine-tune.')
        fine_tune_model(args.data, epochs=args.epochs)
        raise SystemExit(0)

    model = download_base_model()
    if model:
        print("\nBase model ready. Relevant COCO classes:")
        traffic_classes = {
            0: 'person',
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck',
            9: 'traffic light',
        }
        for cls_id, name in traffic_classes.items():
            print(f"  Class {cls_id}: {name}")

        print("\nTo fine-tune on custom data:")
        print("  python ml_models/train.py --fine-tune --data path/to/data.yaml")

        test_model(model, args.test_image)
        print("\nModel setup complete. Ready for Django integration.")
    else:
        print("Failed to prepare the model. Check ultralytics installation and internet access.")

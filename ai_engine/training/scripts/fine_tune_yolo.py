"""
fine_tune_yolo.py
-----------------
Train YOLOv8 on a real labeled dataset and promote best weights to
ai_engine/models/final_traffic_model.pt for backend inference.
"""

import argparse
import logging
import shutil
from pathlib import Path

from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_CONFIG = ROOT_DIR / "ai_engine" / "training" / "configs" / "data.yaml"
CHECKPOINT_DIR = ROOT_DIR / "ai_engine" / "training" / "checkpoints"
FINAL_MODEL_PATH = ROOT_DIR / "ai_engine" / "models" / "final_traffic_model.pt"
BASE_MODEL = ROOT_DIR / "ai_engine" / "models" / "yolov8n.pt"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO model on real traffic dataset")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="traffic_v8_finetune")
    parser.add_argument("--cache", action="store_true", default=False)
    return parser.parse_args()


def build_train_config(args: argparse.Namespace) -> dict:
    return {
        "data": str(DATA_CONFIG),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "name": str(args.name),
        "project": str(CHECKPOINT_DIR),
        "patience": int(args.patience),
        "cache": bool(args.cache),
        "save": True,
        "val": True,
        "device": str(args.device),
        "workers": int(args.workers),
    }


def _validate_paths() -> bool:
    if not DATA_CONFIG.exists():
        logger.error("Dataset config missing: %s", DATA_CONFIG)
        return False

    if not BASE_MODEL.exists():
        logger.error("Base model not found: %s", BASE_MODEL)
        return False

    return True


def _resolve_best_checkpoint(model: YOLO, train_config: dict) -> Path | None:
    trainer = getattr(model, "trainer", None)
    trainer_best = getattr(trainer, "best", None)
    if trainer_best:
        best_path = Path(str(trainer_best))
        if best_path.exists():
            return best_path

    fallback = Path(train_config["project"]) / train_config["name"] / "weights" / "best.pt"
    if fallback.exists():
        return fallback

    return None


def train_model(args: argparse.Namespace) -> bool:
    """Run YOLO fine-tuning and copy the best checkpoint as final model."""
    if not _validate_paths():
        return False

    train_config = build_train_config(args)
    model = YOLO(str(BASE_MODEL))
    logger.info("Starting fine-tuning with config: %s", train_config)

    try:
        model.train(**train_config)
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        return False

    best_path = _resolve_best_checkpoint(model, train_config)
    if not best_path:
        logger.error("Training finished but best checkpoint was not found.")
        return False

    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, FINAL_MODEL_PATH)
    logger.info("Promoted trained model to: %s", FINAL_MODEL_PATH)
    return True


if __name__ == "__main__":
    cli_args = parse_args()
    success = train_model(cli_args)
    if not success:
        raise SystemExit(1)

"""Prepare YOLO-format train/val data from existing real CCTV videos.

This script extracts sampled frames from dataset/video and auto-generates labels
using a YOLO detector (no synthetic data). Output structure:

  dataset/
    images/train
    images/val
    labels/train
    labels/val
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


# COCO -> project class ids in ai_engine/training/configs/data.yaml
CLASS_MAP = {
    0: 0,   # person
    1: 1,   # bicycle
    2: 2,   # car
    3: 3,   # motorcycle
    5: 4,   # bus
    7: 5,   # truck
    9: 6,   # traffic_light
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build YOLO train/val set from real videos")
    parser.add_argument("--dataset-root", default="dataset", help="Dataset root path")
    parser.add_argument("--video-dir", default="dataset/video", help="Input video directory")
    parser.add_argument("--model-path", default="ai_engine/models/final_traffic_model.pt", help="Primary detector model")
    parser.add_argument("--fallback-model", default="ai_engine/models/yolov8n.pt", help="Fallback detector model")
    parser.add_argument("--frame-stride", type=int, default=8, help="Take 1 frame every N frames")
    parser.add_argument("--max-frames-per-video", type=int, default=6, help="Cap extracted frames per video")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--seed", type=int, default=42, help="Split seed")
    parser.add_argument("--clean", action="store_true", help="Delete existing images/labels train/val first")
    return parser.parse_args()


def ensure_dirs(dataset_root: Path) -> dict[str, Path]:
    paths = {
        "images_train": dataset_root / "images" / "train",
        "images_val": dataset_root / "images" / "val",
        "labels_train": dataset_root / "labels" / "train",
        "labels_val": dataset_root / "labels" / "val",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def clean_dirs(paths: dict[str, Path]) -> None:
    for path in paths.values():
        for file in path.glob("*"):
            if file.is_file():
                file.unlink(missing_ok=True)


def select_model(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No model found at {primary} or {fallback}")


def sampled_frames(video_path: Path, stride: int, max_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    frame_idx = 0
    kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride == 0:
            yield frame_idx, frame
            kept += 1
            if kept >= max_frames:
                break
        frame_idx += 1

    cap.release()


def to_yolo_line(cls_id: int, xyxy, w: int, h: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    x1 = max(0.0, min(x1, w - 1))
    x2 = max(0.0, min(x2, w - 1))
    y1 = max(0.0, min(y1, h - 1))
    y2 = max(0.0, min(y2, h - 1))

    bw = max(1e-6, x2 - x1)
    bh = max(1e-6, y2 - y1)
    cx = x1 + (bw / 2.0)
    cy = y1 + (bh / 2.0)

    return f"{cls_id} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    video_dir = Path(args.video_dir)
    model_path = select_model(Path(args.model_path), Path(args.fallback_model))

    paths = ensure_dirs(dataset_root)
    if args.clean:
        clean_dirs(paths)

    videos = sorted(video_dir.glob("*.avi"))
    if not videos:
        raise FileNotFoundError(f"No .avi files found in {video_dir}")

    print(f"Using model: {model_path}")
    print(f"Videos found: {len(videos)}")

    model = YOLO(str(model_path))

    image_count = 0
    split_count = Counter()
    class_count = Counter()

    for vid_idx, video_path in enumerate(videos):
        stem = video_path.stem
        for frame_idx, frame in sampled_frames(video_path, args.frame_stride, args.max_frames_per_video):
            h, w = frame.shape[:2]
            result = model(frame, conf=args.conf, verbose=False)[0]

            split = "val" if random.random() < args.val_ratio else "train"
            img_dir = paths[f"images_{split}"]
            lbl_dir = paths[f"labels_{split}"]

            image_name = f"{stem}_f{frame_idx:04d}.jpg"
            label_name = f"{stem}_f{frame_idx:04d}.txt"
            img_path = img_dir / image_name
            lbl_path = lbl_dir / label_name

            cv2.imwrite(str(img_path), frame)

            lines = []
            if result.boxes is not None:
                for box in result.boxes:
                    coco_cls = int(box.cls[0])
                    mapped_cls = CLASS_MAP.get(coco_cls)
                    if mapped_cls is None:
                        continue
                    lines.append(to_yolo_line(mapped_cls, box.xyxy[0], w, h))
                    class_count[mapped_cls] += 1

            lbl_path.write_text("\n".join(lines), encoding="utf-8")

            image_count += 1
            split_count[split] += 1

        if (vid_idx + 1) % 25 == 0:
            print(f"Processed videos: {vid_idx + 1}/{len(videos)} | images: {image_count}")

    print("\nDataset preparation complete")
    print(f"Total images: {image_count}")
    print(f"Train images: {split_count['train']}")
    print(f"Val images: {split_count['val']}")
    print(f"Class distribution: {dict(sorted(class_count.items()))}")


if __name__ == "__main__":
    main()

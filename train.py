#!/usr/bin/env python3
"""Train script for traffic light detection using Ultralytics YOLOv8.

Features:
- Auto-generates `data.yaml` if missing with classes: green, yellow, red
- Loads optional pretrained weights and starts training on custom dataset
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
import glob
import time


DEFAULT_DATA_YAML = "data.yaml"


def ensure_data_yaml(path: Path):
    if path.exists():
        return path
    # Write a minimal YOLO data.yaml with standard structure
    content = (
        "train: data/images/train\n"
        "val: data/images/val\n\n"
        "nc: 3\n"
        "names: ['green','yellow','red']\n"
    )
    path.write_text(content)
    print(f"Generated {path}")
    return path


def parse_args():
    p = argparse.ArgumentParser(
        description="Train YOLOv8 on traffic light dataset")
    p.add_argument("--data", default=DEFAULT_DATA_YAML,
                   help="Path to data.yaml")
    p.add_argument("--weights", default="yolov8n.pt",
                   help="Pretrained weights or checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640, help="Image size")
    p.add_argument("--batch", type=int, default=16, help="Batch size")
    return p.parse_args()


def find_latest_best_weight(runs_dir: str = "runs/train") -> Path | None:
    # Look for best.pt in latest run folder
    run_folders = sorted(
        glob.glob(f"{runs_dir}/*"), key=lambda p: Path(p).stat().st_mtime)
    for folder in reversed(run_folders):
        cand = Path(folder) / "weights" / "best.pt"
        if cand.exists():
            return cand
        cand = Path(folder) / "weights" / "last.pt"
        if cand.exists():
            return cand
    return None


def main():
    args = parse_args()
    data_path = Path(args.data)
    ensure_data_yaml(data_path)

    # If only running validation, load model and run val
    if args.val_only:
        model = YOLO(args.weights)
        print(f"Running validation on {args.weights} with data {data_path}")
        model.val(data=str(data_path))
        return

    # Create model from pretrained weights and train
    model = YOLO(args.weights)
    print(f"Starting training: weights={args.weights}, data={data_path}")

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )

    # After training, find the best checkpoint and run validation
    time.sleep(0.5)
    best = find_latest_best_weight()
    if best:
        print(f"Found checkpoint {best}, running validation...")
        YOLO(str(best)).val(data=str(data_path))
    else:
        print("No best checkpoint found under runs/train; you can run validation with --val-only and --weights <ckpt>")


if __name__ == "__main__":
    main()

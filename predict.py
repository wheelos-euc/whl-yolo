#!/usr/bin/env python3
"""Predict (single-image) script for traffic light detector using Ultralytics YOLOv8.

Saves an annotated output image to `runs/predict` by default.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(
        description="Run inference on a single image with YOLOv8")
    p.add_argument("--weights", default="yolov8n.pt",
                   help="Weights or checkpoint to load")
    p.add_argument("--source", required=True, help="Path to input image")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold")
    p.add_argument("--save", default=None,
                   help="Optional output path to save annotated image")
    return p.parse_args()


def main():
    args = parse_args()
    img_path = Path(args.source)
    if not img_path.exists():
        raise SystemExit(f"Input file not found: {img_path}")

    model = YOLO(args.weights)

    # Run prediction; Ultralytics will return Results with plot capability
    results = model.predict(source=str(img_path), conf=args.conf)

    # Save annotated image
    out_path = Path(args.save) if args.save else Path("runs/predict")
    out_path.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(results):
        annotated = r.plot()
        # Results.plot() returns an ndarray; save using OpenCV if available
        try:
            import cv2

            save_to = out_path / f"pred_{i}{img_path.suffix}"
            cv2.imwrite(str(save_to), annotated[:, :, ::-1])
            print(f"Saved {save_to}")
        except Exception:
            # Fallback: use PIL
            try:
                from PIL import Image
                import numpy as np

                save_to = out_path / f"pred_{i}{img_path.suffix}"
                Image.fromarray(annotated).save(save_to)
                print(f"Saved {save_to}")
            except Exception:
                print(
                    "Could not save annotated image; ensure OpenCV or Pillow is installed.")


if __name__ == "__main__":
    main()

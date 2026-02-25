#!/usr/bin/env python3
"""Export a trained YOLOv8 model to common deployment formats.

Uses `ultralytics.YOLO.export()` which wraps conversion to ONNX, TorchScript, TensorRT, OpenVINO, TFLite, etc.
If `--weights` is omitted the script will attempt to locate the latest `runs/train/*/weights/best.pt`.
"""
from pathlib import Path
import argparse
import glob

from ultralytics import YOLO


def find_latest_best_weight(runs_dir: str = "runs/train") -> Path | None:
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


def parse_args():
    p = argparse.ArgumentParser(
        description="Export YOLOv8 checkpoint to deployment formats")
    p.add_argument("--weights", default=None,
                   help="Path to weights (pt) or checkpoint")
    p.add_argument("--formats", nargs="+", default=[
                   "onnx"], help="One or more formats: onnx torchscript tflite openvino engine")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Input image size to use for export")
    p.add_argument("--opset", type=int, default=12,
                   help="ONNX opset (if exporting ONNX)")
    return p.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights) if args.weights else None
    if weights is None or not weights.exists():
        cand = find_latest_best_weight()
        if cand:
            weights = cand
            print(f"Auto-selected checkpoint: {weights}")
        else:
            raise SystemExit(
                "No checkpoint provided and none found in runs/train. Provide --weights")

    model = YOLO(str(weights))

    formats = [f.lower() for f in args.formats]
    print(
        f"Exporting {weights} -> {formats} (imgsz={args.imgsz}, opset={args.opset})")

    # ultralytics' export accepts a single format or list
    try:
        model.export(format=formats, imgsz=args.imgsz, opset=args.opset)
        print("Export finished. Check the `runs/` folder for exported artifacts.")
    except Exception as e:
        print("Export failed:", e)


if __name__ == "__main__":
    main()

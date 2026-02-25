# Traffic Light Detection with YOLOv8

Minimal repo to train a traffic-light detector (classes: green, yellow, red) using Ultralytics YOLOv8.

Quick start

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Prepare dataset in YOLO format under `data/`:
- `data/images/train`, `data/images/val`
- `data/labels/train`, `data/labels/val`

3. Train:

```bash
python train.py --weights yolov8n.pt --epochs 50
```

4. Validate a checkpoint:

```bash
python train.py --val-only --weights runs/train/exp/weights/best.pt
```

5. Predict an image:

```bash
python predict.py --weights runs/train/exp/weights/best.pt --source path/to/image.jpg
```

Notes
- `train.py` will auto-generate `data.yaml` if missing (classes: green, yellow, red).
- The script runs validation after training (attempts to locate `best.pt`).

Exporting for deployment

After training you can export the best checkpoint to ONNX / TorchScript / TFLite and other formats using the included script:

```bash
# export to ONNX (default)
python export_model.py --weights runs/train/exp/weights/best.pt --formats onnx

# export multiple formats at once
python export_model.py --weights runs/train/exp/weights/best.pt --formats onnx torchscript tflite
```

Notes on export
- ONNX is a good first step for interoperability; use `--opset` if needed for backend compatibility.
- For edge devices prefer TFLite or TensorRT (engine) and consider post-training quantization.
- Validate exported models with a small set of images to confirm parity with the PyTorch checkpoint.

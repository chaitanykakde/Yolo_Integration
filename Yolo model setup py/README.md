# YOLOv8n TFLite Export Pipeline

## 1) Create virtual environment

Windows PowerShell:

```powershell
python -m venv yolo_env
.\yolo_env\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv yolo_env
source yolo_env/bin/activate
```

## 2) Run export script

```powershell
python .\export_yolov8_tflite.py `
  --android-assets-dir "..\Yolo Demo Android app\app\src\main\assets\models"
```

This performs:

- package install (`ultralytics`, `tensorflow`, `onnx`, `onnxruntime`)
- cache warmup via `yolo task=detect mode=train model=yolov8n.pt data=coco.yaml epochs=1`
- export 3 variants
- rename to:
  - `yolo_models/yolov8n_fp32.tflite`
  - `yolo_models/yolov8n_fp16.tflite`
  - `yolo_models/yolov8n_int8.tflite`
- copy all models to Android assets at `app/src/main/assets/models/`
- create compatibility alias `app/src/main/assets/models/yolov8n.tflite` (FP32)

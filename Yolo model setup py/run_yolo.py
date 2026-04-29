from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "yolo_models"
ANDROID_MODELS_DIR = ROOT.parent / "Yolo Demo Android app" / "app" / "src" / "main" / "assets" / "models"
PT_FILE = ROOT / "yolov8n.pt"
CALIB_DIR = ROOT / "calibration_dataset"


def run(cmd: list[str]) -> None:
    print("\n>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def ensure_dependencies() -> None:
    # Keep versions compatible with Ultralytics + Windows + Python 3.11.
    deps = [
        "pip",
        "install",
        "--upgrade",
        "pip",
        "setuptools",
        "wheel",
        "cmake",
        "numpy==1.26.4",
        "tensorflow==2.15.0",
        "ultralytics",
        "onnx==1.15.0",
        "onnxruntime==1.17.3",
        "onnxsim==0.4.36",
        "onnx2tf==1.17.5",
        "sng4onnx==1.0.1",
    ]
    run([sys.executable, "-m", *deps])


def ensure_pt_model() -> None:
    if PT_FILE.exists():
        return
    run([sys.executable, "-m", "pip", "install", "ultralytics"])
    run(["yolo", "task=detect", "mode=train", "model=yolov8n.pt", "data=coco.yaml", "epochs=1"])
    if not PT_FILE.exists():
        raise FileNotFoundError("yolov8n.pt was not downloaded.")


def export_models() -> None:
    os.environ["YOLO_AUTOINSTALL"] = "False"
    from ultralytics import YOLO  # local import after dependency setup

    model = YOLO(str(PT_FILE))
    print("Model loaded successfully")

    if (ROOT / "bus.jpg").exists():
        model(str(ROOT / "bus.jpg"))
        print("Inference test done")

    print("Exporting FP32...")
    model.export(format="tflite", simplify=False)

    print("Exporting FP16...")
    model.export(format="tflite", half=True, simplify=False)

    print("Exporting INT8...")
    calib_yaml = prepare_local_calibration_dataset()
    try:
        model.export(format="tflite", int8=True, simplify=False, data=str(calib_yaml))
    except Exception as exc:
        print(f"Ultralytics INT8 export failed ({exc}). Falling back to TensorFlow converter...")
        fallback_int8_from_saved_model()


def prepare_local_calibration_dataset() -> Path:
    images_train = CALIB_DIR / "images" / "train"
    images_val = CALIB_DIR / "images" / "val"
    labels_train = CALIB_DIR / "labels" / "train"
    labels_val = CALIB_DIR / "labels" / "val"
    for path in (images_train, images_val, labels_train, labels_val):
        path.mkdir(parents=True, exist_ok=True)

    src_img = ROOT / "bus.jpg"
    if not src_img.exists():
        raise FileNotFoundError("bus.jpg is required for INT8 calibration.")

    for target_dir in (images_train, images_val):
        shutil.copy2(src_img, target_dir / "bus.jpg")
    for target_dir in (labels_train, labels_val):
        (target_dir / "bus.txt").write_text("", encoding="utf-8")

    yaml_path = CALIB_DIR / "coco8_local.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {CALIB_DIR.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: object",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def pick_exported_file(patterns: list[str]) -> Path:
    for pattern in patterns:
        matches = sorted(ROOT.glob(pattern))
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"Could not find model for patterns: {patterns}")


def organize_and_copy() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ANDROID_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    fp32 = pick_exported_file(["**/*float32*.tflite", "**/*full_integer_quant*.tflite"])
    fp16 = pick_exported_file(["**/*float16*.tflite"])
    int8 = pick_exported_file(["**/*int8*.tflite", "**/*integer_quant*.tflite"])

    mapping = {
        "yolov8n_fp32.tflite": fp32,
        "yolov8n_fp16.tflite": fp16,
        "yolov8n_int8.tflite": int8,
    }
    for name, source in mapping.items():
        target = MODELS_DIR / name
        shutil.copy2(source, target)
        shutil.copy2(target, ANDROID_MODELS_DIR / name)
        print(f"Copied: {name}")

    shutil.copy2(MODELS_DIR / "yolov8n_fp32.tflite", ANDROID_MODELS_DIR / "yolov8n.tflite")
    print("Copied compatibility alias: yolov8n.tflite")


def fallback_int8_from_saved_model() -> None:
    import tensorflow as tf
    from PIL import Image

    saved_model_dir = ROOT / "yolov8n_saved_model"
    if not saved_model_dir.exists():
        raise FileNotFoundError("Missing saved model folder for INT8 fallback conversion.")

    img = Image.open(ROOT / "bus.jpg").convert("RGB").resize((640, 640))
    sample = np.asarray(img, dtype=np.float32) / 255.0
    sample = np.expand_dims(sample, axis=0)

    def representative_dataset():
        for _ in range(20):
            yield [sample.astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    quant_model = converter.convert()

    out_path = saved_model_dir / "yolov8n_int8.tflite"
    out_path.write_bytes(quant_model)
    print(f"Created fallback INT8 model: {out_path}")


if __name__ == "__main__":
    ensure_dependencies()
    ensure_pt_model()
    export_models()
    organize_and_copy()
    print("All done: dependencies installed, models exported, and copied to Android assets.")
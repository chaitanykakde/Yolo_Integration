import io
from typing import Any

from PIL import Image, ImageDraw
from ultralytics import YOLO

_MODEL: YOLO | None = None


def _get_model() -> YOLO:
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO("yolov8n.pt")
    return _MODEL


def _to_detections(result: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    names = result.names
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        xyxy = box.xyxy[0].tolist()
        detections.append(
            {
                "label": names[cls_id],
                "confidence": round(confidence, 4),
                "bbox": [round(v, 2) for v in xyxy],
            }
        )
    return detections


def predict_from_path(image_path: str) -> list[dict[str, Any]]:
    model = _get_model()
    results = model.predict(source=image_path, verbose=False)
    return _to_detections(results[0])


def predict_from_bytes(image_bytes: bytes) -> list[dict[str, Any]]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    model = _get_model()
    results = model.predict(source=image, verbose=False)
    return _to_detections(results[0])


def predict_from_bytes_batch(
    image_bytes_list: list[bytes], batch_size: int = 8
) -> list[list[dict[str, Any]]]:
    if not image_bytes_list:
        return []
    model = _get_model()
    all_detections: list[list[dict[str, Any]]] = []
    for i in range(0, len(image_bytes_list), batch_size):
        batch_images = [
            Image.open(io.BytesIO(img_bytes)).convert("RGB")
            for img_bytes in image_bytes_list[i : i + batch_size]
        ]
        results = model.predict(source=batch_images, verbose=False)
        all_detections.extend(_to_detections(result) for result in results)
    return all_detections


def _draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = f"{det['label']} {det['confidence']:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
        text_y = max(y1 - 12, 20)
        draw.text((x1, text_y), label, fill=(255, 0, 0))
    return image


def predict_and_annotate_from_bytes(image_bytes: bytes) -> tuple[list[dict[str, Any]], bytes]:
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    model = _get_model()
    results = model.predict(source=pil_image, verbose=False)
    detections = _to_detections(results[0])
    annotated = _draw_detections(pil_image.copy(), detections)
    out = io.BytesIO()
    annotated.save(out, format="JPEG", quality=92)
    return detections, out.getvalue()


def predict_and_annotate_from_path(image_path: str) -> tuple[list[dict[str, Any]], bytes]:
    with open(image_path, "rb") as f:
        return predict_and_annotate_from_bytes(f.read())


def predict_and_annotate_from_bytes_batch(
    image_bytes_list: list[bytes], batch_size: int = 8
) -> list[dict[str, Any]]:
    if not image_bytes_list:
        return []

    model = _get_model()
    outputs: list[dict[str, Any]] = []

    for i in range(0, len(image_bytes_list), batch_size):
        batch_raw = image_bytes_list[i : i + batch_size]
        batch_images = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in batch_raw]
        results = model.predict(source=batch_images, verbose=False)

        for pil_image, result in zip(batch_images, results):
            detections = _to_detections(result)
            annotated = _draw_detections(pil_image.copy(), detections)
            out = io.BytesIO()
            annotated.save(out, format="JPEG", quality=92)
            inference_ms = float((result.speed or {}).get("inference", 0.0))
            outputs.append(
                {
                    "detections": detections,
                    "annotated_bytes": out.getvalue(),
                    "inference_time_ms": round(inference_ms, 2),
                }
            )

    return outputs

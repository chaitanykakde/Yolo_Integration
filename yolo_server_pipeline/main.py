import base64
import time
from pathlib import Path

import modal
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = modal.App("yolo-server-pipeline")
image = (
    modal.Image.debian_slim()
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .add_local_file("inference.py", remote_path="/root/inference.py")
    .add_local_file("test_image.jpg", remote_path="/root/test_image.jpg")
    .add_local_dir("web/build", remote_path="/root/web/build")
)


@app.function(gpu="T4", image=image)
def run_inference(image_path: str = "test_image.jpg") -> dict:
    from inference import predict_and_annotate_from_path

    start = time.time()
    detections, annotated_bytes = predict_and_annotate_from_path(image_path)
    latency_ms = (time.time() - start) * 1000.0

    top = sorted(detections, key=lambda d: d["confidence"], reverse=True)[:5]
    return {
        "image_path": image_path,
        "inference_time_ms": round(latency_ms, 2),
        "num_detections": len(detections),
        "top_detections": top,
        "annotated_image_base64": base64.b64encode(annotated_bytes).decode("utf-8"),
    }


api = FastAPI(title="YOLOv8 Modal API")
WEB_BUILD_DIR = Path(__file__).parent / "web" / "build"


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


@api.post("/infer")
async def infer(files: list[UploadFile] = File(...)) -> list[dict]:
    from inference import predict_from_bytes_batch

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > 40:
        raise HTTPException(status_code=400, detail="Max 40 images per request.")

    raws: list[bytes] = []
    filenames: list[str] = []
    for uploaded in files:
        raws.append(await uploaded.read())
        filenames.append(uploaded.filename)

    results: list[dict] = []
    start = time.time()
    batch_detections = predict_from_bytes_batch(raws, batch_size=8)
    total_batch_ms = (time.time() - start) * 1000.0
    per_image_ms = round(total_batch_ms / max(len(batch_detections), 1), 2)
    for idx, detections in enumerate(batch_detections):
        results.append(
            {
                "index": idx,
                "filename": filenames[idx],
                "inference_time_ms": per_image_ms,
                "num_detections": len(detections),
                "detections": detections,
            }
        )
    # Keep API response shape stable while adding useful batch timing metadata.
    if results:
        batch_avg_ms = round(total_batch_ms / len(results), 2)
        for item in results:
            item["batch_total_time_ms"] = round(total_batch_ms, 2)
            item["batch_avg_time_per_image_ms"] = batch_avg_ms
    return results


if WEB_BUILD_DIR.exists():
    api.mount("/static", StaticFiles(directory=str(WEB_BUILD_DIR / "static")), name="static")


@api.get("/")
def serve_frontend():
    if WEB_BUILD_DIR.exists():
        return FileResponse(str(WEB_BUILD_DIR / "index.html"))
    raise HTTPException(status_code=503, detail="Frontend not built. Run: cd web && npm run build")


@api.get("/{full_path:path}")
def serve_react_app(full_path: str):
    if full_path in {"health", "infer"}:
        raise HTTPException(status_code=404, detail="Not Found")
    if WEB_BUILD_DIR.exists():
        return FileResponse(str(WEB_BUILD_DIR / "index.html"))
    raise HTTPException(status_code=503, detail="Frontend not built. Run: cd web && npm run build")


@app.function(gpu="T4", image=image, timeout=600)
@modal.asgi_app()
def web_app():
    return api


@app.local_entrypoint()
def main() -> None:
    result = run_inference.remote("test_image.jpg")
    print(f"Inference time (ms): {result['inference_time_ms']}")
    print(f"Detections: {result['num_detections']}")
    print("Top detections:")
    for det in result["top_detections"]:
        print(f"- {det['label']} | conf={det['confidence']} | bbox={det['bbox']}")
    print(f"Annotated image bytes (base64 length): {len(result['annotated_image_base64'])}")

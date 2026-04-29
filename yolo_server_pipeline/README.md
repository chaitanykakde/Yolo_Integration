# YOLOv8 Serverless GPU Pipeline (Modal)

Minimal serverless YOLOv8n inference pipeline with:
- GPU inference on Modal (T4)
- Annotated image output (boxes + labels)
- Multi-image API (max 40 files)
- React dashboard for uploads and result grid

## Project Structure

```
yolo_server_pipeline/
├── main.py
├── inference.py
├── requirements.txt
├── test_image.jpg
├── README.md
└── web/
    ├── package.json
    ├── public/index.html
    └── src/
        ├── App.jsx
        ├── index.js
        ├── styles.css
        └── components/
            ├── ImageUploader.jsx
            └── ResultGrid.jsx
```

## 1) Install Modal

```bash
pip install modal
```

## 2) Authenticate

```bash
modal setup
```

## 3) Run terminal inference (single image)

```bash
modal run main.py
```

You should see:
- inference time (ms)
- number of detections
- top detections

## 4) Deploy API

```bash
modal deploy main.py
```

Deployed API endpoint:
- `POST /infer` with multipart files field `files`
- max 40 images per request
- returns per-image detections and base64 annotated image

## 5) Run React dashboard

```bash
cd web
npm install
npm start
```

Then update `API_URL` in `web/src/App.jsx` with your deployed Modal `/infer` URL.

Frontend features:
- upload multiple images (up to 40)
- preview selected images
- submit to API
- show annotated results in responsive grid

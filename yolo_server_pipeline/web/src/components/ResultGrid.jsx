import React from "react";

export default function ResultGrid({ results, files }) {
  if (!results.length) return null;

  return (
    <section>
      <h2>Processed Results</h2>
      <div className="grid">
        {results.map((item, idx) => (
          <div className="card" key={`${item.filename}-${idx}`}>
            <DetectionPreview file={files?.[item.index ?? idx]} detections={item.detections || []} />
            <small>{item.filename}</small>
            <small>Inference: {item.inference_time_ms} ms</small>
            <small>End-to-end estimate: {item.end_to_end_ms ?? item.inference_time_ms} ms</small>
            <small>Detections: {item.num_detections}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

function DetectionPreview({ file, detections }) {
  const [url, setUrl] = React.useState("");
  const [size, setSize] = React.useState({ width: 1, height: 1 });

  React.useEffect(() => {
    if (!file) return undefined;
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    const img = new Image();
    img.onload = () => setSize({ width: img.naturalWidth || 1, height: img.naturalHeight || 1 });
    img.src = objectUrl;
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  if (!file || !url) return null;

  return (
    <div style={{ position: "relative" }}>
      <img src={url} alt={file.name} />
      <svg
        viewBox={`0 0 ${size.width} ${size.height}`}
        style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%" }}
      >
        {detections.map((det, i) => {
          const [x1, y1, x2, y2] = det.bbox || [0, 0, 0, 0];
          const w = Math.max(x2 - x1, 1);
          const h = Math.max(y2 - y1, 1);
          return (
            <g key={`${det.label}-${i}`}>
              <rect x={x1} y={y1} width={w} height={h} fill="none" stroke="red" strokeWidth="2" />
              <text x={x1} y={Math.max(y1 - 5, 12)} fill="red" fontSize="16">
                {det.label} {Number(det.confidence || 0).toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

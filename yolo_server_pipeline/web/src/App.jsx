import React, { useState } from "react";
import ImageUploader from "./components/ImageUploader";
import ResultGrid from "./components/ResultGrid";

const API_URL = "/infer";

export default function App() {
  const [files, setFiles] = useState([]);
  const [submittedFiles, setSubmittedFiles] = useState([]);
  const [results, setResults] = useState([]);
  const [report, setReport] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const toMs = (value) => Number(value || 0);
  const toMb = (bytes) => bytes / (1024 * 1024);

  const handleSubmit = async () => {
    setError("");
    if (!files.length) return;
    setLoading(true);
    try {
      const startedAt = performance.now();
      const formData = new FormData();
      const requestFiles = files.slice(0, 40);
      setSubmittedFiles(requestFiles);
      requestFiles.forEach((file) => formData.append("files", file, file.name));
      const uploadBytes = requestFiles.reduce((sum, file) => sum + file.size, 0);
      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const responseText = await response.text();
      const endedAt = performance.now();
      const responseBytes = new TextEncoder().encode(responseText).length;
      const json = JSON.parse(responseText);

      const totalRequestMs = endedAt - startedAt;
      const totalInferenceMs = json.reduce((sum, item) => sum + toMs(item.inference_time_ms), 0);
      const networkAndTransferMs = Math.max(totalRequestMs - totalInferenceMs, 0);
      const perImageTransferMs = json.length ? networkAndTransferMs / json.length : 0;

      const enrichedResults = json.map((item) => ({
        ...item,
        transfer_overhead_ms: Number(perImageTransferMs.toFixed(2)),
        estimated_upload_ms: Number((perImageTransferMs / 2).toFixed(2)),
        estimated_download_ms: Number((perImageTransferMs / 2).toFixed(2)),
        end_to_end_ms: Number((toMs(item.inference_time_ms) + perImageTransferMs).toFixed(2)),
      }));

      const latestReport = {
        timestamp: new Date().toLocaleString(),
        imageCount: requestFiles.length,
        totalRequestMs: Number(totalRequestMs.toFixed(2)),
        totalInferenceMs: Number(totalInferenceMs.toFixed(2)),
        networkAndTransferMs: Number(networkAndTransferMs.toFixed(2)),
        avgInferenceMsPerImage: Number((totalInferenceMs / Math.max(json.length, 1)).toFixed(2)),
        avgEndToEndMsPerImage: Number((totalRequestMs / Math.max(json.length, 1)).toFixed(2)),
        uploadMb: Number(toMb(uploadBytes).toFixed(3)),
        responseMb: Number(toMb(responseBytes).toFixed(3)),
      };

      setResults(enrichedResults);
      setReport(latestReport);
      setHistory((prev) => [latestReport, ...prev].slice(0, 20));
    } catch (e) {
      setError(`Request failed: ${e.message}`);
    } finally {
      setLoading(false);
    }
  };

  const aggregate = history.length
    ? {
        calls: history.length,
        totalImages: history.reduce((sum, item) => sum + item.imageCount, 0),
        totalRequestMs: history.reduce((sum, item) => sum + item.totalRequestMs, 0),
      }
    : null;

  return (
    <main className="container">
      <h1>YOLO Serverless Dashboard</h1>
      <ImageUploader files={files} setFiles={setFiles} onSubmit={handleSubmit} loading={loading} />
      {loading && <p>Running GPU inference...</p>}
      {error && <p className="error">{error}</p>}
      <ResultGrid results={results} files={submittedFiles} />
      {report && (
        <section className="card">
          <h2>Detailed Timing Report (Latest Call)</h2>
          <small>Time: {report.timestamp}</small>
          <small>Total images uploaded: {report.imageCount}</small>
          <small>Total request time (upload + server + download): {report.totalRequestMs} ms</small>
          <small>Total model inference time: {report.totalInferenceMs} ms</small>
          <small>Total transfer/overhead time: {report.networkAndTransferMs} ms</small>
          <small>Avg inference per image: {report.avgInferenceMsPerImage} ms</small>
          <small>Avg end-to-end per image: {report.avgEndToEndMsPerImage} ms</small>
          <small>Upload payload size: {report.uploadMb} MB</small>
          <small>Response payload size: {report.responseMb} MB</small>
          <h2>Per-Image Timing</h2>
          {results.map((item, idx) => (
            <small key={`${item.filename}-timing-${idx}`}>
              {idx + 1}. {item.filename} | Inference: {item.inference_time_ms} ms | Est. Upload:{" "}
              {item.estimated_upload_ms} ms | Est. Download: {item.estimated_download_ms} ms | Total:{" "}
              {item.end_to_end_ms} ms
            </small>
          ))}
        </section>
      )}
      {aggregate && (
        <section className="card">
          <h2>Detailed History Summary</h2>
          <small>Total API calls analyzed: {aggregate.calls}</small>
          <small>Total images processed: {aggregate.totalImages}</small>
          <small>Total wall time spent: {aggregate.totalRequestMs.toFixed(2)} ms</small>
          <small>
            Avg wall time per image (history):{" "}
            {(aggregate.totalRequestMs / Math.max(aggregate.totalImages, 1)).toFixed(2)} ms
          </small>
        </section>
      )}
    </main>
  );
}

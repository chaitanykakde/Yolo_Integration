import React, { useMemo } from "react";

export default function ImageUploader({ files, setFiles, onSubmit, loading }) {
  const previews = useMemo(
    () => files.map((file) => ({ name: file.name, url: URL.createObjectURL(file) })),
    [files]
  );

  const handleChange = (event) => {
    const selected = Array.from(event.target.files || []);
    setFiles(selected.slice(0, 40));
  };

  return (
    <section>
      <h2>Upload Images</h2>
      <input type="file" accept="image/*" multiple onChange={handleChange} />
      <p>Max 40 images per request.</p>
      <button onClick={onSubmit} disabled={loading || files.length === 0}>
        {loading ? "Processing..." : "Submit"}
      </button>
      <div className="grid">
        {previews.map((item) => (
          <div key={item.name} className="card">
            <img src={item.url} alt={item.name} />
            <small>{item.name}</small>
          </div>
        ))}
      </div>
    </section>
  );
}

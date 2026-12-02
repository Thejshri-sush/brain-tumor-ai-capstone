import { lazy, Suspense, useEffect, useState } from "react";
import "./App.css";
const Tumour3DViewer = lazy(() => import("./Tumour3DViewer"));

const API = "http://127.0.0.1:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [loading, setLoading] = useState("");
  const [validation, setValidation] = useState(null);
  const [classification, setClassification] = useState(null);
  const [threeD, setThreeD] = useState(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  useEffect(() => {
    fetch(`${API}/health`)
      .then((r) => {
        if (!r.ok) throw new Error("API unavailable");
        return r.json();
      })
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));
  }, []);

  function chooseFile(event) {
    setFile(event.target.files?.[0] || null);
    setValidation(null);
    setClassification(null);
    setError("");
    setMessage("");
  }

  async function sendFile(endpoint) {
    if (!file) {
      setError("Please select an MRI NIfTI file first.");
      return null;
    }
    const data = new FormData();
    data.append("file", file);
    const response = await fetch(`${API}/${endpoint}`, {
      method: "POST",
      body: data
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || `Request failed: ${response.status}`);
    }
    return response;
  }

  async function validateFile() {
    setLoading("validate");
    setError("");
    setMessage("");
    try {
      const response = await sendFile("validate-nifti");
      if (!response) return;
      const result = await response.json();
      setValidation(result);
      setMessage("MRI file validated successfully.");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading("");
    }
  }

  async function runSegmentation() {
    setLoading("segment");
    setError("");
    setMessage("");
    try {
      const response = await sendFile("segment-nifti");
      if (!response) return;
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "predicted_tumour_segmentation.nii.gz";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setMessage("Segmentation completed. Your NIfTI result was downloaded.");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading("");
    }
  }

  async function runClassification() {
    setLoading("classify");
    setError("");
    setMessage("");
    try {
      const response = await sendFile("classify-nifti");
      if (!response) return;
      const result = await response.json();
      setClassification(result);
      setMessage("MRI classification completed.");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading("");
    }
  }

  async function runThreeDAnalysis() {
    setLoading("3d");
    setError("");
    setMessage("");
    try {
      const response = await sendFile("analyze-3d");
      if (!response) return;
      const result = await response.json();
      setThreeD(result);
      setMessage("3D tumour model generated successfully.");
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading("");
    }
  }

  const counts = classification?.positive_slice_counts || {};

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">BT</div>
          <div>
            <strong>Neuro<span>Scan</span> AI</strong>
            <small>Brain Tumour Analysis Platform</small>
          </div>
        </div>
        <div className="api-status">
          <span className={apiOnline ? "status-dot online" : "status-dot"} />
          {apiOnline ? "API Connected" : "API Disconnected"}
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow">MRI ANALYSIS · RESEARCH PROTOTYPE</div>
        <h1>Brain Tumour <span>Intelligence</span></h1>
        <p>Upload an MRI scan to explore AI-based segmentation and slice-level classification.</p>
      </section>

      <section className="workspace">
        <div className="panel upload-panel">
          <div className="panel-heading">
            <div>
              <span className="step">01 / INPUT</span>
              <h2>Upload MRI scan</h2>
            </div>
            <div className="file-icon">↑</div>
          </div>
          <label className="dropzone">
            <input type="file" accept=".nii,.nii.gz" onChange={chooseFile} />
            <span className="upload-symbol">＋</span>
            <strong>{file ? file.name : "Choose an MRI file"}</strong>
            <small>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "NIfTI format · .nii or .nii.gz"}</small>
            <span className="browse">Browse files</span>
          </label>
          <button className="button secondary full" onClick={validateFile} disabled={!file || !!loading}>
            {loading === "validate" ? "Validating..." : "Validate MRI file"}
          </button>
          {validation && (
            <div className="validation-result">
              <strong>✓ File validated</strong>
              <div>Dimensions: {validation.dimensions?.join(" × ") || "Available"}</div>
              <div>Spacing: {validation.voxel_spacing_mm?.join(" × ") || validation.spacing?.join(" × ") || "Available"}</div>
            </div>
          )}
        </div>

        <div className="panel analysis-panel">
          <div className="panel-heading">
            <div>
              <span className="step">02 / ANALYSIS</span>
              <h2>AI processing</h2>
            </div>
            <div className="file-icon">⌘</div>
          </div>
          <div className="analysis-option">
            <div className="option-icon teal">▦</div>
            <div className="option-copy">
              <strong> tumour Segmentation</strong>
              <small>U-Net · 4-class pixel segmentation</small>
            </div>
            <button className="button primary" onClick={runSegmentation} disabled={!file || !!loading}>
              {loading === "segment" ? "Running..." : "Run"}
            </button>
          </div>
          <div className="analysis-option">
            <div className="option-icon purple">◎</div>
            <div className="option-copy">
              <strong>Slice Classification</strong>
              <small>ResNet18 · 3 tumour subregions</small>
            </div>
            <button className="button primary" onClick={runClassification} disabled={!file || !!loading}>
              {loading === "classify" ? "Running..." : "Run"}
            </button>
          </div>
          <div className="analysis-option">
            <div className="option-icon teal">◈</div>
            <div className="option-copy">
              <strong>3D Tumour Analysis</strong>
              <small>Interactive model · Volume and surface measurements</small>
            </div>
            <button className="button primary" onClick={runThreeDAnalysis} disabled={!file || !!loading}>
              {loading === "3d" ? "Generating..." : "Run"}
            </button>
          </div>
          <div className="info-note">
            <span>i</span>
            Select a NIfTI MRI file before running either analysis.
          </div>
        </div>
      </section>

      {error && <div className="alert error">{error}</div>}
      {message && <div className="alert success">{message}</div>}

      {classification && (
        <section className="panel results-panel">
          <div className="panel-heading">
            <div>
              <span className="step">03 / RESULTS</span>
              <h2>Classification summary</h2>
            </div>
            <span className="result-tag">Completed</span>
          </div>
          <div className="result-grid">
            <div className="metric-card">
              <small>Total MRI slices</small>
              <strong>{classification.total_slices ?? "—"}</strong>
            </div>
            {Object.entries(counts).map(([name, count]) => (
              <div className="metric-card" key={name}>
                <small>{name}</small>
                <strong>{count}</strong>
                <span>Positive slices</span>
              </div>
            ))}
          </div>
          <p className="disclaimer">These are research-model slice-level predictions, not a clinical diagnosis.</p>
        </section>
      )}

      {threeD && (
        <section className="panel results-panel three-d-panel">
          <div className="panel-heading">
            <div>
              <span className="step">04 / 3D VISUALIZATION</span>
              <h2>Interactive tumour model</h2>
            </div>
            <span className="result-tag">Generated</span>
          </div>
          <Suspense fallback={<div className="viewer-canvas">Loading 3D viewer...</div>}>
            <Tumour3DViewer modelUrl={`${API}${threeD.model_url}`} />
          </Suspense>
          <p className="viewer-hint">Drag to rotate · Scroll to zoom</p>
          <h3 className="region-heading">Quantitative measurements</h3>
          <div className="result-grid">
            {Object.entries(threeD.regions || {}).map(([name, region]) => (
              <div className="metric-card" key={name}>
                <small>{name.replaceAll("_", " ")}</small>
                <strong>{Number(region.volume_cm3 || 0).toFixed(2)}</strong>
                <span>Volume (cm³)</span>
                <div className="measurement-detail">
                  Surface: {Number(region.surface_area_mm2 || 0).toFixed(1)} mm²
                </div>
                <div className="measurement-detail">
                  Dimensions: {region.bounding_box_dimensions_mm?.map((v) => Number(v).toFixed(1)).join(" × ") || "—"} mm
                </div>
              </div>
            ))}
          </div>
          <p className="disclaimer">Measurements are derived from the AI-predicted segmentation and are for research purposes only.</p>
        </section>
      )}

      <footer>
        <span>NeuroScan AI · Academic Capstone Project</span>
        <span>Research prototype · Not for clinical diagnosis</span>
      </footer>
    </main>
  );
}

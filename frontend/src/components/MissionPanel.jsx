import React, { useState } from "react";
import {
  Upload,
  Play,
  Cpu,
  Gauge,
  CheckCircle2,
  AlertTriangle,
  Compass,
  Video,
} from "lucide-react";
import {
  CHENNAI_ZONES,
  NAVIC_CONSTELLATION,
  validateNavicTelemetry,
} from "../constants/chennaiZones";
import { getOutputMediaUrl } from "../api/client";

export default function MissionPanel({
  selectedZoneId,
  onSelectZone,
  telemetry,
  onTelemetryChange,
  onRunUpload,
  onRunSample,
  isProcessing,
  processError,
  latestRun,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [validationErrors, setValidationErrors] = useState({});

  const handleFieldChange = (field, rawValue) => {
    const next = { ...telemetry, [field]: rawValue };
    onTelemetryChange(next);
    setValidationErrors(validateNavicTelemetry(next));
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    const errs = validateNavicTelemetry(telemetry);
    setValidationErrors(errs);
    if (Object.keys(errs).length > 0 || !selectedFile) return;
    onRunUpload(selectedFile);
  };

  const handleSampleClick = () => {
    const errs = validateNavicTelemetry(telemetry);
    setValidationErrors(errs);
    if (Object.keys(errs).length > 0) return;
    onRunSample();
  };

  const latency = latestRun?.latency_metrics;
  const onnx = latency?.onnx_benchmark;
  const isVideoOutput = latestRun?.media_type === "video";
  const outputUrl = latestRun?.output_filename
    ? getOutputMediaUrl(latestRun.output_filename)
    : null;

  return (
    <section
      id="mission-section"
      aria-label="Mission upload, Chennai zone selector, and annotated media viewer"
      className="grid grid-cols-1 gap-6 lg:grid-cols-12"
    >
      {/* Left: Zone Selector + NavIC Telemetry + Upload */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-5 shadow-lg lg:col-span-5">
        <div className="mb-4 flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-50">
            <Compass className="h-5 w-5 text-sky-400" aria-hidden="true" />
            <span>Chennai Corridor &amp; ISRO NavIC Telemetry</span>
          </h2>
          <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-sky-300">
            {NAVIC_CONSTELLATION}
          </span>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4" noValidate>
          <div>
            <label
              htmlFor="chennai-zone-select"
              className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-300"
            >
              Chennai Disaster Corridor
            </label>
            <select
              id="chennai-zone-select"
              aria-label="Select Chennai disaster corridor"
              value={selectedZoneId}
              onChange={(e) => onSelectZone(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/40"
            >
              {CHENNAI_ZONES.map((z) => (
                <option key={z.zone_id} value={z.zone_id}>
                  {z.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <div>
              <label
                htmlFor="navic-lat-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                NavIC Lat (°N)
              </label>
              <input
                id="navic-lat-input"
                aria-label="ISRO NavIC Latitude"
                type="number"
                step="0.0001"
                value={telemetry.navic_lat}
                onChange={(e) => handleFieldChange("navic_lat", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="navic-lon-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                NavIC Lon (°E)
              </label>
              <input
                id="navic-lon-input"
                aria-label="ISRO NavIC Longitude"
                type="number"
                step="0.0001"
                value={telemetry.navic_lon}
                onChange={(e) => handleFieldChange("navic_lon", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="navic-alt-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                Altitude (m)
              </label>
              <input
                id="navic-alt-input"
                aria-label="ISRO NavIC Altitude in meters"
                type="number"
                step="1"
                value={telemetry.navic_altitude_m}
                onChange={(e) => handleFieldChange("navic_altitude_m", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="pitch-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                Pitch (°)
              </label>
              <input
                id="pitch-input"
                aria-label="Camera pitch in degrees"
                type="number"
                step="1"
                value={telemetry.pitch_deg}
                onChange={(e) => handleFieldChange("pitch_deg", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="yaw-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                Yaw (°)
              </label>
              <input
                id="yaw-input"
                aria-label="Camera yaw in degrees"
                type="number"
                step="1"
                value={telemetry.yaw_deg}
                onChange={(e) => handleFieldChange("yaw_deg", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
            <div>
              <label
                htmlFor="focal-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                Focal (mm)
              </label>
              <input
                id="focal-input"
                aria-label="Camera focal length in millimeters"
                type="number"
                step="0.01"
                value={telemetry.focal_length_mm}
                onChange={(e) => handleFieldChange("focal_length_mm", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
          </div>

          {Object.keys(validationErrors).length > 0 && (
            <div
              role="alert"
              className="rounded-lg border border-amber-500/40 bg-amber-950/50 p-2.5 text-xs text-amber-200"
            >
              {Object.values(validationErrors).map((msg) => (
                <p key={msg} className="flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" aria-hidden="true" />
                  <span>{msg}</span>
                </p>
              ))}
            </div>
          )}

          <div>
            <label
              htmlFor="drone-media-upload"
              className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-300"
            >
              Upload Drone Video (.mp4) or Image (.png/.jpg)
            </label>
            <input
              id="drone-media-upload"
              aria-label="Upload drone video or image file"
              type="file"
              accept=".mp4,.mov,.avi,.mkv,.png,.jpg,.jpeg,.webp"
              onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
              className="block w-full cursor-pointer rounded-lg border border-slate-700 bg-slate-950 text-xs text-slate-300 file:mr-3 file:border-0 file:bg-sky-600 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-white hover:file:bg-sky-500"
            />
          </div>

          <div className="flex flex-wrap gap-3 pt-1">
            <button
              type="submit"
              disabled={isProcessing || !selectedFile || Object.keys(validationErrors).length > 0}
              aria-label="Analyze uploaded drone mission"
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-sky-400"
            >
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>{isProcessing ? "Processing..." : "Analyze Upload"}</span>
            </button>

            <button
              type="button"
              onClick={handleSampleClick}
              disabled={isProcessing || Object.keys(validationErrors).length > 0}
              aria-label="Run sample Chennai disaster mission"
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg border border-emerald-500/50 bg-emerald-950/60 px-4 py-2.5 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-900/60 disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-emerald-400"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>Run Sample Chennai Mission</span>
            </button>
          </div>

          {processError && (
            <p
              role="alert"
              className="rounded-lg border border-rose-500/50 bg-rose-950/50 p-2.5 text-xs text-rose-200"
            >
              {processError}
            </p>
          )}
        </form>
      </div>

      {/* Right: Annotated Video/Image Viewer + Edge-GPU Metrics */}
      <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/90 p-5 shadow-lg lg:col-span-7">
        <div>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-slate-50">
              <Video className="h-5 w-5 text-emerald-400" aria-hidden="true" />
              <span>Annotated Detection Playback</span>
            </h2>
            {latestRun && (
              <span className="rounded-full bg-slate-800 px-3 py-1 text-xs font-medium text-slate-200">
                Run #{latestRun.run_id} • {latestRun.detections?.length || 0} detections
              </span>
            )}
          </div>

          <div className="flex min-h-[280px] items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
            {outputUrl ? (
              isVideoOutput ? (
                <video
                  key={outputUrl}
                  src={outputUrl}
                  controls
                  className="max-h-[340px] w-full object-contain"
                  aria-label="Annotated Chennai disaster drone video playback"
                />
              ) : (
                <img
                  src={outputUrl}
                  alt={`Annotated Chennai disaster detection frame for run ${latestRun.run_id}`}
                  className="max-h-[340px] w-full object-contain"
                />
              )
            ) : (
              <p className="px-6 text-center text-sm text-slate-400">
                Upload a drone .mp4/image or click <strong>Run Sample Chennai Mission</strong> to
                view annotated bounding boxes and ISRO NavIC georeferenced telemetry.
              </p>
            )}
          </div>
        </div>

        {/* Edge-GPU & ONNX Runtime Metrics */}
        <div
          aria-label="Edge GPU and ONNX Runtime inference metrics"
          className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4"
        >
          <div className="rounded-lg border border-slate-800 bg-slate-950/90 p-3">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Gauge className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              <span>Measured FPS</span>
            </div>
            <p className="mt-1 text-lg font-bold text-slate-50">
              {latency ? `${latency.measured_fps}` : "—"}
            </p>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/90 p-3">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Cpu className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              <span>Latency (ms/frame)</span>
            </div>
            <p className="mt-1 text-lg font-bold text-slate-50">
              {latency ? `${latency.ms_per_frame} ms` : "—"}
            </p>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/90 p-3">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
              <span>ONNX Status</span>
            </div>
            <p className="mt-1 text-sm font-semibold text-emerald-300">
              {onnx?.onnx_exported
                ? `Active (${onnx.onnx_ms_per_frame} ms)`
                : latestRun
                  ? "Ready"
                  : "Standby"}
            </p>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/90 p-3">
            <div className="text-xs text-slate-400">Class Breakdown</div>
            <p className="mt-1 truncate text-xs font-medium text-slate-200">
              {latestRun?.class_counts && Object.keys(latestRun.class_counts).length > 0
                ? Object.entries(latestRun.class_counts)
                    .map(([k, v]) => `${k}:${v}`)
                    .join(" · ")
                : "No objects yet"}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

import { NAVIC_CONSTELLATION } from "../constants/chennaiZones";

export const API_BASE_URL = (
  import.meta.env.VITE_API_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

async function handleResponse(res) {
  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const payload = await res.json();
      if (payload?.detail) detail = payload.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return handleResponse(res);
}

export async function fetchZones() {
  const res = await fetch(`${API_BASE_URL}/api/zones`);
  return handleResponse(res);
}

export async function fetchInfrastructure({ navic_lat, navic_lon, zone_id } = {}) {
  const params = new URLSearchParams();
  if (navic_lat !== undefined && navic_lat !== null) params.set("navic_lat", String(navic_lat));
  if (navic_lon !== undefined && navic_lon !== null) params.set("navic_lon", String(navic_lon));
  if (zone_id) params.set("zone_id", zone_id);
  const qs = params.toString();
  const res = await fetch(`${API_BASE_URL}/api/infrastructure${qs ? `?${qs}` : ""}`);
  return handleResponse(res);
}

export async function fetchLatestRun() {
  const res = await fetch(`${API_BASE_URL}/api/latest-run`);
  if (res.status === 404) return null;
  return handleResponse(res);
}

export async function processMissionMedia({ file, telemetry }) {
  const isVideo = /\.(mp4|mov|avi|mkv)$/i.test(file.name);
  const endpoint = isVideo ? "/api/process-video" : "/api/process-image";

  const formData = new FormData();
  formData.append("file", file);
  formData.append("navic_lat", String(telemetry.navic_lat));
  formData.append("navic_lon", String(telemetry.navic_lon));
  formData.append("navic_altitude_m", String(telemetry.navic_altitude_m));
  formData.append("navic_constellation", telemetry.navic_constellation || NAVIC_CONSTELLATION);
  if (telemetry.zone_id) formData.append("zone_id", telemetry.zone_id);
  formData.append("pitch_deg", String(telemetry.pitch_deg));
  formData.append("yaw_deg", String(telemetry.yaw_deg));
  formData.append("roll_deg", String(telemetry.roll_deg ?? 0));
  formData.append("focal_length_mm", String(telemetry.focal_length_mm));
  formData.append("sensor_width_mm", String(telemetry.sensor_width_mm ?? 17.3));

  const res = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(res);
}

export async function runFiveAgentPipeline({ run_id, zone_id, telemetry } = {}) {
  const body = {};
  if (run_id) body.run_id = run_id;
  if (zone_id) body.zone_id = zone_id;
  if (telemetry) body.telemetry = telemetry;

  const res = await fetch(`${API_BASE_URL}/api/run-agents`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return handleResponse(res);
}

export function getOutputMediaUrl(filename) {
  return `${API_BASE_URL}/api/outputs/${encodeURIComponent(filename)}`;
}

export function getGeoJsonExportUrl() {
  return `${API_BASE_URL}/api/export/geojson`;
}

export function getCsvExportUrl() {
  return `${API_BASE_URL}/api/export/csv`;
}

export async function createSampleChennaiImageFile(zone) {
  const canvas = document.createElement("canvas");
  canvas.width = 960;
  canvas.height = 540;
  const ctx = canvas.getContext("2d");

  // Terrain / wet urban surface
  ctx.fillStyle = "#3f5360";
  ctx.fillRect(0, 0, 960, 540);

  // Flooded river / coastal surge band
  ctx.fillStyle = "#244a5e";
  ctx.fillRect(0, 320, 960, 220);

  // Elevated arterial roadway
  ctx.fillStyle = "#52565c";
  ctx.fillRect(0, 210, 960, 95);
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 3;
  ctx.setLineDash([28, 20]);
  ctx.beginPath();
  ctx.moveTo(0, 257);
  ctx.lineTo(960, 257);
  ctx.stroke();
  ctx.setLineDash([]);

  // Rectilinear structures (rooftops detected by OpenCV+ONNX)
  const roofs = [
    [80, 45, 190, 130, "#d1d5db"],
    [350, 50, 175, 125, "#bfc7d1"],
    [660, 40, 210, 135, "#d8d3cc"],
  ];
  for (const [x, y, w, h, fill] of roofs) {
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);
  }

  // Rescue boat in floodwater
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(220, 390, 95, 34);
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 3;
  ctx.strokeRect(220, 390, 95, 34);

  // Stranded high-vis person & vehicle markers
  ctx.fillStyle = "#f97316";
  ctx.fillRect(460, 235, 22, 30);
  ctx.fillStyle = "#38bdf8";
  ctx.fillRect(540, 228, 65, 34);

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  const zoneSlug = zone?.zone_id || "chennai_citywide";
  return new File([blob], `chennai_${zoneSlug}_navic_sample.png`, { type: "image/png" });
}

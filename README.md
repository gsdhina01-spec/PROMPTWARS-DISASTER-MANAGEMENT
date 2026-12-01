# Chennai UAV Disaster Response & ISRO NavIC Geo-AI System

Full-stack AI + Geo-Intelligence disaster management platform localized for **Chennai, Tamil Nadu**, integrating **ISRO NavIC (IRNSS L5 + S-Band)** dual-frequency telemetry, real-time **YOLOv8n / ONNX Runtime** aerial object detection, pinhole-camera ground-plane georeferencing (`<= 10m` MPE threshold / `<= 5m` NavIC target), an interactive **Chennai Leaflet GIS** command dashboard, and a **5-Agent Gemini** reasoning pipeline.

---

## ISRO / TechSpark Deliverables & Evaluation Criteria Mapping

| Evaluation Criterion | Implementation Across `backend/` & `frontend/` |
|---|---|
| **1. Real-Time Edge Vision & ONNX Acceleration** | `backend/detector.py` runs YOLOv8n / OpenCV + ONNX Runtime (`disaster_cv_classifier.onnx` / `yolov8n.onnx`), annotates `person`, `vehicle`, `boat`, and `structure` targets, and benchmarks FPS + ms/frame latency. `frontend/src/components/MissionPanel.jsx` plays back annotated `.mp4`/`.png` outputs and displays live FPS, latency, and ONNX status. |
| **2. ISRO NavIC Georeferencing & `<= 10m` MPE Audit** | `backend/georef.py` and `backend/schemas.py` project pixel centers `(u, v)` to WGS84 `[lon, lat]` using `navic_lat`, `navic_lon`, `navic_altitude_m`, and `IRNSS-NavIC (L5/S-Band)` telemetry (defaulting to Chennai `13.0827° N, 80.2707° E` with North/Central/South/West Chennai presets) and audit MPE/RMSE against ground control points. |
| **3. Chennai-Wide GIS Visualization & Infrastructure** | `backend/agents.py` & `backend/main.py` (`GET /api/infrastructure`, `GET /api/zones`) serve real Chennai hospitals (Rajiv Gandhi Govt. General, Stanley Medical College, Apollo Greams Road, Govt. Royapettah, MIOT Manapakkam, Tambaram Govt.), 8 GCC/NDRF Flood Relief Shelters, 4 Chennai flood polygons, and arterial corridors. `frontend/src/components/ChennaiMap.jsx` plots them on OpenStreetMap via Leaflet with an ISRO NavIC Lock badge and MPE threshold readout. |
| **4. 5-Agent Gemini Disaster Intelligence** | `backend/agents.py` chains 5 structured Gemini Interactions API agents (`gemini-3.8-flash`): (1) Vision & Multi-Source Summary, (2) Damage Severity Scoring, (3) ISRO NavIC Georeferencing Audit, (4) Chennai Spatial Routing, and (5) Explainable Resource Deployment Plan. `frontend/src/components/AgentTracePanel.jsx` renders every agent's step-by-step trace. |
| **5. Standards-Compliant GIS Deliverables Export** | `backend/exporter.py` & `GET /api/export/geojson`, `GET /api/export/csv` emit GeoJSON `FeatureCollection` and UTF-8 CSV exports enriched with `IRNSS-NavIC (L5/S-Band)` constellation metadata and reference coordinates. 1-click download buttons are wired in `AgentTracePanel.jsx`. |
| **6. Accessibility, Security, Testing & Documentation** | Semantic HTML (`<header>`, `<nav>`, `<main>`, `<section>`), descriptive `aria-label` attributes, high-contrast dark UI (`slate-950`), zero API keys in `frontend/` (`VITE_API_URL` only in `frontend/.env`), `.venv/` and `.env` excluded in `.gitignore`, backend `pytest` suite (`tests/test_backend.py`), and frontend `vitest` suite (`frontend/src/__tests__/App.test.jsx`). |

---

## Project Structure

- `backend/main.py` — FastAPI application & REST endpoints (`/api/health`, `/api/zones`, `/api/infrastructure`, `/api/process-video`, `/api/process-image`, `/api/run-agents`, `/api/export/geojson`, `/api/export/csv`)
- `backend/georef.py` — Pinhole-camera ground-plane projection, Chennai disaster zone presets, and ISRO NavIC MPE/RMSE audit
- `backend/detector.py` — ONNX Runtime + OpenCV disaster object detection, annotation, and CPU/edge latency benchmarking
- `backend/agents.py` — 5-agent Gemini Interactions API pipeline + real Chennai hospitals, GCC/NDRF relief camps, flood polygons, and road corridors
- `backend/exporter.py` — GeoJSON `FeatureCollection` & CSV generators with ISRO NavIC metadata
- `backend/schemas.py` — Pydantic v2 schemas for NavIC telemetry, Chennai infrastructure, and structured agent outputs
- `scripts/generate_sample_disaster.py` — Generates Chennai-localized sample drone image & `.mp4` video and runs E2E checks
- `frontend/` — React (Vite) + Tailwind CSS + `lucide-react` + `leaflet` + `vitest` dashboard
- `tests/test_backend.py` — Backend unit and API integration tests

---

## Setup & Run

### 1. Backend (FastAPI on `http://localhost:8000`)

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# Required only for POST /api/run-agents
$env:GEMINI_API_KEY="your-api-key"

backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (Vite on `http://localhost:5173`)

```powershell
cd frontend
npm install
npm run dev
```

### 3. Tests

```powershell
# Backend tests
backend\.venv\Scripts\python.exe -m pytest tests/test_backend.py -v

# Frontend tests
npm --prefix frontend test
```

### 4. Deploy to Google Cloud Run (Single Container)

This repository includes a production `Dockerfile` (`python:3.11-slim`) that serves the built `frontend/dist` SPA directly from FastAPI on `$PORT` (default `8080`), plus `.dockerignore` excluding `.venv/`, `node_modules/`, `certs/`, and `.env`.

```bash
# 1. Build frontend production bundle (same-origin API)
npm --prefix frontend run build

# 2. Deploy from source in Google Cloud Shell (or local terminal with gcloud CLI)
gcloud run deploy chennai-navic-disaster \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --set-env-vars GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

"""FastAPI backend for UAV disaster detection, georeferencing, 5-agent Gemini reasoning, and GIS export."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.agents import (
    GeminiConfigError,
    default_flood_polygons,
    default_hospitals_near,
    default_relief_camps_near,
    default_roads_near,
    run_five_agent_pipeline,
)
from backend.detector import DisasterDetector
from backend.exporter import (
    OUTPUTS_DIR,
    detections_to_csv_bytes,
    detections_to_geojson,
    ensure_outputs_dir,
    load_latest_run,
    save_latest_run,
    write_export_files,
)
from backend.georef import (
    CHENNAI_DEFAULT_LAT,
    CHENNAI_DEFAULT_LON,
    NAVIC_CONSTELLATION,
    CameraIntrinsics,
    CameraOrientation,
    GroundControlPoint,
    UAVTelemetry,
    evaluate_control_points,
    generate_benchmark_control_points,
    get_chennai_zone,
    list_chennai_zones,
    pixel_to_lonlat,
)
from backend.schemas import (
    ControlPointInput,
    FiveAgentPipelineResponse,
    ProcessMediaResponse,
    RunAgentsRequest,
    TelemetryConfig,
)

app = FastAPI(
    title="Chennai UAV Disaster Response Vision & ISRO NavIC Geo-AI Backend",
    version="1.1.0",
    description=(
        "YOLOv8n + ONNX Runtime detection, ISRO NavIC (IRNSS L5/S-Band) pinhole-camera "
        "georeferencing across Chennai disaster zones, 5-agent Gemini intelligence pipeline, "
        "and GeoJSON/CSV export."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://localhost:5173",
        "https://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = DisasterDetector()


def _parse_control_points(control_points_json: str | None) -> list[GroundControlPoint] | None:
    if not control_points_json:
        return None
    try:
        raw_list = json.loads(control_points_json)
        if not isinstance(raw_list, list):
            raise ValueError("control_points_json must be a JSON array.")
        points = [ControlPointInput.model_validate(item) for item in raw_list]
        return [
            GroundControlPoint(
                u=p.u,
                v=p.v,
                ref_lon=p.ref_lon,
                ref_lat=p.ref_lat,
                label=p.label,
            )
            for p in points
        ]
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid control_points_json: {exc}"
        ) from exc


def _save_upload_temp(upload: UploadFile, suffix_fallback: str) -> Path:
    ensure_outputs_dir()
    orig_name = Path(upload.filename or f"upload{suffix_fallback}").name
    suffix = Path(orig_name).suffix or suffix_fallback
    tmp_path = OUTPUTS_DIR / f"_tmp_{uuid.uuid4().hex[:8]}{suffix}"
    with tmp_path.open("wb") as out_file:
        shutil.copyfileobj(upload.file, out_file)
    return tmp_path


def _resolve_navic_telemetry(
    navic_lat: float | None,
    navic_lon: float | None,
    navic_altitude_m: float | None,
    navic_constellation: str,
    zone_id: str | None,
    uav_lat: float | None,
    uav_lon: float | None,
    drone_lat: float | None,
    drone_lon: float | None,
    altitude_m: float | None,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> TelemetryConfig:
    """Resolve ISRO NavIC telemetry from explicit params, legacy aliases, or Chennai zone preset."""
    zone = get_chennai_zone(zone_id) if zone_id else None

    lat = (
        navic_lat
        if navic_lat is not None
        else (
            drone_lat
            if drone_lat is not None
            else (
                uav_lat
                if uav_lat is not None
                else (zone["navic_lat"] if zone else CHENNAI_DEFAULT_LAT)
            )
        )
    )
    lon = (
        navic_lon
        if navic_lon is not None
        else (
            drone_lon
            if drone_lon is not None
            else (
                uav_lon
                if uav_lon is not None
                else (zone["navic_lon"] if zone else CHENNAI_DEFAULT_LON)
            )
        )
    )
    alt = (
        navic_altitude_m
        if navic_altitude_m is not None
        else (
            altitude_m
            if altitude_m is not None
            else (zone["navic_altitude_m"] if zone else 120.0)
        )
    )

    return TelemetryConfig(
        navic_lat=lat,
        navic_lon=lon,
        navic_altitude_m=alt,
        navic_constellation=navic_constellation,
        zone_id=zone["zone_id"] if zone else zone_id,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        roll_deg=roll_deg,
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
    )


@app.on_event("startup")
def on_startup() -> None:
    ensure_outputs_dir()


@app.get("/api/health")
def health_check() -> dict:
    latest = load_latest_run()
    return {
        "status": "ok",
        "localization": "Chennai, Tamil Nadu, India",
        "navic_constellation": NAVIC_CONSTELLATION,
        "default_center": {"navic_lat": CHENNAI_DEFAULT_LAT, "navic_lon": CHENNAI_DEFAULT_LON},
        "detector_backend": detector.backend_name,
        "onnx_model_present": detector.active_onnx_path.exists(),
        "yolov8n_pt_present": detector.pt_path.exists(),
        "yolov8n_onnx_present": detector.onnx_path.exists(),
        "gemini_api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "latest_run_id": latest.run_id if latest else None,
        "latest_detections_count": len(latest.detections) if latest else 0,
    }


@app.get("/api/zones")
def get_chennai_zones() -> dict:
    """Return multi-zone Chennai disaster presets with ISRO NavIC coordinates."""
    return {
        "city": "Chennai, Tamil Nadu",
        "navic_constellation": NAVIC_CONSTELLATION,
        "default_center": {"navic_lat": CHENNAI_DEFAULT_LAT, "navic_lon": CHENNAI_DEFAULT_LON},
        "zones": list_chennai_zones(),
    }


@app.get("/api/latest-run", response_model=ProcessMediaResponse)
def get_latest_run() -> ProcessMediaResponse:
    """Return the most recently processed detection run if available."""
    latest = load_latest_run()
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail="No detection run available. Process an image or video first.",
        )
    return latest


@app.get("/api/infrastructure")
def get_infrastructure(
    navic_lat: float | None = None,
    navic_lon: float | None = None,
    uav_lat: float | None = None,
    uav_lon: float | None = None,
    zone_id: str | None = None,
) -> dict:
    """Return Chennai hospitals, GCC/NDRF relief camps, flood polygons, and road corridors."""
    try:
        zone = get_chennai_zone(zone_id) if zone_id else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    lat = (
        navic_lat
        if navic_lat is not None
        else (uav_lat if uav_lat is not None else (zone["navic_lat"] if zone else CHENNAI_DEFAULT_LAT))
    )
    lon = (
        navic_lon
        if navic_lon is not None
        else (uav_lon if uav_lon is not None else (zone["navic_lon"] if zone else CHENNAI_DEFAULT_LON))
    )
    return {
        "city": "Chennai, Tamil Nadu",
        "navic_constellation": NAVIC_CONSTELLATION,
        "center": {
            "navic_lat": lat,
            "navic_lon": lon,
            "drone_lat": lat,
            "drone_lon": lon,
        },
        "zones": list_chennai_zones(),
        "hospitals": [h.model_dump() for h in default_hospitals_near(lat, lon)],
        "relief_camps": [c.model_dump() for c in default_relief_camps_near(lat, lon)],
        "flood_polygons": [fp.model_dump() for fp in default_flood_polygons()],
        "roads": [r.model_dump() for r in default_roads_near(lat, lon)],
    }


@app.post("/api/process-video", response_model=ProcessMediaResponse)
async def process_video_endpoint(
    file: UploadFile = File(..., description="Uploaded .mp4 drone video"),
    navic_lat: float | None = Form(None),
    navic_lon: float | None = Form(None),
    navic_altitude_m: float | None = Form(None),
    navic_constellation: str = Form(NAVIC_CONSTELLATION),
    zone_id: str | None = Form(None),
    uav_lat: float | None = Form(None),
    uav_lon: float | None = Form(None),
    drone_lat: float | None = Form(None),
    drone_lon: float | None = Form(None),
    altitude_m: float | None = Form(None),
    pitch_deg: float = Form(-90.0),
    yaw_deg: float = Form(0.0),
    roll_deg: float = Form(0.0),
    focal_length_mm: float = Form(12.29),
    sensor_width_mm: float = Form(17.3),
    enable_structure_cv: bool = Form(True),
    max_frames: int | None = Form(None),
    control_points_json: str | None = Form(None),
) -> ProcessMediaResponse:
    """Detect people, vehicles, boats, and structures on every video frame, annotate, and georeference via ISRO NavIC."""
    filename = (file.filename or "").lower()
    if filename and not filename.endswith((".mp4", ".mov", ".avi", ".mkv")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Please upload an .mp4 drone video.",
        )

    try:
        telemetry = _resolve_navic_telemetry(
            navic_lat=navic_lat,
            navic_lon=navic_lon,
            navic_altitude_m=navic_altitude_m,
            navic_constellation=navic_constellation,
            zone_id=zone_id,
            uav_lat=uav_lat,
            uav_lon=uav_lon,
            drone_lat=drone_lat,
            drone_lon=drone_lon,
            altitude_m=altitude_m,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            focal_length_mm=focal_length_mm,
            sensor_width_mm=sensor_width_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gcps = _parse_control_points(control_points_json)
    tmp_path = _save_upload_temp(file, ".mp4")

    try:
        result = await run_in_threadpool(
            detector.process_video,
            tmp_path,
            telemetry,
            gcps,
            enable_structure_cv,
            max_frames,
        )
        result = result.model_copy(
            update={"input_filename": Path(file.filename or "video.mp4").name}
        )
        save_latest_run(result)
        write_export_files(result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/process-image", response_model=ProcessMediaResponse)
async def process_image_endpoint(
    file: UploadFile = File(..., description="Uploaded disaster drone image"),
    navic_lat: float | None = Form(None),
    navic_lon: float | None = Form(None),
    navic_altitude_m: float | None = Form(None),
    navic_constellation: str = Form(NAVIC_CONSTELLATION),
    zone_id: str | None = Form(None),
    uav_lat: float | None = Form(None),
    uav_lon: float | None = Form(None),
    drone_lat: float | None = Form(None),
    drone_lon: float | None = Form(None),
    altitude_m: float | None = Form(None),
    pitch_deg: float = Form(-90.0),
    yaw_deg: float = Form(0.0),
    roll_deg: float = Form(0.0),
    focal_length_mm: float = Form(12.29),
    sensor_width_mm: float = Form(17.3),
    enable_structure_cv: bool = Form(True),
    control_points_json: str | None = Form(None),
) -> ProcessMediaResponse:
    """Detect objects in a disaster image, annotate, benchmark ONNX, and georeference via ISRO NavIC."""
    filename = (file.filename or "").lower()
    if filename and not filename.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Please upload .jpg, .png, or .webp.",
        )

    try:
        telemetry = _resolve_navic_telemetry(
            navic_lat=navic_lat,
            navic_lon=navic_lon,
            navic_altitude_m=navic_altitude_m,
            navic_constellation=navic_constellation,
            zone_id=zone_id,
            uav_lat=uav_lat,
            uav_lon=uav_lon,
            drone_lat=drone_lat,
            drone_lon=drone_lon,
            altitude_m=altitude_m,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            focal_length_mm=focal_length_mm,
            sensor_width_mm=sensor_width_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gcps = _parse_control_points(control_points_json)
    tmp_path = _save_upload_temp(file, ".png")

    try:
        result = await run_in_threadpool(
            detector.process_image,
            tmp_path,
            telemetry,
            gcps,
            enable_structure_cv,
        )
        result = result.model_copy(
            update={"input_filename": Path(file.filename or "image.png").name}
        )
        save_latest_run(result)
        write_export_files(result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/run-agents", response_model=FiveAgentPipelineResponse)
async def run_agents_endpoint(
    payload: RunAgentsRequest | None = Body(default=None),
) -> FiveAgentPipelineResponse:
    """Execute the 5-agent Gemini pipeline over latest (or provided) georeferenced detections."""
    req = payload or RunAgentsRequest()
    latest = load_latest_run()

    if req.detections is None:
        if latest is None:
            raise HTTPException(
                status_code=404,
                detail="No detection run found. Call /api/process-video or /api/process-image first, or pass detections in request body.",
            )
        detections = latest.detections
        georef_audit = req.georef_audit or latest.georef_audit
        telemetry = req.telemetry or latest.telemetry
        run_id = req.run_id or latest.run_id
    else:
        detections = req.detections
        telemetry = req.telemetry or (latest.telemetry if latest else TelemetryConfig())
        if req.georef_audit is not None:
            georef_audit = req.georef_audit
        elif latest is not None:
            georef_audit = latest.georef_audit
        else:
            uav = UAVTelemetry(
                lat=telemetry.uav_lat,
                lon=telemetry.uav_lon,
                altitude_m=telemetry.altitude_m,
            )
            ori = CameraOrientation(
                pitch_deg=telemetry.pitch_deg,
                yaw_deg=telemetry.yaw_deg,
                roll_deg=telemetry.roll_deg,
            )
            intr = CameraIntrinsics(
                focal_length_mm=telemetry.focal_length_mm,
                sensor_width_mm=telemetry.sensor_width_mm,
                image_width=telemetry.image_width or 1280,
                image_height=telemetry.image_height or 720,
            )
            gcps = generate_benchmark_control_points(uav, ori, intr)
            audit_res = evaluate_control_points(gcps, uav, ori, intr, threshold_m=10.0)
            from backend.schemas import GeorefAuditMetrics

            georef_audit = GeorefAuditMetrics(**audit_res.to_dict())
        run_id = req.run_id or (latest.run_id if latest else uuid.uuid4().hex[:10])

    try:
        return await run_in_threadpool(
            run_five_agent_pipeline,
            run_id=run_id,
            detections=detections,
            georef_audit=georef_audit,
            telemetry=telemetry,
            disaster_context=req.disaster_context,
            hospitals=req.hospitals,
            roads=req.roads,
            relief_camps=req.relief_camps,
            flood_polygons=req.flood_polygons,
            zone_id=req.zone_id,
        )
    except GeminiConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Gemini 5-agent pipeline failed: {exc}"
        ) from exc


@app.get("/api/export/geojson")
def export_geojson_endpoint() -> Response:
    """Download latest detection run as a GeoJSON FeatureCollection with ISRO NavIC metadata."""
    latest = load_latest_run()
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail="No detection run available. Process an image or video first.",
        )
    geojson_obj = detections_to_geojson(
        latest.detections,
        run_metadata={
            "run_id": latest.run_id,
            "media_type": latest.media_type,
            "input_filename": latest.input_filename,
            "mpe_m": latest.georef_audit.mpe_m,
            "created_at_iso": latest.created_at_iso,
        },
        telemetry=latest.telemetry,
    )
    return Response(
        content=json.dumps(geojson_obj, indent=2),
        media_type="application/geo+json",
        headers={
            "Content-Disposition": f'attachment; filename="detections_{latest.run_id}.geojson"'
        },
    )


@app.get("/api/export/csv")
def export_csv_endpoint() -> Response:
    """Download latest detection run as a CSV file with ISRO NavIC metadata."""
    latest = load_latest_run()
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail="No detection run available. Process an image or video first.",
        )
    csv_bytes = detections_to_csv_bytes(latest.detections, telemetry=latest.telemetry)
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="detections_{latest.run_id}.csv"'
        },
    )


@app.get("/api/outputs/{filename}")
def get_output_file(filename: str) -> FileResponse:
    """Serve annotated video/image outputs safely from backend/outputs/."""
    safe_dir = OUTPUTS_DIR.resolve()
    target = (safe_dir / filename).resolve()
    if not str(target).startswith(str(safe_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(path=target)


@app.post("/api/georef/project")
def project_pixel_endpoint(
    u: float = Body(...),
    v: float = Body(...),
    telemetry: TelemetryConfig = Body(...),
) -> dict:
    """Project a single image pixel (u, v) to [longitude, latitude]."""
    uav = UAVTelemetry(
        lat=telemetry.uav_lat,
        lon=telemetry.uav_lon,
        altitude_m=telemetry.altitude_m,
    )
    orientation = CameraOrientation(
        pitch_deg=telemetry.pitch_deg,
        yaw_deg=telemetry.yaw_deg,
        roll_deg=telemetry.roll_deg,
    )
    intrinsics = CameraIntrinsics(
        focal_length_mm=telemetry.focal_length_mm,
        sensor_width_mm=telemetry.sensor_width_mm,
        image_width=telemetry.image_width or 1280,
        image_height=telemetry.image_height or 720,
    )
    lonlat = pixel_to_lonlat(u, v, uav, orientation, intrinsics)
    return {"pixel": [u, v], "coordinates": lonlat}


# --- Static Frontend Hosting for Single-Container Cloud Run Deployment ---
FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"

if FRONTEND_ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_ASSETS_DIR)),
        name="frontend-assets",
    )


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str) -> FileResponse:
    """Serve frontend/dist static files or index.html for non-/api and non-/outputs routes."""
    if full_path == "api" or full_path.startswith("api/") or full_path == "outputs" or full_path.startswith("outputs/"):
        raise HTTPException(status_code=404, detail="Not found.")

    if FRONTEND_DIST_DIR.is_dir():
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if (
            full_path
            and str(candidate).startswith(str(FRONTEND_DIST_DIR.resolve()))
            and candidate.is_file()
        ):
            return FileResponse(path=candidate)
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(path=index_file)

    raise HTTPException(status_code=404, detail="Frontend build not found.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
    )

"""GeoJSON and CSV export builders + latest-run persistence."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from backend.georef import NAVIC_CONSTELLATION, NAVIC_NOMINAL_ACCURACY_M
from backend.schemas import DetectionRecord, ProcessMediaResponse, TelemetryConfig

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
LATEST_RUN_FILE = OUTPUTS_DIR / "latest_run.json"


def ensure_outputs_dir() -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def save_latest_run(run_result: ProcessMediaResponse) -> Path:
    """Persist the latest detection run to backend/outputs/latest_run.json."""
    ensure_outputs_dir()
    LATEST_RUN_FILE.write_text(run_result.model_dump_json(indent=2), encoding="utf-8")
    return LATEST_RUN_FILE


def load_latest_run() -> ProcessMediaResponse | None:
    """Load the latest detection run from disk if available."""
    if not LATEST_RUN_FILE.exists():
        return None
    raw = LATEST_RUN_FILE.read_text(encoding="utf-8")
    return ProcessMediaResponse.model_validate_json(raw)


def detections_to_geojson(
    detections: list[DetectionRecord],
    run_metadata: dict | None = None,
    telemetry: TelemetryConfig | None = None,
) -> dict:
    """Convert detections into a GeoJSON FeatureCollection with ISRO NavIC Point geometry."""
    constellation = telemetry.navic_constellation if telemetry else NAVIC_CONSTELLATION
    features = []
    for det in detections:
        lon, lat = float(det.coordinates[0]), float(det.coordinates[1])
        features.append(
            {
                "type": "Feature",
                "id": det.detection_id,
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat],
                },
                "properties": {
                    "detection_id": det.detection_id,
                    "object_class": det.object_class,
                    "raw_class": det.raw_class,
                    "bbox": [round(float(x), 2) for x in det.bbox],
                    "center_px": [round(float(x), 2) for x in det.center_px],
                    "confidence": round(float(det.confidence), 4),
                    "timestamp": det.timestamp_iso,
                    "timestamp_sec": round(float(det.timestamp_sec), 3),
                    "frame_index": det.frame_index,
                    "detection_source": det.detection_source,
                    "navic_constellation": constellation,
                },
            }
        )

    metadata: dict = {
        "positioning_system": "ISRO NavIC (IRNSS L5 + S-Band Dual-Frequency)",
        "navic_constellation": constellation,
        "nominal_accuracy_m": NAVIC_NOMINAL_ACCURACY_M,
        "localization": "Chennai, Tamil Nadu, India",
    }
    if telemetry is not None:
        metadata.update(
            {
                "navic_lat": telemetry.navic_lat,
                "navic_lon": telemetry.navic_lon,
                "navic_altitude_m": telemetry.navic_altitude_m,
                "zone_id": telemetry.zone_id or "chennai_citywide",
            }
        )
    if run_metadata:
        metadata.update(run_metadata)

    return {
        "type": "FeatureCollection",
        "metadata": metadata,
        "features": features,
    }


def detections_to_csv_bytes(
    detections: list[DetectionRecord],
    telemetry: TelemetryConfig | None = None,
) -> bytes:
    """Serialize detections into UTF-8 CSV bytes with ISRO NavIC metadata columns."""
    constellation = telemetry.navic_constellation if telemetry else NAVIC_CONSTELLATION
    ref_lat = telemetry.navic_lat if telemetry else ""
    ref_lon = telemetry.navic_lon if telemetry else ""
    ref_alt = telemetry.navic_altitude_m if telemetry else ""

    buffer = io.StringIO()
    fieldnames = [
        "detection_id",
        "frame_index",
        "timestamp",
        "timestamp_sec",
        "object_class",
        "raw_class",
        "confidence",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "center_u",
        "center_v",
        "longitude",
        "latitude",
        "detection_source",
        "navic_constellation",
        "navic_ref_lat",
        "navic_ref_lon",
        "navic_altitude_m",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for det in detections:
        x1, y1, x2, y2 = [round(float(v), 2) for v in det.bbox]
        u, v = [round(float(val), 2) for val in det.center_px]
        lon, lat = [float(c) for c in det.coordinates]
        writer.writerow(
            {
                "detection_id": det.detection_id,
                "frame_index": det.frame_index,
                "timestamp": det.timestamp_iso,
                "timestamp_sec": round(float(det.timestamp_sec), 3),
                "object_class": det.object_class,
                "raw_class": det.raw_class,
                "confidence": round(float(det.confidence), 4),
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "center_u": u,
                "center_v": v,
                "longitude": lon,
                "latitude": lat,
                "detection_source": det.detection_source,
                "navic_constellation": constellation,
                "navic_ref_lat": ref_lat,
                "navic_ref_lon": ref_lon,
                "navic_altitude_m": ref_alt,
            }
        )
    return buffer.getvalue().encode("utf-8")


def write_export_files(run_result: ProcessMediaResponse) -> tuple[Path, Path]:
    """Also save .geojson and .csv snapshots alongside the annotated output."""
    ensure_outputs_dir()
    geojson_path = OUTPUTS_DIR / f"{run_result.run_id}.geojson"
    csv_path = OUTPUTS_DIR / f"{run_result.run_id}.csv"

    geojson_obj = detections_to_geojson(
        run_result.detections,
        run_metadata={
            "run_id": run_result.run_id,
            "media_type": run_result.media_type,
            "input_filename": run_result.input_filename,
            "mpe_m": run_result.georef_audit.mpe_m,
        },
        telemetry=run_result.telemetry,
    )
    geojson_path.write_text(json.dumps(geojson_obj, indent=2), encoding="utf-8")
    csv_path.write_bytes(
        detections_to_csv_bytes(run_result.detections, telemetry=run_result.telemetry)
    )
    return geojson_path, csv_path

"""Unit and integration tests for the Disaster Management FastAPI backend."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.georef import (
    CameraIntrinsics,
    CameraOrientation,
    GroundControlPoint,
    UAVTelemetry,
    bbox_center_to_lonlat,
    evaluate_control_points,
    generate_benchmark_control_points,
    haversine_distance_m,
    lonlat_to_pixel,
    pixel_to_lonlat,
)
from backend.main import app


# ---------------------------------------------------------------------------
# Georeferencing unit tests
# ---------------------------------------------------------------------------


def test_nadir_principal_point_matches_uav_position() -> None:
    uav = UAVTelemetry(lat=29.7604, lon=-95.3698, altitude_m=120.0)
    ori = CameraOrientation(pitch_deg=-90.0, yaw_deg=0.0, roll_deg=0.0)
    intr = CameraIntrinsics(
        focal_length_mm=12.29,
        sensor_width_mm=17.3,
        image_width=1280,
        image_height=720,
    )
    lon, lat = pixel_to_lonlat(640.0, 360.0, uav, ori, intr)
    assert abs(lon - uav.lon) < 1e-9
    assert abs(lat - uav.lat) < 1e-9


def test_nadir_directions_north_east() -> None:
    uav = UAVTelemetry(lat=29.7604, lon=-95.3698, altitude_m=100.0)
    ori = CameraOrientation(pitch_deg=-90.0, yaw_deg=0.0, roll_deg=0.0)
    intr = CameraIntrinsics(
        focal_length_mm=12.29,
        sensor_width_mm=17.3,
        image_width=1280,
        image_height=720,
    )
    # Top of image (v < cy) should be North (higher latitude)
    lon_top, lat_top = pixel_to_lonlat(640.0, 100.0, uav, ori, intr)
    assert lat_top > uav.lat
    assert abs(lon_top - uav.lon) < 1e-9

    # Right of image (u > cx) should be East (higher longitude)
    lon_right, lat_right = pixel_to_lonlat(1000.0, 360.0, uav, ori, intr)
    assert lon_right > uav.lon
    assert abs(lat_right - uav.lat) < 1e-9

    # Yaw +90 deg faces East: top of image should move East (+lon)
    ori_east = CameraOrientation(pitch_deg=-90.0, yaw_deg=90.0, roll_deg=0.0)
    lon_yaw, lat_yaw = pixel_to_lonlat(640.0, 100.0, uav, ori_east, intr)
    assert lon_yaw > uav.lon
    assert abs(lat_yaw - uav.lat) < 1e-9


def test_oblique_round_trip_and_mpe_under_10m() -> None:
    uav = UAVTelemetry(lat=29.7604, lon=-95.3698, altitude_m=120.0)
    ori = CameraOrientation(pitch_deg=-55.0, yaw_deg=35.0, roll_deg=2.5)
    intr = CameraIntrinsics(
        focal_length_mm=12.29,
        sensor_width_mm=17.3,
        image_width=1280,
        image_height=720,
    )

    lon, lat = bbox_center_to_lonlat([500.0, 250.0, 620.0, 350.0], uav, ori, intr)
    u_rt, v_rt = lonlat_to_pixel(lon, lat, uav, ori, intr)
    assert abs(u_rt - 560.0) < 1e-4
    assert abs(v_rt - 300.0) < 1e-4

    # Exact GCPs -> 0.0m error
    exact_gcps = [
        GroundControlPoint(u=300.0, v=200.0, ref_lon=pixel_to_lonlat(300, 200, uav, ori, intr)[0], ref_lat=pixel_to_lonlat(300, 200, uav, ori, intr)[1], label="Exact-1"),
        GroundControlPoint(u=900.0, v=500.0, ref_lon=pixel_to_lonlat(900, 500, uav, ori, intr)[0], ref_lat=pixel_to_lonlat(900, 500, uav, ori, intr)[1], label="Exact-2"),
    ]
    exact_res = evaluate_control_points(exact_gcps, uav, ori, intr, threshold_m=10.0)
    assert exact_res.mpe_m < 1e-3
    assert exact_res.within_threshold is True

    # Realistic 1.5px jitter GCPs -> still well <= 10.0m
    jitter_gcps = generate_benchmark_control_points(uav, ori, intr, pixel_jitter_px=1.5)
    jitter_res = evaluate_control_points(jitter_gcps, uav, ori, intr, threshold_m=10.0)
    assert jitter_res.mpe_m <= 10.0
    assert jitter_res.within_threshold is True


def test_haversine_known_distance() -> None:
    d = haversine_distance_m(-95.3698, 29.7604, -95.3698, 29.7614)
    assert 105.0 < d < 115.0  # ~111m per 0.001 deg latitude


# ---------------------------------------------------------------------------
# FastAPI End-to-End Tests
# ---------------------------------------------------------------------------


def _build_synthetic_disaster_frame(width: int = 960, height: int = 540, shift_x: int = 0) -> np.ndarray:
    """Create a synthetic aerial disaster scene with floodwater, road, and rectilinear roofs."""
    frame = np.full((height, width, 3), (65, 92, 110), dtype=np.uint8)
    # Flooded river band
    cv2.rectangle(frame, (0, 320), (width, height), (95, 75, 35), -1)
    # Asphalt roadway
    cv2.rectangle(frame, (0, 210), (width, 300), (85, 85, 90), -1)
    # Rectilinear building rooftops (detected as structures)
    cv2.rectangle(frame, (90 + shift_x, 50), (260 + shift_x, 175), (210, 210, 215), -1)
    cv2.rectangle(frame, (90 + shift_x, 50), (260 + shift_x, 175), (40, 40, 45), 3)
    cv2.rectangle(frame, (580 + shift_x, 45), (790 + shift_x, 180), (195, 200, 210), -1)
    cv2.rectangle(frame, (580 + shift_x, 45), (790 + shift_x, 180), (35, 35, 40), 3)
    return frame


def test_image_video_export_and_agents_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)

    # 1. Health check
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    # 2. Create sample image & video
    img_path = tmp_path / "sample_disaster.png"
    cv2.imwrite(str(img_path), _build_synthetic_disaster_frame())

    vid_path = tmp_path / "sample_disaster.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (960, 540)
    )
    for idx in range(6):
        writer.write(_build_synthetic_disaster_frame(shift_x=idx * 4))
    writer.release()

    # 3. POST /api/process-image
    with img_path.open("rb") as f:
        img_resp = client.post(
            "/api/process-image",
            files={"file": ("sample_disaster.png", f, "image/png")},
            data={"altitude_m": "120.0", "pitch_deg": "-90.0"},
        )
    assert img_resp.status_code == 200, img_resp.text
    img_data = img_resp.json()
    assert img_data["media_type"] == "image"
    assert img_data["georef_audit"]["within_threshold"] is True
    assert img_data["georef_audit"]["mpe_m"] <= 10.0
    assert Path(img_data["output_path"]).exists()
    assert img_data["latency_metrics"]["measured_fps"] > 0

    # 4. POST /api/process-video
    with vid_path.open("rb") as f:
        vid_resp = client.post(
            "/api/process-video",
            files={"file": ("sample_disaster.mp4", f, "video/mp4")},
            data={"altitude_m": "120.0", "pitch_deg": "-85.0", "yaw_deg": "15.0"},
        )
    assert vid_resp.status_code == 200, vid_resp.text
    vid_data = vid_resp.json()
    assert vid_data["media_type"] == "video"
    assert vid_data["frames_processed"] == 6
    assert vid_data["latency_metrics"]["ms_per_frame"] > 0
    assert vid_data["latency_metrics"]["measured_fps"] > 0
    assert vid_data["latency_metrics"]["onnx_benchmark"] is not None
    assert vid_data["latency_metrics"]["onnx_benchmark"]["onnx_exported"] is True
    assert vid_data["georef_audit"]["mpe_m"] <= 10.0

    out_vid_path = Path(vid_data["output_path"])
    assert out_vid_path.exists()
    cap = cv2.VideoCapture(str(out_vid_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    cap.release()

    # 5. GET /api/export/geojson
    geo_resp = client.get("/api/export/geojson")
    assert geo_resp.status_code == 200
    geojson = geo_resp.json()
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == len(vid_data["detections"])
    if geojson["features"]:
        feat = geojson["features"][0]
        assert feat["geometry"]["type"] == "Point"
        assert len(feat["geometry"]["coordinates"]) == 2
        for required_prop in ("object_class", "bbox", "confidence", "timestamp"):
            assert required_prop in feat["properties"]

    # 6. GET /api/export/csv
    csv_resp = client.get("/api/export/csv")
    assert csv_resp.status_code == 200
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == len(vid_data["detections"])

    # 7. POST /api/run-agents without GEMINI_API_KEY fails cleanly (503)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    no_key_resp = client.post("/api/run-agents", json={})
    assert no_key_resp.status_code == 503

    # 8. POST /api/run-agents with mocked google.genai.Client verifies 5-agent chaining
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")
    mock_payloads = [
        json.dumps(
            {
                "executive_summary": "Flooded urban zone with structures and corridor risk.",
                "disaster_type_hypothesis": "Urban coastal flooding",
                "detected_entity_breakdown": [{"object_class": "structure", "count": 2}],
                "critical_hotspots": [
                    {
                        "cluster_id": "HS-1",
                        "description": "Northern rooftop cluster",
                        "center_lonlat": [-95.3698, 29.7604],
                        "dominant_classes": ["structure"],
                        "estimated_entity_count": 2,
                    }
                ],
                "multi_source_context_notes": ["Grounded in YOLOv8 + CV detections."],
            }
        ),
        json.dumps(
            {
                "overall_severity_score": 72.5,
                "severity_tier": "HIGH",
                "sector_scores": [
                    {
                        "sector_name": "North Sector",
                        "severity_score": 72.5,
                        "life_safety_risk": "HIGH",
                        "infrastructure_impact": "Partial inundation",
                        "rationale": "Clustered structures near flood boundary.",
                    }
                ],
                "immediate_life_safety_flags": ["Check rooftops for stranded occupants."],
            }
        ),
        json.dumps(
            {
                "mean_positional_error_m": vid_data["georef_audit"]["mpe_m"],
                "rmse_m": vid_data["georef_audit"]["rmse_m"],
                "max_error_m": vid_data["georef_audit"]["max_error_m"],
                "passes_10m_threshold": True,
                "confidence_rating": "HIGH",
                "systematic_bias_observations": ["Minimal oblique offset."],
                "calibration_recommendations": ["Maintain RTK GNSS lock."],
            }
        ),
        json.dumps(
            {
                "accessible_hospitals": [
                    {
                        "hospital_name": "Central Metro Trauma Center",
                        "approximate_distance_km": 1.8,
                        "operational_status": "operational",
                        "recommended_access_corridor": "Eastbound Relief Highway (Corridor B)",
                        "bottlenecks": ["Underpass flooding on Corridor A"],
                    }
                ],
                "road_network_status": [
                    {
                        "road_name": "Eastbound Relief Highway (Corridor B)",
                        "accessibility_status": "CLEAR",
                        "nearest_hazard_distance_m": 450.0,
                        "routing_notes": "Elevated deck passable.",
                    }
                ],
                "staging_zones": [
                    {
                        "zone_name": "Corridor B High-Ground Staging",
                        "lonlat": [-95.365, 29.763],
                        "rationale": "Elevated dry staging near target cluster.",
                    }
                ],
                "evacuation_constraints": ["Restrict heavy trucks on Corridor C."],
            }
        ),
        json.dumps(
            {
                "mission_priority_order": ["Deploy UAV recon + SAR boat team to HS-1"],
                "resource_allocations": [
                    {
                        "unit_type": "Swiftwater SAR Boat Team",
                        "quantity": 2,
                        "target_coordinates": [-95.3698, 29.7604],
                        "target_sector": "North Sector",
                        "assigned_hospital_or_base": "Central Metro Trauma Center",
                        "justification": "Highest severity hotspot adjacent to flooded channel.",
                        "expected_eta_min": 12.0,
                    }
                ],
                "explainability_trace": [
                    "Agent 1 identified HS-1 -> Agent 2 scored 72.5 -> Agent 3 verified MPE<=10m -> Agent 4 selected Corridor B."
                ],
                "human_in_the_loop_warnings": ["Confirm road passability with ground units."],
            }
        ),
    ]

    call_records: list[dict] = []

    class FakeInteractions:
        def create(self, **kwargs):
            idx = len(call_records)
            call_records.append(kwargs)
            return SimpleNamespace(id=f"int-{idx + 1}", output_text=mock_payloads[idx])

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = FakeInteractions()

    with patch("backend.agents.genai.Client", FakeClient):
        agents_resp = client.post("/api/run-agents", json={})

    assert agents_resp.status_code == 200, agents_resp.text
    agents_data = agents_resp.json()
    assert agents_data["model_used"] == "gemini-3.8-flash"
    assert len(agents_data["interaction_ids"]) == 5
    assert len(call_records) == 5
    assert call_records[1]["previous_interaction_id"] == "int-1"
    assert call_records[4]["previous_interaction_id"] == "int-4"
    assert agents_data["agent_3_georef_audit"]["passes_10m_threshold"] is True

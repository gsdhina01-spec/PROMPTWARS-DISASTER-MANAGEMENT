"""Sample disaster drone video/image generator and end-to-end pipeline tester.

Generates:
- samples/disaster_sample.png
- samples/disaster_drone_sample.mp4

When run with `--run-e2e`, it also runs the full backend pipeline in-process
via FastAPI TestClient (or against `--base-url http://127.0.0.1:8000`) to test:
1. POST /api/process-image
2. POST /api/process-video
3. GET /api/export/geojson
4. GET /api/export/csv
5. POST /api/run-agents (if GEMINI_API_KEY is set)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _find_ultralytics_assets() -> list[Path]:
    """Locate bundled ultralytics sample images (e.g. bus.jpg, zidane.jpg) if installed."""
    try:
        import ultralytics

        assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
        if assets_dir.is_dir():
            return [p for p in assets_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}]
    except Exception:
        pass
    return []


def _render_disaster_scene(
    frame_idx: int,
    total_frames: int,
    width: int = 1280,
    height: int = 720,
    photo_patch: np.ndarray | None = None,
    zone_label: str = "CHENNAI",
    navic_lat: float = 13.0827,
    navic_lon: float = 80.2707,
    navic_altitude_m: float = 120.0,
) -> np.ndarray:
    """Render a synthetic Chennai aerial/oblique flood & infrastructure disaster frame."""
    # Base wet terrain / mud / pavement
    canvas = np.full((height, width, 3), (68, 86, 98), dtype=np.uint8)

    # Floodwater zone across bottom ~42% of frame with subtle wave ripples
    water_top = int(height * 0.58)
    cv2.rectangle(canvas, (0, water_top), (width, height), (96, 74, 34), -1)
    for row in range(water_top + 12, height, 22):
        offset = (frame_idx * 6 + row) % 40
        for col in range(offset, width, 85):
            cv2.line(canvas, (col, row), (col + 36, row + 2), (122, 102, 62), 2)

    # Elevated road corridor across middle
    road_top, road_bot = int(height * 0.36), int(height * 0.54)
    cv2.rectangle(canvas, (0, road_top), (width, road_bot), (78, 80, 84), -1)
    cv2.line(canvas, (0, road_top + 4), (width, road_top + 4), (170, 175, 180), 2)
    cv2.line(canvas, (0, road_bot - 4), (width, road_bot - 4), (170, 175, 180), 2)
    dash_shift = (frame_idx * 5) % 80
    for x in range(-dash_shift, width, 80):
        cv2.line(
            canvas,
            (x, (road_top + road_bot) // 2),
            (x + 42, (road_top + road_bot) // 2),
            (195, 220, 235),
            3,
        )

    # Slight UAV pan simulation across frames
    pan_x = int((frame_idx - total_frames / 2.0) * 2.5)

    # Rectangular building rooftops in upper sector (detected as 'structure')
    buildings = [
        (70 + pan_x, 45, 260 + pan_x, 195, (205, 208, 212)),
        (330 + pan_x, 55, 515 + pan_x, 210, (182, 190, 200)),
        (910 + pan_x, 42, 1140 + pan_x, 205, (212, 204, 196)),
    ]
    for x1, y1, x2, y2, fill in buildings:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (32, 36, 40), 3)
        # Rooftop HVAC / skylight detail
        cv2.rectangle(
            canvas,
            (x1 + 25, y1 + 25),
            (x1 + 65, y1 + 60),
            (130, 136, 142),
            -1,
        )

    # Embed real photographic scene patch on the road/bridge (triggers real YOLOv8n vehicle/person boxes)
    if photo_patch is not None:
        ph, pw = photo_patch.shape[:2]
        px = max(10, min(width - pw - 10, 560 + pan_x))
        py = max(10, min(height - ph - 10, 150))
        canvas[py : py + ph, px : px + pw] = photo_patch
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (50, 55, 60), 2)

    # Moving rescue boat in floodwater
    boat_x = 180 + int(frame_idx * 9)
    boat_y = water_top + 115
    hull = np.array(
        [
            [boat_x, boat_y],
            [boat_x + 95, boat_y],
            [boat_x + 125, boat_y + 22],
            [boat_x + 95, boat_y + 42],
            [boat_x, boat_y + 42],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [hull], (235, 235, 240))
    cv2.polylines(canvas, [hull], True, (30, 50, 180), 3)
    # Wake behind boat
    cv2.line(
        canvas,
        (max(0, boat_x - 60), boat_y + 12),
        (boat_x, boat_y + 18),
        (175, 195, 210),
        2,
    )
    cv2.line(
        canvas,
        (max(0, boat_x - 60), boat_y + 30),
        (boat_x, boat_y + 24),
        (175, 195, 210),
        2,
    )

    # Telemetry overlay strip at bottom-left (ISRO NavIC IRNSS L5/S-Band)
    cv2.putText(
        canvas,
        (
            f"ISRO NavIC (IRNSS L5/S-Band) | {zone_label} | "
            f"{navic_lat:.4f}N {navic_lon:.4f}E | ALT {int(navic_altitude_m)}m | PITCH -85 deg | F{frame_idx:03d}"
        ),
        (24, height - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def generate_samples(
    num_frames: int = 30,
    fps: float = 15.0,
    zone_id: str = "chennai_citywide",
) -> tuple[Path, Path, dict]:
    """Create sample Chennai disaster image and .mp4 drone video under samples/."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from backend.georef import get_chennai_zone

    zone = get_chennai_zone(zone_id)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if zone_id == "chennai_citywide" else f"_{zone_id}"
    image_path = SAMPLES_DIR / f"disaster_sample{suffix}.png"
    video_path = SAMPLES_DIR / f"disaster_drone_sample{suffix}.mp4"

    photo_patch: np.ndarray | None = None
    assets = _find_ultralytics_assets()
    bus_asset = next((p for p in assets if "bus" in p.name.lower()), assets[0] if assets else None)
    if bus_asset is not None:
        img = cv2.imread(str(bus_asset))
        if img is not None:
            photo_patch = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)

    width, height = 1280, 720
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {video_path}")

    try:
        for idx in range(num_frames):
            frame = _render_disaster_scene(
                frame_idx=idx,
                total_frames=num_frames,
                width=width,
                height=height,
                photo_patch=photo_patch,
                zone_label=zone["sector"].upper(),
                navic_lat=zone["navic_lat"],
                navic_lon=zone["navic_lon"],
                navic_altitude_m=zone["navic_altitude_m"],
            )
            if idx == num_frames // 2:
                cv2.imwrite(str(image_path), frame)
            writer.write(frame)
    finally:
        writer.release()

    return image_path, video_path, zone


def run_end_to_end(image_path: Path, video_path: Path, zone: dict) -> None:
    """Run the full Chennai + ISRO NavIC backend pipeline in-process using FastAPI TestClient."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)

    print("\n[0/5] Checking /api/zones and /api/infrastructure ...")
    r_zones = client.get("/api/zones")
    r_zones.raise_for_status()
    r_infra = client.get("/api/infrastructure", params={"zone_id": zone["zone_id"]})
    r_infra.raise_for_status()
    infra = r_infra.json()
    print(
        f"  Chennai Zones={len(r_zones.json()['zones'])}, Hospitals={len(infra['hospitals'])}, "
        f"NDRF/GCC Relief Camps={len(infra['relief_camps'])}, Flood Polygons={len(infra['flood_polygons'])}"
    )

    navic_form = {
        "navic_lat": str(zone["navic_lat"]),
        "navic_lon": str(zone["navic_lon"]),
        "navic_altitude_m": str(zone["navic_altitude_m"]),
        "navic_constellation": zone["navic_constellation"],
        "zone_id": zone["zone_id"],
        "pitch_deg": "-85.0",
        "yaw_deg": "10.0",
    }

    print("\n[1/5] Testing POST /api/process-image ...")
    with image_path.open("rb") as f:
        r_img = client.post(
            "/api/process-image",
            files={"file": (image_path.name, f, "image/png")},
            data=navic_form,
        )
    r_img.raise_for_status()
    img_json = r_img.json()
    print(
        f"  Image run_id={img_json['run_id']}, detections={len(img_json['detections'])}, "
        f"counts={img_json['class_counts']}, MPE={img_json['georef_audit']['mpe_m']}m, "
        f"NavIC={img_json['telemetry']['navic_constellation']}, "
        f"FPS={img_json['latency_metrics']['measured_fps']}"
    )

    print("\n[2/5] Testing POST /api/process-video ...")
    with video_path.open("rb") as f:
        r_vid = client.post(
            "/api/process-video",
            files={"file": (video_path.name, f, "video/mp4")},
            data=navic_form,
        )
    r_vid.raise_for_status()
    vid_json = r_vid.json()
    print(
        f"  Video run_id={vid_json['run_id']}, frames={vid_json['frames_processed']}, "
        f"detections={len(vid_json['detections'])}, counts={vid_json['class_counts']}, "
        f"ms/frame={vid_json['latency_metrics']['ms_per_frame']}, "
        f"FPS={vid_json['latency_metrics']['measured_fps']}, "
        f"MPE={vid_json['georef_audit']['mpe_m']}m (<=5m NavIC: {vid_json['georef_audit']['within_navic_5m_threshold']})"
    )
    if vid_json["latency_metrics"].get("onnx_benchmark"):
        print(f"  ONNX Benchmark: {json.dumps(vid_json['latency_metrics']['onnx_benchmark'])}")

    print("\n[3/5] Testing GET /api/export/geojson ...")
    r_geo = client.get("/api/export/geojson")
    r_geo.raise_for_status()
    geo_obj = r_geo.json()
    print(
        f"  GeoJSON features={len(geo_obj['features'])}, "
        f"constellation={geo_obj['metadata'].get('navic_constellation')}"
    )

    print("\n[4/5] Testing GET /api/export/csv ...")
    r_csv = client.get("/api/export/csv")
    r_csv.raise_for_status()
    lines = r_csv.text.strip().splitlines()
    print(f"  CSV lines (incl. header)={len(lines)}")

    print("\n[5/5] Testing POST /api/run-agents ...")
    if os.getenv("GEMINI_API_KEY"):
        r_agents = client.post("/api/run-agents", json={"zone_id": zone["zone_id"]})
        r_agents.raise_for_status()
        ag = r_agents.json()
        print(
            f"  5-Agent Pipeline succeeded in {ag['total_latency_ms']} ms using {ag['model_used']} "
            f"({ag['navic_constellation']})."
        )
    else:
        print("  Skipped live Gemini call because GEMINI_API_KEY is not set.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Chennai ISRO NavIC sample disaster image & video and optionally run E2E backend test."
    )
    parser.add_argument("--frames", type=int, default=30, help="Number of video frames.")
    parser.add_argument("--fps", type=float, default=15.0, help="Sample video FPS.")
    parser.add_argument(
        "--zone",
        type=str,
        default="chennai_citywide",
        help="Chennai disaster zone preset (chennai_citywide, north_chennai, central_chennai, south_chennai, west_chennai).",
    )
    parser.add_argument(
        "--run-e2e",
        action="store_true",
        help="Run end-to-end backend test against generated samples.",
    )
    args = parser.parse_args()

    img_path, vid_path, zone = generate_samples(
        num_frames=args.frames, fps=args.fps, zone_id=args.zone
    )
    print(f"Generated sample image ({zone['zone_name']}): {img_path}")
    print(f"Generated sample video ({zone['zone_name']}): {vid_path}")

    if args.run_e2e:
        run_end_to_end(img_path, vid_path, zone)


if __name__ == "__main__":
    main()

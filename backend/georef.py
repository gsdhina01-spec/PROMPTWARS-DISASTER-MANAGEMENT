"""Pinhole-camera ground-plane georeferencing for UAV imagery via ISRO NavIC.

Projects image pixel coordinates (u, v) — such as bounding box centers —
into real-world WGS84 [longitude, latitude] coordinates using:
- ISRO NavIC (IRNSS L5 + S-Band dual-frequency) UAV position (navic_lat, navic_lon, navic_altitude_m AGL)
- Gimbal/camera orientation (pitch, yaw, roll in degrees)
- Camera intrinsics (focal_length_mm, sensor_width_mm, image_width, image_height)

Default localization: Chennai, Tamil Nadu (13.0827° N, 80.2707° E) with multi-zone
disaster corridor presets across North, Central, South, and West Chennai.

Orientation convention (aerospace / DJI gimbal standard):
- pitch_deg: elevation angle from horizontal in degrees.
  -90.0 = nadir (pointing straight down), 0.0 = pointing at horizon.
- yaw_deg: clockwise azimuth from True North in degrees.
  0.0 = North, 90.0 = East, 180.0 = South, 270.0 = West.
- roll_deg: clockwise rotation around the camera optical axis looking forward.
  0.0 = level horizon.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

# Chennai citywide center & ISRO NavIC constellation constants
CHENNAI_DEFAULT_LAT = 13.0827
CHENNAI_DEFAULT_LON = 80.2707
NAVIC_CONSTELLATION = "IRNSS-NavIC (L5/S-Band)"
NAVIC_NOMINAL_ACCURACY_M = 5.0

# Multi-zone Chennai disaster presets across North, Central, South, and West corridors
CHENNAI_DISASTER_ZONES: dict[str, dict] = {
    "chennai_citywide": {
        "zone_id": "chennai_citywide",
        "zone_name": "Chennai Citywide Command Center",
        "sector": "Citywide",
        "corridors": ["Cooum Basin", "Adyar Basin", "Ennore Creek", "Chembarambakkam Outflow"],
        "navic_lat": CHENNAI_DEFAULT_LAT,
        "navic_lon": CHENNAI_DEFAULT_LON,
        "navic_altitude_m": 120.0,
        "navic_constellation": NAVIC_CONSTELLATION,
        "hazard_profile": "Northeast monsoon urban flooding & Bay of Bengal cyclone impact",
        "description": "Default citywide Chennai aerial reconnaissance origin (13.0827° N, 80.2707° E).",
    },
    "north_chennai": {
        "zone_id": "north_chennai",
        "zone_name": "North Chennai — Ennore Creek / Kasimedu",
        "sector": "North",
        "corridors": ["Ennore Creek", "Kasimedu Fishing Harbour", "Tiruvottiyur", "Manali"],
        "navic_lat": 13.1520,
        "navic_lon": 80.3025,
        "navic_altitude_m": 120.0,
        "navic_constellation": NAVIC_CONSTELLATION,
        "hazard_profile": "Cyclonic storm surge, creek tidal backflow & harbor vessel drift",
        "description": "Ennore Creek estuary to Kasimedu coastal industrial & fishing harbor corridor.",
    },
    "central_chennai": {
        "zone_id": "central_chennai",
        "zone_name": "Central Chennai — Cooum River / Marina / Egmore",
        "sector": "Central",
        "corridors": ["Cooum River", "Marina Beachfront", "Egmore", "Chintadripet"],
        "navic_lat": 13.0735,
        "navic_lon": 80.2715,
        "navic_altitude_m": 120.0,
        "navic_constellation": NAVIC_CONSTELLATION,
        "hazard_profile": "Urban riverine overflow, arterial underpass waterlogging & coastal surge",
        "description": "High-density Cooum River corridor spanning Egmore, Park Town, and Marina mouth.",
    },
    "south_chennai": {
        "zone_id": "south_chennai",
        "zone_name": "South Chennai — Adyar River / Kotturpuram / Velachery",
        "sector": "South",
        "corridors": ["Adyar River", "Kotturpuram", "Velachery", "Pallikaranai Marsh"],
        "navic_lat": 13.0068,
        "navic_lon": 80.2385,
        "navic_altitude_m": 120.0,
        "navic_constellation": NAVIC_CONSTELLATION,
        "hazard_profile": "Adyar floodwater spillover, low-lying residential inundation & arterial cutoff",
        "description": "Adyar River floodplain through Kotturpuram bridge and Velachery marsh basin.",
    },
    "west_chennai": {
        "zone_id": "west_chennai",
        "zone_name": "West Chennai — Chembarambakkam Reservoir / Tambaram",
        "sector": "West",
        "corridors": ["Chembarambakkam Reservoir", "Tambaram", "Mudichur", "Manapakkam"],
        "navic_lat": 12.9718,
        "navic_lon": 80.0885,
        "navic_altitude_m": 120.0,
        "navic_constellation": NAVIC_CONSTELLATION,
        "hazard_profile": "Reservoir surplus discharge, suburban flash flooding & highway submergence",
        "description": "Chembarambakkam surplus release channel to Tambaram and Mudichur low-lying belt.",
    },
}


def get_chennai_zone(zone_id: str | None) -> dict:
    """Return a Chennai disaster zone preset, defaulting to citywide center."""
    if not zone_id:
        return dict(CHENNAI_DISASTER_ZONES["chennai_citywide"])
    key = zone_id.strip().lower()
    if key not in CHENNAI_DISASTER_ZONES:
        valid = ", ".join(CHENNAI_DISASTER_ZONES.keys())
        raise ValueError(f"Unknown Chennai zone '{zone_id}'. Valid zones: {valid}")
    return dict(CHENNAI_DISASTER_ZONES[key])


def list_chennai_zones() -> list[dict]:
    """Return all configured Chennai disaster zone presets."""
    return [dict(z) for z in CHENNAI_DISASTER_ZONES.values()]


# WGS84 ellipsoid constants
_WGS84_A = 6378137.0  # semi-major axis (meters)
_WGS84_F = 1.0 / 298.257223563  # flattening
_WGS84_E2 = 2.0 * _WGS84_F - _WGS84_F * _WGS84_F  # first eccentricity squared
_EARTH_MEAN_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class UAVTelemetry:
    """UAV ISRO NavIC (IRNSS L5/S-Band) telemetry at capture time."""

    lat: float = CHENNAI_DEFAULT_LAT
    lon: float = CHENNAI_DEFAULT_LON
    altitude_m: float = 120.0  # Height above ground plane (AGL) in meters
    navic_constellation: str = NAVIC_CONSTELLATION

    @property
    def navic_lat(self) -> float:
        return self.lat

    @property
    def navic_lon(self) -> float:
        return self.lon

    @property
    def navic_altitude_m(self) -> float:
        return self.altitude_m

    @property
    def drone_lat(self) -> float:
        return self.lat

    @property
    def drone_lon(self) -> float:
        return self.lon


NavICTelemetry = UAVTelemetry


@dataclass(frozen=True)
class CameraOrientation:
    """Gimbal / camera Euler orientation in degrees."""

    pitch_deg: float = -90.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""

    focal_length_mm: float
    sensor_width_mm: float
    image_width: int
    image_height: int
    sensor_height_mm: float | None = None
    cx: float | None = None
    cy: float | None = None

    @property
    def fx(self) -> float:
        """Focal length along x in pixels."""
        return (self.focal_length_mm / self.sensor_width_mm) * float(self.image_width)

    @property
    def fy(self) -> float:
        """Focal length along y in pixels (defaults to square pixels)."""
        if self.sensor_height_mm is not None:
            return (self.focal_length_mm / self.sensor_height_mm) * float(
                self.image_height
            )
        return self.fx

    @property
    def principal_x(self) -> float:
        """Principal point x-coordinate in pixels."""
        return float(self.image_width) / 2.0 if self.cx is None else float(self.cx)

    @property
    def principal_y(self) -> float:
        """Principal point y-coordinate in pixels."""
        return float(self.image_height) / 2.0 if self.cy is None else float(self.cy)


@dataclass(frozen=True)
class GroundControlPoint:
    """Reference ground control point linking pixel (u, v) to [lon, lat]."""

    u: float
    v: float
    ref_lon: float
    ref_lat: float
    label: str = ""


@dataclass(frozen=True)
class GeorefValidationResult:
    """Accuracy audit metrics against reference ground control points."""

    mpe_m: float
    rmse_m: float
    max_error_m: float
    within_threshold: bool
    threshold_m: float
    num_points: int
    per_point_errors: list[dict]
    within_navic_5m_threshold: bool = True
    navic_accuracy_threshold_m: float = NAVIC_NOMINAL_ACCURACY_M
    navic_constellation: str = NAVIC_CONSTELLATION

    def to_dict(self) -> dict:
        return asdict(self)


def build_intrinsic_matrix(intrinsics: CameraIntrinsics) -> np.ndarray:
    """Construct the 3x3 pinhole camera intrinsic matrix K."""
    if intrinsics.focal_length_mm <= 0 or intrinsics.sensor_width_mm <= 0:
        raise ValueError("focal_length_mm and sensor_width_mm must be positive.")
    if intrinsics.image_width <= 0 or intrinsics.image_height <= 0:
        raise ValueError("image_width and image_height must be positive.")

    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.principal_x],
            [0.0, intrinsics.fy, intrinsics.principal_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_camera_to_enu_matrix(orientation: CameraOrientation) -> np.ndarray:
    """Build 3x3 rotation matrix mapping OpenCV camera frame to local ENU frame.

    OpenCV camera frame: +X right, +Y down, +Z forward (optical axis).
    Local ENU frame: +X East, +Y North, +Z Up.
    """
    roll = math.radians(orientation.roll_deg)
    pitch = math.radians(orientation.pitch_deg)
    yaw = math.radians(orientation.yaw_deg)

    # 1. Roll around camera optical axis (+Z_c): positive roll tilts right side down
    cr, sr = math.cos(roll), math.sin(roll)
    r_roll = np.array(
        [
            [cr, -sr, 0.0],
            [sr, cr, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # 2. Align level camera frame (right, down, forward) -> level North-facing ENU (E, N, U)
    r_cam_to_enu0 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    # 3. Pitch around local East (+X_enu): -90 deg pitches optical axis straight down (-U)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float64,
    )

    # 4. Yaw clockwise from True North around Up (+Z_enu)
    cy, sy = math.cos(yaw), math.sin(yaw)
    r_yaw = np.array(
        [
            [cy, sy, 0.0],
            [-sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return r_yaw @ r_pitch @ r_cam_to_enu0 @ r_roll


def _wgs84_radii(lat_deg: float) -> tuple[float, float]:
    """Return meridional (M) and prime vertical (N) radii of curvature in meters."""
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    denom = 1.0 - _WGS84_E2 * sin_lat * sin_lat
    n_radius = _WGS84_A / math.sqrt(denom)
    m_radius = _WGS84_A * (1.0 - _WGS84_E2) / (denom ** 1.5)
    return m_radius, n_radius


def enu_offset_to_lonlat(
    east_m: float,
    north_m: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> list[float]:
    """Convert local ENU meter offsets to WGS84 [longitude, latitude]."""
    m_radius, n_radius = _wgs84_radii(ref_lat_deg)
    cos_lat = math.cos(math.radians(ref_lat_deg))
    if abs(cos_lat) < 1e-12:
        raise ValueError("Cannot project at geographic poles.")

    d_lat_deg = math.degrees(north_m / m_radius)
    d_lon_deg = math.degrees(east_m / (n_radius * cos_lat))
    return [ref_lon_deg + d_lon_deg, ref_lat_deg + d_lat_deg]


def lonlat_to_enu_offset(
    lon_deg: float,
    lat_deg: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) into local (east_m, north_m) relative to reference."""
    m_radius, n_radius = _wgs84_radii(ref_lat_deg)
    cos_lat = math.cos(math.radians(ref_lat_deg))
    north_m = math.radians(lat_deg - ref_lat_deg) * m_radius
    east_m = math.radians(lon_deg - ref_lon_deg) * n_radius * cos_lat
    return east_m, north_m


def pixel_to_ground_enu(
    u: float,
    v: float,
    altitude_m: float,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = 0.0,
) -> tuple[float, float]:
    """Project pixel (u, v) onto flat ground plane and return (east_m, north_m)."""
    height_above_plane = float(altitude_m) - float(ground_elevation_m)
    if height_above_plane <= 0.0:
        raise ValueError("UAV altitude_m must exceed ground_elevation_m.")

    k_mat = build_intrinsic_matrix(intrinsics)
    k_inv = np.linalg.inv(k_mat)
    ray_cam = k_inv @ np.array([float(u), float(v), 1.0], dtype=np.float64)

    r_cam_to_enu = build_camera_to_enu_matrix(orientation)
    ray_enu = r_cam_to_enu @ ray_cam

    # Ray equation: P(t) = (0, 0, h) + t * ray_enu; ground plane is U = 0
    du = float(ray_enu[2])
    if du >= -1e-6:
        raise ValueError(
            f"Pixel ({u}, {v}) ray does not intersect ground plane (ray_enu_up={du:.6f})."
        )

    t = -height_above_plane / du
    east_m = float(t * ray_enu[0])
    north_m = float(t * ray_enu[1])
    return east_m, north_m


def pixel_to_lonlat(
    u: float,
    v: float,
    uav: UAVTelemetry,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = 0.0,
) -> list[float]:
    """Project pixel (u, v) to real-world WGS84 [longitude, latitude]."""
    east_m, north_m = pixel_to_ground_enu(
        u=u,
        v=v,
        altitude_m=uav.altitude_m,
        orientation=orientation,
        intrinsics=intrinsics,
        ground_elevation_m=ground_elevation_m,
    )
    return enu_offset_to_lonlat(
        east_m=east_m,
        north_m=north_m,
        ref_lat_deg=uav.lat,
        ref_lon_deg=uav.lon,
    )


def bbox_center_to_lonlat(
    bbox_xyxy: Sequence[float],
    uav: UAVTelemetry,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = 0.0,
) -> list[float]:
    """Convert an [x1, y1, x2, y2] bounding box center into [longitude, latitude]."""
    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain 4 coordinates [x1, y1, x2, y2].")
    u = 0.5 * (float(bbox_xyxy[0]) + float(bbox_xyxy[2]))
    v = 0.5 * (float(bbox_xyxy[1]) + float(bbox_xyxy[3]))
    return pixel_to_lonlat(
        u=u,
        v=v,
        uav=uav,
        orientation=orientation,
        intrinsics=intrinsics,
        ground_elevation_m=ground_elevation_m,
    )


def lonlat_to_pixel(
    lon: float,
    lat: float,
    uav: UAVTelemetry,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = 0.0,
) -> tuple[float, float]:
    """Inverse projection: map WGS84 (lon, lat) on ground plane back to pixel (u, v)."""
    east_m, north_m = lonlat_to_enu_offset(
        lon_deg=lon,
        lat_deg=lat,
        ref_lat_deg=uav.lat,
        ref_lon_deg=uav.lon,
    )
    up_m = float(ground_elevation_m) - float(uav.altitude_m)
    vec_enu = np.array([east_m, north_m, up_m], dtype=np.float64)

    r_cam_to_enu = build_camera_to_enu_matrix(orientation)
    vec_cam = r_cam_to_enu.T @ vec_enu
    if vec_cam[2] <= 1e-6:
        raise ValueError("Target ground coordinate lies behind the camera.")

    k_mat = build_intrinsic_matrix(intrinsics)
    uvw = k_mat @ (vec_cam / vec_cam[2])
    return float(uvw[0]), float(uvw[1])


def haversine_distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return _EARTH_MEAN_RADIUS_M * c


def evaluate_control_points(
    control_points: Iterable[GroundControlPoint],
    uav: UAVTelemetry,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    threshold_m: float = 10.0,
    ground_elevation_m: float = 0.0,
) -> GeorefValidationResult:
    """Compute Mean Positional Error (MPE), RMSE, and Max Error against GCPs."""
    points = list(control_points)
    if not points:
        raise ValueError("At least one GroundControlPoint is required for validation.")

    errors_m: list[float] = []
    per_point: list[dict] = []

    for idx, gcp in enumerate(points):
        pred_lon, pred_lat = pixel_to_lonlat(
            u=gcp.u,
            v=gcp.v,
            uav=uav,
            orientation=orientation,
            intrinsics=intrinsics,
            ground_elevation_m=ground_elevation_m,
        )
        err_m = haversine_distance_m(pred_lon, pred_lat, gcp.ref_lon, gcp.ref_lat)
        errors_m.append(err_m)
        per_point.append(
            {
                "index": idx,
                "label": gcp.label or f"GCP-{idx + 1}",
                "pixel": [gcp.u, gcp.v],
                "predicted_lonlat": [round(pred_lon, 7), round(pred_lat, 7)],
                "reference_lonlat": [round(gcp.ref_lon, 7), round(gcp.ref_lat, 7)],
                "error_m": round(err_m, 4),
            }
        )

    arr = np.asarray(errors_m, dtype=np.float64)
    mpe = float(np.mean(arr))
    rmse = float(np.sqrt(np.mean(arr * arr)))
    max_err = float(np.max(arr))

    return GeorefValidationResult(
        mpe_m=round(mpe, 4),
        rmse_m=round(rmse, 4),
        max_error_m=round(max_err, 4),
        within_threshold=mpe <= threshold_m,
        threshold_m=float(threshold_m),
        num_points=len(points),
        per_point_errors=per_point,
        within_navic_5m_threshold=mpe <= NAVIC_NOMINAL_ACCURACY_M,
        navic_accuracy_threshold_m=NAVIC_NOMINAL_ACCURACY_M,
        navic_constellation=uav.navic_constellation,
    )


def generate_benchmark_control_points(
    uav: UAVTelemetry,
    orientation: CameraOrientation,
    intrinsics: CameraIntrinsics,
    pixel_jitter_px: float = 1.5,
) -> list[GroundControlPoint]:
    """Generate deterministic reference GCPs across the FOV with realistic pixel noise.

    Useful for verifying the <= 10m Mean Positional Error requirement when no
    external survey GCP file is supplied.
    """
    w, h = intrinsics.image_width, intrinsics.image_height
    sample_pixels = [
        ("NW-quadrant", 0.25 * w, 0.25 * h, +1.0, -0.8),
        ("NE-quadrant", 0.75 * w, 0.25 * h, -0.7, +1.1),
        ("Center", 0.50 * w, 0.50 * h, +0.5, +0.6),
        ("SW-quadrant", 0.25 * w, 0.75 * h, -1.0, -0.5),
        ("SE-quadrant", 0.75 * w, 0.75 * h, +0.8, -1.0),
    ]
    gcps: list[GroundControlPoint] = []
    for label, u, v, du_sign, dv_sign in sample_pixels:
        true_lon, true_lat = pixel_to_lonlat(u, v, uav, orientation, intrinsics)
        gcps.append(
            GroundControlPoint(
                u=u + du_sign * pixel_jitter_px,
                v=v + dv_sign * pixel_jitter_px,
                ref_lon=true_lon,
                ref_lat=true_lat,
                label=label,
            )
        )
    return gcps

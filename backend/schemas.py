"""Pydantic schemas for detection, georeferencing, exports, and 5-agent pipeline."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, computed_field, model_validator


class TelemetryConfig(BaseModel):
    """UAV ISRO NavIC (IRNSS L5/S-Band) telemetry, gimbal orientation, and camera intrinsics."""

    navic_lat: float = Field(
        default=13.0827,
        description="ISRO NavIC (IRNSS L5/S-Band) UAV latitude in decimal degrees (Chennai center default)",
    )
    navic_lon: float = Field(
        default=80.2707,
        description="ISRO NavIC (IRNSS L5/S-Band) UAV longitude in decimal degrees (Chennai center default)",
    )
    navic_altitude_m: float = Field(
        default=120.0,
        gt=0.0,
        description="ISRO NavIC UAV altitude AGL in meters",
    )
    navic_constellation: str = Field(
        default="IRNSS-NavIC (L5/S-Band)",
        description="Positioning constellation and dual-frequency signal band",
    )
    zone_id: str | None = Field(
        default=None,
        description="Optional Chennai disaster zone preset identifier",
    )
    pitch_deg: float = Field(
        default=-90.0,
        ge=-90.0,
        le=0.0,
        description="Camera pitch in degrees (-90=nadir, 0=horizon)",
    )
    yaw_deg: float = Field(default=0.0, description="Camera yaw clockwise from North in degrees")
    roll_deg: float = Field(default=0.0, description="Camera roll in degrees")
    focal_length_mm: float = Field(default=12.29, gt=0.0, description="Focal length in mm")
    sensor_width_mm: float = Field(default=17.3, gt=0.0, description="Sensor width in mm")
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_aliases(cls, data: Any) -> Any:
        """Accept legacy uav_lat/uav_lon/altitude_m and drone_lat/drone_lon keys."""
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "navic_lat" not in normalized:
            if "drone_lat" in normalized:
                normalized["navic_lat"] = normalized["drone_lat"]
            elif "uav_lat" in normalized:
                normalized["navic_lat"] = normalized["uav_lat"]
        if "navic_lon" not in normalized:
            if "drone_lon" in normalized:
                normalized["navic_lon"] = normalized["drone_lon"]
            elif "uav_lon" in normalized:
                normalized["navic_lon"] = normalized["uav_lon"]
        if "navic_altitude_m" not in normalized and "altitude_m" in normalized:
            normalized["navic_altitude_m"] = normalized["altitude_m"]
        return normalized

    @computed_field
    @property
    def drone_lat(self) -> float:
        """Backward-compatible alias for navic_lat."""
        return self.navic_lat

    @computed_field
    @property
    def drone_lon(self) -> float:
        """Backward-compatible alias for navic_lon."""
        return self.navic_lon

    @property
    def uav_lat(self) -> float:
        """Backward-compatible Python attribute alias for navic_lat."""
        return self.navic_lat

    @property
    def uav_lon(self) -> float:
        """Backward-compatible Python attribute alias for navic_lon."""
        return self.navic_lon

    @property
    def altitude_m(self) -> float:
        """Backward-compatible Python attribute alias for navic_altitude_m."""
        return self.navic_altitude_m


class ControlPointInput(BaseModel):
    """Optional reference ground control point for MPE validation."""

    u: float
    v: float
    ref_lon: float
    ref_lat: float
    label: str = ""


class DetectionRecord(BaseModel):
    """Single georeferenced object detection."""

    detection_id: str
    frame_index: int
    timestamp_sec: float
    timestamp_iso: str
    object_class: Literal["person", "vehicle", "boat", "structure"]
    raw_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    center_px: list[float] = Field(min_length=2, max_length=2, description="[u, v]")
    coordinates: list[float] = Field(
        min_length=2, max_length=2, description="[longitude, latitude]"
    )
    detection_source: str = "yolov8n"


class ONNXBenchmarkResult(BaseModel):
    """Comparison between PyTorch yolov8n.pt and exported ONNX Runtime inference."""

    onnx_model_path: str
    onnx_exported: bool
    pytorch_ms_per_frame: float
    pytorch_fps: float
    onnx_ms_per_frame: float
    onnx_fps: float
    speedup_ratio: float
    onnx_detections_count: int


class LatencyMetrics(BaseModel):
    """Measured inference and annotation latency metrics."""

    total_processing_ms: float
    total_inference_ms: float
    ms_per_frame: float
    measured_fps: float
    onnx_benchmark: ONNXBenchmarkResult | None = None


class GeorefAuditMetrics(BaseModel):
    """Positional error audit against reference ground control points."""

    mpe_m: float
    rmse_m: float
    max_error_m: float
    within_threshold: bool
    threshold_m: float = 10.0
    within_navic_5m_threshold: bool = True
    navic_accuracy_threshold_m: float = 5.0
    navic_constellation: str = "IRNSS-NavIC (L5/S-Band)"
    num_points: int
    per_point_errors: list[dict]


class ChennaiZonePreset(BaseModel):
    """Pre-configured Chennai disaster corridor / sector preset with NavIC coordinates."""

    zone_id: str
    zone_name: str
    sector: Literal["Citywide", "North", "Central", "South", "West"]
    corridors: list[str]
    navic_lat: float
    navic_lon: float
    navic_altitude_m: float = 120.0
    navic_constellation: str = "IRNSS-NavIC (L5/S-Band)"
    hazard_profile: str
    description: str

    @computed_field
    @property
    def drone_lat(self) -> float:
        return self.navic_lat

    @computed_field
    @property
    def drone_lon(self) -> float:
        return self.navic_lon


class ProcessMediaResponse(BaseModel):
    """Response payload for POST /api/process-video and POST /api/process-image."""

    run_id: str
    media_type: Literal["video", "image"]
    input_filename: str
    output_path: str
    output_filename: str
    image_width: int
    image_height: int
    frames_processed: int
    source_fps: float | None = None
    created_at_iso: str
    telemetry: TelemetryConfig
    latency_metrics: LatencyMetrics
    georef_audit: GeorefAuditMetrics
    class_counts: dict[str, int]
    detections: list[DetectionRecord]


class HospitalInfo(BaseModel):
    """Chennai hospital / medical facility reference data."""

    name: str
    lon: float
    lat: float
    zone: str = "Central Chennai"
    capacity_beds: int = 100
    trauma_level: str = "Level II"
    status: str = "operational"
    distance_km: float | None = None


class ReliefCampInfo(BaseModel):
    """Greater Chennai Corporation (GCC) / NDRF flood relief shelter."""

    name: str
    lon: float
    lat: float
    zone: str
    operator: str = "Greater Chennai Corporation / NDRF"
    capacity_persons: int = 500
    status: str = "active"
    distance_km: float | None = None


class FloodPolygonInfo(BaseModel):
    """Chennai river/reservoir/coastal flood inundation polygon (GeoJSON-compatible)."""

    polygon_id: str
    name: str
    zone: str
    water_body: str
    severity: Literal["MODERATE", "HIGH", "CRITICAL"] = "HIGH"
    estimated_depth_m: float = 1.2
    coordinates: list[list[list[float]]]


class RoadInfo(BaseModel):
    """Chennai arterial / bypass road corridor reference data."""

    name: str
    start_lonlat: list[float] = Field(min_length=2, max_length=2)
    end_lonlat: list[float] = Field(min_length=2, max_length=2)
    zone: str = "Chennai"
    road_type: str = "arterial"
    reported_condition: str = "passable"


class RunAgentsRequest(BaseModel):
    """Optional overrides for POST /api/run-agents (defaults to latest detection run)."""

    run_id: str | None = None
    zone_id: str | None = None
    disaster_context: str = (
        "Chennai, Tamil Nadu northeast monsoon urban flood and Bay of Bengal cyclone "
        "corridor aerial reconnaissance using ISRO NavIC (IRNSS L5 + S-Band) telemetry."
    )
    detections: list[DetectionRecord] | None = None
    georef_audit: GeorefAuditMetrics | None = None
    telemetry: TelemetryConfig | None = None
    hospitals: list[HospitalInfo] | None = None
    roads: list[RoadInfo] | None = None
    relief_camps: list[ReliefCampInfo] | None = None
    flood_polygons: list[FloodPolygonInfo] | None = None


# --- 5-Agent Structured Output Models ---


class ClassCountItem(BaseModel):
    object_class: str
    count: int


class HotspotCluster(BaseModel):
    cluster_id: str
    description: str
    center_lonlat: list[float]
    dominant_classes: list[str]
    estimated_entity_count: int


class Agent1VisionSummary(BaseModel):
    executive_summary: str
    disaster_type_hypothesis: str
    detected_entity_breakdown: list[ClassCountItem]
    critical_hotspots: list[HotspotCluster]
    multi_source_context_notes: list[str]


class SectorSeverity(BaseModel):
    sector_name: str
    severity_score: float = Field(ge=0.0, le=100.0)
    life_safety_risk: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    infrastructure_impact: str
    rationale: str


class Agent2DamageSeverity(BaseModel):
    overall_severity_score: float = Field(ge=0.0, le=100.0)
    severity_tier: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    sector_scores: list[SectorSeverity]
    immediate_life_safety_flags: list[str]


class Agent3GeorefAudit(BaseModel):
    mean_positional_error_m: float
    rmse_m: float
    max_error_m: float
    passes_10m_threshold: bool
    passes_navic_5m_threshold: bool = True
    navic_constellation: str = "IRNSS-NavIC (L5/S-Band)"
    confidence_rating: Literal["HIGH", "MEDIUM", "LOW"]
    systematic_bias_observations: list[str]
    calibration_recommendations: list[str]


class HospitalAccess(BaseModel):
    hospital_name: str
    approximate_distance_km: float
    operational_status: str
    recommended_access_corridor: str
    bottlenecks: list[str]


class RoadSegmentAssessment(BaseModel):
    road_name: str
    accessibility_status: Literal["CLEAR", "RESTRICTED", "BLOCKED", "UNKNOWN"]
    nearest_hazard_distance_m: float
    routing_notes: str


class StagingZone(BaseModel):
    zone_name: str
    lonlat: list[float]
    rationale: str


class Agent4SpatialRouting(BaseModel):
    accessible_hospitals: list[HospitalAccess]
    road_network_status: list[RoadSegmentAssessment]
    staging_zones: list[StagingZone]
    evacuation_constraints: list[str]


class ResourceAllocation(BaseModel):
    unit_type: str
    quantity: int
    target_coordinates: list[float]
    target_sector: str
    assigned_hospital_or_base: str
    justification: str
    estimated_eta_min: float = Field(
        default=15.0,
        validation_alias=AliasChoices("estimated_eta_min", "expected_eta_min"),
    )


class Agent5DeploymentPlan(BaseModel):
    mission_priority_order: list[str]
    resource_allocations: list[ResourceAllocation]
    explainability_trace: list[str]
    human_in_the_loop_warnings: list[str]


class FiveAgentPipelineResponse(BaseModel):
    run_id: str
    model_used: str
    model_note: str
    navic_constellation: str = "IRNSS-NavIC (L5/S-Band)"
    total_latency_ms: float
    interaction_ids: list[str]
    agent_1_vision_summary: Agent1VisionSummary
    agent_2_damage_severity: Agent2DamageSeverity
    agent_3_georef_audit: Agent3GeorefAudit
    agent_4_spatial_routing: Agent4SpatialRouting
    agent_5_deployment_plan: Agent5DeploymentPlan

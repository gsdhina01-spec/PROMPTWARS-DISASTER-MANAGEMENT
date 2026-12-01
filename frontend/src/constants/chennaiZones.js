export const CHENNAI_CENTER = [13.0827, 80.2707];
export const NAVIC_CONSTELLATION = "IRNSS-NavIC (L5/S-Band)";
export const ISRO_MPE_THRESHOLD_M = 10.0;
export const NAVIC_DUAL_BAND_TARGET_M = 5.0;

export const CHENNAI_ZONES = [
  {
    zone_id: "chennai_citywide",
    label: "All Chennai (Citywide)",
    zone_name: "Chennai Citywide Command Center",
    sector: "Citywide",
    navic_lat: 13.0827,
    navic_lon: 80.2707,
    navic_altitude_m: 120.0,
    hazard_profile: "Northeast monsoon urban flooding & Bay of Bengal cyclone impact",
  },
  {
    zone_id: "north_chennai",
    label: "North — Ennore / Kasimedu",
    zone_name: "North Chennai — Ennore Creek / Kasimedu",
    sector: "North",
    navic_lat: 13.152,
    navic_lon: 80.3025,
    navic_altitude_m: 120.0,
    hazard_profile: "Cyclonic storm surge, creek tidal backflow & harbor vessel drift",
  },
  {
    zone_id: "central_chennai",
    label: "Central — Cooum / Marina",
    zone_name: "Central Chennai — Cooum River / Marina / Egmore",
    sector: "Central",
    navic_lat: 13.0735,
    navic_lon: 80.2715,
    navic_altitude_m: 120.0,
    hazard_profile: "Urban riverine overflow, arterial underpass waterlogging & coastal surge",
  },
  {
    zone_id: "south_chennai",
    label: "South — Adyar / Kotturpuram / Velachery",
    zone_name: "South Chennai — Adyar River / Kotturpuram / Velachery",
    sector: "South",
    navic_lat: 13.0068,
    navic_lon: 80.2385,
    navic_altitude_m: 120.0,
    hazard_profile: "Adyar floodwater spillover, low-lying residential inundation & arterial cutoff",
  },
  {
    zone_id: "west_chennai",
    label: "West — Chembarambakkam / Tambaram",
    zone_name: "West Chennai — Chembarambakkam Reservoir / Tambaram",
    sector: "West",
    navic_lat: 12.9718,
    navic_lon: 80.0885,
    navic_altitude_m: 120.0,
    hazard_profile: "Reservoir surplus discharge, suburban flash flooding & highway submergence",
  },
];

export function validateNavicTelemetry(values) {
  const errors = {};
  const lat = Number(values.navic_lat);
  const lon = Number(values.navic_lon);
  const alt = Number(values.navic_altitude_m);
  const pitch = Number(values.pitch_deg);
  const yaw = Number(values.yaw_deg);
  const focal = Number(values.focal_length_mm);

  if (Number.isNaN(lat) || lat < 12.7 || lat > 13.4) {
    errors.navic_lat = "NavIC Latitude must be within Chennai corridor (12.70° N – 13.40° N).";
  }
  if (Number.isNaN(lon) || lon < 79.9 || lon > 80.45) {
    errors.navic_lon = "NavIC Longitude must be within Chennai corridor (79.90° E – 80.45° E).";
  }
  if (Number.isNaN(alt) || alt <= 0 || alt > 1500) {
    errors.navic_altitude_m = "Altitude AGL must be between 1m and 1500m.";
  }
  if (Number.isNaN(pitch) || pitch < -90 || pitch > 0) {
    errors.pitch_deg = "Pitch must be between -90° (nadir) and 0° (horizon).";
  }
  if (Number.isNaN(yaw) || yaw < -360 || yaw > 360) {
    errors.yaw_deg = "Yaw must be between -360° and 360°.";
  }
  if (Number.isNaN(focal) || focal <= 0 || focal > 200) {
    errors.focal_length_mm = "Focal length must be between 0.1 mm and 200 mm.";
  }

  return errors;
}

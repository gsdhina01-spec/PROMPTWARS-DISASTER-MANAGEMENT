import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import {
  CHENNAI_CENTER,
  CHENNAI_ZONES,
  NAVIC_CONSTELLATION,
  validateNavicTelemetry,
} from "../constants/chennaiZones";

// Mock Leaflet so jsdom does not require canvas/SVG layout
vi.mock("leaflet", () => {
  const layerMock = () => ({
    addTo: vi.fn().mockReturnThis(),
    clearLayers: vi.fn(),
    bindPopup: vi.fn().mockReturnThis(),
  });
  const mapMock = () => ({
    setView: vi.fn(),
    remove: vi.fn(),
  });
  return {
    default: {
      map: vi.fn(mapMock),
      tileLayer: vi.fn(() => ({ addTo: vi.fn() })),
      layerGroup: vi.fn(layerMock),
      polygon: vi.fn(layerMock),
      polyline: vi.fn(layerMock),
      circleMarker: vi.fn(layerMock),
    },
  };
});

import App from "../App";

describe("Chennai NavIC Constants & Validation", () => {
  it("defaults to Chennai center (13.0827, 80.2707) and ISRO NavIC constellation", () => {
    expect(CHENNAI_CENTER).toEqual([13.0827, 80.2707]);
    expect(NAVIC_CONSTELLATION).toBe("IRNSS-NavIC (L5/S-Band)");
    expect(CHENNAI_ZONES.map((z) => z.zone_id)).toEqual([
      "chennai_citywide",
      "north_chennai",
      "central_chennai",
      "south_chennai",
      "west_chennai",
    ]);
  });

  it("validates ISRO NavIC telemetry bounds for Chennai", () => {
    const valid = validateNavicTelemetry({
      navic_lat: 13.0827,
      navic_lon: 80.2707,
      navic_altitude_m: 120,
      pitch_deg: -85,
      yaw_deg: 10,
      focal_length_mm: 12.29,
    });
    expect(Object.keys(valid)).toHaveLength(0);

    const invalid = validateNavicTelemetry({
      navic_lat: 29.76,
      navic_lon: -95.36,
      navic_altitude_m: -5,
      pitch_deg: 15,
      yaw_deg: 10,
      focal_length_mm: 0,
    });
    expect(invalid.navic_lat).toBeDefined();
    expect(invalid.navic_lon).toBeDefined();
    expect(invalid.navic_altitude_m).toBeDefined();
    expect(invalid.pitch_deg).toBeDefined();
    expect(invalid.focal_length_mm).toBeDefined();
  });
});

describe("Chennai Disaster Command App", () => {
  beforeEach(() => {
    global.fetch = vi.fn((url) => {
      if (String(url).includes("/api/health")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              status: "ok",
              localization: "Chennai, Tamil Nadu, India",
              navic_constellation: "IRNSS-NavIC (L5/S-Band)",
            }),
        });
      }
      if (String(url).includes("/api/infrastructure")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              hospitals: [
                {
                  name: "Rajiv Gandhi Government General Hospital",
                  lat: 13.0815,
                  lon: 80.2772,
                  zone: "Central Chennai",
                  trauma_level: "Level I",
                  capacity_beds: 2700,
                  status: "operational",
                },
              ],
              relief_camps: [
                {
                  name: "GCC / NDRF Flood Relief Shelter - Egmore / Ripon Command",
                  lat: 13.0785,
                  lon: 80.265,
                  zone: "Central Chennai",
                  capacity_persons: 1100,
                  status: "active",
                },
              ],
              flood_polygons: [],
              roads: [],
            }),
        });
      }
      if (String(url).includes("/api/latest-run")) {
        return Promise.resolve({ ok: false, status: 404 });
      }
      return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
    });
  });

  it("renders semantic landmarks, ISRO NavIC Lock badge without GPS/GPRS, and export links", async () => {
    render(<App />);

    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(
      screen.getByRole("navigation", { name: /Primary disaster command navigation/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("main")).toBeInTheDocument();

    expect(screen.getAllByText(/ISRO NavIC/i).length).toBeGreaterThan(0);
    expect(screen.queryByText(/\bGPS\b/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/\bGPRS\b/i)).not.toBeInTheDocument();

    const geoLink = screen.getByRole("link", { name: /Download GeoJSON/i });
    const csvLink = screen.getByRole("link", { name: /Download CSV/i });
    expect(geoLink).toHaveAttribute("href", expect.stringContaining("/api/export/geojson"));
    expect(csvLink).toHaveAttribute("href", expect.stringContaining("/api/export/csv"));

    await waitFor(() => {
      expect(screen.getByText(/API Online/i)).toBeInTheDocument();
    });
  });

  it("updates NavIC coordinates when switching Chennai disaster corridor", () => {
    render(<App />);

    const select = screen.getByLabelText(/Select Chennai disaster corridor/i);
    fireEvent.change(select, { target: { value: "north_chennai" } });

    const latInput = screen.getByLabelText(/ISRO NavIC Latitude/i);
    const lonInput = screen.getByLabelText(/ISRO NavIC Longitude/i);
    expect(Number(latInput.value)).toBeCloseTo(13.152, 3);
    expect(Number(lonInput.value)).toBeCloseTo(80.3025, 3);
  });
});

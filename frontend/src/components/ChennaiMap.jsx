import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import { Map as MapIcon, Satellite, ShieldCheck, Layers } from "lucide-react";
import {
  CHENNAI_CENTER,
  ISRO_MPE_THRESHOLD_M,
  NAVIC_CONSTELLATION,
} from "../constants/chennaiZones";

const CLASS_COLORS = {
  person: "#f97316",
  vehicle: "#38bdf8",
  boat: "#facc15",
  structure: "#34d399",
};

const SEVERITY_COLORS = {
  CRITICAL: "#ef4444",
  HIGH: "#f97316",
  MODERATE: "#eab308",
};

export default function ChennaiMap({
  infrastructure,
  latestRun,
  activeZone,
  agentResult,
}) {
  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const layersRef = useRef({
    polygons: null,
    routes: null,
    infrastructure: null,
    detections: null,
  });

  const [showPolygons, setShowPolygons] = useState(true);
  const [showInfra, setShowInfra] = useState(true);
  const [showRoutes, setShowRoutes] = useState(true);
  const [showDetections, setShowDetections] = useState(true);

  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;

    const map = L.map(mapContainerRef.current, {
      center: CHENNAI_CENTER,
      zoom: 12,
      zoomControl: true,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors | ISRO NavIC Chennai GIS",
      maxZoom: 19,
    }).addTo(map);

    layersRef.current.polygons = L.layerGroup().addTo(map);
    layersRef.current.routes = L.layerGroup().addTo(map);
    layersRef.current.infrastructure = L.layerGroup().addTo(map);
    layersRef.current.detections = L.layerGroup().addTo(map);

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Re-center map when active Chennai zone changes
  useEffect(() => {
    if (!mapRef.current || !activeZone) return;
    const zoom = activeZone.zone_id === "chennai_citywide" ? 12 : 13;
    mapRef.current.setView([activeZone.navic_lat, activeZone.navic_lon], zoom, {
      animate: true,
    });
  }, [activeZone]);

  // Render flood polygons, roads/rescue routes, hospitals, relief camps, and detections
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const { polygons, routes, infrastructure: infraLayer, detections } = layersRef.current;
    polygons.clearLayers();
    routes.clearLayers();
    infraLayer.clearLayers();
    detections.clearLayers();

    if (showPolygons && infrastructure?.flood_polygons) {
      for (const fp of infrastructure.flood_polygons) {
        const ring = fp.coordinates?.[0] || [];
        const latLngs = ring.map(([lon, lat]) => [lat, lon]);
        const color = SEVERITY_COLORS[fp.severity] || "#f97316";
        L.polygon(latLngs, {
          color,
          fillColor: color,
          fillOpacity: 0.24,
          weight: 2,
        })
          .bindPopup(
            `<strong>${fp.name}</strong><br/>Zone: ${fp.zone}<br/>Severity: ${fp.severity} (~${fp.estimated_depth_m}m)`
          )
          .addTo(polygons);
      }
    }

    if (showRoutes && infrastructure?.roads) {
      for (const road of infrastructure.roads) {
        const start = [road.start_lonlat[1], road.start_lonlat[0]];
        const end = [road.end_lonlat[1], road.end_lonlat[0]];
        L.polyline([start, end], {
          color: "#38bdf8",
          weight: 4,
          dashArray: "8 6",
          opacity: 0.85,
        })
          .bindPopup(
            `<strong>${road.name}</strong><br/>Status: ${road.reported_condition}`
          )
          .addTo(routes);
      }

      // Also plot Agent 5 rescue dispatch vectors if available
      const allocations = agentResult?.agent_5_deployment_plan?.resource_allocations || [];
      for (const alloc of allocations) {
        if (Array.isArray(alloc.target_coordinates) && alloc.target_coordinates.length === 2) {
          const targetLatLng = [alloc.target_coordinates[1], alloc.target_coordinates[0]];
          L.circleMarker(targetLatLng, {
            radius: 10,
            color: "#c084fc",
            fillColor: "#a855f7",
            fillOpacity: 0.35,
            weight: 2,
          })
            .bindPopup(
              `<strong>Dispatch: ${alloc.unit_type} (x${alloc.quantity})</strong><br/>Base: ${alloc.assigned_hospital_or_base}<br/>ETA: ${alloc.estimated_eta_min} min`
            )
            .addTo(routes);
        }
      }
    }

    if (showInfra) {
      for (const h of infrastructure?.hospitals || []) {
        L.circleMarker([h.lat, h.lon], {
          radius: 8,
          color: "#ffffff",
          fillColor: "#ef4444",
          fillOpacity: 0.95,
          weight: 2,
        })
          .bindPopup(
            `<strong>🏥 ${h.name}</strong><br/>Zone: ${h.zone}<br/>${h.trauma_level} • ${h.capacity_beds} beds<br/>${h.status}`
          )
          .addTo(infraLayer);
      }

      for (const c of infrastructure?.relief_camps || []) {
        L.circleMarker([c.lat, c.lon], {
          radius: 7,
          color: "#ffffff",
          fillColor: "#10b981",
          fillOpacity: 0.9,
          weight: 2,
        })
          .bindPopup(
            `<strong>⛺ ${c.name}</strong><br/>Zone: ${c.zone}<br/>Capacity: ${c.capacity_persons} persons<br/>${c.status}`
          )
          .addTo(infraLayer);
      }
    }

    if (showDetections && latestRun?.detections) {
      for (const det of latestRun.detections) {
        const [lon, lat] = det.coordinates;
        const color = CLASS_COLORS[det.object_class] || "#e2e8f0";
        L.circleMarker([lat, lon], {
          radius: 6,
          color: "#0f172a",
          fillColor: color,
          fillOpacity: 0.95,
          weight: 1.5,
        })
          .bindPopup(
            `<strong>${det.object_class.toUpperCase()}</strong> (${det.raw_class})<br/>Confidence: ${(
              det.confidence * 100
            ).toFixed(1)}%<br/>NavIC Coords: [${lat.toFixed(6)}, ${lon.toFixed(6)}]`
          )
          .addTo(detections);
      }
    }
  }, [
    infrastructure,
    latestRun,
    agentResult,
    showPolygons,
    showInfra,
    showRoutes,
    showDetections,
  ]);

  const audit = latestRun?.georef_audit;
  const mpe = audit?.mpe_m;
  const passesThreshold = audit ? audit.within_threshold : true;

  return (
    <section
      id="gis-map-section"
      aria-label="Interactive Chennai Leaflet GIS map and NavIC accuracy"
      className="rounded-xl border border-slate-800 bg-slate-900/90 p-5 shadow-lg"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-50">
            <MapIcon className="h-5 w-5 text-sky-400" aria-hidden="true" />
            <span>Interactive Chennai GIS Map &amp; ISRO NavIC Georeferencing</span>
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            OpenStreetMap base • Flood polygons, Chennai hospitals, GCC/NDRF relief shelters, and
            rescue corridors
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-950/60 px-3 py-1.5 text-xs font-semibold text-emerald-200"
            aria-label={`ISRO NavIC Lock ${NAVIC_CONSTELLATION}`}
          >
            <Satellite className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            <span>ISRO NavIC Lock ({NAVIC_CONSTELLATION})</span>
          </div>

          <div
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              passesThreshold
                ? "border-sky-500/40 bg-sky-950/60 text-sky-200"
                : "border-rose-500/40 bg-rose-950/60 text-rose-200"
            }`}
            aria-label="Mean Positional Error against ISRO 10 meter threshold"
          >
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            <span>
              MPE: {mpe !== undefined ? `${mpe} m` : "—"} (Threshold ≤ {ISRO_MPE_THRESHOLD_M}m)
            </span>
          </div>
        </div>
      </div>

      {/* Layer toggles */}
      <div
        role="group"
        aria-label="Map layer visibility toggles"
        className="mb-3 flex flex-wrap items-center gap-3 text-xs"
      >
        <span className="flex items-center gap-1 font-semibold text-slate-300">
          <Layers className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
          Layers:
        </span>
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
          <input
            type="checkbox"
            checked={showDetections}
            onChange={(e) => setShowDetections(e.target.checked)}
            className="rounded border-slate-600 bg-slate-950 text-sky-500"
          />
          <span>Detections ({latestRun?.detections?.length || 0})</span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
          <input
            type="checkbox"
            checked={showPolygons}
            onChange={(e) => setShowPolygons(e.target.checked)}
            className="rounded border-slate-600 bg-slate-950 text-sky-500"
          />
          <span>Flood Polygons ({infrastructure?.flood_polygons?.length || 0})</span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
          <input
            type="checkbox"
            checked={showInfra}
            onChange={(e) => setShowInfra(e.target.checked)}
            className="rounded border-slate-600 bg-slate-950 text-sky-500"
          />
          <span>
            Hospitals &amp; NDRF Camps (
            {(infrastructure?.hospitals?.length || 0) +
              (infrastructure?.relief_camps?.length || 0)}
            )
          </span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
          <input
            type="checkbox"
            checked={showRoutes}
            onChange={(e) => setShowRoutes(e.target.checked)}
            className="rounded border-slate-600 bg-slate-950 text-sky-500"
          />
          <span>Rescue Corridors</span>
        </label>
      </div>

      <div
        ref={mapContainerRef}
        className="h-[440px] w-full rounded-lg border border-slate-800"
        aria-label="Chennai Leaflet OpenStreetMap canvas"
      />
    </section>
  );
}

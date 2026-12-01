import React from "react";
import { Radio, Satellite, ShieldAlert, Activity, MapPin } from "lucide-react";
import { NAVIC_CONSTELLATION } from "../constants/chennaiZones";

export default function HeaderNav({ health, activeZone }) {
  const isOnline = health?.status === "ok";

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div
            className="flex h-10 w-10 items-center justify-center rounded-lg bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/40"
            aria-hidden="true"
          >
            <ShieldAlert className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-50 sm:text-xl">
              Chennai UAV Disaster Command
            </h1>
            <p className="flex items-center gap-1.5 text-xs text-slate-300">
              <MapPin className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              <span>Chennai, Tamil Nadu • {activeZone?.zone_name || "Citywide"}</span>
            </p>
          </div>
        </div>

        <nav
          aria-label="Primary disaster command navigation"
          className="flex flex-wrap items-center gap-2 sm:gap-3"
        >
          <a
            href="#mission-section"
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            Mission &amp; Media
          </a>
          <a
            href="#gis-map-section"
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            Chennai GIS Map
          </a>
          <a
            href="#agents-export-section"
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            5-Agent Trace &amp; Exports
          </a>

          <div
            className="flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-950/60 px-3 py-1 text-xs font-semibold text-emerald-200"
            aria-label={`ISRO NavIC ${NAVIC_CONSTELLATION} Lock Active`}
          >
            <Satellite className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            <span>ISRO NavIC Lock • {NAVIC_CONSTELLATION}</span>
          </div>

          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
              isOnline
                ? "border-sky-500/40 bg-sky-950/60 text-sky-200"
                : "border-rose-500/40 bg-rose-950/60 text-rose-200"
            }`}
            aria-label={`Backend API status: ${isOnline ? "Connected" : "Offline"}`}
          >
            {isOnline ? (
              <Activity className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            ) : (
              <Radio className="h-3.5 w-3.5 text-rose-400" aria-hidden="true" />
            )}
            <span>{isOnline ? "API Online" : "API Offline"}</span>
          </div>
        </nav>
      </div>
    </header>
  );
}

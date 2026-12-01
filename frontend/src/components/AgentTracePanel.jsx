import React from "react";
import {
  Bot,
  Download,
  FileJson,
  FileSpreadsheet,
  AlertCircle,
  Sparkles,
} from "lucide-react";
import { getCsvExportUrl, getGeoJsonExportUrl } from "../api/client";

export default function AgentTracePanel({
  latestRun,
  agentResult,
  isRunningAgents,
  agentError,
  onRunAgents,
}) {
  const a1 = agentResult?.agent_1_vision_summary;
  const a2 = agentResult?.agent_2_damage_severity;
  const a3 = agentResult?.agent_3_georef_audit;
  const a4 = agentResult?.agent_4_spatial_routing;
  const a5 = agentResult?.agent_5_deployment_plan;

  return (
    <section
      id="agents-export-section"
      aria-label="5-Agent execution trace and deliverables export"
      className="rounded-xl border border-slate-800 bg-slate-900/90 p-5 shadow-lg"
    >
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-50">
            <Bot className="h-5 w-5 text-purple-400" aria-hidden="true" />
            <span>5-Agent Gemini Reasoning Trace &amp; GIS Deliverables</span>
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Sequential Interactions API chain grounded in ISRO NavIC (≤ 5m) and Chennai flood
            corridors
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onRunAgents}
            disabled={isRunningAgents || !latestRun}
            aria-label="Run 5-agent Gemini disaster reasoning pipeline"
            className="inline-flex items-center gap-2 rounded-lg bg-purple-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-purple-500 disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-purple-400"
          >
            <Sparkles className="h-4 w-4" aria-hidden="true" />
            <span>{isRunningAgents ? "Running 5 Agents..." : "Run 5-Agent Pipeline"}</span>
          </button>

          <a
            href={getGeoJsonExportUrl()}
            download
            aria-label="Download GeoJSON detections with NavIC metadata"
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/50 bg-sky-950/60 px-3.5 py-2 text-sm font-semibold text-sky-200 transition hover:bg-sky-900/60 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            <FileJson className="h-4 w-4" aria-hidden="true" />
            <span>Download GeoJSON</span>
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
          </a>

          <a
            href={getCsvExportUrl()}
            download
            aria-label="Download CSV detections with NavIC metadata"
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-950/60 px-3.5 py-2 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-900/60 focus:outline-none focus:ring-2 focus:ring-emerald-400"
          >
            <FileSpreadsheet className="h-4 w-4" aria-hidden="true" />
            <span>Download CSV</span>
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      </div>

      {agentError && (
        <div
          role="alert"
          className="mb-4 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-950/50 p-3 text-xs text-amber-200"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
          <span>{agentError}</span>
        </div>
      )}

      {!agentResult ? (
        <div className="rounded-lg border border-dashed border-slate-700 bg-slate-950/70 p-6 text-center text-sm text-slate-400">
          Process a Chennai drone image/video first, then click{" "}
          <strong>Run 5-Agent Pipeline</strong> to inspect the step-by-step reasoning trace across
          Vision Summary, Damage Severity, NavIC Georef Audit, Spatial Routing, and Resource
          Deployment.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {/* Agent 1 */}
          <article className="rounded-lg border border-slate-800 bg-slate-950/90 p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-sky-400">
              Agent 1 • Vision &amp; Multi-Source Summary
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-200">{a1?.executive_summary}</p>
            <p className="mt-2 text-[11px] text-slate-400">
              <strong>Hypothesis:</strong> {a1?.disaster_type_hypothesis}
            </p>
            {a1?.critical_hotspots?.length > 0 && (
              <ul className="mt-2 space-y-1 text-[11px] text-slate-300">
                {a1.critical_hotspots.map((hs) => (
                  <li key={hs.cluster_id}>
                    • <strong>{hs.cluster_id}</strong>: {hs.description} (
                    {hs.estimated_entity_count})
                  </li>
                ))}
              </ul>
            )}
          </article>

          {/* Agent 2 */}
          <article className="rounded-lg border border-slate-800 bg-slate-950/90 p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-amber-400">
              Agent 2 • Damage Severity Scoring
            </h3>
            <p className="mt-2 text-lg font-bold text-slate-50">
              {a2?.overall_severity_score}/100{" "}
              <span className="ml-1 rounded bg-amber-500/20 px-2 py-0.5 text-xs text-amber-300">
                {a2?.severity_tier}
              </span>
            </p>
            <ul className="mt-2 space-y-1 text-[11px] text-slate-300">
              {a2?.sector_scores?.map((s) => (
                <li key={s.sector_name}>
                  • <strong>{s.sector_name}</strong>: {s.severity_score}/100 ({s.life_safety_risk})
                </li>
              ))}
            </ul>
          </article>

          {/* Agent 3 */}
          <article className="rounded-lg border border-slate-800 bg-slate-950/90 p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-emerald-400">
              Agent 3 • ISRO NavIC Georef Audit
            </h3>
            <p className="mt-2 text-xs text-slate-200">
              MPE: <strong>{a3?.mean_positional_error_m}m</strong> • RMSE:{" "}
              <strong>{a3?.rmse_m}m</strong> • Confidence:{" "}
              <strong>{a3?.confidence_rating}</strong>
            </p>
            <p className="mt-1 text-[11px] text-emerald-300">
              {a3?.passes_10m_threshold ? "PASS ≤ 10m ISRO Threshold" : "EXCEEDS 10m Threshold"}
            </p>
            <ul className="mt-2 space-y-1 text-[11px] text-slate-400">
              {a3?.calibration_recommendations?.map((rec, i) => (
                <li key={i}>• {rec}</li>
              ))}
            </ul>
          </article>

          {/* Agent 4 */}
          <article className="rounded-lg border border-slate-800 bg-slate-950/90 p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              Agent 4 • Chennai Spatial Routing
            </h3>
            <ul className="mt-2 space-y-1.5 text-[11px] text-slate-300">
              {a4?.accessible_hospitals?.slice(0, 4).map((h) => (
                <li key={h.hospital_name}>
                  • <strong>{h.hospital_name}</strong> ({h.approximate_distance_km} km) via{" "}
                  {h.recommended_access_corridor}
                </li>
              ))}
            </ul>
          </article>

          {/* Agent 5 */}
          <article className="rounded-lg border border-slate-800 bg-slate-950/90 p-4 md:col-span-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-purple-400">
              Agent 5 • Explainable Resource Deployment Plan
            </h3>
            <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <p className="text-[11px] font-semibold text-slate-300">Allocations</p>
                <ul className="mt-1 space-y-1 text-[11px] text-slate-300">
                  {a5?.resource_allocations?.map((alloc, i) => (
                    <li key={i}>
                      • {alloc.quantity}x <strong>{alloc.unit_type}</strong> → {alloc.target_sector}{" "}
                      ({alloc.assigned_hospital_or_base}, ETA {alloc.estimated_eta_min}m)
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <p className="text-[11px] font-semibold text-slate-300">Explainability Trace</p>
                <ul className="mt-1 space-y-1 text-[11px] text-slate-400">
                  {a5?.explainability_trace?.map((line, i) => (
                    <li key={i}>• {line}</li>
                  ))}
                </ul>
              </div>
            </div>
          </article>
        </div>
      )}
    </section>
  );
}

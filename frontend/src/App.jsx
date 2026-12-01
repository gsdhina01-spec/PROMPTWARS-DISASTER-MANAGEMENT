import React, { useEffect, useMemo, useState } from "react";
import HeaderNav from "./components/HeaderNav";
import MissionPanel from "./components/MissionPanel";
import ChennaiMap from "./components/ChennaiMap";
import AgentTracePanel from "./components/AgentTracePanel";
import { CHENNAI_ZONES, NAVIC_CONSTELLATION } from "./constants/chennaiZones";
import {
  createSampleChennaiImageFile,
  fetchHealth,
  fetchInfrastructure,
  fetchLatestRun,
  processMissionMedia,
  runFiveAgentPipeline,
} from "./api/client";

export default function App() {
  const [selectedZoneId, setSelectedZoneId] = useState("chennai_citywide");
  const [telemetry, setTelemetry] = useState({
    navic_lat: 13.0827,
    navic_lon: 80.2707,
    navic_altitude_m: 120,
    navic_constellation: NAVIC_CONSTELLATION,
    zone_id: "chennai_citywide",
    pitch_deg: -85,
    yaw_deg: 10,
    roll_deg: 0,
    focal_length_mm: 12.29,
    sensor_width_mm: 17.3,
  });

  const [health, setHealth] = useState(null);
  const [infrastructure, setInfrastructure] = useState(null);
  const [latestRun, setLatestRun] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processError, setProcessError] = useState(null);

  const [agentResult, setAgentResult] = useState(null);
  const [isRunningAgents, setIsRunningAgents] = useState(false);
  const [agentError, setAgentError] = useState(null);

  const activeZone = useMemo(
    () => CHENNAI_ZONES.find((z) => z.zone_id === selectedZoneId) || CHENNAI_ZONES[0],
    [selectedZoneId]
  );

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth({ status: "offline" }));
    fetchLatestRun().then((run) => {
      if (run) setLatestRun(run);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    fetchInfrastructure({
      navic_lat: activeZone.navic_lat,
      navic_lon: activeZone.navic_lon,
      zone_id: activeZone.zone_id,
    })
      .then(setInfrastructure)
      .catch(() => {});
  }, [activeZone]);

  const handleSelectZone = (zoneId) => {
    setSelectedZoneId(zoneId);
    const zone = CHENNAI_ZONES.find((z) => z.zone_id === zoneId);
    if (zone) {
      setTelemetry((prev) => ({
        ...prev,
        zone_id: zone.zone_id,
        navic_lat: zone.navic_lat,
        navic_lon: zone.navic_lon,
        navic_altitude_m: zone.navic_altitude_m,
      }));
    }
  };

  const handleRunUpload = async (file) => {
    setIsProcessing(true);
    setProcessError(null);
    try {
      const result = await processMissionMedia({ file, telemetry });
      setLatestRun(result);
    } catch (err) {
      setProcessError(err.message || "Failed to process uploaded mission media.");
    } finally {
      setIsProcessing(false);
    }
  };

  const handleRunSample = async () => {
    setIsProcessing(true);
    setProcessError(null);
    try {
      const sampleFile = await createSampleChennaiImageFile(activeZone);
      const result = await processMissionMedia({ file: sampleFile, telemetry });
      setLatestRun(result);
    } catch (err) {
      setProcessError(err.message || "Failed to run sample Chennai mission.");
    } finally {
      setIsProcessing(false);
    }
  };

  const handleRunAgents = async () => {
    setIsRunningAgents(true);
    setAgentError(null);
    try {
      const res = await runFiveAgentPipeline({
        run_id: latestRun?.run_id,
        zone_id: selectedZoneId,
        telemetry: latestRun?.telemetry,
      });
      setAgentResult(res);
    } catch (err) {
      setAgentError(err.message || "5-Agent Gemini pipeline failed.");
    } finally {
      setIsRunningAgents(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <HeaderNav health={health} activeZone={activeZone} />
      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <MissionPanel
          selectedZoneId={selectedZoneId}
          onSelectZone={handleSelectZone}
          telemetry={telemetry}
          onTelemetryChange={setTelemetry}
          onRunUpload={handleRunUpload}
          onRunSample={handleRunSample}
          isProcessing={isProcessing}
          processError={processError}
          latestRun={latestRun}
        />

        <ChennaiMap
          infrastructure={infrastructure}
          latestRun={latestRun}
          activeZone={activeZone}
          agentResult={agentResult}
        />

        <AgentTracePanel
          latestRun={latestRun}
          agentResult={agentResult}
          isRunningAgents={isRunningAgents}
          agentError={agentError}
          onRunAgents={handleRunAgents}
        />
      </main>
    </div>
  );
}

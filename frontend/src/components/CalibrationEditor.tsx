"use client";

import React, { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

type Point = [number, number];
type ZoneKey = "rack_home_polygon" | "floor_drop_polygon" | "active_use_polygon";
type Station = { id: string; polygon_zones: Record<string, any> };
type Frame = { image_url: string; source_video: string; width: number; height: number };

const ZONES: { key: ZoneKey; label: string; color: string }[] = [
  { key: "rack_home_polygon", label: "Rack shelves", color: "#4edea3" },
  { key: "floor_drop_polygon", label: "Floor drop area", color: "#f59e0b" },
  { key: "active_use_polygon", label: "Workout area", color: "#60a5fa" },
];

export default function CalibrationEditor({ cameraId, stationId, sourceVideo, onSavedChange }: {
  cameraId: string; stationId: string; sourceVideo?: string;
  onSavedChange?: (saved: boolean) => void;
}) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [zones, setZones] = useState<Record<ZoneKey, Point[]>>({
    rack_home_polygon: [], floor_drop_polygon: [], active_use_polygon: [],
  });
  const [active, setActive] = useState<ZoneKey>("rack_home_polygon");
  const [saved, setSaved] = useState(false);
  const [message, setMessage] = useState("");
  const [stored, setStored] = useState<Record<string, any>>({});

  useEffect(() => {
    let cancelled = false;
    setMessage("");
    setFrame(null);
    setSaved(false);
    onSavedChange?.(false);
    Promise.all([
      apiFetch<Station[]>("/api/stations"),
      apiFetch<Frame>(`/api/cv/calibration-frame/${cameraId}${sourceVideo ? `?filename=${encodeURIComponent(sourceVideo)}` : ""}`),
      apiFetch<{valid: boolean; errors: string[]}>(`/api/cv/calibration-status/${cameraId}?station_id=${encodeURIComponent(stationId)}${sourceVideo ? `&filename=${encodeURIComponent(sourceVideo)}` : ""}`),
    ]).then(([stations, nextFrame, status]) => {
      if (cancelled) return;
      const current = stations.find((s) => s.id === stationId)?.polygon_zones || {};
      setStored(current);
      setZones({
        rack_home_polygon: current.rack_home_polygon || [],
        floor_drop_polygon: current.floor_drop_polygon || [],
        active_use_polygon: current.active_use_polygon || [],
      });
      const isSaved = Boolean(status.valid && sourceVideo);
      setSaved(isSaved);
      onSavedChange?.(isSaved);
      setFrame(nextFrame);
      if (!isSaved) setMessage(status.errors.join(" ") + " Existing outlines are drafts; review them on this frame before saving.");
    }).catch((error) => { if (!cancelled) setMessage(`Could not load calibration: ${error.message}`); });
    return () => { cancelled = true; };
  }, [cameraId, stationId, sourceVideo, onSavedChange]);

  function addPoint(event: React.MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const point: Point = [
      Math.max(0, Math.min(1, Math.round(((event.clientX - rect.left) / rect.width) * 10000) / 10000)),
      Math.max(0, Math.min(1, Math.round(((event.clientY - rect.top) / rect.height) * 10000) / 10000)),
    ];
    setZones((previous) => ({ ...previous, [active]: [...previous[active], point] }));
    setSaved(false);
    onSavedChange?.(false);
  }

  async function save() {
    if (ZONES.some(({ key }) => zones[key].length < 3)) {
      setMessage("Draw at least three points for each zone before saving.");
      return;
    }
    try {
      await apiFetch(`/api/stations/${stationId}`, {
        method: "PATCH",
        body: JSON.stringify({ polygon_zones: {
          ...stored, ...zones, calibrated: true, reference_video: frame?.source_video,
          reference_width: frame?.width, reference_height: frame?.height,
        } }),
      });
      setSaved(true);
      onSavedChange?.(true);
      setMessage("Calibration saved. You can now run with calibration.");
    } catch (error: any) {
      setMessage(`Could not save calibration: ${error.message}`);
    }
  }

  async function unsave() {
    try {
      await apiFetch(`/api/stations/${stationId}`, {
        method: "PATCH",
        body: JSON.stringify({ polygon_zones: { ...stored, ...zones, calibrated: false } }),
      });
      setSaved(false);
      onSavedChange?.(false);
      setMessage("Calibration unsaved. You can still run without calibration.");
    } catch (error: any) {
      setMessage(`Could not unsave calibration: ${error.message}`);
    }
  }

  return (
    <section className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm space-y-4">
      <div>
        <h2 className="text-xl font-bold">Calibrate {cameraId} rack and floor zones</h2>
        <p className="text-sm text-slate-600 mt-1">
          Click around each area on the frame. Trace the rack shelves closely and keep the floor area separate.
          Use a fixed camera angle for videos assigned to this camera.
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        {ZONES.map(({ key, label, color }) => (
          <button key={key} type="button" onClick={() => setActive(key)}
            className={`px-3 py-2 rounded-lg border text-xs font-semibold ${active === key ? "border-slate-800 bg-slate-100" : "border-slate-200"}`}>
            <span className="inline-block w-2.5 h-2.5 rounded-full mr-2" style={{ backgroundColor: color }} />
            {label} ({zones[key].length})
          </button>
        ))}
        <button type="button" onClick={() => { setZones((z) => ({ ...z, [active]: z[active].slice(0, -1) })); setSaved(false); onSavedChange?.(false); }}
          className="px-3 py-2 rounded-lg border border-slate-200 text-xs">Undo point</button>
        <button type="button" onClick={() => { setZones((z) => ({ ...z, [active]: [] })); setSaved(false); onSavedChange?.(false); }}
          className="px-3 py-2 rounded-lg border border-slate-200 text-xs">Clear zone</button>
      </div>
      {frame ? (
        <div className="relative max-w-4xl border border-slate-300 rounded-lg overflow-hidden" style={{ aspectRatio: `${frame.width}/${frame.height}` }}>
          <img src={frame.image_url} alt={`Calibration frame from ${frame.source_video}`} className="absolute inset-0 w-full h-full" />
          <svg className="absolute inset-0 w-full h-full cursor-crosshair" viewBox="0 0 1000 1000"
            preserveAspectRatio="none" onClick={addPoint} aria-label="Click to add zone points">
            {ZONES.map(({ key, color }) => (
              <g key={key}>
                {zones[key].length >= 3 && <polygon points={zones[key].map(([x, y]) => `${x * 1000},${y * 1000}`).join(" ")}
                  fill={color} fillOpacity="0.16" stroke={color} strokeWidth="3" />}
                {zones[key].map(([x, y], i) => <circle key={i} cx={x * 1000} cy={y * 1000} r="8" fill={color} stroke="white" strokeWidth="2" />)}
              </g>
            ))}
          </svg>
        </div>
      ) : <p className="text-sm text-slate-500">Loading calibration frame…</p>}
      <div className="flex items-center gap-4">
        <button type="button" onClick={save} disabled={!frame || !sourceVideo}
          className="px-4 py-2 rounded-lg bg-[#004ac6] text-white text-sm font-bold disabled:opacity-50">Save calibration</button>
        <button type="button" onClick={unsave} disabled={!sourceVideo}
          className="px-4 py-2 rounded-lg border border-slate-300 text-sm font-bold disabled:opacity-50">Unsave calibration</button>
        <span className="text-xs text-slate-600">{saved ? "Calibrated" : "Needs calibration"}</span>
      </div>
      {message && <p role="status" className="text-sm text-slate-700">{message}</p>}
    </section>
  );
}

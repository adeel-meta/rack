"use client";

import React, { useEffect, useState } from "react";
import AppShell from "@/components/AppShell";
import CalibrationEditor from "@/components/CalibrationEditor";
import WebcamPersonTest from "@/components/WebcamPersonTest";
import { API_BASE, apiFetch } from "@/lib/api";

function LivePreview({ jobId }: { jobId: string }) {
  const [source, setSource] = useState("");
  useEffect(() => {
    const base = process.env.NEXT_PUBLIC_UPLOAD_API_URL ||
      `${window.location.protocol}//${window.location.hostname}:8000`;
    setSource(`${base}/api/cv/video-jobs/${jobId}/preview`);
  }, [jobId]);
  return (
    <div>
      {source && <img
        key={jobId}
        src={source}
        className="w-full aspect-video object-contain bg-[#0b1c30] rounded-lg"
        alt="Buffered model preview with detections and station state"
      />}
      <p className="mt-1 text-slate-600">Preview buffers about 2 seconds and adapts to processing speed. The final video plays at normal speed.</p>
    </div>
  );
}

const SCENARIOS = [
  {
    id: "SELF_RESTORATION",
    label: "Self-Restoration (+5 Pts)",
    description:
      "Alex M. (#1084) un-racks Dumbbell and restores to rack_home_polygon.",
  },
  {
    id: "GOOD_SAMARITAN",
    label: "Good-Samaritan Restoration (+5 Pts)",
    description:
      "Sam T. (#1520) displaces equipment; Jordan K. (#0942) restores it to rack.",
  },
  {
    id: "BETWEEN_SETS_GRACE",
    label: "Between-Sets Grace Timer (No Violation)",
    description:
      "Equipment placed on floor for 45s (<180s grace window) — prevents false penalty (SOW 5.5).",
  },
  {
    id: "WALK_AWAY_ABANDON",
    label: "Walk-Away Abandonment (Non-Compliant)",
    description:
      "Member exits walk_away_boundary past grace period leaving weight displaced.",
  },
  {
    id: "OCCLUDED_INCONCLUSIVE",
    label: "Occluded / Multi-Person INCONCLUSIVE (0 Pts)",
    description:
      "Overlapping persons / camera occlusion triggers SOW 5.8 INCONCLUSIVE gate (zero points).",
  },
];

interface CameraChoice { id: string; name: string; }
interface StationChoice { id: string; camera_id: string; name: string; }

export default function CamerasAndCVStudioPage() {
  const [cameras, setCameras] = useState<CameraChoice[]>([]);
  const [stations, setStations] = useState<StationChoice[]>([]);
  const [cameraId, setCameraId] = useState("");
  const [stationId, setStationId] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    Promise.all([apiFetch<CameraChoice[]>("/api/cameras"), apiFetch<StationChoice[]>("/api/stations")])
      .then(([cameraRows, stationRows]) => {
        if (!active) return;
        setCameras(cameraRows);
        setStations(stationRows);
        const saved = window.localStorage.getItem("allrack_selected_camera");
        const selected = cameraRows.find((camera) => camera.id === saved)?.id || cameraRows[0]?.id || "";
        setCameraId(selected);
        setStationId(stationRows.find((station) => station.camera_id === selected)?.id || "");
        if (!selected) setError("No cameras are configured.");
      }).catch((reason) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, []);
  function chooseCamera(id: string) {
    setCameraId(id);
    setStationId(stations.find((station) => station.camera_id === id)?.id || "");
    window.localStorage.setItem("allrack_selected_camera", id);
  }
  if (!cameraId) return <AppShell><p role="status">{error || "Loading cameras…"}</p></AppShell>;
  return <CameraWorkspace key={`${cameraId}:${stationId}`} selectedCamera={cameraId} selectedStation={stationId}
    cameras={cameras} stations={stations.filter((station) => station.camera_id === cameraId)}
    onCameraChange={chooseCamera} onStationChange={setStationId} />;
}

function CameraWorkspace({ selectedCamera, selectedStation, cameras, stations, onCameraChange, onStationChange }: {
  selectedCamera: string; selectedStation: string; cameras: CameraChoice[]; stations: StationChoice[];
  onCameraChange: (id: string) => void; onStationChange: (id: string) => void;
}) {
  const [stagedVideo, setStagedVideo] = useState<any>(null);
  const [calibrationSaved, setCalibrationSaved] = useState(false);
  const [useCalibration, setUseCalibration] = useState(true);
  const [sampleFps, setSampleFps] = useState(5.0);
  const [videoReport, setVideoReport] = useState<any>(null);

  const [selectedScenario, setSelectedScenario] = useState("SELF_RESTORATION");
  const [simResult, setSimResult] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [pilotMetrics, setPilotMetrics] = useState<any>(null);
  const [uploading, setUploading] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [startingJob, setStartingJob] = useState(false);
  const [videoJob, setVideoJob] = useState<any>(null);
  const [sourcePlaybackError, setSourcePlaybackError] = useState(false);

  useEffect(() => {
    // Preserve the previous single-camera workspace on its first upgrade.
    if (selectedCamera === "CAM_01") {
      for (const name of ["allrack_video_job_id", "allrack_staged_video"]) {
        const old = window.localStorage.getItem(name);
        if (old && !window.localStorage.getItem(`${name}_${selectedCamera}`)) window.localStorage.setItem(`${name}_${selectedCamera}`, old);
        window.localStorage.removeItem(name);
      }
    }
    const savedJobId = window.localStorage.getItem(`allrack_video_job_id_${selectedCamera}`);
    if (savedJobId) setVideoJob({ job_id: savedJobId, status: "queued" });
    const staged = window.localStorage.getItem(`allrack_staged_video_${selectedCamera}`);
    if (staged) {
      try { setStagedVideo(JSON.parse(staged)); } catch { window.localStorage.removeItem(`allrack_staged_video_${selectedCamera}`); }
    }
    apiFetch("/api/cv/model-info")
      .then(setModelInfo)
      .catch(() => {});
    apiFetch("/api/analytics/pilot-validation")
      .then(setPilotMetrics)
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!videoJob?.job_id || ["completed", "failed", "interrupted", "cancelled"].includes(videoJob.status)) return;
    const uploadApiBase = process.env.NEXT_PUBLIC_UPLOAD_API_URL ||
      `${window.location.protocol}//${window.location.hostname}:8000`;
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      let finished = false;
      try {
        const res = await fetch(`${uploadApiBase}/api/cv/video-jobs/${videoJob.job_id}`);
        if (!res.ok) throw new Error(`Status request failed (${res.status})`);
        const status = await res.json();
        if (!active) return;
        setVideoJob(status);
        if (status.status === "completed") setVideoReport(status.report);
        if (["failed", "interrupted", "cancelled"].includes(status.status)) {
          setVideoReport({ error: status.error || "Video processing stopped" });
        }
        finished = ["completed", "failed", "interrupted", "cancelled"].includes(status.status);
      } catch (err: any) {
        if (!active) return;
        setVideoReport({ error: err?.message || "Could not load video job status" });
        setVideoJob((previous: any) => ({ ...previous, status: "failed" }));
        finished = true;
      } finally {
        if (active && !finished) timer = window.setTimeout(poll, 500);
      }
    };
    poll();
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [videoJob?.job_id, videoJob?.status]);

  async function handleVideoUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file || uploading || removing || startingJob) return;
    setVideoReport(null);
    setVideoJob(null);
    setStagedVideo(null);
    setCalibrationSaved(false);
    setSourcePlaybackError(false);
    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      // Video inference can take longer than the Next.js rewrite proxy timeout.
      const uploadApiBase =
        process.env.NEXT_PUBLIC_UPLOAD_API_URL ||
        `${window.location.protocol}//${window.location.hostname}:8000`;
      const res = await fetch(
        `${uploadApiBase}/api/cv/upload-video/${selectedCamera}`,
        {
          method: "POST",
          body: formData,
        }
      );
      const responseText = await res.text();
      let data: any;
      try {
        data = JSON.parse(responseText);
      } catch {
        throw new Error(`Upload failed (${res.status}). Check the backend logs.`);
      }
      if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
      setStagedVideo(data);
      window.localStorage.setItem(`allrack_staged_video_${selectedCamera}`, JSON.stringify(data));
      window.localStorage.removeItem(`allrack_video_job_id_${selectedCamera}`);
    } catch (err: any) {
      setVideoReport({ error: err?.message || "Upload failed" });
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function runUploadedVideo() {
    if (!stagedVideo || startingJob || !selectedStation || (useCalibration && !calibrationSaved)) return;
    setStartingJob(true);
    try {
      setVideoReport(null);
      const data = await apiFetch<any>(`/api/cv/run-uploaded-video/${selectedCamera}`, {
        method: "POST",
        body: JSON.stringify({ filename: stagedVideo.uploaded_file, sample_fps: sampleFps,
          use_calibration: useCalibration, station_id: selectedStation || undefined }),
      });
      setVideoJob(data);
      window.localStorage.setItem(`allrack_video_job_id_${selectedCamera}`, data.job_id);
    } catch (error: any) {
      setVideoReport({ error: error.message || "Could not start video processing" });
    } finally { setStartingJob(false); }
  }

  async function removeUploadedVideo() {
    const filename = stagedVideo?.uploaded_file;
    if (!filename || removing || startingJob || ["queued", "running"].includes(videoJob?.status)) return;
    setRemoving(true);
    try {
      await apiFetch(`/api/cv/upload-video/${selectedCamera}/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });
      setStagedVideo(null);
      setVideoJob(null);
      setVideoReport(null);
      setCalibrationSaved(false);
      setSourcePlaybackError(false);
      window.localStorage.removeItem(`allrack_staged_video_${selectedCamera}`);
      window.localStorage.removeItem(`allrack_video_job_id_${selectedCamera}`);
    } catch (error: any) {
      setVideoReport({ error: error?.message || "Could not remove uploaded video" });
    } finally {
      setRemoving(false);
    }
  }

  async function runScenario() {
    try {
      const res = await apiFetch("/api/cv/simulate-scenario", {
        method: "POST",
        body: JSON.stringify({
          camera_id: selectedCamera,
          station_id: selectedStation,
          scenario_type: selectedScenario,
        }),
      });
      setSimResult(res);
      apiFetch("/api/analytics/pilot-validation")
        .then(setPilotMetrics)
        .catch(() => {});
    } catch (err: any) {
      setSimResult({ error: err?.message || "Failed to execute scenario" });
    }
  }

  const ckpt = modelInfo?.checkpoint || {
    architecture: "yolov8s.pt",
    imgsz: 640,
    epochs: 80,
    names: {
      0: "Barbell",
      1: "Dumbbell",
      2: "Leg Press",
      3: "Person",
      4: "Smith Machine",
    },
    metrics: {},
  };
  const trainingMetric = (value: number | null | undefined) =>
    typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "Unavailable";

  const s12 = pilotMetrics?.sow_section_12_metrics;
  const metric = (value: number | null | undefined) =>
    value == null ? "Pending ground truth" : `${(value * 100).toFixed(1)}%`;
  const jobSourceUrl = typeof videoJob?.source_video === "string" && videoJob.source_video
    ? `/media/uploads/${encodeURIComponent(videoJob.source_video)}`
    : null;

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-end gap-4 rounded-xl border border-slate-200 bg-white p-4">
        <label className="text-xs font-semibold text-slate-600">Camera
          <select aria-label="Camera" value={selectedCamera} disabled={uploading || removing || startingJob} onChange={(event) => onCameraChange(event.target.value)}
            className="mt-1 block rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900">
            {cameras.map((camera) => <option key={camera.id} value={camera.id}>{camera.id} · {camera.name}</option>)}
          </select>
        </label>
        <label className="text-xs font-semibold text-slate-600">Station
          <select aria-label="Station" value={selectedStation} disabled={uploading || removing || startingJob || stations.length < 2} onChange={(event) => onStationChange(event.target.value)}
            className="mt-1 block rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900">
            {!stations.length && <option value="">No station configured</option>}
            {stations.map((station) => <option key={station.id} value={station.id}>{station.name}</option>)}
          </select>
        </label>
        <p className="max-w-lg text-xs text-slate-600">Each camera keeps its own recording and job. The same verified member ID appears across cameras; new tracks wait for face confirmation.</p>
      </div>
      <div className="space-y-8 max-w-7xl mx-auto">
        <div>
          <h1 className="text-[28px] font-bold text-[#0b1c30]">
            3-Camera Testing Studio
          </h1>
          <p className="text-sm text-[#434655] mt-1">
            Test person detection with a live webcam, or analyze uploaded CCTV videos with
            YOLO detection, body tracking, and station rules. Uploaded recordings produce annotated MP4
            video &amp; compliance events.
          </p>
        </div>

        <WebcamPersonTest cameraId={selectedCamera} modelReady={modelInfo?.person_model_loaded} />

        {/* Trained Model Telemetry Banner */}
        <div className="bg-[#0b1c30] text-white rounded-2xl p-6 shadow-sm grid grid-cols-1 md:grid-cols-5 gap-4">
          <div className="md:col-span-2">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#4edea3]">
              {modelInfo?.ultralytics_runtime_loaded ? "Gym model loaded" : "Gym model status unavailable"}
            </span>
            <h2 className="text-lg font-extrabold mt-0.5 font-mono">
              ALL_Rack_YOLOv8s_baselineB.pt
            </h2>
            <p className="text-xs text-slate-300 mt-1">
              Classes:{" "}
              {Object.entries(ckpt.names || {})
                .map(([k, v]) => `${k}:${v}`)
                .join(" • ")}
            </p>
            <p className="text-xs text-slate-300 mt-1">Person specialist: {modelInfo?.person_model_loaded ? "YOLOv8n loaded" : "unavailable"}. IDs identify body tracks within one run.</p>
            <p className="text-xs text-amber-200 mt-1">Metrics shown here are checkpoint training-set results, not measured accuracy on this camera.</p>
          </div>
          <div>
            <span className="text-[10px] uppercase text-[#adc6ff]">
              Training precision
            </span>
            <div className="text-2xl font-extrabold text-[#4edea3]">
              {trainingMetric(ckpt.metrics?.precision)}
            </div>
          </div>
          <div>
            <span className="text-[10px] uppercase text-[#adc6ff]">
              Training recall
            </span>
            <div className="text-2xl font-extrabold text-white">
              {trainingMetric(ckpt.metrics?.recall)}
            </div>
          </div>
          <div>
            <span className="text-[10px] uppercase text-[#adc6ff]">
              mAP@50 / mAP@50-95
            </span>
            <div className="text-2xl font-extrabold text-[#4edea3]">
              {trainingMetric(ckpt.metrics?.mAP50)} / {trainingMetric(ckpt.metrics?.mAP50_95)}
            </div>
          </div>
        </div>

        {/* Section 1: Offline Video Pipeline Runner (3 Pre-Staged CCTV Videos + Custom Upload) */}
        <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
            <div>
              <span className="text-[10px] font-mono font-bold uppercase px-2.5 py-0.5 rounded bg-[#4edea3]/25 text-[#006a63]">
                END-TO-END VIDEO FILE PIPELINE
              </span>
              <h2 className="text-xl font-bold text-[#0b1c30] mt-1">
                1. Upload and Test Your Video
              </h2>
              <p className="text-xs text-[#434655]">
                Upload an .mp4, .mov, .avi, or .mkv file. Then choose whether to run with saved calibration or without it.
              </p>
            </div>

            <div className="flex items-center gap-3">
              <div className="flex items-center gap-2 bg-[#f8f9ff] px-3 py-1.5 rounded-lg border border-slate-200 text-xs">
                <span className="font-semibold text-[#434655]">
                  Sample FPS:
                </span>
                <select
                  value={sampleFps}
                  onChange={(e) => setSampleFps(Number(e.target.value))}
                  className="font-bold text-[#0b1c30] bg-transparent"
                >
                  <option value={5.0}>5 FPS (Body tracking)</option>
                  <option value={10.0}>10 FPS (More tracking detail)</option>
                </select>
              </div>
              <span className="text-xs text-[#434655]">Sets model and rule sampling; the output video keeps the source frame rate.</span>

              <label className="cursor-pointer px-4 py-2.5 rounded-lg bg-[#0b1c30] hover:bg-[#004ac6] text-white text-xs font-bold transition-colors">
                {uploading
                  ? "Uploading video..."
                  : "+ Upload Custom Video (.mp4/.mov/.avi/.mkv)"}
                <input
                  type="file"
                  disabled={uploading || removing || startingJob}
                  accept=".mp4,.mov,.avi,.mkv,video/mp4,video/quicktime,video/x-matroska"
                  onChange={handleVideoUpload}
                  className="hidden"
                />
              </label>
            </div>
          </div>

          {stagedVideo && selectedStation && <CalibrationEditor key={stagedVideo.uploaded_file} cameraId={selectedCamera} stationId={selectedStation}
            sourceVideo={stagedVideo.uploaded_file} onSavedChange={setCalibrationSaved} />}

          {stagedVideo && (
            <div className="space-y-3 rounded-xl border border-slate-200 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-sm font-bold">Uploaded: {stagedVideo.uploaded_file}</p>
                <button type="button" onClick={removeUploadedVideo}
                  disabled={removing || startingJob || ["queued", "running"].includes(videoJob?.status)}
                  className="px-3 py-2 rounded-lg border border-red-300 text-red-700 text-xs font-bold disabled:opacity-50">
                  {removing ? "Removing..." : "Remove video"}
                </button>
              </div>
              {["queued", "running"].includes(videoJob?.status) && (
                <p className="text-xs text-slate-600">You can remove this video after processing finishes.</p>
              )}
              <video controls src={stagedVideo.source_url} className="w-full max-w-2xl aspect-video bg-[#0b1c30] rounded-lg"
                onError={() => setSourcePlaybackError(true)} />
              {sourcePlaybackError && <p className="text-xs text-amber-700">This browser cannot play the source format. Model previews and the final MP4 will be viewable after running.</p>}
              <div className="flex flex-wrap gap-4 text-sm">
                <label><input type="radio" checked={useCalibration} onChange={() => setUseCalibration(true)} /> With saved calibration</label>
                <label><input type="radio" checked={!useCalibration} onChange={() => setUseCalibration(false)} /> Without calibration</label>
              </div>
              {useCalibration && !calibrationSaved && <p className="text-xs text-amber-700">Draw zones on this video's frame and save calibration before running.</p>}
              {!useCalibration && <p className="text-xs text-slate-600">Detection and tracking run; calibrated rule events and points are disabled.</p>}
              <button type="button" onClick={runUploadedVideo}
                disabled={removing || startingJob || !selectedStation || ["queued", "running"].includes(videoJob?.status) || (useCalibration && !calibrationSaved)}
                className="px-4 py-2 rounded-lg bg-[#004ac6] text-white text-sm font-bold disabled:opacity-50">{startingJob ? "Starting…" : "Run model on uploaded video"}</button>
            </div>
          )}

          {/* Video Pipeline Output Viewer */}
          {videoJob && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs space-y-2">
              <div className="font-bold">Video run {videoJob.job_id}: {videoJob.status} ({videoJob.phase})</div>
              {videoJob.calibration_status && !videoJob.calibration_status.valid && (
                <p className="text-amber-800">{videoJob.calibration_status.errors.join(" ")}</p>
              )}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div>
                  <div className="font-bold mb-2">Uploaded video</div>
                  {jobSourceUrl ? (
                    <>
                      <video controls className="w-full aspect-video bg-[#0b1c30] rounded-lg"
                        src={jobSourceUrl} onError={() => setSourcePlaybackError(true)} />
                      <a className="text-[#004ac6] underline" href={jobSourceUrl}
                        download={videoJob.source_video}>Download source video</a>
                    </>
                  ) : (
                    <div className="w-full aspect-video bg-[#0b1c30] rounded-lg flex items-center justify-center text-white">
                      Loading uploaded video...
                    </div>
                  )}
                  {sourcePlaybackError && <p className="text-amber-700 mt-1">This browser cannot play the source format. The annotated preview is shown beside it; the completed output will be an MP4.</p>}
                </div>
                <div>
                  <div className="font-bold mb-2">Model output {videoJob.status === "completed" ? "(full video below)" : "(live preview)"}</div>
                  {videoJob.status === "running" && videoJob.preview_url ? (
                    <LivePreview jobId={videoJob.job_id} />
                  ) : videoJob.preview_url ? (
                    <img className="w-full aspect-video object-contain bg-[#0b1c30] rounded-lg"
                      src={`${videoJob.preview_url}?frame=${videoJob.sampled_frames || 0}`}
                      alt="Latest annotated frame with detections and station state" />
                  ) : <div className="w-full aspect-video bg-[#0b1c30] rounded-lg flex items-center justify-center text-white">Waiting for first analyzed frame...</div>}
                </div>
              </div>
              <div>{videoJob.processed_frames || 0} / {videoJob.total_frames || "?"} frames processed
                {videoJob.timestamp_sec != null ? ` • video time ${videoJob.timestamp_sec}s` : ""}</div>
              <progress className="w-full" value={videoJob.processed_frames || 0}
                max={videoJob.total_frames || 1} />
              <div className="max-h-40 overflow-y-auto font-mono space-y-1" aria-label="Processing logs">
                {(videoJob.logs || []).map((line: string, index: number) => <div key={index}>{line}</div>)}
              </div>
              <a href={`${process.env.NEXT_PUBLIC_UPLOAD_API_URL || `${window.location.protocol}//${window.location.hostname}:8000`}/api/cv/video-jobs/${videoJob.job_id}`}
                target="_blank" rel="noreferrer" className="text-[#004ac6] underline">Open run log and JSON report</a>
            </div>
          )}
          {videoReport?.error && (
            <div role="alert" className="rounded-lg border border-red-300 bg-red-50 p-4 text-sm font-semibold text-red-800">
              {videoReport.error}
            </div>
          )}
          {videoReport && !videoReport.error && (
            <div className="pt-4 border-t border-slate-200 space-y-6">
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Annotated Video & Keyframe Preview */}
                <div className="lg:col-span-7 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-[#0b1c30]">
                      Annotated CV Output Video ({videoReport.camera_id} •{" "}
                      {videoReport.source_video})
                    </h3>
                    <span className="text-xs font-mono font-bold text-[#006a63]">
                      Processed {videoReport.video_metadata?.sampled_frames}{" "}
                      frames in{" "}
                      {videoReport.video_metadata?.processing_time_sec}s
                    </span>
                  </div>

                  <div className="rounded-xl overflow-hidden bg-[#0b1c30] border border-slate-300">
                    <video
                      key={videoReport.annotated_video_url}
                      src={`${API_BASE}${videoReport.annotated_video_url}`}
                      poster={`${API_BASE}${videoReport.keyframe_snapshot_url}`}
                      controls
                      autoPlay
                      loop
                      muted
                      className="w-full max-h-[380px] object-contain"
                    />
                  </div>

                  <div className="p-3 rounded-xl bg-[#f8f9ff] border border-slate-200 flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#434655]">
                      Annotated Keyframe Snapshot:
                    </span>
                    <a
                      href={`${API_BASE}${videoReport.keyframe_snapshot_url}`}
                      target="_blank"
                      rel="noreferrer"
                      className="font-bold text-[#004ac6] hover:underline"
                    >
                      Open High-Res Annotated Keyframe JPG ↗
                    </a>
                  </div>
                </div>

                {/* Detection Breakdown, Generated Events & Frame Timeline */}
                <div className="lg:col-span-5 space-y-4">
                  <div className="p-4 rounded-xl bg-[#f8f9ff] border border-slate-200 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold uppercase text-[#737686]">
                        Detected Classes Summary
                      </span>
                      <span className="text-xs font-mono font-bold text-[#0b1c30]">
                        Final State: {videoReport.final_station_state}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2.5">
                      {Object.entries(videoReport.class_summary || {}).map(
                        ([clsName, stats]: [string, any]) => (
                          <div
                            key={clsName}
                            className="p-3 rounded-lg bg-white border border-slate-200"
                          >
                            <div className="text-xs font-bold text-[#0b1c30]">
                              {clsName}
                            </div>
                            <div className="text-lg font-extrabold text-[#006a63]">
                              {stats.total_detections} hits
                            </div>
                            <div className="text-[11px] text-[#737686]">
                              Avg Conf:{" "}
                              {(stats.avg_confidence * 100).toFixed(1)}%
                            </div>
                          </div>
                        )
                      )}
                    </div>
                  </div>

                  {/* Generated Compliance Events */}
                  <div className="p-4 rounded-xl bg-white border border-slate-200 space-y-2.5">
                    <span className="text-xs font-bold uppercase text-[#737686] block">
                      Generated Compliance Events
                    </span>
                    {!videoReport.calibrated && <p className="text-xs text-amber-700 font-semibold">
                      Calibrate this camera above, then rerun the video. Automatic scoring is held until calibration is saved.
                    </p>}
                    {videoReport.generated_events?.length ? (
                      videoReport.generated_events.map((ev: any) => (
                        <div
                          key={ev.id}
                          className="p-3.5 rounded-xl bg-[#4edea3]/15 border border-[#4edea3] space-y-1 text-xs"
                        >
                          <div className="flex items-center justify-between font-bold text-[#0b1c30]">
                            <span>
                              {ev.id} • {ev.event_type}
                            </span>
                            <span
                              className={
                                ev.points_delta >= 0
                                  ? "text-[#006a63]"
                                  : "text-[#ba1a1a]"
                              }
                            >
                              {ev.points_delta >= 0
                                ? `+${ev.points_delta} Pts`
                                : `${ev.points_delta} Pts`}
                            </span>
                          </div>
                          <div className="text-[#434655]">
                            Member:{" "}
                            <strong>
                              {ev.attributed_member_name}{" "}
                              {ev.attributed_member_number || ""}
                              {ev.local_track_id && <span className="ml-2 text-xs font-normal text-slate-500">{ev.local_track_id} · {ev.identification_status || "Unknown"}{ev.attributed_member_id ? ` · ${ev.attributed_member_id}` : ""}</span>}
                            </strong>{" "}
                            • Status: <strong>{ev.status_badge}</strong> • Conf:{" "}
                            {(ev.confidence * 100).toFixed(1)}%
                          </div>
                        </div>
                      ))
                    ) : (
                      <p className="text-xs text-[#434655]">
                        No violation triggered during clip window.
                      </p>
                    )}
                  </div>

                  {/* Frame-by-Frame Timeline Scroll */}
                  <div className="p-4 rounded-xl bg-[#f8f9ff] border border-slate-200">
                    <span className="text-xs font-bold uppercase text-[#737686] block mb-2">
                      Frame-by-Frame Detection &amp; State Timeline
                    </span>
                    <div className="max-h-44 overflow-y-auto space-y-1.5 text-[11px] font-mono">
                      {(videoReport.timeline || []).map((step: any) => (
                        <div
                          key={step.frame_index}
                          className="p-2 rounded bg-white border border-slate-200 flex flex-wrap items-center justify-between gap-2"
                        >
                          <span>
                            f#{step.frame_index} (t={step.timestamp_sec}s)
                          </span>
                          <span className="text-[#004ac6] font-bold">
                            {step.station_state}
                          </span>
                          <span className="text-[#006a63]">
                            {step.detections_count} objs
                          </span>
                          <div className="w-full space-y-1 text-slate-700">
                            {(step.active_tracks || []).filter((track: any) => track.class_name === "Person").map((track: any) => (
                              <div key={track.track_id}>
                                {track.member_id ? `${track.member_id} · Verified · score ${Number(track.match_score || 0).toFixed(2)}` :
                                  `Person · ${track.verification_state === "PENDING" ? "Pending" : "Unknown"}`}
                                <span className="text-slate-500"> · {track.local_track_id || `local track ${track.track_id}`} · faces {track.face_sample_count || 0}/3</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Section 2: Quick State-Transition Scenario Simulator & SOW Section 12 Metrics */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
            <h2 className="text-base font-bold text-[#0b1c30]">
              2. Edge Case &amp; Rule Engine Scenario Simulator ({selectedCamera})
            </h2>

            <div className="space-y-2.5">
              {SCENARIOS.map((sc) => (
                <label
                  key={sc.id}
                  className={`block p-3.5 rounded-xl border cursor-pointer transition-colors ${
                    selectedScenario === sc.id
                      ? "bg-[#eff4ff] border-[#004ac6]"
                      : "bg-[#f8f9ff] border-slate-200"
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <input
                      type="radio"
                      name="scenario"
                      checked={selectedScenario === sc.id}
                      onChange={() => setSelectedScenario(sc.id)}
                    />
                    <span className="text-xs font-bold text-[#0b1c30]">
                      {sc.label}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#434655] mt-1 pl-5">
                    {sc.description}
                  </p>
                </label>
              ))}
            </div>

            <button
              onClick={runScenario}
              className="px-5 py-2.5 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-xs font-bold transition-colors"
            >
              Execute Edge-Case Scenario →
            </button>
          </div>

          <div className="lg:col-span-6 space-y-6">
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm">
              <h2 className="text-base font-bold text-[#0b1c30] mb-3">
                Scenario State Machine &amp; Attribution Output
              </h2>
              {simResult ? (
                <div className="space-y-3 text-xs">
                  <div className="flex items-center justify-between p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                    <span className="font-semibold text-[#434655]">
                      Final Station State:
                    </span>
                    <span className="font-mono font-bold text-[#004ac6]">
                      {simResult.final_station_state}
                    </span>
                  </div>

                  {simResult.generated_event ? (
                    <div className="p-4 rounded-xl bg-[#4edea3]/15 border border-[#4edea3] space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-extrabold text-[#0b1c30]">
                          Event {simResult.generated_event.id}:{" "}
                          {simResult.generated_event.event_type}
                        </span>
                        <span className="font-bold text-[#006a63]">
                          {simResult.generated_event.points_delta >= 0
                            ? `+${simResult.generated_event.points_delta} Pts`
                            : `${simResult.generated_event.points_delta} Pts`}
                        </span>
                      </div>
                      <p className="text-[#434655]">
                        Attributed Member:{" "}
                        <strong>
                          {simResult.generated_event.attributed_member_name}
                        </strong>{" "}
                        • Outcome:{" "}
                        <strong>
                          {simResult.generated_event.outcome_category}
                        </strong>
                      </p>
                    </div>
                  ) : (
                    <div className="p-3 rounded-lg bg-amber-50 border border-amber-200 text-[#824500] font-semibold">
                      Between-Sets Grace Timer Active: No violation triggered
                      (SOW Section 5.5).
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-xs text-[#737686]">
                  Select an edge-case scenario on the left to test Between-Sets
                  Grace Timer, Good-Samaritan Restoration, or Multi-Person
                  Occlusion (`INCONCLUSIVE`).
                </p>
              )}
            </div>

            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-[#0b1c30]">
                  SOW Section 12 Pilot Acceptance Metrics
                </h2>
                <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded bg-[#eff4ff] text-[#004ac6]">
                  Ground Truth Required
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                  <span className="text-[10px] font-bold uppercase text-[#737686]">
                    Event Precision
                  </span>
                  <div className="text-lg font-extrabold text-[#006a63] mt-0.5">
                    {metric(s12?.event_precision)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                  <span className="text-[10px] font-bold uppercase text-[#737686]">
                    Event Recall
                  </span>
                  <div className="text-lg font-extrabold text-[#006a63] mt-0.5">
                    {metric(s12?.event_recall)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                  <span className="text-[10px] font-bold uppercase text-[#737686]">
                    Attribution Acc.
                  </span>
                  <div className="text-lg font-extrabold text-[#004ac6] mt-0.5">
                    {metric(s12?.attribution_accuracy)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                  <span className="text-[10px] font-bold uppercase text-[#737686]">
                    False Attr. Rate
                  </span>
                  <div className="text-lg font-extrabold text-[#0b1c30] mt-0.5">
                    {metric(s12?.false_attribution_rate)}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#f8f9ff] border border-slate-200">
                  <span className="text-[10px] font-bold uppercase text-[#737686]">
                    INCONCLUSIVE Rate
                  </span>
                  <div className="text-lg font-extrabold text-[#434655] mt-0.5">
                    {metric(s12?.inconclusive_rate)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}

"use client";

import React, { useEffect, useRef, useState } from "react";
import { CAPTURE_FPS, MAX_BUFFER_FRAMES, PLAYBACK_DELAY_MS, detectionAtTime, fitFrameDimensions, frameIndexAtTime,
  type DetectionSample, type WebcamResult } from "@/lib/webcam-playback";

interface BufferedFrame { time: number; bitmap: ImageBitmap; }

function drawFrame(canvas: HTMLCanvasElement, frame: BufferedFrame, result: WebcamResult | null) {
  if (canvas.width !== frame.bitmap.width || canvas.height !== frame.bitmap.height) {
    canvas.width = frame.bitmap.width;
    canvas.height = frame.bitmap.height;
  }
  const drawing = canvas.getContext("2d");
  if (!drawing) return;
  drawing.drawImage(frame.bitmap, 0, 0);
  drawing.lineWidth = 2;
  drawing.font = "bold 13px sans-serif";
  for (const person of result?.persons || []) {
    const [x1, y1, x2, y2] = person.bbox;
    const x = x1 * canvas.width, y = y1 * canvas.height;
    const verified = person.verification_state === "VERIFIED" && person.member_id;
    const label = verified ? `${person.member_name || "Member"} · ${person.member_id}` :
      `${person.verification_state === "PENDING" ? "Collecting face" : "Unknown"} · ${person.local_track_id || `track ${person.track_id}`}`;
    const labelWidth = Math.min(canvas.width, drawing.measureText(label).width + 14);
    const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
    const labelY = Math.max(0, y - 25);
    drawing.strokeStyle = verified ? "#4edea3" : "#fbbf24";
    drawing.strokeRect(x, y, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height);
    drawing.fillStyle = verified ? "#065f46" : "#78350f";
    drawing.fillRect(labelX, labelY, labelWidth, 25);
    drawing.fillStyle = "#ffffff";
    drawing.fillText(label, labelX + 7, labelY + 17, canvas.width - 14);
  }
}

export default function WebcamPersonTest({ cameraId, modelReady }: { cameraId: string; modelReady?: boolean }) {
  const [status, setStatus] = useState<"idle" | "starting" | "running">("idle");
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [sourceMode, setSourceMode] = useState<"webcam" | "video">("webcam");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [finished, setFinished] = useState(false);
  const [progress, setProgress] = useState({ current: 0, duration: 0 });
  const [summary, setSummary] = useState({ maxPeople: 0, localTracks: 0, members: [] as string[] });
  const [result, setResult] = useState<WebcamResult | null>(null);
  const [bufferReady, setBufferReady] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [metrics, setMetrics] = useState({ frames: 0, inferenceFps: 0, playbackFps: 0, latency: 0 });
  const video = useRef<HTMLVideoElement>(null);
  const output = useRef<HTMLCanvasElement>(null);
  const capture = useRef<HTMLCanvasElement | null>(null);
  const inference = useRef<HTMLCanvasElement | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const fileUrl = useRef<string | null>(null);
  const endedAt = useRef<number | null>(null);
  const finishing = useRef(false);
  const totals = useRef({ maxPeople: 0, tracks: new Set<string>(), members: new Set<string>() });
  const session = useRef<string | null>(null);
  const generation = useRef(0);
  const timer = useRef<number>();
  const animation = useRef<number>();
  const request = useRef<AbortController | null>(null);
  const frames = useRef<BufferedFrame[]>([]);
  const samples = useRef<DetectionSample[]>([]);
  const capturePending = useRef(false);
  const lastCapture = useRef(0);
  const lastInference = useRef(-1);
  const lastMediaTime = useRef(-1);
  const lastRendered = useRef(-1);
  const lastHud = useRef(0);
  const startedAt = useRef(0);
  const processed = useRef(0);
  const played = useRef(0);
  const playbackWindow = useRef({ time: 0, frames: 0, fps: 0 });
  const latency = useRef(0);

  function stop(updateUI = true, preserveOutput = false) {
    generation.current += 1;
    window.clearTimeout(timer.current);
    if (animation.current !== undefined) window.cancelAnimationFrame(animation.current);
    request.current?.abort();
    request.current = null;
    const endedSession = session.current;
    session.current = null;
    if (endedSession) void fetch(`/api/cv/webcam/${cameraId}/sessions/${endedSession}`, { method: "DELETE", keepalive: true }).catch(() => {});
    stream.current?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
    stream.current = null;
    frames.current.forEach((frame) => frame.bitmap.close());
    frames.current = [];
    samples.current = [];
    capturePending.current = false;
    if (video.current) {
      video.current.pause(); video.current.srcObject = null;
      video.current.removeAttribute("src"); video.current.load();
    }
    if (fileUrl.current) { URL.revokeObjectURL(fileUrl.current); fileUrl.current = null; }
    endedAt.current = null;
    finishing.current = false;
    for (const canvas of [preserveOutput ? null : output.current, capture.current, inference.current]) {
      canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    }
    if (updateUI) {
      setStatus("idle"); setMessage("");
      if (!preserveOutput) { setResult(null); setBufferReady(false); setFinished(false); }
    }
  }

  useEffect(() => {
    let active = true;
    navigator.mediaDevices?.enumerateDevices().then((list) => {
      if (active) setDevices(list.filter((device) => device.kind === "videoinput"));
    }).catch(() => {});
    return () => { active = false; stop(false); };
  }, []);

  function tick(now: number, token: number) {
    if (token !== generation.current || !session.current) return;
    const source = video.current;
    if (source && !source.paused && !source.ended && source.readyState >= 2 && source.videoWidth && source.videoHeight &&
        !capturePending.current && now - lastCapture.current >= 1000 / CAPTURE_FPS) {
      lastCapture.current = now - ((now - lastCapture.current) % (1000 / CAPTURE_FPS));
      capturePending.current = true;
      const canvas = capture.current || document.createElement("canvas");
      capture.current = canvas;
      const scale = Math.min(1, 640 / Math.max(source.videoWidth, source.videoHeight));
      const width = Math.round(source.videoWidth * scale), height = Math.round(source.videoHeight * scale);
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      canvas.getContext("2d")?.drawImage(source, 0, 0, canvas.width, canvas.height);
      void createImageBitmap(canvas).then((bitmap) => {
        if (token !== generation.current) { bitmap.close(); return; }
        frames.current.push({ time: now, bitmap });
        while (frames.current.length > MAX_BUFFER_FRAMES) frames.current.shift()?.bitmap.close();
      }).catch(() => {
        if (token === generation.current) { stop(); setError("Could not buffer video pictures. Start again to retry."); }
      }).finally(() => { if (token === generation.current) capturePending.current = false; });
    }
    const target = now - PLAYBACK_DELAY_MS;
    const index = frameIndexAtTime(frames.current, target);
    let visibleResult: WebcamResult | null = null;
    if (index >= 0 && output.current) {
      const frame = frames.current[index];
      if (target - frame.time < 250) {
        visibleResult = detectionAtTime(samples.current, frame.time);
        if (frame.time !== lastRendered.current) {
          drawFrame(output.current, frame, visibleResult);
          lastRendered.current = frame.time;
          played.current += 1;
        }
      }
      for (let i = 0; i < index; i += 1) frames.current.shift()?.bitmap.close();
    }
    if (now - playbackWindow.current.time >= 1000) {
      playbackWindow.current.fps = (played.current - playbackWindow.current.frames) * 1000 / Math.max(1, now - playbackWindow.current.time);
      playbackWindow.current.time = now;
      playbackWindow.current.frames = played.current;
    }
    if (now - lastHud.current >= 250) {
      lastHud.current = now;
      setBufferReady(played.current > 0);
      setResult(visibleResult);
      setMetrics({ frames: processed.current, inferenceFps: processed.current * 1000 / Math.max(1, now - startedAt.current),
        playbackFps: playbackWindow.current.fps, latency: latency.current });
      if (sourceMode === "video" && source && Number.isFinite(source.duration)) {
        setProgress({ current: source.currentTime, duration: source.duration });
      }
      setSummary({ maxPeople: totals.current.maxPeople, localTracks: totals.current.tracks.size, members: Array.from(totals.current.members) });
    }
    if (endedAt.current !== null && target >= endedAt.current && !request.current) {
      if (!finishing.current) { finishing.current = true; void finishVideo(token); }
      return;
    }
    animation.current = window.requestAnimationFrame((next) => tick(next, token));
  }

  async function finishVideo(token: number) {
    const currentSession = session.current;
    if (!currentSession) return;
    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 20000);
    let failureMessage = "";
    try {
      const response = await fetch(`/api/cv/webcam/${cameraId}/sessions/${currentSession}/finish`, {
        method: "POST", signal: controller.signal,
      });
      if (!response.ok) throw new Error("Final face-crop batch could not complete. Replay the test to retry.");
      const final = await response.json();
      if (token !== generation.current) return;
      for (const member of final.verified_members || []) totals.current.members.add(`${member.member_name} · ${member.member_id}`);
    } catch (failure) {
      failureMessage = failure instanceof Error ? failure.message : "Final identity check failed.";
    } finally {
      window.clearTimeout(timeout);
      if (token === generation.current) {
        stop(true, true);
        setSummary({ maxPeople: totals.current.maxPeople, localTracks: totals.current.tracks.size, members: Array.from(totals.current.members) });
        setFinished(true);
        if (failureMessage) setMessage(failureMessage);
      }
    }
  }

  async function analyze(token: number) {
    if (token !== generation.current || !session.current || endedAt.current !== null) return;
    const frame = frames.current[frames.current.length - 1];
    const source = sourceMode === "video" ? video.current : null;
    if (!frame || frame.time <= lastInference.current || document.hidden ||
        (source && (source.paused || source.currentTime <= lastMediaTime.current))) {
      timer.current = window.setTimeout(() => void analyze(token), 100);
      return;
    }
    lastInference.current = frame.time;
    const frameStarted = performance.now();
    let retryDelay = 200;
    let timeout: number | undefined;
    try {
      const canvas = inference.current || document.createElement("canvas");
      inference.current = canvas;
      // Saved CCTV needs its original face detail; playback still uses small, bounded bitmaps.
      const dimensions = source ? fitFrameDimensions(source.videoWidth, source.videoHeight) :
        { width: frame.bitmap.width, height: frame.bitmap.height };
      if (canvas.width !== dimensions.width || canvas.height !== dimensions.height) {
        canvas.width = dimensions.width; canvas.height = dimensions.height;
      }
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Your browser could not capture the video picture.");
      const observationTime = source ? performance.now() : frame.time;
      const sourceTimestamp = source ? source.currentTime : frame.time / 1000;
      if (source) lastMediaTime.current = sourceTimestamp;
      context.drawImage(source || frame.bitmap, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(
        (value) => value ? resolve(value) : reject(new Error("Could not capture a video frame.")), "image/jpeg", 0.9,
      ));
      if (token !== generation.current || !session.current) return;
      const controller = new AbortController();
      request.current = controller;
      timeout = window.setTimeout(() => controller.abort(), 20000);
      const body = new FormData();
      body.append("file", blob, "webcam.jpg");
      body.append("session_id", session.current);
      body.append("timestamp_sec", String(sourceTimestamp));
      const response = await fetch(`/api/cv/webcam/${cameraId}/detect`, { method: "POST", body, signal: controller.signal });
      if (token !== generation.current) return;
      if (response.status === 429) { retryDelay = 1000; setMessage("Detector busy; video playback continues."); return; }
      if (!response.ok) {
        const details = await response.json().catch(() => null);
        throw new Error(typeof details?.detail === "string" ? details.detail : `Detection failed (HTTP ${response.status}). Check the backend connection.`);
      }
      const next: WebcamResult = await response.json();
      if (token !== generation.current) return;
      samples.current.push({ time: observationTime, result: next });
      while (samples.current.length > 20) samples.current.shift();
      processed.current += 1;
      totals.current.maxPeople = Math.max(totals.current.maxPeople, next.person_count);
      for (const person of next.persons) {
        totals.current.tracks.add(person.local_track_id || `${cameraId}_T_${person.track_id}`);
        if (person.verification_state === "VERIFIED" && person.member_id) {
          totals.current.members.add(`${person.member_name || "Member"} · ${person.member_id}`);
        }
      }
      for (const member of next.retired_identities || []) totals.current.members.add(`${member.member_name} · ${member.member_id}`);
      latency.current = Math.round(performance.now() - frameStarted);
      setMessage("");
    } catch (failure) {
      if (token !== generation.current) return;
      setMessage(failure instanceof Error && failure.name === "AbortError" ? "Detection timed out; retrying while video continues." :
        failure instanceof Error ? failure.message : "Detection failed; retrying while video continues.");
      retryDelay = 1500;
    } finally {
      window.clearTimeout(timeout);
      if (token === generation.current && session.current) {
        request.current = null;
        timer.current = window.setTimeout(() => void analyze(token), Math.max(10, retryDelay - (performance.now() - frameStarted)));
      }
    }
  }

  async function start() {
    if (status !== "idle") return;
    const token = ++generation.current;
    setStatus("starting"); setError(""); setMessage(""); setResult(null); setBufferReady(false); setFinished(false);
    setProgress({ current: 0, duration: 0 });
    totals.current = { maxPeople: 0, tracks: new Set<string>(), members: new Set<string>() };
    setSummary({ maxPeople: 0, localTracks: 0, members: [] });
    setMetrics({ frames: 0, inferenceFps: 0, playbackFps: 0, latency: 0 });
    processed.current = 0; played.current = 0; lastInference.current = -1; lastMediaTime.current = -1;
    lastRendered.current = -1; lastCapture.current = 0;
    try {
      if (!video.current) throw new Error("Video preview is unavailable.");
      if (sourceMode === "video") {
        if (!selectedFile) throw new Error("Choose a video file first.");
        fileUrl.current = URL.createObjectURL(selectedFile);
        video.current.srcObject = null;
        video.current.src = fileUrl.current;
        video.current.playbackRate = 1;
      } else {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("Webcam access needs HTTPS or localhost.");
        const media = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
          width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 },
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" }),
        } });
        if (token !== generation.current) { media.getTracks().forEach((track) => track.stop()); return; }
        stream.current = media;
        media.getVideoTracks().forEach((track) => { track.onended = () => {
          if (token === generation.current) { stop(); setError("Webcam disconnected. Reconnect it and start again."); }
        }; });
        video.current.srcObject = media;
      }
      session.current = crypto.randomUUID();
      await video.current.play();
      if (token !== generation.current) return;
      startedAt.current = performance.now();
      playbackWindow.current = { time: startedAt.current, frames: 0, fps: 0 };
      lastHud.current = 0;
      setStatus("running");
      navigator.mediaDevices?.enumerateDevices().then((list) => {
        if (token === generation.current) setDevices(list.filter((device) => device.kind === "videoinput"));
      }).catch(() => {});
      animation.current = window.requestAnimationFrame((now) => tick(now, token));
      void analyze(token);
    } catch (failure) {
      if (token !== generation.current) return;
      stop();
      const name = failure instanceof Error ? failure.name : "";
      setError(name === "NotAllowedError" ? "Camera permission denied. Allow camera access for this site, then start again." :
        name === "NotFoundError" ? "No webcam found. Connect a camera and start again." :
        name === "NotReadableError" ? "This webcam is unavailable or in use by another app. Close that app and retry." :
        sourceMode === "video" ? "This video could not be played. Try an H.264 MP4 or WebM file." :
        failure instanceof Error ? failure.message : "Could not open the webcam.");
    }
  }

  const active = status !== "idle";
  return (
    <section id="webcam-test" className="space-y-5 rounded-2xl border border-slate-200 bg-white p-4 md:p-6" aria-label="Webcam and video recognition test">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-700">Person and face recognition test · {cameraId}</span>
          <h2 className="mt-1 text-xl font-bold">Test a webcam or saved video</h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">ByteTrack follows each person first. Three clear face crops must match an active, checked-in member before their name and ID appear.</p>
        </div>
        <span role="status" aria-live="polite" className={`rounded-full px-3 py-2 text-xs font-bold ${result ? result.person_count ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800" : "bg-slate-100 text-slate-600"}`}>
          {finished ? "Video test complete" : result ? result.person_count ? `${result.person_count} person${result.person_count > 1 ? "s" : ""} detected` : "No person detected" : status === "starting" ? "Opening source…" : status === "running" ? bufferReady ? "Detection catching up…" : "Buffering preview…" : "Test stopped"}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-xs font-semibold text-slate-600">Test source
          <select aria-label="Test source" value={sourceMode} disabled={active} onChange={(event) => {
            stop(); setSourceMode(event.target.value as "webcam" | "video"); setError("");
            setSummary({ maxPeople: 0, localTracks: 0, members: [] });
            setProgress({ current: 0, duration: 0 });
            setMetrics({ frames: 0, inferenceFps: 0, playbackFps: 0, latency: 0 });
          }} className="mt-1 block rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900">
            <option value="webcam">Live webcam</option><option value="video">Saved video</option>
          </select>
        </label>
        {sourceMode === "webcam" ? <label className="max-w-full text-xs font-semibold text-slate-600">Webcam device
          <select aria-label="Webcam device" value={deviceId} disabled={active} onChange={(event) => setDeviceId(event.target.value)}
            className="mt-1 block max-w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900">
            <option value="">Default webcam</option>
            {devices.map((device, index) => <option key={device.deviceId || index} value={device.deviceId}>{device.label || `Camera ${index + 1}`}</option>)}
          </select>
        </label> : <label className="max-w-full text-xs font-semibold text-slate-600">Video file
          <input aria-label="Video file" type="file" accept="video/*,.mp4,.webm,.mov,.mkv" disabled={active}
            onChange={(event) => {
              stop(); setError(""); setSelectedFile(event.target.files?.[0] || null);
              setSummary({ maxPeople: 0, localTracks: 0, members: [] });
              setProgress({ current: 0, duration: 0 });
              setMetrics({ frames: 0, inferenceFps: 0, playbackFps: 0, latency: 0 });
            }} className="mt-1 block max-w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900" />
        </label>}
        <button type="button" onClick={() => void start()} disabled={active || modelReady === false || (sourceMode === "video" && !selectedFile)} className="rounded-lg bg-[#004ac6] px-4 py-2 text-sm font-bold text-white disabled:opacity-50">{sourceMode === "video" ? finished ? "Replay video test" : "Start video test" : "Start webcam test"}</button>
        <button type="button" onClick={() => stop()} disabled={!active} className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-semibold disabled:opacity-50">{sourceMode === "video" ? "Stop video test" : "Stop webcam"}</button>
        <span className="text-xs text-slate-500">Buffered playback · 1.5-second delay · up to 24 FPS</span>
      </div>
      {sourceMode === "video" && <div className="space-y-2 text-xs text-slate-600">
        <p>Choose an MP4 or WebM video. It plays at normal speed; sampled frames are sent for recognition. The full file is not uploaded or saved.</p>
        {selectedFile && <p className="break-all font-semibold">{selectedFile.name} · {(selectedFile.size / 1_048_576).toFixed(1)} MB</p>}
        {progress.duration > 0 && <div className="flex items-center gap-3">
          <progress aria-label="Video test progress" value={progress.current} max={progress.duration} className="h-2 flex-1" />
          <span>{progress.current.toFixed(1)} / {progress.duration.toFixed(1)} seconds</span>
        </div>}
      </div>}
      {modelReady === false && <p role="alert" className="rounded-lg bg-amber-50 p-3 text-sm text-amber-900">Person model unavailable. Check the backend person-model setup.</p>}
      {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
      {message && <p role="status" className="text-sm text-amber-800">{message}</p>}
      <div className="grid gap-4 lg:grid-cols-2">
        <div><h3 className="mb-2 text-sm font-bold">{sourceMode === "video" ? "Original video · normal speed" : "Live webcam"}</h3>
          <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-xl bg-slate-900">
            <video ref={video} autoPlay playsInline muted aria-label="Test source preview"
              onEnded={() => { if (session.current && sourceMode === "video") endedAt.current = performance.now(); }}
              onError={() => { if (session.current && sourceMode === "video") { stop(); setError("This video could not be decoded. Try an H.264 MP4 or WebM file."); } }}
              className="h-full w-full object-contain" />
            {!active && <p className="absolute px-4 text-center text-sm text-slate-300">{sourceMode === "video" ? finished ? "Video test complete. Replay or choose another video." : "Choose a video file and start the test." : "Start the webcam and allow camera access."}</p>}
          </div>
        </div>
        <div><h3 className="mb-2 text-sm font-bold">Buffered recognition preview</h3>
          <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-xl bg-slate-900">
            <canvas ref={output} aria-label="Person and member recognition results" className="h-full w-full object-contain" />
            {!bufferReady && <p className="absolute inset-0 flex items-center justify-center bg-slate-900 px-4 text-center text-sm text-slate-300">{active ? "Building a short playback buffer…" : "Recognition results will appear here."}</p>}
          </div>
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-4 text-sm md:grid-cols-5">
        <div><dt className="text-xs text-slate-500">Playback</dt><dd className="font-bold">{metrics.playbackFps.toFixed(1)} FPS</dd></div>
        <div><dt className="text-xs text-slate-500">Inference</dt><dd className="font-bold">{metrics.inferenceFps.toFixed(1)} FPS</dd></div>
        <div><dt className="text-xs text-slate-500">Frames analyzed</dt><dd className="font-bold">{metrics.frames}</dd></div>
        <div><dt className="text-xs text-slate-500">Model processing</dt><dd className="font-bold">{result ? `${Math.round(result.processing_ms)} ms` : "—"}</dd></div>
        <div><dt className="text-xs text-slate-500">Response time</dt><dd className="font-bold">{metrics.frames ? `${metrics.latency} ms` : "—"}</dd></div>
      </dl>
      {(active || finished || metrics.frames > 0) && <div className="rounded-xl bg-emerald-50 p-3 text-sm text-emerald-950" aria-label="Test summary">
        <p><strong>{finished ? "Completed test" : "Test summary"}</strong> · Local tracks: {summary.localTracks} · Most people in one frame: {summary.maxPeople} · Verified members: {summary.members.length}</p>
        {summary.members.length > 0 && <p className="mt-1 break-all">{summary.members.join(", ")}</p>}
      </div>}
      {result && <div className="space-y-2 text-sm" aria-label="Recognized people">
        <p className="text-xs text-slate-500">{result.recognition.message} · {result.recognition.eligible_members} eligible member{result.recognition.eligible_members === 1 ? "" : "s"}</p>
        {result.persons.map((person) => <div key={person.track_id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 p-3">
          <span className="font-semibold">{person.member_name && person.member_id ? `${person.member_name} · ${person.member_id}` : `Unknown person · ${person.local_track_id || `track ${person.track_id}`}`}</span>
          <span className="text-xs text-slate-600">{person.verification_state === "VERIFIED" ? `Verified · face score ${person.identity_score.toFixed(2)}` :
            person.identity_reason === "CONFIRMING" ? `Collecting best face crops · ${person.face_sample_count || 0}/3` : person.identity_reason === "NO_CONFIDENT_MATCH" ? "Face batch did not confidently match an enrolled member" :
            person.identity_reason === "FACE_TOO_SMALL" ? "Face below 40px; waiting for a closer view" :
            person.identity_reason === "FACE_NOT_FRONTAL" ? "Waiting for a straighter face angle" :
            person.identity_reason === "FACE_BLURRY" ? "Waiting for a sharper face" :
            person.identity_reason === "MULTIPLE_FACES" ? "More than one face in this body crop; skipped" :
            person.identity_reason === "NO_ELIGIBLE_MEMBERS" ? "Enroll and check in a member to identify them" : person.identity_reason === "FACE_MODELS_UNAVAILABLE" ? "Face models unavailable" : "Looking for a clear face…"}</span>
        </div>)}
      </div>}
      <p className="text-xs text-slate-500">YOLO → ByteTrack · targets 5 analysis FPS with no queued requests · top 3 face crops → one SFace batch · score ≥ 0.60 and margin ≥ 0.08 on all 3 frames. Video plays independently.</p>
    </section>
  );
}

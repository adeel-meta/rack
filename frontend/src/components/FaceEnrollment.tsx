"use client";

import React, { useEffect, useRef, useState } from "react";
import { apiFetch } from "@/lib/api";

export type FacePose = "front" | "left" | "right";
export interface FacePhoto { pose: FacePose; image: string; }
export interface FaceReadiness {
  enrollment_enabled: boolean;
  models_ready: boolean;
  message: string;
  auto_score_enabled: boolean;
}

const STEPS: { pose: FacePose; label: string; help: string }[] = [
  { pose: "front", label: "Front", help: "Look straight ahead with your whole face visible." },
  { pose: "left", label: "Slight left", help: "Turn your head slightly to your left. Keep both eyes visible." },
  { pose: "right", label: "Slight right", help: "Turn your head slightly to your right. Keep both eyes visible." },
];

export default function FaceEnrollment({ photos, onChange, disabled = false,
  onBusyChange }: {
  photos: FacePhoto[];
  onChange: (photos: FacePhoto[]) => void;
  disabled?: boolean;
  onBusyChange: (busy: boolean) => void;
}) {
  const [readiness, setReadiness] = useState<FaceReadiness | null>(null);
  const [pose, setPose] = useState<FacePose>("front");
  const [busy, setBusy] = useState(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [notice, setNotice] = useState("");
  const [feedback, setFeedback] = useState<Partial<Record<FacePose, string>>>({});
  const stream = useRef<MediaStream | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const generation = useRef(0);
  const cameraAttempt = useRef(0);
  const busyRef = useRef(false);

  useEffect(() => {
    let active = true;
    apiFetch<FaceReadiness>("/api/face/readiness")
      .then((result) => { if (active) setReadiness(result); })
      .catch((error) => { if (active) setNotice(error.message); });
    return () => {
      active = false;
      generation.current += 1;
      cameraAttempt.current += 1;
      stream.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    if (disabled) {
      cameraAttempt.current += 1;
      stream.current?.getTracks().forEach((track) => track.stop());
      stream.current = null;
      if (video.current) video.current.srcObject = null;
      setCameraOn(false);
      setCameraStarting(false);
    }
  }, [disabled]);

  const ready = readiness?.enrollment_enabled && readiness.models_ready;
  const locked = disabled || busy;
  const captureLocked = locked || !ready;

  function stopCamera() {
    cameraAttempt.current += 1;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setCameraOn(false);
    setCameraStarting(false);
  }

  async function startCamera() {
    const attempt = ++cameraAttempt.current;
    setNotice("");
    setCameraStarting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Webcam capture needs HTTPS or localhost. You can upload photos instead.");
      }
      const next = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 1280 }, audio: false });
      if (attempt !== cameraAttempt.current) {
        next.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.current = next;
      if (video.current) video.current.srcObject = next;
      setCameraOn(true);
    } catch (error) {
      if (attempt === cameraAttempt.current) {
        setNotice(error instanceof Error ? `${error.message} Upload JPEG or PNG photos if the webcam is unavailable.` : "Camera unavailable. Upload photos instead.");
      }
    } finally {
      if (attempt === cameraAttempt.current) setCameraStarting(false);
    }
  }

  async function validate(image: string | Promise<string>, target: FacePose) {
    if (busyRef.current) return;
    busyRef.current = true;
    const current = generation.current;
    setBusy(true);
    onBusyChange(true);
    onChange(photos.filter((photo) => photo.pose !== target));
    setFeedback((old) => ({ ...old, [target]: "Checking photo…" }));
    try {
      const dataUrl = await image;
      if (current !== generation.current) return;
      await apiFetch("/api/face/validate-photo", {
        method: "POST",
        body: JSON.stringify({ pose: target, image: dataUrl }),
      });
      if (current !== generation.current) return;
      onChange([...photos.filter((photo) => photo.pose !== target), { pose: target, image: dataUrl }]);
      setFeedback((old) => ({ ...old, [target]: "Clear face accepted" }));
      const next = STEPS.find((step) => step.pose !== target && !photos.some((photo) => photo.pose === step.pose));
      if (next) setPose(next.pose);
    } catch (error) {
      if (current === generation.current) setFeedback((old) => ({ ...old, [target]: error instanceof Error ? error.message : "Photo could not be checked. Retake it." }));
    } finally {
      if (current === generation.current) {
        busyRef.current = false;
        setBusy(false);
        onBusyChange(false);
      }
    }
  }

  async function upload(event: React.ChangeEvent<HTMLInputElement>, target: FacePose) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || busyRef.current) return;
    if (!["image/jpeg", "image/png"].includes(file.type) || file.size > 6_000_000) {
      setFeedback((old) => ({ ...old, [target]: "Choose a JPEG or PNG under 6 MB." }));
      return;
    }
    const dataUrl = new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read this file. Try another photo."));
      reader.readAsDataURL(file);
    });
    void validate(dataUrl, target);
  }

  function capture() {
    const source = video.current;
    if (!source?.videoWidth || !source.videoHeight) {
      setNotice("Wait for the camera picture before capturing.");
      return;
    }
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 1600 / Math.max(source.videoWidth, source.videoHeight));
    canvas.width = Math.round(source.videoWidth * scale);
    canvas.height = Math.round(source.videoHeight * scale);
    canvas.getContext("2d")?.drawImage(source, 0, 0, canvas.width, canvas.height);
    void validate(canvas.toDataURL("image/jpeg", 0.9), pose);
  }

  return (
    <section className="space-y-4" aria-label="Face enrollment">
      <div className="flex items-center justify-between gap-2">
        <h2 className="font-bold text-[#0b1c30]">Face enrollment</h2>
        <span className="text-xs font-semibold text-[#004ac6]">{photos.length}/3 photos</span>
      </div>
      <p className="text-xs text-slate-600">Capture three angles in even lighting. Only face templates are saved. Photos stay in this form until you save or close it.</p>
      {readiness && !ready && <p role="status" className="text-xs rounded-lg bg-amber-50 p-3 text-amber-900">{readiness.message}</p>}
      <div className="grid grid-cols-3 gap-2">
        {STEPS.map((step) => {
          const photo = photos.find((item) => item.pose === step.pose);
          return <div key={step.pose} className={`rounded-lg border p-2 ${pose === step.pose ? "border-blue-600 bg-blue-50" : "border-slate-200"}`}>
            <button type="button" onClick={() => setPose(step.pose)} disabled={locked}
              aria-pressed={pose === step.pose} className="w-full text-left text-xs font-bold">{step.label}</button>
            {photo ? <img src={photo.image} alt={`${step.label} enrollment preview`} className="mt-2 aspect-square w-full rounded object-cover" /> :
              <div className="mt-2 flex aspect-square items-center justify-center rounded bg-slate-100 text-xs text-slate-500">{step.label}</div>}
            <label className={`mt-2 block text-center text-xs font-semibold ${captureLocked ? "text-slate-400" : "text-blue-700 cursor-pointer"}`}>
              {photo ? "Replace photo" : "Upload photo"}
              <input aria-label={`Upload ${step.label.toLowerCase()} photo`} type="file" accept="image/jpeg,image/png" className="sr-only"
                disabled={captureLocked} onChange={(event) => void upload(event, step.pose)} />
            </label>
            <p aria-live="polite" className={`mt-1 break-words text-[11px] ${photo ? "text-emerald-700" : "text-slate-600"}`}>{feedback[step.pose]}</p>
          </div>;
        })}
      </div>
      <p className="text-xs font-semibold text-slate-700">{STEPS.find((step) => step.pose === pose)?.help}</p>
      <video ref={video} autoPlay playsInline muted hidden={!cameraOn} className="aspect-video w-full rounded-lg bg-slate-900" />
      <div className="flex flex-wrap gap-2">
        {cameraOn ? <>
          <button type="button" disabled={captureLocked} onClick={capture} className="rounded-lg bg-blue-700 px-3 py-2 text-xs font-bold text-white disabled:opacity-50">Capture {STEPS.find((step) => step.pose === pose)?.label.toLowerCase()}</button>
          <button type="button" onClick={stopCamera} className="rounded-lg border px-3 py-2 text-xs">Stop camera</button>
        </> : <button type="button" disabled={captureLocked || cameraStarting} onClick={() => void startCamera()}
          className="rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold disabled:opacity-50">{cameraStarting ? "Opening camera…" : "Use webcam"}</button>}
      </div>
      {notice && <p role="status" className="text-xs text-red-700">{notice}</p>}
      {photos.length === 3 && <p className="text-xs font-semibold text-emerald-700">Three photos ready. Save to finish enrollment.</p>}
    </section>
  );
}

export const PLAYBACK_DELAY_MS = 1500;
export const CAPTURE_FPS = 24;
export const MAX_BUFFER_FRAMES = 72;

export function fitFrameDimensions(width: number, height: number, maxEdge = 1920, maxPixels = 2_073_600) {
  const scale = Math.min(1, maxEdge / Math.max(width, height), Math.sqrt(maxPixels / (width * height)));
  return { width: Math.floor(width * scale), height: Math.floor(height * scale) };
}

export interface WebcamPerson {
  confidence: number;
  bbox: [number, number, number, number];
  source: string;
  track_id: number;
  local_track_id?: string;
  identity_epoch?: number;
  face_sample_count?: number;
  face_batch_done?: boolean;
  member_id: string | null;
  member_name: string | null;
  verification_state: string;
  identity_score: number;
  identity_reason: string;
}

export interface WebcamResult {
  camera_id: string;
  width: number;
  height: number;
  person_count: number;
  processing_ms: number;
  model: string;
  persons: WebcamPerson[];
  recognition: { available: boolean; eligible_members: number; message: string };
  retired_identities?: { member_id: string; member_name: string; local_track_id: string }[];
}

export interface DetectionSample { time: number; result: WebcamResult; }

export function frameIndexAtTime(frames: { time: number }[], target: number): number {
  let index = -1;
  for (let i = 0; i < frames.length && frames[i].time <= target; i += 1) index = i;
  return index;
}

export function detectionAtTime(samples: DetectionSample[], timestamp: number): WebcamResult | null {
  const index = frameIndexAtTime(samples, timestamp);
  if (index < 0) return null;
  const before = samples[index];
  const after = samples[index + 1];
  const age = timestamp - before.time;
  const gap = after ? after.time - before.time : Infinity;
  // Do not keep stale boxes on moving video when inference falls behind.
  if (age > 800 && (!after || gap > 1600)) return null;
  const persons = before.result.persons.flatMap((person) => {
    const next = after?.result.persons.find((candidate) => candidate.track_id === person.track_id &&
      candidate.identity_epoch === person.identity_epoch);
    if (after && !next && age > Math.min(350, gap / 2)) return [];
    if (!next || gap > 1600 || gap <= 0) return [person];
    const amount = Math.max(0, Math.min(1, age / gap));
    const bbox = person.bbox.map((coordinate, i) => coordinate + (next.bbox[i] - coordinate) * amount) as WebcamPerson["bbox"];
    // Identity comes from the already-confirmed earlier observation, never a future match.
    return [{ ...person, bbox }];
  });
  return { ...before.result, persons, person_count: persons.length };
}

"""Bounded-memory, read-only person/identity diagnostics for complete recordings.

Optional optimized runtimes are analysis dependencies, not production configuration.
Multiple consecutive chunks require explicit original source-time offsets so a file
boundary does not reset an otherwise continuous camera track.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import psutil

from app.config import settings
from app.cv.byte_tracker import ByteTrackMultiCameraTracker
from app.cv.calibration import polygon_error
from app.cv.detector import AllRackDetector, Detection, _nms_boxes, _unletterbox_box, in_ignore_zone
from app.cv.face_service import enrolled_roster
from app.cv.track_identity import TrackIdentityService
from app.db.database import SessionLocal


class OptimizedPeopleDetector:
    def __init__(self, model_path, runtime, threads):
        self.runtime = runtime
        if runtime == "openvino":
            import openvino as ov
            core = ov.Core()
            model = core.read_model(str(model_path))
            self.compiled = core.compile_model(model, "CPU", {
                "INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1,
                "INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY",
            })
            self.request = self.compiled.create_infer_request()
        else:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                                providers=["CPUExecutionProvider"])

    def detect(self, bgr, ignore_zones=()):
        height, width = bgr.shape[:2]
        scale = min(640 / width, 640 / height)
        sw, sh = round(width * scale), round(height * scale)
        px, py = (640-sw)//2, (640-sh)//2
        rgb = cv2.cvtColor(cv2.resize(bgr, (sw, sh)), cv2.COLOR_BGR2RGB)
        padded = cv2.copyMakeBorder(rgb, py, 640-sh-py, px, 640-sw-px,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        if self.runtime == "openvino":
            pred = self.request.infer({0: tensor})[self.compiled.output(0)][0]
        else:
            pred = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0][0]
        # Preserve the existing COCO argmax, score gates, geometry, and person NMS.
        classes, scores = pred[4:].argmax(axis=0), pred[4:].max(axis=0)
        chosen = (classes == 0) & (scores >= settings.person_tracking_conf_threshold)
        boxes, scores = pred[:4, chosen].T.copy(), scores[chosen]
        if not len(boxes):
            return []
        center = boxes[:, :2].copy()
        boxes[:, :2] = (center - boxes[:, 2:]/2) / 640
        boxes[:, 2:] = (center + boxes[:, 2:]/2) / 640
        boxes = np.clip(boxes, 0, 1)
        output = []
        full_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for index in _nms_boxes(boxes, scores, settings.person_nms_iou)[:30]:
            box = boxes[index]
            if box[2]-box[0] <= .005 or box[3]-box[1] <= .01:
                continue
            restored = _unletterbox_box(tuple(float(v) for v in box), bgr.shape, scale, px, py)
            if restored[2] <= restored[0] or restored[3] <= restored[1]:
                continue
            if in_ignore_zone(restored, ignore_zones):
                continue
            score = round(float(scores[index]), 4)
            output.append(Detection(3, "Person", score, restored,
                                    AllRackDetector.compute_appearance_histogram(full_rgb, restored),
                                    source="COCO_PERSON", tracking_only=score < settings.person_conf_threshold))
        return output


class MeasuredIdentity(TrackIdentityService):
    def __init__(self):
        super().__init__()
        self.quality = Counter()
        self.accepted_sizes = []
        self.feature_calls = 0
        self.batch_calls = 0

    def _candidate(self, body, timestamp):
        candidate, reason = super()._candidate(body, timestamp)
        self.quality[reason] += 1
        if candidate is not None:
            self.accepted_sizes.append(candidate.size_px)
        return candidate, reason

    def _candidate_embedding(self, candidate):
        self.feature_calls += 1
        return super()._candidate_embedding(candidate)

    def _resolve_batch(self, track, templates):
        self.batch_calls += 1
        return super()._resolve_batch(track, templates)


def distribution(values):
    if not values:
        return {"count": 0, "mean": 0, "p50": 0, "p95": 0, "max": 0}
    return {"count": len(values), "mean": round(float(np.mean(values)), 3),
            "p50": round(float(np.percentile(values, 50)), 3),
            "p95": round(float(np.percentile(values, 95)), 3), "max": round(float(max(values)), 3)}


def public_track(track):
    return {"local_track_id": track.local_track_id, "identity_epoch": track.identity_epoch,
            "bbox": [round(float(x), 6) for x in track.bbox_xyxy], "confidence": track.confidence,
            "partial_observation": track.partial_observation,
            "member_id": track.member_id, "verification_state": track.verification_state,
            "face_samples": track.face_sample_count, "face_batches": track.face_batch_count,
            "identity_reason": track.face_feedback, "match_score": track.match_score}


def inside_source_gap(timestamp, gaps, sampling_interval):
    # The fps filter repeats pictures across missing source packets. Those repeats
    # are useful for playback but cannot count as independent face observations.
    return any(gap["before_sec"]-sampling_interval <= timestamp <= gap["after_sec"]+sampling_interval
               for gap in gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--offsets", nargs="+", type=float)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime", choices=("openvino", "onnx"), default="onnx")
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hardware-decode", action="store_true")
    parser.add_argument("--vaapi-device", default="/dev/dri/renderD128")
    parser.add_argument("--vaapi-driver")
    parser.add_argument("--timing-audit")
    parser.add_argument("--ignore-zones", type=Path, help="JSON array of normalized ignore polygons")
    parser.add_argument("--no-fuse-score", action="store_true", help="Use IoU alone for offline association")
    parser.add_argument("--new-track-threshold", type=float, default=settings.person_conf_threshold)
    args = parser.parse_args()
    offsets = args.offsets or ([0.] if len(args.videos) == 1 else [])
    if len(offsets) != len(args.videos) or not 5 <= args.fps <= 10:
        parser.error("Provide one original source offset per video, and FPS between 5 and 10")
    if any(not np.isfinite(t) or t < 0 for t in offsets) or any(b <= a for a, b in zip(offsets, offsets[1:])):
        parser.error("Offsets must be finite, non-negative, and strictly increasing")
    if not settings.person_conf_threshold <= args.new_track_threshold <= 1:
        parser.error("New-track threshold must be between the person high-score threshold and 1")
    ignore_zones = []
    if args.ignore_zones:
        try:
            ignore_zones = json.loads(args.ignore_zones.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read ignore zones: {exc}")
        if not isinstance(ignore_zones, list) or any(polygon_error(polygon) for polygon in ignore_zones):
            parser.error("Ignore zones must be an array of valid normalized polygons")
    os.nice(10)
    cv2.setNumThreads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "snapshots").mkdir(exist_ok=True)
    if (output / "frames.jsonl").exists():
        parser.error("Output already contains frame results; choose a new output directory")
    detector = OptimizedPeopleDetector(args.model, args.runtime, args.threads)
    gaps = json.loads(Path(args.timing_audit).read_text()).get("gaps", []) if args.timing_audit else []
    skipped_gap_frames = 0
    tracker = ByteTrackMultiCameraTracker(tracking_fps=args.fps, fuse_score=not args.no_fuse_score,
                                          new_track_threshold=args.new_track_threshold)
    identity = MeasuredIdentity()
    catalogue, parts = {}, []
    started, cpu_started = time.monotonic(), time.process_time()
    child_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    me = psutil.Process()
    max_rss = 0
    roster, templates, refresh_at = [], {}, -1.

    def record_track(track, timestamp, part, observed=True):
        key = f"{track.local_track_id}:{track.identity_epoch}"
        if key not in catalogue and not track.confirmed:
            return
        item = catalogue.setdefault(key, {"local_track_id": track.local_track_id,
                                          "identity_epoch": track.identity_epoch,
                                          "first_sec": timestamp, "last_sec": timestamp,
                                          "observations": 0, "parts": [], "member_id": None,
                                          "max_face_samples": 0, "max_face_batches": 0})
        if observed:
            item["last_sec"] = timestamp
            item["observations"] += 1
        if part not in item["parts"]:
            item["parts"].append(part)
        item["max_face_samples"] = max(item["max_face_samples"], track.face_sample_count)
        item["max_face_batches"] = max(item["max_face_batches"], track.face_batch_count)
        item["verification_state"] = track.verification_state
        if track.member_id:
            item.update(member_id=track.member_id, match_score=track.match_score)

    with (output / "frames.jsonl").open("w") as journal:
        for part_number, (video, offset) in enumerate(zip(args.videos, offsets), 1):
            metadata = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=width,height:format=duration", "-of", "json", video]))
            width, height = metadata["streams"][0]["width"], metadata["streams"][0]["height"]
            duration = float(metadata["format"]["duration"])
            command = ["ffmpeg", "-nostdin", "-v", "warning"]
            if args.hardware_decode:
                command += ["-hwaccel", "vaapi", "-hwaccel_device", args.vaapi_device]
            command += ["-threads", "1", "-i", video, "-an", "-sn", "-vf", f"fps={args.fps}",
                        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
            log = (output / f"decoder_part_{part_number:02d}.log").open("w")
            decoder_env = dict(os.environ)
            if args.vaapi_driver:
                decoder_env["LIBVA_DRIVER_NAME"] = args.vaapi_driver
            decoder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log,
                                       env=decoder_env, bufsize=width*height*6)
            before_quality, before_features, before_batches = identity.quality.copy(), identity.feature_calls, identity.batch_calls
            part_start, index, next_snapshot, refresh_wall = time.monotonic(), 0, 0., 0.
            counts, detect_ms, identity_ms, decode_ms, seen = [], [], [], [], set()
            try:
                while True:
                    before = time.perf_counter()
                    content = decoder.stdout.read(width*height*3)
                    if not content:
                        break
                    if len(content) != width*height*3:
                        raise RuntimeError("Decoder returned an incomplete frame")
                    decode_ms.append((time.perf_counter()-before)*1000)
                    local_time, timestamp = index/args.fps, offset+index/args.fps
                    frame = np.frombuffer(content, np.uint8).reshape(height, width, 3)
                    if timestamp >= refresh_at:
                        with SessionLocal() as db:
                            roster, templates = enrolled_roster(db)
                        refresh_at = timestamp+30
                    source_gap = inside_source_gap(timestamp, gaps, 1/args.fps)
                    skipped_gap_frames += int(source_gap)
                    before = time.perf_counter()
                    people = [] if source_gap else detector.detect(frame, ignore_zones)
                    detect_ms.append((time.perf_counter()-before)*1000)
                    if source_gap:
                        tracker.predict(args.camera, timestamp)
                        tracks = []
                    else:
                        tracks = tracker.update(args.camera, people, timestamp_sec=timestamp, frame_size=(width, height))
                    retired = tracker.drain_retired(args.camera)
                    before = time.perf_counter()
                    identity.invalidate_unenrolled(tracker.active_tracks.get(args.camera, [])+retired, templates)
                    if templates and not source_gap:
                        identity.identify_tracks(frame, tracks, templates, timestamp)
                    identity.finalize_tracks(retired, templates)
                    identity_ms.append((time.perf_counter()-before)*1000)
                    for track in tracks:
                        seen.add(track.local_track_id)
                        record_track(track, timestamp, part_number)
                    for track in retired:
                        record_track(track, timestamp, part_number, observed=False)
                    counts.append(len(tracks))
                    journal.write(json.dumps({"part": part_number, "source_sec": round(timestamp, 3),
                                              "part_sec": local_time, "source_gap": source_gap,
                                              "tracks": [public_track(t) for t in tracks]})+"\n")
                    if local_time >= next_snapshot:
                        snapshot = cv2.resize(frame, (1280, 720))
                        for track in tracks:
                            x1,y1,x2,y2 = track.bbox_xyxy
                            a,b,c,d = round(x1*1280),round(y1*720),round(x2*1280),round(y2*720)
                            color = (90,210,90) if track.member_id else (0,180,255)
                            cv2.rectangle(snapshot,(a,b),(c,d),color,2)
                            cv2.putText(snapshot,track.member_id or track.local_track_id,(a,max(16,b-4)),
                                        cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
                        cv2.imwrite(str(output/"snapshots"/f"part_{part_number:02d}_{int(local_time):05d}.jpg"),snapshot)
                        next_snapshot += 300
                    index += 1
                    if time.monotonic()-refresh_wall >= 15:
                        refresh_wall = time.monotonic()
                        max_rss = max(max_rss, me.memory_info().rss)
                        state = {"status": "running", "part": part_number, "part_source_sec": round(local_time,1),
                                 "part_duration_sec": duration, "frames": index, "wall_sec": round(refresh_wall-started,1),
                                 "analysis_fps": round(index/(refresh_wall-part_start),2),
                                 "rss_mb": round(me.memory_info().rss/1_048_576,1),
                                 "eligible_members": len(templates), "sface_batches": identity.batch_calls}
                        (output/"progress.json").write_text(json.dumps(state,indent=2))
                        print(json.dumps(state),flush=True)
                        journal.flush()
                if decoder.wait() != 0:
                    raise RuntimeError(f"Decoder failed; inspect {log.name}")
            finally:
                if decoder.poll() is None:
                    decoder.kill(); decoder.wait()
                decoder.stdout.close(); log.close()
            part_report = {"part": part_number, "video": Path(video).name, "source_offset_sec": offset,
                           "format_duration_sec": duration, "frames": index, "source_width": width, "source_height": height,
                           "wall_sec": round(time.monotonic()-part_start,2), "visible_tracks": sorted(seen),
                           "people_per_frame": distribution(counts), "detection_ms": distribution(detect_ms),
                           "identity_ms": distribution(identity_ms), "decode_wait_ms": distribution(decode_ms),
                           "face_quality": dict(identity.quality-before_quality),
                           "feature_calls": identity.feature_calls-before_features,
                           "sface_batches": identity.batch_calls-before_batches}
            parts.append(part_report)
            (output/f"part_{part_number:02d}_summary.json").write_text(json.dumps(part_report,indent=2))
    final_timestamp = offsets[-1]+max(0,index-1)/args.fps
    final_tracks = tracker.active_tracks.get(args.camera, [])+tracker.drain_retired(args.camera)
    identity.finalize_tracks(final_tracks, templates)
    for track in final_tracks:
        record_track(track,final_timestamp,len(parts),observed=False)
    child_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {"status": "complete", "camera": args.camera, "tracking_run_id": tracker.run_id,
              "runtime": args.runtime, "precision": "FP32", "analysis_target_fps": args.fps,
              "hardware_decode": args.hardware_decode, "vaapi_driver": args.vaapi_driver,
              "source_resolution_for_face_crops": "original", "detector_input": [640,640],
              "ignore_zones": ignore_zones, "fuse_score": tracker.fuse_score,
              "new_track_threshold": tracker.new_track_threshold,
              "source_gaps": gaps, "skipped_repeated_gap_frames": skipped_gap_frames,
              "wall_sec": round(time.monotonic()-started,2), "worker_cpu_sec": round(time.process_time()-cpu_started,2),
              "decoder_cpu_sec": round(child_end.ru_utime+child_end.ru_stime-child_start.ru_utime-child_start.ru_stime,2),
              "decoder_peak_rss_mb": round(child_end.ru_maxrss/1024,1),
              "peak_rss_mb": round(max(max_rss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)/1_048_576,1),
              "eligible_members": len(templates), "face_threshold": identity.min_cosine, "face_margin": identity.min_margin,
              "parts": parts, "confirmed_local_track_count": len({t['local_track_id'] for t in catalogue.values()}),
              "identity_segment_count": len(catalogue), "face_quality": dict(identity.quality),
              "accepted_face_size_px": distribution(identity.accepted_sizes),
              "sface_feature_calls": identity.feature_calls, "sface_batches": identity.batch_calls,
              "model_proposed_member_ids": sorted({t['member_id'] for t in catalogue.values() if t['member_id']}),
              "tracks": list(catalogue.values()), "read_only": True,
              "limitations": ["Trajectories are not distinct physical people", "No ground-truth tracking or face labels supplied",
                              "No equipment action attribution without a calibrated CAM_04 station"]}
    (output/"summary.json").write_text(json.dumps(report,indent=2))
    (output/"progress.json").write_text(json.dumps({k:v for k,v in report.items() if k not in ("tracks","parts")},indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("tracks","parts")}),flush=True)


if __name__ == "__main__":
    main()

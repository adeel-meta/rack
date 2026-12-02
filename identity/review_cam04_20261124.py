"""Review CAM 04 2026-11-24 09:02-10:22 video for enrolled-member visibility.

Same gates/models as identity_pipeline.py (YuNet + SFace, FACE_MIN_W=40,
FACE_MIN_CONF=0.6, frontal rule, MEMBER_THRESH=0.40 cosine), but standalone:
samples frames across the full clip, runs YuNet, and for every face that
passes the gate extracts an SFace embedding and matches it against the 8
enrolled members in member_gallery.json.

Writes:
  review_report.json  — per-sample detections + per-member best matches
  frame_t{secs}.jpg   — annotated frames (green box = gate PASS, red = reject)
Usage (on the PC that holds the video + models):
  .venv/bin/python identity/review_cam04_20261124.py
"""
import json
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
CLIP = Path("/home/waisf/Downloads/CAM 04(192.168.2.247)_20261124_090201_102223.mkv")
YUNET = BASE / "models" / "face_detection_yunet_2023mar.onnx"
SFACE = BASE / "models" / "face_recognition_sface_2021dec.onnx"
MEMBER_GALLERY = BASE / "identity" / "member_gallery.json"
OUT = BASE / "outputs" / "cam04-20261124-review"

FACE_MIN_W = 40
FACE_MIN_CONF = 0.6
MEMBER_THRESH = 0.40
STEP_S = 60  # sample every 60 s across the whole clip


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def face_is_frontal(f):
    x, y, w, h = [float(v) for v in f[:4]]
    x_re, y_re, x_le, y_le = [float(v) for v in f[4:8]]
    if not (x + 0.15 * w <= x_re <= x + 0.85 * w and
            x + 0.15 * w <= x_le <= x + 0.85 * w):
        return False
    if not (y + 0.2 * h <= y_re <= y + 0.7 * h and
            y + 0.2 * h <= y_le <= y + 0.7 * h):
        return False
    if abs(x_re - x_le) < 0.25 * w:
        return False
    if abs(y_re - y_le) > 0.2 * h:
        return False
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gallery = []
    data = json.loads(MEMBER_GALLERY.read_text())
    for m in data.get("members", []):
        gallery.append({**m, "emb": np.array(m["embedding"], dtype=np.float32)})
    print(f"member gallery: {len(gallery)} enrolled "
          f"({', '.join(m['name'] for m in gallery)})", flush=True)

    yunet = cv2.FaceDetectorYN_create(str(YUNET), "", (320, 320), 0.5, 0.3, 5000)
    sface = cv2.FaceRecognizerSF_create(str(SFACE), "")

    cap = cv2.VideoCapture(str(CLIP))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {CLIP}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    print(f"clip: {CLIP.name} fps={fps:.2f} {W}x{H} duration={duration:.1f}s "
          f"({duration/60:.1f} min)", flush=True)
    yunet.setInputSize((W, H))

    times = list(range(0, int(duration), STEP_S))
    samples = []
    all_faces = []   # every raw YuNet detection, for size stats
    matches = []     # gate-passing faces with member match
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            samples.append({"t": t, "read_ok": False, "faces": []})
            continue
        _, faces = yunet.detect(frame)
        det_list = []
        has_face = False
        if faces is not None:
            for f in faces:
                fx, fy, fw, fh = [float(v) for v in f[:4]]
                conf = float(f[14])
                frontal = face_is_frontal(f)
                gate = bool(fw >= FACE_MIN_W and conf >= FACE_MIN_CONF and frontal)
                rec = {"x": round(fx), "y": round(fy), "w": round(fw),
                       "h": round(fh), "conf": round(conf, 2),
                       "frontal": frontal, "gate": gate}
                det_list.append(rec)
                all_faces.append({"t": t, **rec})
                if gate:
                    has_face = True
                    aligned = sface.alignCrop(frame, f)
                    emb = sface.feature(aligned).flatten().astype(np.float32)
                    best, best_score = None, -1.0
                    for m in gallery:
                        s = cosine(emb, m["emb"])
                        if s > best_score:
                            best, best_score = m, s
                    rec["member_best"] = best["name"] if best else None
                    rec["member_best_id"] = best["id"] if best else None
                    rec["member_best_score"] = round(best_score, 3)
                    rec["member_match"] = bool(best_score >= MEMBER_THRESH)
                    matches.append({"t": t, **rec})
        samples.append({"t": t, "read_ok": True, "faces": det_list})
        # Save an annotated frame whenever any face was detected, plus a
        # sparse set of clean overviews (every 10 min) for visual review.
        if det_list or (t % 600 == 0):
            vis = frame.copy()
            for d in det_list:
                col = (0, 200, 0) if d["gate"] else (0, 0, 255)
                cv2.rectangle(vis, (d["x"], d["y"]),
                              (d["x"] + d["w"], d["y"] + d["h"]), col, 3)
                lbl = (f"w={d['w']} c={d['conf']:.2f} "
                       f"{'FRONT' if d['frontal'] else 'side/back'}")
                if d.get("member_best"):
                    lbl += f" -> {d['member_best']} {d['member_best_score']:.2f}"
                cv2.putText(vis, lbl, (max(0, d["x"]), max(30, d["y"] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            mm, ss = divmod(t, 60)
            cv2.putText(vis, f"t={mm:02d}:{ss:02d}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.imwrite(str(OUT / f"frame_t{t:05d}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        if (t // STEP_S) % 10 == 0:
            print(f"  ... t={t}s ({len(samples)} samples, "
                  f"{len(all_faces)} faces so far)", flush=True)
    cap.release()

    # Per-member best match across the whole clip.
    per_member = {}
    for m in gallery:
        cands = [r for r in matches if r.get("member_best_id") == m["id"]]
        best = max(cands, key=lambda r: r["member_best_score"]) if cands else None
        per_member[m["name"]] = {
            "id": m["id"], "quality": m.get("quality"),
            "enrolled_face_w": m.get("face_w"),
            "n_gate_faces_best_match": len(cands),
            "best_score": best["member_best_score"] if best else None,
            "best_t": best["t"] if best else None,
            "matched": bool(best and best["member_best_score"] >= MEMBER_THRESH),
        }

    widths = [f["w"] for f in all_faces]
    report = {
        "clip": str(CLIP),
        "fps": round(fps, 2), "width": W, "height": H,
        "duration_s": round(duration, 1),
        "sample_step_s": STEP_S, "n_samples": len(times),
        "n_samples_read_ok": sum(1 for s in samples if s["read_ok"]),
        "n_samples_with_faces": sum(1 for s in samples if s["faces"]),
        "n_faces_total": len(all_faces),
        "n_faces_gate_pass": sum(1 for f in all_faces if f["gate"]),
        "face_widths": sorted(widths),
        "face_width_max": max(widths) if widths else None,
        "face_width_median": float(np.median(widths)) if widths else None,
        "n_faces_frontal": sum(1 for f in all_faces if f["frontal"]),
        "n_member_matches": sum(1 for r in matches if r["member_match"]),
        "per_member": per_member,
        "matches": matches,
        "samples": samples,
    }
    (OUT / "review_report.json").write_text(json.dumps(report, indent=2))
    print(f"done: {len(times)} samples, {len(all_faces)} faces, "
          f"{report['n_faces_gate_pass']} gate-pass, "
          f"{report['n_member_matches']} member matches", flush=True)
    print(f"wrote {OUT / 'review_report.json'}", flush=True)


if __name__ == "__main__":
    main()

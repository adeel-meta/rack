#!/usr/bin/env python3
"""ALL Rack identity pipeline — person tracking + face re-ID + scoring hook.

Stages
  1. Person detect + ByteTrack (buffer 60) -> raw track IDs.
  2. Face detect (YuNet) -> attach to the person track it sits in;
     auto-zoom crop from the full-res frame (face + padding, upscaled
     to 224x224) saved per identity. The wall-mural painted face
     (fixed region) is excluded.
  3. Face embedding (OpenCV SFace) -> up to 3 embeddings per track.
  4. Re-ID merge: a new track's first face is compared (cosine) against
     every existing identity's gallery; above threshold it merges into
     that identity. A track that never shows a face stays unassigned and
     becomes its own identity only if it is long enough to be real.
  4b. Member match (face recognition): each identity's first face is
     also compared against the enrolled member gallery
     (identity/member_gallery.json, built by enroll_members.py from the
     members' portrait photos). Above MEMBER_THRESH the identity is
     NAMED after that member. The name is a LOCK: once assigned it never
     changes for that identity, so events attribute to the right member
     and the identity cannot flip to someone else on a later face.
  4c. Member match (appearance ReID): the rack camera is too far for
     faces (9-41px in test.webm), so appearance (body/clothes, yolo26n-
     reid) is a second signal into the SAME lock. Each tracked person's
     appearance embedding is compared against the enrolled appearance
     gallery (identity/appearance_gallery.json, built by
     enroll_appearance.py). Above APPEARANCE_THRESH the identity is
     NAMED. Face OR appearance can lock the name, whichever matches
     first. Appearance is outfit-dependent (it matches the clothes in
     the enrollment photo); face is the stable-across-days signal.
  5. Dumbbell carrying signal (dumbbell-v3 ONNX, sampled): a dumbbell
     whose centre sits inside a person's box marks that identity as
     carrying in that frame.
  6. Scoring hook (scoring.py): each identity carries a score;
     +1 RETURN, -1 MISSING, INCONCLUSIVE changes nothing. A labelled
     demo feed verifies the machinery (it is NOT real events).

Outputs (outputs/identity/):
  identities.json   per identity: tracks, frames, best face, carrying, score
  similarity.json   intra- vs inter-identity cosine stats (threshold check)
  identity_PN_face.jpg  best zoomed face per identity
  track_tNNNs.jpg   annotated frames with IDENTITY labels
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.utils.reid import ReID

from scoring import IdentityScore, demo_events

BASE = Path(__file__).resolve().parent.parent  # project root (all-rack)
IDENTITY_DIR = BASE / "identity"
OUT = BASE / "outputs" / "identity"
CLIP = Path(os.environ.get(
    "ALLRACK_CLIP",
    str(BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4")))
MEMBER_GALLERY = IDENTITY_DIR / "member_gallery.json"
APPEARANCE_GALLERY = IDENTITY_DIR / "appearance_gallery.json"
REID_MODEL = BASE / "models" / "yolo26n-reid.onnx"
YUNET = BASE / "models" / "face_detection_yunet_2023mar.onnx"
SFACE = BASE / "models" / "face_recognition_sface_2021dec.onnx"
TRACKER = IDENTITY_DIR / "bytetrack.yaml"
DUMBBELL = BASE / "weights" / "dumbbell-v3.onnx"
# Speed fix (2026-12-02): INT8-quantized ONNX models, built by
# scripts/quantize_models.py. The pipeline prefers the INT8 file when it
# exists and falls back to the FP32 file otherwise, so a bad quantize can
# be reverted by deleting the *-int8.onnx file. yolov8n is exported from
# yolov8n.pt to ONNX first (ONNX Runtime is faster than PyTorch on CPU).
YOLO_PT = BASE / "yolov8n.pt"
YOLO_ONNX = BASE / "yolov8n.onnx"
YOLO_INT8 = BASE / "yolov8n-int8.onnx"
DUMBBELL_INT8 = BASE / "weights" / "dumbbell-v3-int8.onnx"
REID_INT8 = BASE / "models" / "yolo26n-reid-int8.onnx"


def pick_model(fp32_path, int8_path):
    """Prefer the INT8-quantized model when it exists, else the FP32 one."""
    if int8_path.is_file():
        return int8_path
    return fp32_path

MURAL_ROI = (0.38, 0.0, 0.45, 0.12)     # painted face, fixed background
MIRROR_STRIP = (0.0, 0.0, 0.16, 0.45)    # left-wall mirror reflections
PROCESS_EVERY = 6        # ~4.7 fps of the 28 fps clip
FACE_EVERY = 3           # face + dumbbell pass every 3rd processed frame
FACE_MIN_W = 40          # only embed faces wide enough to carry identity
FACE_MIN_CONF = 0.6
FACE_PAD = 0.25          # padding around the face crop for the zoom
ZOOM_SIZE = 224
MIN_FRAMES = 20          # tracks shorter than this are noise for counting
REID_THRESH = 0.363      # SFace cosine threshold (OpenCV default)
MEMBER_THRESH = 0.40     # member-match threshold: stricter than re-ID, so a
                         # live face is only NAMED when it really matches an
                         # enrolled portrait (a wrong name is worse than none)
APPEARANCE_THRESH = 0.60  # appearance member-match threshold: same as the
                         # ReID track-merge threshold in reid_pipeline.py.
REID_EVERY = 3           # appearance pass every 3rd processed frame
MAX_EMBS = 3
DUMBELL_CONF = 0.25
DUMBELL_IMGSZ = 960    # reverted 2026-12-02: imgsz 640 gave NO speedup
                         # (run5 .pt+640 = 441s vs run2 .pt+960 = 420s) and
                         # 960 is more accurate on small dumbbells.


def load_member_gallery():
    """Enrolled members: list of {id, name, photo, quality, embedding}.

    Built by enroll_members.py from identity/member_photos/*.jpg.
    Missing file -> empty gallery (pipeline still runs, nobody is named).
    """
    if not MEMBER_GALLERY.is_file():
        print(f"member gallery: no file at {MEMBER_GALLERY} - no names",
              flush=True)
        return []
    data = json.loads(MEMBER_GALLERY.read_text())
    members = []
    for m in data.get("members", []):
        emb = np.array(m["embedding"], dtype=np.float32)
        members.append({**m, "emb": emb})
    print(f"member gallery: {len(members)} enrolled "
          f"({', '.join(m['name'] for m in members)})", flush=True)
    return members


def match_member(emb, gallery):
    """Best enrolled member for an embedding, or (None, best score)."""
    best, best_score = None, -1.0
    for m in gallery:
        s = cosine(emb, m["emb"])
        if s > best_score:
            best, best_score = m, s
    return best, best_score


def load_appearance_gallery():
    """Enrolled members' appearance (body/clothes) embeddings.

    Built by enroll_appearance.py from identity/member_photos/*.jpg
    (person box via YOLO, embedding via yolo26n-reid). Missing file ->
    empty gallery (pipeline still runs, nobody is named by appearance).
    """
    if not APPEARANCE_GALLERY.is_file():
        print(f"appearance gallery: no file at {APPEARANCE_GALLERY} - "
              f"no appearance names", flush=True)
        return []
    data = json.loads(APPEARANCE_GALLERY.read_text())
    gallery = []
    for m in data:
        emb = np.asarray(m["emb"], dtype=np.float32)
        n = np.linalg.norm(emb)
        if n < 1e-9:
            continue
        gallery.append({"id": m["id"], "name": m["name"],
                        "photo": m.get("photo", ""), "emb": emb / n})
    print(f"appearance gallery: {len(gallery)} enrolled "
          f"({', '.join(m['name'] for m in gallery)})", flush=True)
    return gallery


def match_appearance(emb, gallery):
    """Best enrolled member for an appearance embedding, or (None, -1)."""
    best, best_score = None, -1.0
    for m in gallery:
        s = cosine(emb, m["emb"])
        if s > best_score:
            best, best_score = m, s
    return best, best_score


def in_roi(cx, cy, roi):
    x0, y0, x1, y1 = roi
    return x0 <= cx <= x1 and y0 <= cy <= y1


def face_is_frontal(f):
    """True if YuNet's landmarks look like a real frontal face.

    Back-of-head and looking-down detections have eye landmarks that are
    bunched together, outside the face box, or at wildly different heights.
    A frontal face has both eyes inside the box, well separated, roughly
    level, with the nose between them. (v1 let a 123px looking-down face
    and a 70px back-of-head become 'best faces' and merge wrong people.)
    """
    x, y, w, h = [float(v) for v in f[:4]]
    x_re, y_re, x_le, y_le = [float(v) for v in f[4:8]]
    x_nt, _y_nt = float(f[8]), float(f[9])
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
    if not (min(x_re, x_le) <= x_nt <= max(x_re, x_le)):
        return False
    return True


def zoom_crop(frame, x, y, w, h):
    H, W = frame.shape[:2]
    pad = int(max(w, h) * FACE_PAD)
    x0 = max(0, int(x - pad))
    y0 = max(0, int(y - pad))
    x1 = min(W, int(x + w + pad))
    y1 = min(H, int(y + h + pad))
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (ZOOM_SIZE, ZOOM_SIZE),
                      interpolation=cv2.INTER_CUBIC)


class Identity:
    """One merged person: one or more ByteTrack tracks, one face gallery."""

    def __init__(self, pid):
        self.pid = pid
        self.tracks = []
        self.frames = 0
        self.embs = []           # list of (np.ndarray 128-d, face_w, t)
        self.best_face_w = 0
        self.best_face_conf = 0.0
        self.best_t = None
        self.carrying_frames = 0
        self.mean_cx = 0.0
        self.mean_cy = 0.0
        self._pos_n = 0
        # Member lock (face recognition): set once, never changed.
        self.member_id = None
        self.member_name = None
        self.member_conf = None
        self.member_best = None   # (name, score) of closest member, even below threshold
        self.member_best_score = None
        self.member_source = None  # "face" or "appearance" — which method locked it
        # Appearance (body/clothes) ReID: same lock, second signal.
        self.app_embs = []       # list of (np.ndarray 512-d, box area)
        self.app_best = None
        self.app_best_score = None

    def add_track(self, tid):
        if tid not in self.tracks:
            self.tracks.append(tid)

    def add_position(self, cx, cy):
        self.mean_cx = (self.mean_cx * self._pos_n + cx) / (self._pos_n + 1)
        self.mean_cy = (self.mean_cy * self._pos_n + cy) / (self._pos_n + 1)
        self._pos_n += 1

    def mirror_suspect(self):
        return in_roi(self.mean_cx, self.mean_cy, MIRROR_STRIP)

    def best_emb(self):
        if not self.embs:
            return None
        return max(self.embs, key=lambda e: e[1])[0]

    def best_app_emb(self):
        if not self.app_embs:
            return None
        return max(self.app_embs, key=lambda e: e[1])[0]

    def to_dict(self, score):
        return {"identity": self.pid, "tracks": self.tracks,
                "frames": self.frames, "mirror_suspect": self.mirror_suspect(),
                "best_face_w": self.best_face_w,
                "best_face_conf": self.best_face_conf, "best_t": self.best_t,
                "embeddings": len(self.embs),
                "carrying_frames": self.carrying_frames,
                "member_id": self.member_id,
                "member_name": self.member_name,
                "member_conf": self.member_conf,
                "member_source": self.member_source,
                "member_best": self.member_best,
                "member_best_score": self.member_best_score,
                "appearance_best": self.app_best,
                "appearance_best_score": self.app_best_score,
                "appearance_embeddings": len(self.app_embs),
                "score": score.score,
                "score_applied": len(score.events),
                "score_inconclusive": len(score.inconclusive)}


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Person tracker: PyTorch .pt is FASTER than ONNX on this CPU (run4:
    # yolov8n.onnx at imgsz 640 took 525s vs 420s for .pt at imgsz 960).
    # INT8 ONNX was slower still (run3, stopped). So keep .pt; the imgsz
    # 640 change below is the only speed change kept.
    print("person model: yolov8n.pt", flush=True)
    yolo = YOLO(str(YOLO_PT))
    dumbbell_path = pick_model(DUMBBELL, DUMBBELL_INT8)
    print(f"dumbbell model: {dumbbell_path.name}", flush=True)
    dumbbell = YOLO(str(dumbbell_path))
    yunet = cv2.FaceDetectorYN_create(str(YUNET), "", (320, 320), 0.5, 0.3, 5000)
    sface = cv2.FaceRecognizerSF_create(str(SFACE), "")
    reid_path = pick_model(REID_MODEL, REID_INT8)
    print(f"reid model: {reid_path.name}", flush=True)
    reid_model = ReID(str(reid_path))
    member_gallery = load_member_gallery()
    app_gallery = load_appearance_gallery()

    if not CLIP.is_file():
        raise SystemExit(
            f"clip not found: {CLIP}\n"
            f"  Set ALLRACK_CLIP to a real clip, e.g. "
            f"ALLRACK_CLIP=/home/waisf/Videos/Screencasts/test.webm")

    cap = cv2.VideoCapture(str(CLIP))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0

    identities = []            # list[Identity]
    track_to_identity = {}     # raw track id -> Identity
    track_frames = {}          # raw track id -> frames seen
    track_pos = {}             # raw track id -> [cx_sum, cy_sum, n]
                               # (positions for EVERY track, so identities
                               # created at the end get a real mean position
                               # instead of defaulting to (0, 0), which the
                               # mirror check reads as 'in the mirror strip')
    next_pid = [1]

    def new_identity():
        ident = Identity(f"P{next_pid[0]}")
        next_pid[0] += 1
        identities.append(ident)
        return ident

    def match_identity(emb):
        """Best matching identity for an embedding, or (None, best score).

        Compares against each identity's BEST (largest frontal) embedding
        only — matching against any gallery embedding let garbage faces
        (tiny/profile) merge the wrong people in v1.
        """
        best, best_score = None, -1.0
        for ident in identities:
            b = ident.best_emb()
            if b is None:
                continue
            s = cosine(emb, b)
            if s > best_score:
                best, best_score = ident, s
        return best, best_score

    def assign_member(ident, emb):
        """Lock an identity to an enrolled member (once, never changed).

        Compares the face embedding against the enrolled member gallery.
        Records the closest member + score always (member_best), and sets
        the NAME only when the score clears MEMBER_THRESH. A locked name
        is never overwritten by a later face.
        """
        if ident.member_name is not None or not member_gallery:
            return
        m, score = match_member(emb, member_gallery)
        if m is None:
            return
        ident.member_best = m["name"]
        ident.member_best_score = round(score, 3)
        if score >= MEMBER_THRESH:
            ident.member_id = m["id"]
            ident.member_name = m["name"]
            ident.member_conf = round(score, 3)
            ident.member_source = "face"

    def assign_member_by_appearance(ident, emb):
        """Lock an identity to a member by APPEARANCE (body/clothes).

        Same lock rule as face: only when the identity has no name yet,
        never overwritten. Records the closest member + score always
        (app_best), sets the NAME only when the score clears
        APPEARANCE_THRESH. Face and appearance feed the SAME lock —
        whichever matches first names the identity.
        """
        if ident.member_name is not None or not app_gallery:
            return
        m, score = match_appearance(emb, app_gallery)
        if m is None:
            return
        ident.app_best = m["name"]
        ident.app_best_score = round(score, 3)
        if score >= APPEARANCE_THRESH:
            ident.member_id = m["id"]
            ident.member_name = m["name"]
            ident.member_conf = round(score, 3)
            ident.member_source = "appearance"

    fidx = 0
    pidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % PROCESS_EVERY != 0:
            fidx += 1
            continue
        pidx += 1
        t = fidx / src_fps
        H, W = frame.shape[:2]
        res = yolo.track(frame, persist=True, tracker=str(TRACKER),
                         classes=[0], conf=0.25, imgsz=960, verbose=False)
        boxes = res[0].boxes
        persons = []   # (track_id, box)
        if boxes is not None and boxes.id is not None:
            for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist()):
                x0, y0, x1, y1 = [int(v) for v in xyxy]
                tid = int(tid)
                track_frames[tid] = track_frames.get(tid, 0) + 1
                pos = track_pos.setdefault(tid, [0.0, 0.0, 0])
                pos[0] += (x0 + x1) / 2 / W
                pos[1] += (y0 + y1) / 2 / H
                pos[2] += 1
                persons.append((tid, (x0, y0, x1, y1)))
                ident = track_to_identity.get(tid)
                if ident is not None:
                    ident.frames += 1
                    ident.add_position((x0 + x1) / 2 / W, (y0 + y1) / 2 / H)

        if pidx % FACE_EVERY == 0:
            # --- dumbbell carrying signal (sampled) ---
            dres = dumbbell.predict(frame, conf=DUMBELL_CONF,
                                    imgsz=DUMBELL_IMGSZ, verbose=False)[0]
            dumbbells = []
            for b in dres.boxes:
                if dres.names[int(b.cls.item())] != "dumbbell":
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                dumbbells.append(((x1 + x2) / 2, (y1 + y2) / 2))
            for (tid, (x0, y0, x1, y1)) in persons:
                if any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in dumbbells):
                    ident = track_to_identity.get(tid)
                    if ident is not None:
                        ident.carrying_frames += 1

            # --- face detect + embed + re-ID merge ---
            yunet.setInputSize((W, H))
            _, faces = yunet.detect(frame)
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh = [float(v) for v in f[:4]]
                    conf = float(f[14])
                    # Quality gate: only large, confident, FRONTAL faces get
                    # embedded. Small/profile/back-of-head faces produce
                    # garbage embeddings that merge the wrong people (v1).
                    if (fw < FACE_MIN_W or conf < FACE_MIN_CONF
                            or not face_is_frontal(f)):
                        continue
                    cx, cy = (fx + fw / 2) / W, (fy + fh / 2) / H
                    if in_roi(cx, cy, MURAL_ROI):
                        continue
                    # attach to the person box containing the face centre
                    owner = None
                    for (tid, (x0, y0, x1, y1)) in persons:
                        if x0 <= fx + fw / 2 <= x1 and y0 <= fy + fh / 2 <= y1:
                            owner = tid
                            break
                    if owner is None:
                        continue
                    aligned = sface.alignCrop(frame, f)
                    emb = sface.feature(aligned).flatten().astype(np.float32)
                    ident = track_to_identity.get(owner)
                    if ident is None:
                        match, score = match_identity(emb)
                        if match is not None and score >= REID_THRESH:
                            ident = match          # re-ID: same person, new track
                        else:
                            ident = new_identity()
                        ident.add_track(owner)
                        track_to_identity[owner] = ident
                    assign_member(ident, emb)   # member lock (once, never overwritten)
                    if len(ident.embs) < MAX_EMBS or fw > ident.best_face_w:
                        if len(ident.embs) >= MAX_EMBS:
                            ident.embs.pop(0)
                        ident.embs.append((emb, int(fw), round(t, 1)))
                    if fw > ident.best_face_w:
                        ident.best_face_w = int(fw)
                        ident.best_face_conf = round(conf, 2)
                        ident.best_t = round(t, 1)
                        zoom = zoom_crop(frame, fx, fy, fw, fh)
                        cv2.imwrite(str(OUT / f"identity_{ident.pid}_face.jpg"),
                                    zoom, [cv2.IMWRITE_JPEG_QUALITY, 92])

            # --- appearance ReID + member match (every 3rd frame) ---
            # Face is too small on this camera (9-41px), so appearance
            # (body/clothes) is the second signal into the SAME member
            # lock. Runs on the tracked person boxes; creates an identity
            # for a track that has no face yet, so appearance alone can
            # name someone. Outfit-dependent: only matches the clothes in
            # the enrollment photo.
            if pidx % REID_EVERY == 0 and persons:
                dets = np.array(
                    [[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                     for (_tid, (x0, y0, x1, y1)) in persons],
                    dtype=np.float32)
                try:
                    app_embs = reid_model(frame, dets)
                except Exception:
                    app_embs = None
                if app_embs is not None:
                    for (tid, (x0, y0, x1, y1)), emb in zip(persons,
                                                            app_embs):
                        if emb is None:
                            continue
                        emb = np.asarray(emb, dtype=np.float32).flatten()
                        nrm = np.linalg.norm(emb)
                        if nrm < 1e-9:
                            continue
                        emb = emb / nrm
                        ident = track_to_identity.get(tid)
                        if ident is None:
                            ident = new_identity()
                            ident.add_track(tid)
                            track_to_identity[tid] = ident
                        area = (x1 - x0) * (y1 - y0)
                        if (len(ident.app_embs) < MAX_EMBS or area > max(
                                (a for (_e, a) in ident.app_embs),
                                default=0)):
                            ident.app_embs.append((emb, area))
                            ident.app_embs.sort(key=lambda e: e[1],
                                               reverse=True)
                            del ident.app_embs[MAX_EMBS:]
                        assign_member_by_appearance(ident, emb)

        # annotated frame every ~26 s of video
        if pidx % 60 == 0:
            ann = frame.copy()
            for (tid, (x0, y0, x1, y1)) in persons:
                ident = track_to_identity.get(tid)
                if ident is None:
                    label = f"T{tid}"
                elif ident.member_name:
                    label = f"{ident.pid} {ident.member_name}"
                else:
                    label = ident.pid
                cv2.rectangle(ann, (x0, y0), (x1, y1), (255, 0, 0), 2)
                cv2.putText(ann, label, (x0, max(15, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.putText(ann, f"t={t:.1f}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(OUT / f"track_t{int(t):03d}s.jpg"), ann,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        fidx += 1
    cap.release()

    # --- unassigned long tracks become their own identities ---
    for tid, n in sorted(track_frames.items()):
        if tid not in track_to_identity and n >= MIN_FRAMES:
            ident = new_identity()
            ident.add_track(tid)
            ident.frames = n
            cx, cy, pn = track_pos.get(tid, [0.0, 0.0, 0])
            if pn:
                ident.mean_cx = cx / pn
                ident.mean_cy = cy / pn
                ident._pos_n = pn
            track_to_identity[tid] = ident

    # True frame counts for every identity (assigned ones only counted
    # frames after their first face; use the per-track totals instead).
    for ident in identities:
        ident.frames = sum(track_frames.get(t, 0) for t in ident.tracks)

    # --- scoring demo (labelled logic test, not real events) ---
    # Only real (non-mirror) identities take part in the scoreboard.
    demo_ids = [ident.pid for ident in identities if not ident.mirror_suspect()]
    scores = {ident.pid: IdentityScore(ident.pid) for ident in identities}
    feed = demo_events(demo_ids)
    for ev in feed:
        if ev["identity"] in scores:
            scores[ev["identity"]].apply(ev)
    for ev in feed:  # apply twice: the duplicate guard must block the 2nd run
        if ev["identity"] in scores:
            scores[ev["identity"]].apply(ev)

    # --- similarity report (threshold validation) ---
    intra, inter = [], []
    for ident in identities:
        embs = [e for (e, _w, _t) in ident.embs]
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                intra.append(round(cosine(embs[i], embs[j]), 3))
    bests = [(ident.pid, ident.best_emb()) for ident in identities
             if ident.best_emb() is not None]
    for i in range(len(bests)):
        for j in range(i + 1, len(bests)):
            inter.append(round(cosine(bests[i][1], bests[j][1]), 3))
    sim_report = {
        "threshold": REID_THRESH,
        "intra_identity_pairs": len(intra),
        "intra_min": min(intra) if intra else None,
        "intra_mean": round(sum(intra) / len(intra), 3) if intra else None,
        "intra_max": max(intra) if intra else None,
        "inter_identity_pairs": len(inter),
        "inter_min": min(inter) if inter else None,
        "inter_mean": round(sum(inter) / len(inter), 3) if inter else None,
        "inter_max": max(inter) if inter else None,
        "intra_values": intra,
        "inter_values": inter,
    }
    with open(OUT / "similarity.json", "w") as fh:
        json.dump(sim_report, fh, indent=2)

    summary = {
        "processed_frames": pidx,
        "raw_track_ids": len(track_frames),
        "identities": len(identities),
        "identities_with_face": sum(1 for i in identities if i.embs),
        "identities_with_appearance": sum(
            1 for i in identities if i.app_embs),
        "identities_with_member": sum(1 for i in identities
                                      if i.member_name),
        "identities_with_member_by_face": sum(
            1 for i in identities if i.member_source == "face"),
        "identities_with_member_by_appearance": sum(
            1 for i in identities if i.member_source == "appearance"),
        "identities_mirror_suspect": sum(1 for i in identities
                                         if i.mirror_suspect()),
        "demo_scoreboard": {pid: s.score for pid, s in scores.items()},
        "identities_detail": [i.to_dict(scores[i.pid]) for i in identities],
    }
    with open(OUT / "identities.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in sim_report.items()
                      if not k.endswith("_values")}, indent=2))


if __name__ == "__main__":
    main()

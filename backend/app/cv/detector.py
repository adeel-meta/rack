import importlib.metadata
import io
import pickle
import sys
import threading
import types
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure local venv site-packages with torch/cv2/ultralytics/numpy>=2 is loaded first
_VENV_SITE = "/home/waisf/Downloads/aegistrade_autonomous_trading_system/.venv/lib/python3.10/site-packages"
if Path(_VENV_SITE).exists() and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

import numpy as np

from app.config import settings, BASE_DIR
from app.cv.zones import bbox_iou, point_in_polygon

# Uploaded videos and webcam tests share loaded networks and their mutable caches.
_INFERENCE_LOCK = threading.Lock()

CLASS_NAMES: Dict[int, str] = {
    0: "Barbell",
    1: "Dumbbell",
    2: "Leg Press",
    3: "Person",
    4: "Smith Machine",
}

# Equipment covering half a camera frame is not localized enough to use as an object.
MAX_EQUIPMENT_BOX_AREA = 0.50
MAX_PERSON_BOX_AREA = 0.55
MIN_PERSON_CONFIDENCE = 0.25  # Distant visible person scored 0.275 on CAM_01 clip.
PERSON_MERGE_IOU = settings.person_nms_iou

# Dumbbell cameras: skip the upper wall so rack pixels fill the 640 input.
CAM_DETECTION_ROI = {
    "CAM_01": [[0.05, 0.20], [0.95, 0.20], [0.95, 0.95], [0.05, 0.95]],
    "CAM_02": [[0.05, 0.15], [0.95, 0.15], [0.95, 0.92], [0.05, 0.92]],
}

# CAM_01 mirror is the upper-left quarter of the frame. Reflections there are not floor actors.
CAM_IGNORE_ZONES = {
    "CAM_01": [[[0.00, 0.00], [0.25, 0.00], [0.25, 0.40], [0.00, 0.40]]],
}


def _plausible_equipment_box(box: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    return 0 < (x2 - x1) * (y2 - y1) < MAX_EQUIPMENT_BOX_AREA


def _plausible_person_box(box: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    return 0 < (x2 - x1) * (y2 - y1) < MAX_PERSON_BOX_AREA


def _duplicate_person_box(a, b) -> bool:
    if bbox_iou(a, b) >= PERSON_MERGE_IOU:
        return True
    width = max(a[2] - a[0], b[2] - b[0])
    height = max(a[3] - a[1], b[3] - b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    # Reject a nested upper-body fragment only when its horizontal center and
    # upper edge align. Nearby people with distinct positions stay separate.
    return (smaller > 0 and intersection / smaller >= 0.90
            and abs((a[0] + a[2] - b[0] - b[2]) / 2) < width * 0.25
            and abs(a[1] - b[1]) < height * 0.15)


def _unletterbox_box(
    box: Tuple[float, float, float, float],
    image_shape: Tuple[int, ...],
    scale: float,
    pad_x: int,
    pad_y: int,
) -> Tuple[float, float, float, float]:
    height, width = image_shape[:2]
    return (
        max(0.0, min(1.0, (box[0] * 640 - pad_x) / (width * scale))),
        max(0.0, min(1.0, (box[1] * 640 - pad_y) / (height * scale))),
        max(0.0, min(1.0, (box[2] * 640 - pad_x) / (width * scale))),
        max(0.0, min(1.0, (box[3] * 640 - pad_y) / (height * scale))),
    )


def resolve_frame_regions(
    camera_id: str,
    polygon_zones: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[List[List[float]]], List[List[List[float]]]]:
    """Detection crop and mirror ignore polygons, in normalized frame coordinates."""
    zones = polygon_zones or {}
    roi = zones.get("detection_roi") or CAM_DETECTION_ROI.get(camera_id)
    ignore = zones.get("ignore_zones", CAM_IGNORE_ZONES.get(camera_id, []))
    if ignore is None:
        ignore = CAM_IGNORE_ZONES.get(camera_id, [])
    return roi, ignore


def crop_to_roi(
    frame: np.ndarray,
    polygon: Optional[List[List[float]]],
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Crop to the polygon's bounding rectangle. Returns the crop and its top-left origin."""
    height, width = frame.shape[:2]
    if polygon is None or len(polygon) < 3:
        return frame, (0, 0)
    xs = [float(point[0]) * width for point in polygon]
    ys = [float(point[1]) * height for point in polygon]
    x = max(0, min(width - 1, int(min(xs))))
    y = max(0, min(height - 1, int(min(ys))))
    x2 = max(x + 1, min(width, int(max(xs) + 0.999)))
    y2 = max(y + 1, min(height, int(max(ys) + 0.999)))
    box_w, box_h = x2 - x, y2 - y
    if box_w < 32 or box_h < 32 or box_w * box_h >= 0.92 * width * height:
        return frame, (0, 0)
    return frame[y:y2, x:x2].copy(), (x, y)


def box_to_full_frame(
    box: Tuple[float, float, float, float],
    origin: Tuple[int, int],
    crop_shape: Tuple[int, ...],
    frame_shape: Tuple[int, ...],
) -> Tuple[float, float, float, float]:
    """Map a crop-normalized xyxy box back onto the full frame."""
    origin_x, origin_y = origin
    crop_h, crop_w = crop_shape[:2]
    frame_h, frame_w = frame_shape[:2]
    if origin_x == 0 and origin_y == 0 and crop_h == frame_h and crop_w == frame_w:
        return box
    x1 = (origin_x + box[0] * crop_w) / frame_w
    y1 = (origin_y + box[1] * crop_h) / frame_h
    x2 = (origin_x + box[2] * crop_w) / frame_w
    y2 = (origin_y + box[3] * crop_h) / frame_h
    return (
        max(0.0, min(1.0, float(x1))),
        max(0.0, min(1.0, float(y1))),
        max(0.0, min(1.0, float(x2))),
        max(0.0, min(1.0, float(y2))),
    )


def in_ignore_zone(
    box: Tuple[float, float, float, float],
    ignore_zones: List[List[List[float]]],
) -> bool:
    center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    return any(point_in_polygon(center, polygon) for polygon in ignore_zones)


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]  # normalized [x1, y1, x2, y2] in [0..1]
    appearance_hist: List[float] = field(default_factory=lambda: [0.33, 0.33, 0.34])
    tracking_only: bool = False
    source: str = "MODEL"

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, y2)


class _DummyUnpickleObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _SafeCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins":
            return getattr(__import__(module), name)
        return type(f"{module}.{name}", (_DummyUnpickleObj,), {})

    def persistent_load(self, pid):
        return f"TENSOR_{pid}"


class _FlexShimModule(types.ModuleType):
    __version__ = "4.9.0"

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return _FlexShimModule(name)

    def __call__(self, *args, **kwargs):
        return _FlexShimModule("call")


def _prepare_ultralytics_imports() -> None:
    """Provide safe metadata shims for optional plotting/vision packages when loading Ultralytics nn modules."""
    orig_version = importlib.metadata.version

    def _safe_version(pkg: str) -> str:
        try:
            return orig_version(pkg)
        except Exception:
            return "0.28.0"

    importlib.metadata.version = _safe_version
    for mod_name in [
        "scipy",
        "scipy.spatial",
        "scipy.ndimage",
        "matplotlib",
        "matplotlib.pyplot",
        "psutil",
        "torchvision",
        "torchvision.ops",
    ]:
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except Exception:
                sys.modules[mod_name] = _FlexShimModule(mod_name)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.50) -> List[int]:
    """Pure NumPy Non-Maximum Suppression on [N, 4] (x1, y1, x2, y2) boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


class AllRackDetector:
    """
    Loads the trained YOLOv8s checkpoint `ALL_Rack_YOLOv8s_baselineB.pt` (5 classes:
    Barbell, Dumbbell, Leg Press, Person, Smith Machine) and optional CCTV dumbbell
    checkpoint `dumbbell_cctv_weights.pt`, executing real PyTorch neural network inference
    plus foreground actor & station localization on gym video streams.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ):
        self.model_path = self._resolve_model_path(model_path)
        self.cctv_dumbbell_path = str(BASE_DIR / "models" / "dumbbell_cctv_weights.pt")
        self.person_model_path = settings.person_model_path
        self.person_conf_threshold = max(MIN_PERSON_CONFIDENCE, settings.person_conf_threshold)
        self.conf_threshold = conf_threshold or settings.default_conf_threshold
        self.iou_threshold = iou_threshold or settings.default_iou_threshold
        self.checkpoint_metadata: Dict[str, Any] = self._inspect_checkpoint(self.model_path)
        self.class_names: Dict[int, str] = self.checkpoint_metadata.get("names", CLASS_NAMES)
        self._yolo_model = None
        self._cctv_dumbbell_model = None
        self._person_model = None
        self._use_half = False
        self._load_pytorch_models()

    @staticmethod
    def _resolve_model_path(custom_path: Optional[str]) -> str:
        candidates = [
            custom_path,
            settings.model_path,
            settings.fallback_root_model_path,
        ]
        for c in candidates:
            if c and Path(c).exists():
                return str(Path(c).resolve())
        return settings.model_path

    @staticmethod
    def _inspect_checkpoint(pt_path: str) -> Dict[str, Any]:
        path = Path(pt_path)
        if not path.exists():
            return {
                "exists": False,
                "path": pt_path,
                "names": CLASS_NAMES,
                "nc": 5,
            }
        try:
            with zipfile.ZipFile(path, "r") as z:
                pkl_entries = [n for n in z.namelist() if n.endswith("data.pkl")]
                if not pkl_entries:
                    return {"exists": True, "path": str(path), "names": CLASS_NAMES, "nc": 5}
                raw = z.read(pkl_entries[0])
            ckpt = _SafeCheckpointUnpickler(io.BytesIO(raw)).load()
            model_obj = ckpt.get("model")
            model_dict = getattr(model_obj, "__dict__", {}) if model_obj else {}
            names = model_dict.get("names", CLASS_NAMES)
            nc = model_dict.get("nc", len(names))
            train_metrics = ckpt.get("train_metrics", {})
            train_args = ckpt.get("train_args", {})
            return {
                "exists": True,
                "path": str(path),
                "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "version": ckpt.get("version", "8.4.193"),
                "date": ckpt.get("date", "2026-10-30"),
                "architecture": train_args.get("model", "yolov8s.pt"),
                "imgsz": train_args.get("imgsz", 640),
                "epochs": train_args.get("epochs", 80),
                "names": {int(k): str(v) for k, v in names.items()},
                "nc": int(nc),
                "metrics": {
                    "precision": round(float(train_metrics["metrics/precision(B)"]), 5) if train_metrics.get("metrics/precision(B)") is not None else None,
                    "recall": round(float(train_metrics["metrics/recall(B)"]), 5) if train_metrics.get("metrics/recall(B)") is not None else None,
                    "mAP50": round(float(train_metrics["metrics/mAP50(B)"]), 5) if train_metrics.get("metrics/mAP50(B)") is not None else None,
                    "mAP50_95": round(float(train_metrics["metrics/mAP50-95(B)"]), 5) if train_metrics.get("metrics/mAP50-95(B)") is not None else None,
                },
            }
        except Exception as exc:
            return {
                "exists": path.exists(),
                "path": str(path),
                "names": CLASS_NAMES,
                "nc": 5,
                "inspect_note": str(exc),
            }

    def _load_pytorch_models(self) -> None:
        import torch

        _prepare_ultralytics_imports()
        self._use_half = bool(torch.cuda.is_available())
        if not self._use_half:
            torch.set_num_threads(max(1, settings.cpu_inference_threads))

        try:
            if Path(self.model_path).exists():
                ckpt1 = torch.load(self.model_path, map_location="cpu", weights_only=False)
                self._yolo_model = self._place_model(ckpt1["model"], channels_last=True)
        except Exception as exc1:
            print("YOLO load error:", exc1)
            self._yolo_model = None

        try:
            if Path(self.cctv_dumbbell_path).exists():
                ckpt2 = torch.load(self.cctv_dumbbell_path, map_location="cpu", weights_only=False)
                self._cctv_dumbbell_model = self._place_model(ckpt2["model"])
        except Exception as exc2:
            print("CCTV Dumbbell load error:", exc2)
            self._cctv_dumbbell_model = None

        try:
            if Path(self.person_model_path).is_file():
                checkpoint = torch.load(self.person_model_path, map_location="cpu", weights_only=False)
                model = checkpoint["model"]
                names = model.names
                if str(names[0]).lower() != "person":
                    raise ValueError("person model class 0 must be COCO Person")
                self._person_model = self._place_model(model)
        except Exception as exc:
            print("COCO person model load error:", exc)
            self._person_model = None

    def _place_model(self, model: Any, channels_last: bool = False) -> Any:
        """Eval mode on CUDA FP16 when a GPU is present, otherwise CPU FP32."""
        import torch

        model = model.float().eval()
        for param in model.parameters():
            param.requires_grad_(False)
        if not torch.cuda.is_available():
            return model.to(memory_format=torch.channels_last) if channels_last else model
        try:
            placed = model.half().to("cuda") if self._use_half else model.to("cuda")
            return placed
        except Exception as exc:
            print("YOLO CUDA move failed:", exc)
            self._use_half = False
            return model.float()

    @staticmethod
    def compute_appearance_histogram(
        frame_rgb: Optional[np.ndarray],
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> List[float]:
        """Spatial HSV histograms aid body continuity; they do not establish identity."""
        if frame_rgb is None or frame_rgb.ndim != 3:
            return [0.34, 0.33, 0.33]
        h, w, _ = frame_rgb.shape
        x1 = max(0, min(w - 1, int(bbox_xyxy[0] * w)))
        y1 = max(0, min(h - 1, int(bbox_xyxy[1] * h)))
        x2 = max(x1 + 1, min(w, int(bbox_xyxy[2] * w)))
        y2 = max(y1 + 1, min(h, int(bbox_xyxy[3] * h)))
        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return [0.34, 0.33, 0.33]
        import cv2
        # Use the inner body to reduce background and changing box-edge influence.
        ch, cw = crop.shape[:2]
        body = crop[int(ch*.15):max(int(ch*.85), int(ch*.15)+1), int(cw*.15):max(int(cw*.85), int(cw*.15)+1)]
        hsv = cv2.cvtColor(body, cv2.COLOR_RGB2HSV)
        signature = []
        for section in np.array_split(hsv, 2, axis=0):
            if section.size:
                hist = cv2.calcHist([section], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
                signature.extend((.25 * hist / max(float(hist.sum()), 1.0)).tolist())
                brightness = cv2.calcHist([section], [2], None, [16], [0, 256]).flatten()
                signature.extend((.75 * brightness / max(float(brightness.sum()), 1.0)).tolist())
            else:
                signature.extend([0.0] * 48)
        return signature

    def _run_raw_torch_yolo(
        self,
        model: Any,
        frame_rgb: np.ndarray,
        conf_thresh: float = 0.35,
    ) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
        """Run inference on an aspect-preserving 640 square and map boxes back to the input."""
        import cv2
        import torch

        height, width = frame_rgb.shape[:2]
        scale = min(640 / width, 640 / height)
        scaled_w, scaled_h = round(width * scale), round(height * scale)
        pad_x, pad_y = (640 - scaled_w) // 2, (640 - scaled_h) // 2
        resized = cv2.resize(frame_rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        resized = cv2.copyMakeBorder(
            resized, pad_y, 640 - scaled_h - pad_y, pad_x, 640 - scaled_w - pad_x,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        try:
            param = next(model.parameters())
            tensor = tensor.to(device=param.device, dtype=param.dtype)
            if model is self._yolo_model and param.device.type == "cpu":
                tensor = tensor.contiguous(memory_format=torch.channels_last)
        except (StopIteration, AttributeError):
            pass
        with _INFERENCE_LOCK, torch.inference_mode():
            raw_out = model(tensor)
            pred = (raw_out[0] if isinstance(raw_out, tuple) else raw_out)[0].float().cpu().numpy()  # [4+nc, 8400]

        xywh = pred[:4, :].T  # [8400, 4] in 640x640 coords (cx, cy, w, h)
        cls_probs = pred[4:, :]  # [nc, 8400]
        cls_ids = np.argmax(cls_probs, axis=0)
        max_scores = np.max(cls_probs, axis=0)

        mask = max_scores >= conf_thresh
        if not np.any(mask):
            return []

        xywh = xywh[mask]
        cls_ids = cls_ids[mask]
        max_scores = max_scores[mask]

        x1 = np.clip((xywh[:, 0] - xywh[:, 2] / 2.0) / 640.0, 0.0, 1.0)
        y1 = np.clip((xywh[:, 1] - xywh[:, 3] / 2.0) / 640.0, 0.0, 1.0)
        x2 = np.clip((xywh[:, 0] + xywh[:, 2] / 2.0) / 640.0, 0.0, 1.0)
        y2 = np.clip((xywh[:, 1] + xywh[:, 3] / 2.0) / 640.0, 0.0, 1.0)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        results: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        for cid in np.unique(cls_ids):
            c_idx = np.where(cls_ids == cid)[0]
            is_person = ((model is getattr(self, "_person_model", None) and int(cid) == 0)
                         or (model is self._yolo_model and int(cid) == 3))
            keep = _nms_boxes(boxes[c_idx], max_scores[c_idx], iou_threshold=settings.person_nms_iou if is_person else 0.45)
            for k in keep[:30 if is_person else 8]:
                idx = c_idx[k]
                b = boxes[idx]
                if (b[2] - b[0]) > (0.005 if is_person else 0.015) and (b[3] - b[1]) > (0.01 if is_person else 0.015):
                    box = _unletterbox_box(tuple(float(v) for v in b), frame_rgb.shape, scale, pad_x, pad_y)
                    if box[2] > box[0] and box[3] > box[1]:
                        results.append((int(cid), float(max_scores[idx]), box))
        return results

    def detect_webcam_people(self, frame_rgb: np.ndarray) -> List[Detection]:
        """Full-frame person diagnostics, including close-up webcam users.

        CCTV masks, body-area limits, motion proposals, and equipment rules do
        not apply to a webcam test. Only actual COCO person-model results count.
        """
        if self._person_model is None:
            raise RuntimeError("Person detector is unavailable. Check the configured person model")
        threshold = min(self.person_conf_threshold, settings.person_tracking_conf_threshold)
        people = []
        for class_id, confidence, box in self._run_raw_torch_yolo(
            self._person_model, frame_rgb, conf_thresh=threshold,
        ):
            if (class_id != 0 or not np.isfinite(confidence) or confidence < threshold or
                    not all(np.isfinite(value) for value in box)):
                continue
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                continue
            people.append(Detection(class_id=3, class_name="Person", confidence=round(confidence, 4),
                                    bbox_xyxy=box, source="COCO_PERSON",
                                    tracking_only=confidence < self.person_conf_threshold,
                                    appearance_hist=self.compute_appearance_histogram(frame_rgb, box)))
        return people

    def _detect_motion_persons(
        self,
        frame_rgb: np.ndarray,
        prev_frame_rgb: Optional[np.ndarray],
    ) -> List[Detection]:
        """Find compact moving actors when the gym-trained model misses a CCTV person."""
        if prev_frame_rgb is None or prev_frame_rgb.shape != frame_rgb.shape:
            return []
        import cv2

        height, width = frame_rgb.shape[:2]
        previous = cv2.GaussianBlur(cv2.cvtColor(prev_frame_rgb, cv2.COLOR_RGB2GRAY), (7, 7), 0)
        current = cv2.GaussianBlur(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), (7, 7), 0)
        _, mask = cv2.threshold(cv2.absdiff(previous, current), 22, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        frame_area = float(width * height)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if not frame_area * 0.0015 <= area <= frame_area * 0.12:
                continue
            x, y, box_w, box_h = cv2.boundingRect(contour)
            box_area = box_w * box_h / frame_area
            if (not 0.002 <= box_area <= 0.15 or box_h < box_w * 0.75
                    or y / height > 0.88):
                continue
            box = (x / width, y / height, (x + box_w) / width, (y + box_h) / height)
            boxes.append(box)
            if len(boxes) >= 8:
                break

        # One moving body can form separate head and leg contours. Join only
        # vertically adjacent contours with substantial horizontal overlap.
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    x_overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                    y_gap = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
                    if x_overlap >= 0.5 * min(a[2] - a[0], b[2] - b[0]) and y_gap <= 0.025:
                        boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                        boxes.pop(j)
                        merged = True
                        break
                if merged:
                    break

        persons = []
        for box in boxes[:4]:
            persons.append(Detection(
                class_id=3,
                class_name="Person",
                confidence=0.60,
                source="MOTION",
                bbox_xyxy=box,
                appearance_hist=self.compute_appearance_histogram(frame_rgb, box),
            ))
        return persons

    def detect_frame(
        self,
        frame_rgb: Optional[np.ndarray] = None,
        synthetic_detections: Optional[List[Detection]] = None,
        prev_frame_rgb: Optional[np.ndarray] = None,
        camera_id: str = "CAM_01",
        polygon_zones: Optional[Dict[str, Any]] = None,
    ) -> List[Detection]:
        """
        Run object detection on an RGB frame using YOLOv8s (`ALL_Rack_YOLOv8s_baselineB.pt`)
        + overhead CCTV dumbbell detector (`dumbbell_cctv_weights.pt`), with motion
        fallback for missed persons in the two overhead camera views.
        """
        if synthetic_detections is not None:
            return [d for d in synthetic_detections if d.confidence >= self.conf_threshold]

        if frame_rgb is None:
            return []

        detections: List[Detection] = []
        roi, ignore_zones = resolve_frame_regions(camera_id, polygon_zones)
        infer_frame, origin = crop_to_roi(frame_rgb, roi)

        # 1. Run primary 5-class YOLOv8s model (ALL_Rack_YOLOv8s_baselineB.pt)
        if self._yolo_model is not None:
            raw_5cls = self._run_raw_torch_yolo(
                self._yolo_model, infer_frame, conf_thresh=max(0.35, self.conf_threshold - 0.08)
            )
            for cid, conf, norm_box in raw_5cls:
                norm_box = box_to_full_frame(norm_box, origin, infer_frame.shape, frame_rgb.shape)
                if in_ignore_zone(norm_box, ignore_zones):
                    continue
                cls_name = self.class_names.get(cid, CLASS_NAMES.get(cid, "Equipment"))
                if cls_name == "Person" and (
                    conf < getattr(self, "person_conf_threshold", MIN_PERSON_CONFIDENCE)
                    or not _plausible_person_box(norm_box)
                ):
                    continue
                if cls_name != "Person" and not _plausible_equipment_box(norm_box):
                    continue
                # Filter class relevance by camera view (SOW Section 3.1)
                if camera_id in ("CAM_01", "CAM_02") and cls_name == "Leg Press":
                    continue
                hist = (
                    self.compute_appearance_histogram(frame_rgb, norm_box)
                    if cls_name == "Person"
                    else [0.33, 0.33, 0.34]
                )
                detections.append(
                    Detection(
                        class_id=cid,
                        class_name=cls_name,
                        confidence=round(conf, 4),
                        bbox_xyxy=norm_box,
                        appearance_hist=hist,
                    )
                )

        # 2. A COCO nano model supplies people missed by the gym checkpoint.
        if getattr(self, "_person_model", None) is not None and camera_id in ("CAM_01", "CAM_02"):
            raw_people = self._run_raw_torch_yolo(
                self._person_model, infer_frame,
                conf_thresh=min(settings.person_tracking_conf_threshold, getattr(self, "person_conf_threshold", MIN_PERSON_CONFIDENCE)),
            )
            for cid, conf, norm_box in raw_people:
                if cid != 0:  # COCO class 0 = person
                    continue
                norm_box = box_to_full_frame(norm_box, origin, infer_frame.shape, frame_rgb.shape)
                if (conf < settings.person_tracking_conf_threshold
                        or not _plausible_person_box(norm_box)
                        or in_ignore_zone(norm_box, ignore_zones)):
                    continue
                person = Detection(
                    class_id=3,
                    class_name="Person",
                    confidence=round(conf, 4),
                    bbox_xyxy=norm_box,
                    appearance_hist=self.compute_appearance_histogram(frame_rgb, norm_box),
                    tracking_only=conf < getattr(self, "person_conf_threshold", MIN_PERSON_CONFIDENCE),
                    source="COCO_PERSON",
                )
                overlap = [d for d in detections if d.class_name == "Person"
                           and _duplicate_person_box(d.bbox_xyxy, person.bbox_xyxy)]
                if overlap and max(d.confidence for d in overlap) >= person.confidence:
                    continue
                for old in overlap:
                    detections.remove(old)
                detections.append(person)

        # 3. Run overhead CCTV dumbbell specialist model (dumbbell_cctv_weights.pt) for CAM_01 and CAM_02
        if self._cctv_dumbbell_model is not None and camera_id in ("CAM_01", "CAM_02"):
            raw_db = self._run_raw_torch_yolo(self._cctv_dumbbell_model, infer_frame, conf_thresh=0.38)
            for cid, conf, norm_box in raw_db:
                norm_box = box_to_full_frame(norm_box, origin, infer_frame.shape, frame_rgb.shape)
                if in_ignore_zone(norm_box, ignore_zones):
                    continue
                if cid == 0 and _plausible_equipment_box(norm_box):  # class 0 = dumbbell
                    detections.append(
                        Detection(
                            class_id=1,
                            class_name="Dumbbell",
                            confidence=round(conf, 4),
                            bbox_xyxy=norm_box,
                            appearance_hist=[0.33, 0.33, 0.34],
                        )
                    )

        if camera_id in ("CAM_01", "CAM_02") and not any(d.class_name == "Person" and not d.tracking_only for d in detections):
            detections.extend(
                person for person in self._detect_motion_persons(frame_rgb, prev_frame_rgb)
                if not in_ignore_zone(person.bbox_xyxy, ignore_zones)
            )

        return detections

import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    app_name: str = "ALL Rack AI-Powered Gym Compliance & Reward Platform"
    version: str = "1.4.2-MVP"
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://allrack:allrack_mvp_password@127.0.0.1:5432/allrack_mvp",
    )
    model_path: str = os.getenv(
        "YOLO_MODEL_PATH",
        str(BASE_DIR / "models" / "ALL_Rack_YOLOv8s_baselineB.pt"),
    )
    fallback_root_model_path: str = str(BASE_DIR / "ALL_Rack_YOLOv8s_baselineB.pt")
    person_model_path: str = os.getenv("PERSON_MODEL_PATH", str(BACKEND_DIR / "models" / "yolov8n.pt"))
    person_conf_threshold: float = float(os.getenv("PERSON_CONF_THRESHOLD", "0.25"))
    person_tracking_conf_threshold: float = float(os.getenv("PERSON_TRACKING_CONF_THRESHOLD", "0.12"))
    person_nms_iou: float = float(os.getenv("PERSON_NMS_IOU", "0.65"))
    person_track_buffer_sec: float = float(os.getenv("PERSON_TRACK_BUFFER_SEC", "4.0"))
    media_dir: str = str(BACKEND_DIR / "media")
    default_conf_threshold: float = float(os.getenv("YOLO_CONF_THRESHOLD", "0.45"))
    default_iou_threshold: float = float(os.getenv("YOLO_IOU_THRESHOLD", "0.70"))
    cpu_inference_threads: int = int(os.getenv("YOLO_CPU_THREADS", "2"))
    min_state_confidence: float = float(os.getenv("MIN_STATE_CONFIDENCE", "0.70"))
    min_attribution_margin: float = float(os.getenv("MIN_ATTRIBUTION_MARGIN", "0.20"))
    default_grace_period_sec: int = int(os.getenv("DEFAULT_GRACE_PERIOD_SEC", "180"))
    default_displacement_window_sec: int = int(os.getenv("DEFAULT_DISPLACEMENT_WINDOW_SEC", "300"))
    restoration_confirm_frames: int = int(os.getenv("RESTORATION_CONFIRM_FRAMES", "15"))
    face_detector_path: str = os.getenv("FACE_DETECTOR_PATH", str(BACKEND_DIR / "models" / "face_detection_yunet_2023mar.onnx"))
    face_recognizer_path: str = os.getenv("FACE_RECOGNIZER_PATH", str(BACKEND_DIR / "models" / "face_recognition_sface_2021dec.onnx"))
    face_model_id: str = "sface_2021dec"
    face_auto_score_enabled: bool = os.getenv("FACE_AUTO_SCORE_ENABLED", "false").lower() == "true"
    face_min_cosine: float = float(os.getenv("FACE_MIN_COSINE", "0.60"))
    face_min_margin: float = float(os.getenv("FACE_MIN_MARGIN", "0.08"))
    face_enrollment_min_sharpness: float = float(os.getenv("FACE_ENROLLMENT_MIN_SHARPNESS", "80"))
    face_probe_interval_sec: float = 0.5
    face_collection_sec: float = 1.5
    face_min_sharpness: float = 35.0
    person_tracking_fps: float = 5.0


settings = Settings()

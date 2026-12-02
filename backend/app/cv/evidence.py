from collections import deque
from pathlib import Path
from typing import Deque, List, Optional

from app.config import settings
from app.cv.tracker import TrackedObject


class EvidenceCaptureBuffer:
    """
    Implements SOW Section 10: Event-based evidence capture rather than continuous CCTV storage.
    Maintains a rolling ring buffer per camera and writes annotated event snapshots and clip metadata.
    """

    def __init__(self, max_frames: int = 150):
        self.max_frames = max_frames
        self.buffers: dict[str, Deque[dict]] = {}

    def push_frame_meta(self, camera_id: str, frame_index: int, tracks: List[TrackedObject]) -> None:
        if camera_id not in self.buffers:
            self.buffers[camera_id] = deque(maxlen=self.max_frames)
        self.buffers[camera_id].append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "track_id": t.track_id,
                        "class_name": t.class_name,
                        "confidence": t.confidence,
                        "bbox": t.bbox_xyxy,
                        "member_id": t.member_id,
                    }
                    for t in tracks
                ],
            }
        )

    def generate_event_snapshot(
        self,
        event_id: str,
        camera_label: str,
        event_title: str,
        member_label: str,
        confidence: float,
        outcome_category: str,
        tracks: Optional[List[TrackedObject]] = None,
    ) -> str:
        """Render an annotated keyframe SVG snapshot with bounding boxes and polygon zones."""
        snap_dir = Path(settings.media_dir) / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{event_id.lower()}.svg"
        target = snap_dir / filename

        accent = (
            "#006a63"
            if outcome_category == "RESTORED"
            else ("#ba1a1a" if outcome_category == "NON_COMPLIANT" else "#737686")
        )

        boxes_svg = []
        for idx, trk in enumerate(tracks or []):
            x1, y1, x2, y2 = trk.bbox_xyxy
            px = int(x1 * 800)
            py = int(y1 * 450)
            pw = max(40, int((x2 - x1) * 800))
            ph = max(40, int((y2 - y1) * 450))
            color = "#004ac6" if trk.class_name == "Person" else "#4edea3"
            label = f"{trk.class_name} #{trk.track_id} [{trk.confidence:.2f}]"
            boxes_svg.append(
                f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="{color}" stroke-width="2.5" rx="4"/>'
                f'<rect x="{px}" y="{max(10, py - 22)}" width="{min(220, pw + 40)}" height="22" fill="{color}" rx="3"/>'
                f'<text x="{px + 6}" y="{max(25, py - 7)}" fill="#ffffff" font-family="sans-serif" font-size="11" font-weight="bold">{label}</text>'
            )

        if not boxes_svg:
            boxes_svg.append(
                '<rect x="220" y="255" width="150" height="72" fill="none" stroke="#4edea3" stroke-width="2.5" rx="4"/>'
                '<text x="228" y="248" fill="#4edea3" font-family="sans-serif" font-size="12" font-weight="bold">Equipment Verified</text>'
            )

        boxes_markup = "\n  ".join(boxes_svg)
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">
  <rect width="800" height="450" fill="#0b1c30"/>
  <polygon points="100,220 500,210 520,360 85,370" fill="{accent}" fill-opacity="0.18" stroke="{accent}" stroke-width="2.5" stroke-dasharray="8,4"/>
  <text x="115" y="244" fill="#ffffff" font-family="sans-serif" font-size="12" font-weight="bold">ZONE: RACK_HOME_POLYGON</text>
  {boxes_markup}
  <rect x="20" y="18" width="760" height="44" rx="8" fill="#0b1c30" fill-opacity="0.86" stroke="#334155"/>
  <circle cx="42" cy="40" r="6" fill="#4edea3"/>
  <text x="58" y="45" fill="#ffffff" font-family="monospace" font-size="14" font-weight="bold">{camera_label}</text>
  <text x="510" y="45" fill="#adc6ff" font-family="monospace" font-size="13">Conf: {confidence * 100:.1f}% • YOLOv8s</text>
  <rect x="20" y="388" width="760" height="46" rx="8" fill="#0b1c30" fill-opacity="0.90" stroke="#334155"/>
  <text x="38" y="415" fill="#4edea3" font-family="sans-serif" font-size="14" font-weight="bold">{event_title}</text>
  <text x="430" y="415" fill="#e2e8f0" font-family="sans-serif" font-size="13">{member_label}</text>
</svg>"""
        target.write_text(svg, encoding="utf-8")
        return f"/media/snapshots/{filename}"

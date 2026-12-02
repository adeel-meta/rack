#!/usr/bin/env python3
"""
Offline CCTV Video Testing & Verification Pipeline CLI for ALL Rack MVP.

Usage:
  # Run all 3 staged CCTV gym videos (CAM_01, CAM_02, CAM_03):
  PYTHONPATH=backend python3 backend/scripts/test_video_pipeline.py

  # Run a specific video file:
  PYTHONPATH=backend python3 backend/scripts/test_video_pipeline.py \
      --video /path/to/gym_clip.mkv --camera CAM_01 --fps 2.0
"""
import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.cv.video_pipeline import video_test_pipeline  # noqa: E402
from app.db.database import Base, SessionLocal, engine  # noqa: E402
from app.db.seed import seed_initial_data  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="ALL Rack Offline Video Testing Pipeline")
    parser.add_argument("--video", type=str, default=None, help="Path to a custom video file (.mp4/.mov/.avi/.mkv)")
    parser.add_argument("--camera", type=str, default="CAM_01", choices=["CAM_01", "CAM_02", "CAM_03"])
    parser.add_argument("--fps", type=float, default=5.0, help="Body tracking FPS (5–10; source playback speed is preserved)")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_initial_data(db)

        if args.video:
            targets = [{"video_path": args.video, "camera_id": args.camera}]
        else:
            samples = video_test_pipeline.list_sample_videos()
            sample_dir = BACKEND_ROOT / "media" / "sample_videos"
            targets = [
                {
                    "video_path": str(sample_dir / s["filename"]),
                    "camera_id": s["camera_id"],
                }
                for s in samples
                if s["exists"]
            ]

        all_reports = []
        print("=" * 88)
        print("ALL RACK AI-POWERED GYM COMPLIANCE — OFFLINE VIDEO PIPELINE VERIFICATION")
        print(f"Primary Model : {video_test_pipeline.detector.model_path}")
        print(f"CCTV DB Model : {video_test_pipeline.detector.cctv_dumbbell_path}")
        print("=" * 88)

        for t in targets:
            rep = video_test_pipeline.run_video_file(
                db=db,
                video_path=t["video_path"],
                camera_id=t["camera_id"],
                sample_fps=args.fps,
            )
            all_reports.append(rep)
            meta = rep["video_metadata"]
            print(
                f"\n[{rep['camera_id']}] {rep['station_name']} | Source: {rep['source_video']} "
                f"({meta['width']}x{meta['height']}, {meta['duration_sec']}s, {meta['sampled_frames']} sampled frames in {meta['processing_time_sec']}s)"
            )
            print(f"  Annotated MP4  : backend{rep['annotated_video_url']}")
            print(f"  Keyframe JPG   : backend{rep['keyframe_snapshot_url']}")
            print(f"  Final FSM State: {rep['final_station_state']}")
            print("  Detections     :")
            for cls_name, stats in rep["class_summary"].items():
                print(
                    f"    - {cls_name:15s}: {stats['total_detections']:3d} detections "
                    f"(avg conf: {stats['avg_confidence'] * 100:.1f}%)"
                )
            if rep["generated_events"]:
                for ev in rep["generated_events"]:
                    print(
                        f"  Generated Event: {ev['id']} | {ev['event_type']} | {ev['status_badge']} | "
                        f"Member: {ev['attributed_member_name']} ({ev['attributed_member_number']}) | "
                        f"Points: {ev['points_delta']:+d} Pts | Conf: {ev['confidence'] * 100:.1f}%"
                    )

        if args.json_out:
            Path(args.json_out).write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
            print(f"\nSaved full JSON report to {args.json_out}")
        print("\n" + "=" * 88)
    finally:
        db.close()


if __name__ == "__main__":
    main()

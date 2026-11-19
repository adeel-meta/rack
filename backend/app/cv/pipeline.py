import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.cv.attribution import AttributionEngine
from app.cv.detector import AllRackDetector, Detection
from app.cv.evidence import EvidenceCaptureBuffer
from app.cv.face_service import enrolled_roster
from app.cv.track_identity import TrackIdentityService
from app.cv.byte_tracker import ByteTrackMultiCameraTracker
from app.cv.deferred_identity import DeferredIdentityResolver
from app.cv.state_machine import StationStateMachine
from app.db.models import ComplianceEvent, Member, Station, SystemPolicy
from app.services.rule_engine import apply_rule_for_event


class AllRackCVPipeline:
    """
    End-to-end ALL Rack CV Pipeline connecting:
    YOLOv8s Detector -> ByteTrack -> best-face identity -> StationStateMachine (FSM)
    -> AttributionEngine (SOW 5.6–5.8 INCONCLUSIVE Gate) -> RuleEngine -> EvidenceCaptureBuffer.
    """

    def __init__(self):
        self.detector = AllRackDetector()
        self.tracker = ByteTrackMultiCameraTracker()
        self.attribution_engine = AttributionEngine()
        self.face_service = TrackIdentityService()
        self.deferred_identity = DeferredIdentityResolver(self.tracker.run_id)
        self.evidence_buffer = EvidenceCaptureBuffer()
        self.station_machines: Dict[str, StationStateMachine] = {}

    def get_or_create_fsm(self, station: Station, confirm_frames: int = 2) -> StationStateMachine:
        if station.id not in self.station_machines:
            self.station_machines[station.id] = StationStateMachine(
                station_id=station.id,
                polygon_zones=station.polygon_zones or {},
                grace_period_sec=station.grace_period_sec or 180,
                displacement_window_sec=station.displacement_window_sec or 300,
                restoration_confirm_frames=confirm_frames,
            )
        else:
            fsm = self.station_machines[station.id]
            fsm.grace_period_sec = station.grace_period_sec or 180
            fsm.displacement_window_sec = station.displacement_window_sec or 300
            fsm.polygon_zones = station.polygon_zones or fsm.polygon_zones
        return self.station_machines[station.id]

    def process_detections_step(
        self,
        db: Session,
        camera_id: str,
        station_id: str,
        detections: List[Detection],
        timestamp_sec: float,
        occluded: bool = False,
        frame_index: int = 0,
        frame_bgr=None,
    ) -> Dict[str, Any]:
        station = db.query(Station).filter(Station.id == station_id).first()
        if not station:
            raise ValueError(f"Station {station_id} not found")

        policy = db.query(SystemPolicy).first()
        if policy:
            self.attribution_engine.min_state_confidence = policy.min_state_confidence
            self.attribution_engine.min_attribution_margin = self.face_service.min_margin

        roster, templates = enrolled_roster(db)
        members_by_id = {m["id"]: m for m in roster}

        filtered = self.detector.detect_frame(synthetic_detections=detections)
        tracks = self.tracker.update(
            camera_id=camera_id,
            detections=filtered,
            checked_in_roster=roster,
            timestamp_sec=timestamp_sec,
            frame_size=frame_bgr.shape[1::-1] if frame_bgr is not None else None,
        )
        fsm = self.get_or_create_fsm(station, confirm_frames=1)
        identity_tracks = list(self.tracker.active_tracks.get(camera_id, []))
        identity_tracks += [t for t in (fsm.creator_track, fsm.last_interactor_track) if t is not None]
        self.face_service.invalidate_unenrolled(identity_tracks, templates)
        if frame_bgr is not None and templates:
            self.face_service.identify_tracks(frame_bgr, tracks, templates, timestamp_sec)
        self.deferred_identity.resolve(tracks, members_by_id, timestamp_sec)
        retired = self.tracker.drain_retired(camera_id)
        self.face_service.finalize_tracks(retired, templates)
        self.deferred_identity.resolve(retired, members_by_id, timestamp_sec)
        self.evidence_buffer.push_frame_meta(camera_id, frame_index, tracks)

        fsm = self.get_or_create_fsm(station, confirm_frames=1)
        transition = fsm.step(tracks=tracks, timestamp_sec=timestamp_sec, occluded=occluded)
        station.current_state = (
            "COMPLIANT" if transition.current_state == "RESTORED" else transition.current_state
        )

        created_event: Optional[ComplianceEvent] = None
        if transition.transition_occurred and transition.event_trigger in (
            "RESTORED",
            "NON_COMPLIANT",
            "INCONCLUSIVE",
        ):
            decision = self.attribution_engine.evaluate(
                transition=transition,
                members_by_id=members_by_id,
                require_verified_member=True,
            )
            evt_id = f"EVT-{uuid.uuid4().hex[:6].upper()}"
            rule_application = apply_rule_for_event(
                db=db,
                station=station,
                decision=decision,
                policy=policy,
                event_id=evt_id,
            )
            now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
            snap_url = self.evidence_buffer.generate_event_snapshot(
                event_id=evt_id,
                camera_label=f"{camera_id} • {station.name}",
                event_title=f"{transition.event_type} ({rule_application['points_delta']:+d} Pts)"
                if rule_application["points_delta"] != 0
                else f"{transition.event_type} (0 Pts)",
                member_label=f"{decision.attributed_member_name} ({decision.attributed_member_number or 'Unverified'})",
                confidence=decision.confidence,
                outcome_category=decision.outcome_category,
                tracks=tracks,
            )

            created_event = ComplianceEvent(
                id=evt_id,
                camera_id=camera_id,
                station_id=station.id,
                station_name=station.name,
                event_type=transition.event_type or "State Transition",
                outcome_category=decision.outcome_category,
                status_badge=decision.status_badge,
                transition_summary=transition.transition_summary or "State Transition",
                offender_member_id=decision.offender_member_id,
                restorer_member_id=decision.restorer_member_id,
                attributed_member_id=decision.attributed_member_id,
                attributed_member_name=decision.attributed_member_name,
                attributed_member_number=decision.attributed_member_number,
                attribution_status=decision.attribution_status,
                confidence=decision.confidence,
                attribution_margin=decision.attribution_margin,
                points_delta=rule_application["points_delta"],
                rule_id=rule_application["rule_id"],
                snapshot_url=snap_url,
                clip_duration_sec=12,
                audit_date=datetime.now(timezone.utc).strftime("%b %d, %Y"),
                display_time=now_str[:5],
                endorsed_by_admin=(decision.attribution_status == "CONFIRMED"),
                event_metadata={
                    "camera_label": f"{camera_id} • {now_str}",
                    "member_full_name": (
                        f"{decision.attributed_member_name} ({decision.attributed_member_number})"
                        if decision.attributed_member_number
                        else "Unattributed"
                    ),
                    "detected_classes": list({t.class_name for t in tracks}),
                    "self_restoration": decision.self_restoration,
                    "inconclusive_reason": decision.inconclusive_reason,
                    "identity_score": decision.identity_score,
                    "second_best_score": decision.second_best_score,
                    "identity_model": "sface_2021dec",
                },
            )
            db.add(created_event)
            self.deferred_identity.register(created_event, transition)
            actors = [t for t in (transition.creator_track, transition.restorer_track) if t is not None]
            self.deferred_identity.resolve(actors, members_by_id, timestamp_sec)

        db.commit()
        return {
            "camera_id": camera_id,
            "station_id": station.id,
            "previous_state": transition.previous_state,
            "current_state": station.current_state,
            "transition_occurred": transition.transition_occurred,
            "active_tracks": [
                {
                    "track_id": t.track_id,
                    "local_track_id": t.local_track_id,
                    "verification_state": t.verification_state,
                    "face_sample_count": t.face_sample_count,
                    "class_name": t.class_name,
                    "confidence": t.confidence,
                    "bbox_xyxy": t.bbox_xyxy,
                    "member_id": t.member_id,
                    "reid_similarity": t.reid_similarity,
                }
                for t in tracks
            ],
            "generated_event_id": created_event.id if created_event else None,
            "generated_event": {
                "id": created_event.id,
                "event_type": created_event.event_type,
                "outcome_category": created_event.outcome_category,
                "status_badge": created_event.status_badge,
                "attributed_member_name": created_event.attributed_member_name,
                "points_delta": created_event.points_delta,
                "confidence": created_event.confidence,
                "snapshot_url": created_event.snapshot_url,
            }
            if created_event
            else None,
        }


cv_pipeline = AllRackCVPipeline()

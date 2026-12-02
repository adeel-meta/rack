from dataclasses import dataclass
from typing import Dict, List, Optional

from app.config import settings
from app.cv.state_machine import StateTransitionResult
from app.cv.tracker import TrackedObject


@dataclass
class AttributionDecision:
    attribution_status: str  # CONFIRMED, INCONCLUSIVE
    outcome_category: str  # RESTORED, NON_COMPLIANT, INCONCLUSIVE
    status_badge: str  # Restored, Non-Compliant, Inconclusive
    offender_member_id: Optional[str]
    restorer_member_id: Optional[str]
    attributed_member_id: Optional[str]
    attributed_member_name: str
    attributed_member_number: Optional[str]
    confidence: float
    attribution_margin: float
    self_restoration: bool
    inconclusive_reason: Optional[str] = None
    identity_score: float = 0.0
    second_best_score: float = 0.0


class AttributionEngine:
    """
    Implements SOW Sections 5.6, 5.7, and 5.8:
    - Distinguishes creator of non-compliant state (`offender_member_id`) vs. restorer (`restorer_member_id`).
    - Enforces deterministic `INCONCLUSIVE` gating when confidence < min_state_confidence,
      camera occlusion occurs, multi-person overlap margin < min_attribution_margin, or
      no verified member identity is linked when required.
    """

    def __init__(
        self,
        min_state_confidence: Optional[float] = None,
        min_attribution_margin: Optional[float] = None,
        auto_score_enabled: Optional[bool] = None,
    ):
        self.min_state_confidence = min_state_confidence or settings.min_state_confidence
        self.min_attribution_margin = settings.face_min_margin if min_attribution_margin is None else min_attribution_margin
        self.auto_score_enabled = settings.face_auto_score_enabled if auto_score_enabled is None else auto_score_enabled

    def evaluate(
        self,
        transition: StateTransitionResult,
        members_by_id: Dict[str, Dict],
        require_verified_member: bool = True,
    ) -> AttributionDecision:
        nearby: List[TrackedObject] = transition.nearby_person_tracks or []
        primary_track = (
            transition.restorer_track
            if transition.event_trigger == "RESTORED"
            else transition.creator_track
        )

        # Identity margin is the best-vs-second SFace candidate score gap.
        margin = round(primary_track.match_score - primary_track.second_best_score, 4) if primary_track else 0.0

        combined_conf = round(
            min(
                transition.state_confidence,
                primary_track.confidence if primary_track else transition.state_confidence,
            ),
            4,
        )

        offender_id = (transition.creator_track.member_id if transition.creator_track and
                       transition.creator_track.verification_state == "VERIFIED" else None)
        restorer_id = (transition.restorer_track.member_id if transition.restorer_track and
                       transition.restorer_track.verification_state == "VERIFIED" else None)
        target_member_id = restorer_id if transition.event_trigger == "RESTORED" else offender_id

        # Check all SOW 5.8 INCONCLUSIVE conditions
        inconclusive_reason: Optional[str] = None
        if transition.occluded or transition.event_trigger == "INCONCLUSIVE":
            inconclusive_reason = "Camera occlusion obstructed equipment state transition (SOW 5.8)"
        elif transition.action_ambiguous:
            inconclusive_reason = "The person who interacted with the equipment could not be determined"
        elif not self.auto_score_enabled:
            inconclusive_reason = "Face scoring awaits pilot validation"
        elif combined_conf < self.min_state_confidence:
            inconclusive_reason = (
                f"Detection/state confidence {combined_conf:.2f} below threshold {self.min_state_confidence:.2f}"
            )
        elif primary_track and margin < self.min_attribution_margin:
            inconclusive_reason = (
                f"Identity margin {margin:.2f} < {self.min_attribution_margin:.2f}"
            )
        elif len(nearby) >= 2 and any(p.verification_state != "VERIFIED" for p in nearby):
            inconclusive_reason = "Multiple people in the interaction zone without clear identities"
        elif require_verified_member and not target_member_id:
            inconclusive_reason = "Interacting person track not linked to a verified checked-in member"

        if inconclusive_reason:
            return AttributionDecision(
                attribution_status="INCONCLUSIVE",
                outcome_category="INCONCLUSIVE",
                status_badge="Inconclusive",
                offender_member_id=offender_id,
                restorer_member_id=restorer_id,
                attributed_member_id=None,
                attributed_member_name="Unattributed",
                attributed_member_number=None,
                confidence=combined_conf,
                attribution_margin=margin,
                self_restoration=False,
                inconclusive_reason=inconclusive_reason,
                identity_score=primary_track.match_score if primary_track else 0.0,
                second_best_score=primary_track.second_best_score if primary_track else 0.0,
            )

        member_info = members_by_id.get(target_member_id or "", {})
        short_name = member_info.get("short_name", "Verified Member")
        member_num = member_info.get("member_number", "#0000")
        is_self = bool(offender_id and restorer_id and offender_id == restorer_id)

        badge = "Restored" if transition.event_trigger == "RESTORED" else "Non-Compliant"
        outcome = "RESTORED" if transition.event_trigger == "RESTORED" else "NON_COMPLIANT"

        return AttributionDecision(
            attribution_status="CONFIRMED",
            outcome_category=outcome,
            status_badge=badge,
            offender_member_id=offender_id,
            restorer_member_id=restorer_id,
            attributed_member_id=target_member_id,
            attributed_member_name=short_name,
            attributed_member_number=member_num,
            confidence=combined_conf,
            attribution_margin=margin,
            self_restoration=is_self,
            inconclusive_reason=None,
            identity_score=primary_track.match_score if primary_track else 0.0,
            second_best_score=primary_track.second_best_score if primary_track else 0.0,
        )

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.cv.tracker import TrackedObject
from app.cv.zones import euclidean_distance, evaluate_equipment_zones

EQUIPMENT_CLASSES = {"Barbell", "Dumbbell", "Leg Press", "Smith Machine"}
PORTABLE_WEIGHT_CLASSES = {"Barbell", "Dumbbell"}


@dataclass
class StateTransitionResult:
    station_id: str
    previous_state: str
    current_state: str
    transition_occurred: bool
    event_trigger: Optional[str] = None  # RESTORED, NON_COMPLIANT, INCONCLUSIVE
    event_type: Optional[str] = None
    transition_summary: Optional[str] = None
    creator_track: Optional[TrackedObject] = None
    restorer_track: Optional[TrackedObject] = None
    nearby_person_tracks: Optional[List[TrackedObject]] = None
    state_confidence: float = 0.95
    occluded: bool = False
    action_ambiguous: bool = False


def people_too_close_to_distinguish(people: List[TrackedObject], point) -> bool:
    if not people:
        return False
    ranked = sorted(people, key=lambda person: euclidean_distance(person.center, point))
    if ranked[0].partial_observation:
        return True
    return len(ranked) >= 2 and (
        euclidean_distance(ranked[1].center, point) - euclidean_distance(ranked[0].center, point) < 0.08
    )


class StationStateMachine:
    """
    Implements SOW Sections 5.3–5.5:
    - COMPLIANT: Equipment inside rack_home_polygon (or unloaded).
    - IN_USE: Equipment displaced while Person is in active_use_polygon.
    - BETWEEN_SETS_GRACE: Temporary placement while Person rests between sets (no violation within grace timer).
    - NON_COMPLIANT: Grace timer expired OR Person walks away outside walk_away_boundary leaving equipment displaced.
    - RESTORED: Equipment returned to rack_home_polygon and confirmed stable for N frames.
    """

    def __init__(
        self,
        station_id: str,
        polygon_zones: Dict[str, List[List[float]]],
        grace_period_sec: int = 180,
        displacement_window_sec: int = 300,
        restoration_confirm_frames: int = 5,
    ):
        self.station_id = station_id
        self.polygon_zones = polygon_zones
        self.grace_period_sec = grace_period_sec
        self.displacement_window_sec = displacement_window_sec
        self.restoration_confirm_frames = restoration_confirm_frames

        self.state: str = "COMPLIANT"
        self.displaced_Start_sec: Optional[float] = None
        self.grace_start_sec: Optional[float] = None
        self.restoration_stable_frames: int = 0
        self.creator_track: Optional[TrackedObject] = None
        self.creator_ambiguous = False
        self.last_interactor_track: Optional[TrackedObject] = None
        self.home_streaks: Dict[int, int] = {}
        self.away_streaks: Dict[int, int] = {}
        self.displaced_track_ids: set[int] = set()
        self.restore_streaks: Dict[int, int] = {}

    def _step_calibrated(
        self, tracks: List[TrackedObject], timestamp_sec: float, occluded: bool
    ) -> StateTransitionResult:
        """Only score a weight that was observed at home, left, then returned."""
        previous = self.state
        people = [t for t in tracks if t.class_name == "Person"]
        weights = [t for t in tracks if t.class_name in PORTABLE_WEIGHT_CLASSES]
        observed_ids = {t.track_id for t in weights}
        restored_track: Optional[TrackedObject] = None
        for weight in weights:
            zone = evaluate_equipment_zones(weight.center, self.polygon_zones)
            at_home = zone["in_rack_home"] and not zone["in_floor_drop"]
            away = zone["in_floor_drop"] or (not zone["in_rack_home"] and zone["in_active_use"])
            tid = weight.track_id
            if at_home:
                self.home_streaks[tid] = self.home_streaks.get(tid, 0) + 1
                self.away_streaks[tid] = 0
                if tid in self.displaced_track_ids:
                    self.restore_streaks[tid] = self.restore_streaks.get(tid, 0) + 1
                    if self.restore_streaks[tid] >= self.restoration_confirm_frames:
                        restored_track = weight
            elif away:
                self.restore_streaks[tid] = 0
                self.away_streaks[tid] = self.away_streaks.get(tid, 0) + 1
                if self.home_streaks.get(tid, 0) >= 2 and self.away_streaks[tid] >= 2:
                    if tid not in self.displaced_track_ids:
                        self.displaced_track_ids.add(tid)
                        if self.displaced_Start_sec is None:
                            self.displaced_Start_sec = timestamp_sec
                        if people:
                            nearest = min(people, key=lambda p: euclidean_distance(p.center, weight.center))
                            self.creator_track = nearest
                            self.creator_ambiguous = people_too_close_to_distinguish(people, weight.center)
                            if not nearest.partial_observation:
                                self.last_interactor_track = nearest
            else:
                self.away_streaks[tid] = 0

        if restored_track is not None:
            self.displaced_track_ids.discard(restored_track.track_id)
            self.restore_streaks.pop(restored_track.track_id, None)
            restorer = min(people, key=lambda p: euclidean_distance(p.center, restored_track.center)) if people else None
            creator = self.creator_track
            action_ambiguous = self.creator_ambiguous or people_too_close_to_distinguish(people, restored_track.center)
            if not self.displaced_track_ids:
                self.state = "COMPLIANT"
                self.displaced_Start_sec = None
                self.grace_start_sec = None
                self.creator_track = None
                self.creator_ambiguous = False
            return StateTransitionResult(
                self.station_id, previous, "RESTORED", True, "RESTORED",
                "Rerack Restoration", "Tracked weight returned to calibrated rack",
                creator, restorer, people, restored_track.confidence, occluded, action_ambiguous,
            )

        if not self.displaced_track_ids:
            self.state = "COMPLIANT"
        elif occluded or not (self.displaced_track_ids & observed_ids):
            self.state = "INCONCLUSIVE"
            if previous != "INCONCLUSIVE":
                return StateTransitionResult(
                    self.station_id, previous, self.state, True, "INCONCLUSIVE",
                    "Tracking Interrupted", "Displaced weight is no longer visible",
                    self.creator_track, None, people, 0.0, True,
                )
        else:
            creator_present = bool(self.creator_track and any(
                p.track_id == self.creator_track.track_id and
                evaluate_equipment_zones(p.center, self.polygon_zones)["in_active_use"]
                for p in people
            ))
            if creator_present:
                self.grace_start_sec = timestamp_sec
                self.state = "IN_USE"
            else:
                if self.grace_start_sec is None:
                    self.grace_start_sec = timestamp_sec
                elapsed = timestamp_sec - self.grace_start_sec
                total = timestamp_sec - (self.displaced_Start_sec or timestamp_sec)
                self.state = "NON_COMPLIANT" if (
                    elapsed >= self.grace_period_sec or total >= self.displacement_window_sec
                ) else "BETWEEN_SETS_GRACE"
                if self.state == "NON_COMPLIANT" and previous != "NON_COMPLIANT":
                    return StateTransitionResult(
                        self.station_id, previous, self.state, True, "NON_COMPLIANT",
                        "Rack Abandonment", "Tracked weight remained displaced beyond grace",
                        self.creator_track, None, people, 0.85, False, self.creator_ambiguous,
                    )
        return StateTransitionResult(
            self.station_id, previous, self.state, previous != self.state,
            nearby_person_tracks=people, occluded=occluded,
        )

    def step(
        self,
        tracks: List[TrackedObject],
        timestamp_sec: float,
        occluded: bool = False,
    ) -> StateTransitionResult:
        if self.polygon_zones.get("calibrated"):
            return self._step_calibrated(tracks, timestamp_sec, occluded)
        prev_state = self.state
        person_tracks = [t for t in tracks if t.class_name == "Person"]
        equipment_tracks = [t for t in tracks if t.class_name in EQUIPMENT_CLASSES]

        # Evaluate whether portable weights (Dumbbell / Barbell) are displaced outside rack_home_polygon
        any_displaced = False
        all_in_rack_home = True
        min_eq_conf = 0.95
        displaced_center = (0.5, 0.5)

        portable_tracks = [t for t in equipment_tracks if t.class_name in PORTABLE_WEIGHT_CLASSES]
        target_eq = portable_tracks if portable_tracks else equipment_tracks

        if not target_eq:
            # If occluded while previously displaced/in-use, emit an INCONCLUSIVE occlusion event
            if occluded and self.state in ("IN_USE", "BETWEEN_SETS_GRACE"):
                self.state = "INCONCLUSIVE"
                return StateTransitionResult(
                    station_id=self.station_id,
                    previous_state=prev_state,
                    current_state=self.state,
                    transition_occurred=True,
                    event_trigger="INCONCLUSIVE",
                    event_type="Occluded Interaction",
                    transition_summary="Occluded → Zero Score (SOW 5.8)",
                    creator_track=self.creator_track,
                    restorer_track=None,
                    nearby_person_tracks=person_tracks,
                    state_confidence=0.55,
                    occluded=True,
                )
            return StateTransitionResult(
                station_id=self.station_id,
                previous_state=prev_state,
                current_state=self.state,
                transition_occurred=False,
            )

        for eq in target_eq:
            min_eq_conf = min(min_eq_conf, eq.confidence)
            z = evaluate_equipment_zones(eq.center, self.polygon_zones)
            if not z["in_rack_home"]:
                any_displaced = True
                all_in_rack_home = False
                displaced_center = eq.center

        # Identify closest person to the equipment
        closest_person: Optional[TrackedObject] = None
        if person_tracks:
            closest_person = min(
                person_tracks,
                key=lambda p: euclidean_distance(p.center, displaced_center),
            )

        person_in_active_zone = False
        person_walked_away = True
        for p in person_tracks:
            pz = evaluate_equipment_zones(p.center, self.polygon_zones)
            if pz["in_active_use"]:
                person_in_active_zone = True
                person_walked_away = False
            elif pz["in_walk_away_boundary"]:
                person_walked_away = False

        if closest_person and person_in_active_zone:
            if not closest_person.partial_observation:
                self.last_interactor_track = closest_person
            if self.creator_track is None:
                self.creator_track = closest_person
                self.creator_ambiguous = people_too_close_to_distinguish(person_tracks, displaced_center)

        # State transitions
        if any_displaced:
            self.restoration_stable_frames = 0
            if self.displaced_Start_sec is None:
                self.displaced_Start_sec = timestamp_sec

            if person_in_active_zone:
                self.state = "IN_USE"
                self.grace_start_sec = timestamp_sec
                return StateTransitionResult(
                    station_id=self.station_id,
                    previous_state=prev_state,
                    current_state=self.state,
                    transition_occurred=(prev_state != self.state),
                    nearby_person_tracks=person_tracks,
                    state_confidence=min_eq_conf,
                )

            # Person is not actively in the workout zone: check between-set grace timer & walk-away
            if self.grace_start_sec is None:
                self.grace_start_sec = timestamp_sec
            elapsed_grace = timestamp_sec - self.grace_start_sec
            elapsed_total = timestamp_sec - (self.displaced_Start_sec or timestamp_sec)

            if (
                elapsed_grace >= self.grace_period_sec
                or elapsed_total >= self.displacement_window_sec
            ):
                if self.state != "NON_COMPLIANT":
                    self.state = "NON_COMPLIANT"
                    return StateTransitionResult(
                        station_id=self.station_id,
                        previous_state=prev_state,
                        current_state=self.state,
                        transition_occurred=True,
                        event_trigger="NON_COMPLIANT",
                        event_type="Rack Abandonment",
                        transition_summary="In-Use → Abandoned (>Grace Expired)",
                        creator_track=self.creator_track or self.last_interactor_track,
                        restorer_track=None,
                        nearby_person_tracks=person_tracks,
                        state_confidence=min_eq_conf,
                        occluded=occluded,
                        action_ambiguous=self.creator_ambiguous,
                    )
            else:
                self.state = "BETWEEN_SETS_GRACE"
                return StateTransitionResult(
                    station_id=self.station_id,
                    previous_state=prev_state,
                    current_state=self.state,
                    transition_occurred=(prev_state != self.state),
                    nearby_person_tracks=person_tracks,
                    state_confidence=min_eq_conf,
                )

        # Equipment is inside rack_home_polygon
        if all_in_rack_home and self.state in ("IN_USE", "BETWEEN_SETS_GRACE", "NON_COMPLIANT", "INCONCLUSIVE"):
            self.restoration_stable_frames += 1
            if self.restoration_stable_frames >= self.restoration_confirm_frames:
                restorer = closest_person or self.last_interactor_track
                creator = self.creator_track or restorer
                action_ambiguous = self.creator_ambiguous or people_too_close_to_distinguish(person_tracks, displaced_center)
                self.state = "COMPLIANT"
                self.displaced_Start_sec = None
                self.grace_start_sec = None
                self.restoration_stable_frames = 0
                self.creator_track = None
                self.creator_ambiguous = False
                return StateTransitionResult(
                    station_id=self.station_id,
                    previous_state=prev_state,
                    current_state="RESTORED",
                    transition_occurred=True,
                    event_trigger="RESTORED",
                    event_type="Rerack Restoration",
                    transition_summary="Displaced → Restored",
                    creator_track=creator,
                    restorer_track=restorer,
                    nearby_person_tracks=person_tracks,
                    state_confidence=min_eq_conf,
                    occluded=occluded,
                    action_ambiguous=action_ambiguous,
                )

        return StateTransitionResult(
            station_id=self.station_id,
            previous_state=prev_state,
            current_state=self.state,
            transition_occurred=False,
            nearby_person_tracks=person_tracks,
            state_confidence=min_eq_conf,
        )

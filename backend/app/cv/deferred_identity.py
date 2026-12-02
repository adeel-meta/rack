"""Attach later-confirmed identities to body-linked events without awarding points."""
from collections import defaultdict


class DeferredIdentityResolver:
    def __init__(self, run_id):
        self.run_id = run_id
        self._pending = defaultdict(list)

    def register(self, event, transition):
        metadata = dict(event.event_metadata or {})
        metadata.update(tracking_run_id=self.run_id, identification_status="UNKNOWN")
        links = {}
        if not transition.action_ambiguous and not transition.occluded:
            for role, track in (("offender", transition.creator_track), ("restorer", transition.restorer_track)):
                if track is None:
                    continue
                links[role] = {"local_track_id": track.local_track_id, "identity_epoch": track.identity_epoch}
                self._pending[(track.local_track_id, track.identity_epoch)].append((event, role))
            primary = "restorer" if transition.event_trigger == "RESTORED" else "offender"
            if primary in links:
                metadata["local_track_id"] = links[primary]["local_track_id"]
                metadata["identification_status"] = "PENDING"
                metadata["identity_primary_role"] = primary
        else:
            metadata["identity_blocked"] = "Ambiguous or occluded equipment action"
        metadata["body_tracks"] = links
        event.event_metadata = metadata

    def resolve(self, tracks, members, timestamp):
        resolved = []
        for track in tracks:
            if track.verification_state != "VERIFIED" or track.member_id not in members:
                continue
            links = self._pending.pop((track.local_track_id, track.identity_epoch), [])
            for event, role in links:
                # Another recording/camera or an operator override must never be rewritten.
                if (event.camera_id != track.camera_id or event.attribution_status == "OVERRIDDEN" or
                        (event.event_metadata or {}).get("tracking_run_id") != self.run_id):
                    continue
                setattr(event, f"{role}_member_id", track.member_id)
                metadata = dict(event.event_metadata or {})
                metadata[f"{role}_identity"] = {"member_id": track.member_id, "score": track.match_score,
                                                "resolved_at_sec": timestamp}
                if metadata.get("identity_primary_role") == role:
                    member = members[track.member_id]
                    event.attributed_member_id = track.member_id
                    event.attributed_member_name = member.get("full_name", member.get("short_name", "Verified Member"))
                    event.attributed_member_number = member.get("member_number")
                    event.attribution_margin = round(track.match_score - track.second_best_score, 4)
                    metadata.update(identification_status="VERIFIED", identity_score=track.match_score,
                                    second_best_score=track.second_best_score, identity_resolved_at_sec=timestamp,
                                    member_full_name=event.attributed_member_name)
                metadata["self_restoration"] = bool(event.offender_member_id and
                                                    event.offender_member_id == event.restorer_member_id)
                event.event_metadata = metadata
                resolved.append(event.id)
        return resolved

    def finish(self):
        for links in self._pending.values():
            for event, _ in links:
                metadata = dict(event.event_metadata or {})
                if metadata.get("identification_status") == "PENDING":
                    metadata["identification_status"] = "UNKNOWN"
                    event.event_metadata = metadata
        self._pending.clear()

"""ALL Rack entry check-in — Approach 2 (naming).

The floor camera cannot name a member: faces are 25 px and mostly profile.
The name comes from the DOOR, not the floor. This module is the link
between the two:

  * A member checks in at entry (QR code / member card / entry camera
    with a big frontal face). That creates a check-in event (member, time).
  * The first NEW track that appears near a frame edge within a short
    window after the check-in is linked to that member.
  * From then on, every +1/-1 on that track is scored under the member's
    name. A track with no linked member stays INCONCLUSIVE — it is never
    scored against a named person.

On the CAM 04 test clip there is no visible entry (the clip starts
mid-session, everyone is already inside), so the demo feeds SIMULATED
check-ins for the long tracks. The module itself implements the real rule;
the demo only simulates the entry events. Real deployment needs a QR
scanner or an entry camera at the door — hardware the client provides.
"""

from __future__ import annotations

# Demo registry ONLY. These are not the real people in the footage.
DEMO_MEMBERS = {
    "M101": "Ahmed (demo)",
    "M102": "Bilal (demo)",
    "M103": "Usman (demo)",
    "M104": "Ali (demo)",
    "M105": "Hassan (demo)",
}

ENTRY_WINDOW_SECONDS = 30.0   # track must first appear within this long after check-in
EDGE_MARGIN = 0.10            # first position within 10% of any frame border = entering


class CheckInLog:
    """Check-in events + the link from member to floor track."""

    def __init__(self):
        self.events = []       # [{member_id, t}]
        self.links = {}        # track_id -> member_id
        self.unlinked = []     # track_ids with no member

    def check_in(self, member_id, t):
        self.events.append({"member_id": member_id, "t": float(t)})

    def link_tracks(self, tracks):
        """Link tracks to members.

        tracks: {track_id: {"first_t": float, "first_pos": (cx, cy)}}
        A track links to the earliest unmatched check-in whose window it
        falls in and whose first position is near a frame edge.
        Returns the links dict.
        """
        used = set()
        for tid, info in sorted(tracks.items(), key=lambda kv: kv[1]["first_t"]):
            cx, cy = info["first_pos"]
            near_edge = (cx <= EDGE_MARGIN or cx >= 1 - EDGE_MARGIN
                         or cy <= EDGE_MARGIN or cy >= 1 - EDGE_MARGIN)
            for ev in self.events:
                if ev["member_id"] in used:
                    continue
                if ev["t"] <= info["first_t"] <= ev["t"] + ENTRY_WINDOW_SECONDS:
                    if near_edge:
                        self.links[tid] = ev["member_id"]
                        used.add(ev["member_id"])
                        break
        self.unlinked = [tid for tid in tracks if tid not in self.links]
        return self.links

    def member_for(self, track_id):
        return self.links.get(track_id)


def named_scoreboard(identities, links, scores):
    """Scoreboard keyed by member name.

    identities: list of identity dicts with keys identity, tracks, score.
    links: {track_id: member_id} (from CheckInLog).
    scores: {identity_id: score}.
    Tracks with no member are reported as INCONCLUSIVE, never as a name.
    """
    board = []
    for ident in identities:
        member = None
        for tid in ident["tracks"]:
            if tid in links:
                member = links[tid]
                break
        name = DEMO_MEMBERS.get(member, "Unlinked — INCONCLUSIVE") if member else "Unlinked — INCONCLUSIVE"
        board.append({"identity": ident["identity"], "member": name,
                      "score": scores.get(ident["identity"], 0),
                      "tracks": ident["tracks"]})
    return board

"""ALL Rack scoring — the +1 / -1 rules (SOW section 5.5 slot states,
section 12 acceptance; user-confirmed 2026-11-25).

  RETURN  -> +1   dumbbell restored to its slot — no time limit, and to
                  whoever re-racks it (not necessarily the taker)
  MISSING -> -1   dumbbell not restored after the grace period expires
                  (grace = 300 s / 5 min, user-set 2026-11-30); -1 goes
                  to the taker

Guards:
  * INCONCLUSIVE (attribution unreliable) changes nothing — no auto demerit.
  * One event per (identity, slot, take) — a frame-level repeat is not a
    new event.
  * An event only applies to the identity it is attributed to; an
    unattributed event goes to the INCONCLUSIVE queue, never to a person.

The event detector (slot state machine) is a separate stage; it feeds this
module plain event dicts. demo_events() runs a labelled logic test so the
+1/-1 machinery can be verified without real events.
"""

RETURN = +1
MISSING = -1

# User-set 2026-11-30: 5 min grace (was 120 s). SOW 5.5 values were
# placeholders until the client confirms them.
GRACE_SECONDS = 300


class IdentityScore:
    """Score ledger for one identity (one person)."""

    def __init__(self, identity_id):
        self.identity_id = identity_id
        self.score = 0
        self.events = []        # applied events (audit trail)
        self.inconclusive = []  # events that changed nothing

    def apply(self, event):
        """Apply one event dict. Returns True if the score changed."""
        kind = event.get("kind")
        if kind not in ("RETURN", "MISSING"):
            self.inconclusive.append({**event, "reason": "unknown kind"})
            return False
        if not event.get("attributed", True):
            self.inconclusive.append({**event, "reason": "unattributed"})
            return False
        # One event per (identity, slot, take, kind): a take can now yield
        # BOTH a MISSING (grace expired, -1 to the taker) and a later
        # RETURN (+1 to whoever re-racks it) — the kind is part of the key
        # so the second still counts.
        key = (event.get("slot"), event.get("take_id"), kind)
        if any((e.get("slot"), e.get("take_id"), e.get("kind")) == key
               for e in self.events):
            return False  # already counted for this take
        self.score += RETURN if kind == "RETURN" else MISSING
        self.events.append(event)
        return True

    def to_dict(self):
        return {"identity": self.identity_id, "score": self.score,
                "applied": len(self.events),
                "inconclusive": len(self.inconclusive)}


def demo_events(identities):
    """Labelled logic test ONLY — these events did not happen on the clip.
    Verifies the +1/-1 machinery against the identities found:
      1. a RETURN for the first identity  -> +1
      2. a MISSING for the second identity -> -1
      3. an UNATTRIBUTED MISSING           -> no change (INCONCLUSIVE)
    """
    feed = []
    ids = list(identities)
    if ids:
        feed.append({"kind": "RETURN", "slot": "DEMO-S1",
                     "take_id": "DEMO-T1", "identity": ids[0],
                     "attributed": True, "demo": True})
    if len(ids) > 1:
        feed.append({"kind": "MISSING", "slot": "DEMO-S2",
                     "take_id": "DEMO-T2", "identity": ids[1],
                     "attributed": True, "demo": True})
    feed.append({"kind": "MISSING", "slot": "DEMO-S3", "take_id": "DEMO-T3",
                 "identity": ids[0] if ids else "P1", "attributed": False,
                 "demo": True})
    return feed

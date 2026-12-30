"""Read-only receipt counts for a single authorized school broadcast."""
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse


router = APIRouter(prefix="/trust-voice/school-safety", tags=["School operational broadcasts"])

# The snapshot is keyed by (alert_id, recipient_id). An All Clear is a separate
# message with its own recipients. Look up the parent only for the drill flag.
# Match the current broadcast inbox's 24-hour history cutoff for closed alerts.
_REACH = """
    SELECT a.category = 'all_clear' AS all_clear,
           a.closed_at IS NOT NULL AS closed,
           (a.district_origin_id IS NOT NULL OR p.district_origin_id IS NOT NULL) AS district_drill,
           count(r.recipient_id) FILTER (WHERE r.revoked_at IS NULL) AS recipients,
           count(r.revoked_at) AS revoked,
           count(r.provider_accepted_at) FILTER (WHERE r.revoked_at IS NULL) AS provider_accepted,
           count(r.acknowledged_at) FILTER (WHERE r.revoked_at IS NULL) AS acknowledged,
           count(r.recipient_id) FILTER (WHERE r.revoked_at IS NULL
                                        AND r.acknowledged_at IS NULL
                                        AND r.provider_accepted_at IS NULL) AS delivery_unknown
      FROM verifyd_safety_broadcasts a
 LEFT JOIN verifyd_safety_broadcasts p
        ON p.school_id = a.school_id AND p.alert_id = a.parent_alert_id
 LEFT JOIN verifyd_safety_broadcast_recipients r ON r.alert_id = a.alert_id
     WHERE a.school_id = %s AND a.alert_id = %s
       AND (a.closed_at IS NULL OR a.closed_at > NOW() - INTERVAL '24 hours')
  GROUP BY a.alert_id, a.category, a.closed_at, a.district_origin_id, p.district_origin_id
"""


def _summary(row):
    """The provider and acknowledgment counts can overlap. Never infer safety."""
    awaiting = row["recipients"] - row["acknowledged"]
    kind = "all_clear" if row["all_clear"] else "district_drill" if row["district_drill"] else "alert"
    return {
        "ok": True,
        "kind": kind,
        "district_drill": bool(row["district_drill"]),
        "closed": bool(row["closed"]),
        "recipients": row["recipients"],
        "revoked": row["revoked"],
        "provider_accepted": row["provider_accepted"],
        "acknowledged": row["acknowledged"],
        "awaiting_acknowledgment": awaiting,
        "accepted_awaiting_acknowledgment": awaiting - row["delivery_unknown"],
        "delivery_unknown": row["delivery_unknown"],
        "follow_up": 0 if row["closed"] else awaiting,
        # No authoritative per-device delivery or welfare signals are recorded
        # here. Free-text replies and private family threads are never parsed.
        "device_delivered": None,
        "confirmed_safe": None,
        "needs_help": None,
    }


@router.get("/schools/{school_id}/broadcasts/{alert_id}/reach")
def reach(school_id: str, alert_id: str, authorization: Optional[str] = Header(default=None)):
    """Return aggregate counts for school leadership, without initiating contact."""
    from database import get_db
    from trust_voice_school_broadcasts import enabled, role
    from trust_voice_school_principal_alerts import _readiness
    from trust_voice_school_safety_training import _actor

    actor_id = str(_actor(authorization)["id"])
    if not enabled():
        raise HTTPException(503, detail={"error": "broadcast_disabled"})

    with get_db() as conn:
        cur = conn.cursor()
        # Existing membership checks cover the principal, accepted admin
        # delegations, account state and the school's current signoff.
        kind, _ = role(cur, school_id, actor_id)
        if kind != "admin":
            raise HTTPException(403, detail={"error": "broadcast_admin_required"})
        state = _readiness(cur, school_id)
        if not state["approved"] or state["suspended"]:
            raise HTTPException(403, detail={"error": "broadcast_school_not_ready"})
        cur.execute(_REACH, (school_id, alert_id))
        row = cur.fetchone()
        if row is None:
            raise HTTPException(404, detail={"error": "broadcast_not_found"})

    return JSONResponse(_summary(row), headers={"Cache-Control": "private, no-store"})

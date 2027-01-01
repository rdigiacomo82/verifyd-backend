"""Aggregate broadcast receipts and isolated, audited staff follow-up."""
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


# The access decision and the names must describe the same incident snapshot.
# Only active staff roles from the original assignment can appear. An All Clear
# is never a new opportunity to look up the people on its parent's recipient list.
_STAFF_FOLLOW_UP = """
    WITH members AS (
        {role_sql} AND m.role IN ('principal','responder')
    ), incident AS (
        SELECT a.alert_id
          FROM verifyd_safety_broadcasts a
          JOIN members me ON me.identity_id = %s AND me.kind = %s
     LEFT JOIN verifyd_safety_broadcast_recipients mine
            ON mine.alert_id = a.alert_id AND mine.recipient_id = me.identity_id
         WHERE a.school_id = %s AND a.alert_id = %s
           AND a.closed_at IS NULL AND a.category <> 'all_clear'
           AND a.parent_alert_id IS NULL
           AND mine.revoked_at IS NULL
           AND (me.kind = 'admin' OR
                (me.kind = 'response' AND a.coordinator_id = me.identity_id
                 AND (a.sender_id = me.identity_id OR mine.role_kind = me.kind)))
    ), pending AS (
        SELECT r.alert_id, i.display_name, i.handle
          FROM incident a
          JOIN verifyd_safety_broadcast_recipients r ON r.alert_id = a.alert_id
          JOIN members m ON m.identity_id = r.recipient_id AND m.kind = r.role_kind
          JOIN verifyd_identities i ON i.id = m.identity_id
         WHERE r.role_kind IN ('admin','response','staff')
           AND r.acknowledged_at IS NULL AND r.revoked_at IS NULL
    )
    SELECT p.alert_id IS NOT NULL AS present, p.display_name, p.handle
      FROM incident a LEFT JOIN pending p ON p.alert_id = a.alert_id
     ORDER BY p.handle
"""


@router.get("/schools/{school_id}/broadcasts/{alert_id}/staff-follow-up")
def staff_follow_up(school_id: str, alert_id: str, authorization: Optional[str] = Header(default=None)):
    """List outstanding staff on demand. No contact details, notifications or welfare claims."""
    from database import get_db
    from trust_voice_school_broadcasts import ROLE_SQL, enabled, extensions_enabled, gate, role
    from trust_voice_school_safety_consents import POLICY_VERSION
    from trust_voice_school_safety_training import _actor, _audit

    actor_id = str(_actor(authorization)["id"])
    if not enabled():
        raise HTTPException(503, detail={"error": "broadcast_disabled"})

    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = role(cur, school_id, actor_id)
        if kind != "admin" and not (kind == "response" and extensions_enabled()):
            raise HTTPException(403, detail={"error": "broadcast_command_required"})
        if not gate(cur, school_id):
            raise HTTPException(403, detail={"error": "broadcast_school_not_ready"})
        cur.execute(_STAFF_FOLLOW_UP.format(role_sql=ROLE_SQL),
                    (POLICY_VERSION, POLICY_VERSION, school_id, actor_id, kind, school_id, alert_id))
        rows = cur.fetchall()
        if not rows:
            raise HTTPException(404, detail={"error": "broadcast_not_found"})
        # An accessible incident always returns one row, even if nobody is pending.
        staff = [{"display_name": r["display_name"], "handle": r["handle"]}
                 for r in rows if r["present"]]
        if any(not (person["handle"] or "").strip() for person in staff):
            raise HTTPException(409, detail={"error": "broadcast_follow_up_unavailable"})
        _audit(cur, school_id, actor_id, "broadcast_staff_follow_up_viewed", alert_id)

    return JSONResponse({"ok": True, "count": len(staff), "staff": staff},
                        headers={"Cache-Control": "private, no-store", "Vary": "Authorization"})

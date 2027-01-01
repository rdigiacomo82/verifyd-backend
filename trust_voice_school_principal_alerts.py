"""Principal-originated operational school alerts, independent of student reports.

No practice conversion, automatic 911, private family thread, or student release.
Only an approved live school can enable this separate feature. Database receipt,
push-provider acceptance and individual staff acknowledgment are distinct.
"""
from __future__ import annotations
import logging
import os
import threading
import uuid
from typing import Literal, Optional
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_school_safety_training import (
    _actor, _audit, _school_response_authorized, _school_response_recipients,
)
from trust_voice_school_safety_registration import _application_schema
from trust_voice_school_incident_chat import _live_allowed_in_cursor
from trust_voice_push import notify_identity_push
from safety_attention_policy import attention_schools, attention_enabled

router = APIRouter(prefix="/trust-voice/school-safety", tags=["Principal operational alerts"])
log = logging.getLogger("verifyd.safety.principal_alerts")
_ready = False
_lock = threading.Lock()


def _fail(status, error):
    raise HTTPException(status, detail={"error": error})


def _enabled():
    return os.getenv("VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def _automatic_enabled():
    return os.getenv("VERIFYD_SAFETY_STAFF_AUTO_ACTIVATION_ENABLED", "false").strip().lower() in {"1","true","yes","on"}


def _readiness(cur, school_id):
    # An approved application and current school signoff are prerequisites,
    # not substitutes for the separately versioned operational agreement.
    cur.execute("""SELECT EXISTS(SELECT 1 FROM verifyd_safety_school_applications a
        WHERE a.school_id=%s AND a.status='approved' AND a.reviewed_by IS NOT NULL) AS approved,
        EXISTS(SELECT 1 FROM verifyd_safety_live_school_activation l
        WHERE l.school_id=%s AND l.active=FALSE) AS suspended,
        EXISTS(SELECT 1 FROM verifyd_safety_staff_operational_ack o
        JOIN verifyd_safety_training_members m ON m.school_id=o.school_id
          AND m.identity_id=o.principal_id AND m.role='principal'
        JOIN verifyd_identities i ON i.id=m.identity_id AND i.status='active'
        WHERE o.school_id=%s AND o.policy_version='2026-12-01.staff-operational.v1'
          AND o.revoked_at IS NULL) AS acknowledged""",(school_id,school_id,school_id))
    row = cur.fetchone() or {}
    from trust_voice_school_safety_consents import _school_accepted
    from trust_voice_push import _enabled as push_enabled, _configured as push_configured
    accepted = bool(row.get("approved") and _school_accepted(cur,school_id))
    backups = verified_backups = 0
    if accepted:
        cur.execute("""SELECT count(*) AS n, count(*) FILTER (WHERE i.email_verified) AS verified
            FROM verifyd_safety_school_admin_delegations d
            JOIN verifyd_safety_training_members m ON m.school_id=d.school_id
                AND m.identity_id=d.identity_id AND m.role='responder'
            JOIN verifyd_identities i ON i.id=d.identity_id AND i.status='active'
            WHERE d.school_id=%s AND d.accepted_at IS NOT NULL AND d.revoked_at IS NULL""",(school_id,))
        delegation = cur.fetchone() or {}
        backups = int(delegation.get("n") or 0)
        verified_backups = int(delegation.get("verified") or 0)
    return {"approved":accepted,"suspended":bool(row.get("suspended")),
        "acknowledged":bool(row.get("acknowledged")),"accepted_backups":backups,
        "verified_backups":verified_backups,
        "push_configured":bool(push_enabled() and push_configured()),
        "automatic_enabled":_automatic_enabled()}


def _auto_ready(cur,school_id):
    if not _automatic_enabled():
        return False
    r = _readiness(cur,school_id)
    return bool(r["approved"] and not r["suspended"] and r["acknowledged"]
        and r["accepted_backups"] and r["push_configured"])


def _gate(cur, school_id):
    # Staff-only rollout. Do not reclassify student training reports or grant
    # guardian live delivery based on a staff operational acknowledgment.
    return _enabled() and (_live_allowed_in_cursor(cur, school_id) or _auto_ready(cur,school_id))


def _require_live(cur, school_id):
    if not _gate(cur, school_id):
        _fail(503, "principal_operational_alerts_not_enabled")


def _sender(cur, school_id, actor_id):
    if _school_response_authorized(cur, school_id, actor_id) not in ("principal","responder"):
        _fail(403, "principal_alert_sender_required")


def _principal(cur, school_id, actor_id):
    if _school_response_authorized(cur, school_id, actor_id) != "principal":
        _fail(403, "principal_alert_sender_required")


def _schema():
    global _ready
    _application_schema()
    if _ready:
        return
    with _lock:
        if _ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_principal_alerts (
                alert_id TEXT PRIMARY KEY,
                school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
                sender_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                client_id TEXT NOT NULL,
                category TEXT NOT NULL CHECK(category IN ('lockdown','fire','shelter','medical','assembly','reunification','transport','other')),
                instructions TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                closed_at TIMESTAMPTZ,
                closed_by TEXT REFERENCES verifyd_identities(id),
                UNIQUE(school_id,sender_id,client_id)
            )""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_principal_alert_recipients (
                alert_id TEXT NOT NULL REFERENCES verifyd_safety_principal_alerts(alert_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                attempts INTEGER NOT NULL DEFAULT 0,
                attempted_at TIMESTAMPTZ,
                provider_accepted_at TIMESTAMPTZ,
                acknowledged_at TIMESTAMPTZ,
                revoked_at TIMESTAMPTZ,
                PRIMARY KEY(alert_id,recipient_id)
            )""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_staff_operational_ack (
                school_id TEXT PRIMARY KEY REFERENCES verifyd_safety_training_schools(school_id),
                principal_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                policy_version TEXT NOT NULL,
                accepted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                revoked_at TIMESTAMPTZ
            )""")
            cur.execute("ALTER TABLE verifyd_safety_principal_alerts ADD COLUMN IF NOT EXISTS attention_repeat BOOLEAN NOT NULL DEFAULT FALSE")
            cur.execute("CREATE INDEX IF NOT EXISTS principal_alert_school_idx ON verifyd_safety_principal_alerts(school_id,created_at DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS principal_alert_recipient_idx ON verifyd_safety_principal_alert_recipients(recipient_id,alert_id)")
        _ready = True


class AlertInput(BaseModel):
    client_id: uuid.UUID
    category: Literal["lockdown", "fire", "shelter", "medical", "assembly", "reunification", "transport", "other"]
    instructions: str = Field(default="", max_length=400)
    hold_confirmed: Literal[True]


class CloseInput(BaseModel):
    confirmed: Literal[True]


class OperationalAcknowledgment(BaseModel):
    policy_version: Literal["2026-12-01.staff-operational.v1"]
    district_authorized: Literal[True]
    staff_delivery_verified: Literal[True]
    procedures_and_privacy_reviewed: Literal[True]


@router.post("/schools/{school_id}/principal-alerts/operational-acknowledgment")
def accept_operational(school_id:str,payload:OperationalAcknowledgment,
                       authorization:Optional[str]=Header(default=None)):
    actor_id=str(_actor(authorization)["id"])
    _schema()
    with get_db() as conn:
        cur=conn.cursor()
        _principal(cur,school_id,actor_id)
        readiness=_readiness(cur,school_id)
        if not readiness["automatic_enabled"] or not readiness["approved"] or readiness["suspended"]:
            _fail(409,"school_operational_readiness_required")
        # School authorization is independent of delivery readiness. The
        # existing _auto_ready and recipient checks still gate actual sending.
        cur.execute("""INSERT INTO verifyd_safety_staff_operational_ack
            (school_id,principal_id,policy_version) VALUES(%s,%s,%s)
            ON CONFLICT(school_id) DO UPDATE SET principal_id=EXCLUDED.principal_id,
                policy_version=EXCLUDED.policy_version,accepted_at=NOW(),revoked_at=NULL""",
            (school_id,actor_id,payload.policy_version))
        _audit(cur,school_id,actor_id,"school_staff_operational_acknowledged",payload.policy_version)
    return {"ok":True,"recorded":True,"staff_only":True}


@router.post("/schools/{school_id}/principal-alerts/operational-withdrawal")
def withdraw_operational(school_id:str,payload:CloseInput,
                         authorization:Optional[str]=Header(default=None)):
    actor_id=str(_actor(authorization)["id"])
    _schema()
    with get_db() as conn:
        cur=conn.cursor()
        _principal(cur,school_id,actor_id)
        cur.execute("UPDATE verifyd_safety_staff_operational_ack SET revoked_at=NOW() WHERE school_id=%s",(school_id,))
        _audit(cur,school_id,actor_id,"school_staff_operational_withdrawn",school_id)
    return {"ok":True,"withdrawn":True,"legacy_live_authorization_unchanged":True}


def _instructions(payload):
    value = payload.instructions.strip()
    if payload.category == "other" and not value:
        _fail(422, "principal_alert_instructions_required")
    return value


def _receipt(cur, alert_id, duplicate=False):
    cur.execute("""SELECT a.alert_id,a.client_id,a.category,a.created_at,a.closed_at,
        COUNT(r.recipient_id) AS recipient_count,
        COUNT(r.provider_accepted_at) AS provider_accepted_count,
        COUNT(r.acknowledged_at) AS acknowledged_count,
        COUNT(r.revoked_at) AS revoked_count
        FROM verifyd_safety_principal_alerts a
        LEFT JOIN verifyd_safety_principal_alert_recipients r ON r.alert_id=a.alert_id
        WHERE a.alert_id=%s GROUP BY a.alert_id""", (alert_id,))
    row = dict(cur.fetchone())
    return {"ok": True, "mode": "live", "server_recorded": True, "duplicate": duplicate,
            "device_delivery_confirmed": False, "emergency_services_connected": False, **row}


@router.get("/schools/{school_id}/principal-alerts")
def read_alerts(school_id: str, authorization: Optional[str] = Header(default=None)):
    actor_id = str(_actor(authorization)["id"])
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        role = _school_response_authorized(cur, school_id, actor_id)
        live = _gate(cur, school_id)
        # The sender can view the school ledger. A recipient only sees their own assigned alerts.
        cur.execute("""SELECT a.alert_id,a.category,a.instructions,a.created_at,a.closed_at,
            CASE WHEN a.sender_id=%s THEN a.client_id ELSE NULL END AS client_id,
            i.handle AS sender_handle,r.acknowledged_at AS my_acknowledged_at,
            (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL) AS assigned_to_me,
            (SELECT count(*) FROM verifyd_safety_principal_alert_recipients x WHERE x.alert_id=a.alert_id) AS recipient_count,
            (SELECT count(*) FROM verifyd_safety_principal_alert_recipients x WHERE x.alert_id=a.alert_id AND x.provider_accepted_at IS NOT NULL) AS provider_accepted_count,
            (SELECT count(*) FROM verifyd_safety_principal_alert_recipients x WHERE x.alert_id=a.alert_id AND x.acknowledged_at IS NOT NULL) AS acknowledged_count,
            (SELECT count(*) FROM verifyd_safety_principal_alert_recipients x WHERE x.alert_id=a.alert_id AND x.revoked_at IS NOT NULL) AS revoked_count
            FROM verifyd_safety_principal_alerts a
            JOIN verifyd_identities i ON i.id=a.sender_id
            LEFT JOIN verifyd_safety_principal_alert_recipients r ON r.alert_id=a.alert_id AND r.recipient_id=%s
            WHERE a.school_id=%s AND (%s='principal' OR a.sender_id=%s OR (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL))
            AND (a.closed_at IS NULL OR a.closed_at>NOW()-INTERVAL '24 hours')
            ORDER BY (a.closed_at IS NULL) DESC,a.created_at DESC LIMIT 50""", (actor_id,actor_id,school_id,role,actor_id))
        alerts = [dict(x) for x in cur.fetchall()]
        if role == "principal":
            for a in alerts:
                cur.execute("""SELECT i.handle,r.provider_accepted_at,r.acknowledged_at,r.revoked_at,r.attempts
                    FROM verifyd_safety_principal_alert_recipients r JOIN verifyd_identities i ON i.id=r.recipient_id
                    WHERE r.alert_id=%s ORDER BY i.handle""",(a["alert_id"],))
                a["recipients"] = [dict(x) for x in cur.fetchall()]
        else:
            for a in alerts:
                if a.get("client_id") is None:
                    for k in ("recipient_count","provider_accepted_count","acknowledged_count","revoked_count"):
                        a.pop(k,None)
                else:
                    cur.execute("""SELECT i.handle,r.provider_accepted_at,r.acknowledged_at,r.revoked_at,r.attempts
                        FROM verifyd_safety_principal_alert_recipients r JOIN verifyd_identities i ON i.id=r.recipient_id
                        WHERE r.alert_id=%s ORDER BY i.handle""",(a["alert_id"],))
                    a["recipients"]=[dict(x) for x in cur.fetchall()]
        recipients = len([x for x in _school_response_recipients(cur,school_id) if x != actor_id]) if role in ("principal","responder") and live else 0
        readiness = _readiness(cur,school_id) if _automatic_enabled() else None
    return {"ok": True,"mode":"live","role":role,"live_enabled":live,
            "operational_readiness":readiness,
            "send_enabled":bool(live and role in ("principal","responder") and recipients),
            "eligible_recipient_count":recipients,"alerts":alerts,"emergency_services_connected":False}


@router.post("/schools/{school_id}/principal-alerts")
def create_alert(school_id: str, payload: AlertInput, background_tasks: BackgroundTasks,
                 authorization: Optional[str] = Header(default=None)):
    actor_id = str(_actor(authorization)["id"])
    _schema()
    instructions = _instructions(payload)
    client_id = str(payload.client_id)
    with get_db() as conn:
        cur = conn.cursor()
        _sender(cur,school_id,actor_id)
        # Serialize duplicate requests, then recheck authorization inside the transaction.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("principal-alert:"+school_id,))
        _sender(cur,school_id,actor_id)
        cur.execute("""SELECT alert_id,category,instructions FROM verifyd_safety_principal_alerts
            WHERE school_id=%s AND sender_id=%s AND client_id=%s""",(school_id,actor_id,client_id))
        old = cur.fetchone()
        if old:
            if old["category"]!=payload.category or old["instructions"]!=instructions:
                _fail(409,"principal_alert_client_id_conflict")
            return _receipt(cur,old["alert_id"],True)
        _require_live(cur,school_id)
        recipients = []
        for rid in _school_response_recipients(cur,school_id):
            if rid == actor_id:
                continue
            _school_response_authorized(cur,school_id,rid)
            recipients.append(rid)
        if not recipients:
            _fail(409,"no_approved_school_alert_recipients")
        aid = "sspa_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_principal_alerts(alert_id,school_id,sender_id,client_id,category,instructions,attention_repeat)
            VALUES(%s,%s,%s,%s,%s,%s,%s)""",(aid,school_id,actor_id,client_id,payload.category,instructions,attention_enabled(school_id,payload.category)))
        for rid in sorted(set(recipients)):
            cur.execute("""INSERT INTO verifyd_safety_principal_alert_recipients(alert_id,recipient_id)
                VALUES(%s,%s)""",(aid,rid))
        _audit(cur,school_id,actor_id,"principal_operational_alert_created",aid)
        receipt = _receipt(cur,aid)
    # Fast attempt after commit; the existing school delivery loop retries the durable rows.
    background_tasks.add_task(dispatch_principal_pending_once,aid)
    return receipt


@router.post("/schools/{school_id}/principal-alerts/{alert_id}/acknowledge")
def acknowledge_alert(school_id:str,alert_id:str,authorization:Optional[str]=Header(default=None)):
    actor_id = str(_actor(authorization)["id"])
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        _school_response_authorized(cur,school_id,actor_id)
        cur.execute("""SELECT a.closed_at,r.acknowledged_at FROM verifyd_safety_principal_alerts a
            JOIN verifyd_safety_principal_alert_recipients r ON r.alert_id=a.alert_id
            WHERE a.school_id=%s AND a.alert_id=%s AND r.recipient_id=%s AND r.revoked_at IS NULL FOR UPDATE OF a,r""",(school_id,alert_id,actor_id))
        row = cur.fetchone()
        if not row:
            _fail(404,"principal_alert_not_assigned")
        if row["closed_at"] is not None and row["acknowledged_at"] is None:
            _fail(409,"principal_alert_closed")
        if row["acknowledged_at"] is None:
            cur.execute("UPDATE verifyd_safety_principal_alert_recipients SET acknowledged_at=NOW() WHERE alert_id=%s AND recipient_id=%s",(alert_id,actor_id))
            _audit(cur,school_id,actor_id,"principal_operational_alert_acknowledged",alert_id)
    return {"ok":True,"acknowledged":True,"alert_id":alert_id}


@router.post("/schools/{school_id}/principal-alerts/{alert_id}/close")
def close_alert(school_id:str,alert_id:str,payload:CloseInput,authorization:Optional[str]=Header(default=None)):
    actor_id = str(_actor(authorization)["id"])
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        _principal(cur,school_id,actor_id)
        cur.execute("SELECT closed_at FROM verifyd_safety_principal_alerts WHERE school_id=%s AND alert_id=%s FOR UPDATE",(school_id,alert_id))
        row = cur.fetchone()
        if not row:
            _fail(404,"principal_alert_not_found")
        if row["closed_at"] is None:
            cur.execute("UPDATE verifyd_safety_principal_alerts SET closed_at=NOW(),closed_by=%s WHERE alert_id=%s",(actor_id,alert_id))
            _audit(cur,school_id,actor_id,"principal_operational_alert_closed_not_all_clear",alert_id)
    return {"ok":True,"closed":True,"all_clear_broadcast":False}


def dispatch_principal_pending_once(alert_id=None,limit=12):
    """Best-effort worker. Each attempt is claimed in a committed transaction.

    Legacy delivery: four attempts at least 75s apart. Explicit pilot alerts:
    up to eight attempts in six minutes, including after provider acceptance.
    A successful provider response is not proof of device display or human receipt.
    No replay of expired/closed alerts and no retry after actual acknowledgment.
    """
    if not _enabled():
        return {"jobs":0,"provider_accepted":0}
    _schema()
    jobs=accepted=0
    for _ in range(max(1,min(int(limit),20))):
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("""SELECT a.alert_id,a.school_id,a.sender_id,r.recipient_id,a.category,r.attempts,
                    (a.attention_repeat AND a.school_id=ANY(cfg.schools)) AS enhanced
                FROM verifyd_safety_principal_alert_recipients r
                JOIN verifyd_safety_principal_alerts a ON a.alert_id=r.alert_id
                CROSS JOIN (SELECT %s::text[] AS schools) cfg
                WHERE a.closed_at IS NULL AND a.created_at>NOW()-INTERVAL '10 minutes'
                AND r.acknowledged_at IS NULL AND r.revoked_at IS NULL
                AND CASE WHEN a.attention_repeat AND a.school_id=ANY(cfg.schools) THEN
                    a.category IN ('lockdown','fire','shelter','medical','other')
                    AND a.created_at>NOW()-INTERVAL '6 minutes' AND r.attempts<8
                    AND (r.attempted_at IS NULL OR r.attempted_at<=NOW()-CASE
                        WHEN r.attempts<=2 THEN INTERVAL '15 seconds'
                        WHEN r.attempts=3 THEN INTERVAL '30 seconds' ELSE INTERVAL '60 seconds' END)
                    ELSE r.provider_accepted_at IS NULL AND r.attempts<4
                        AND (r.attempted_at IS NULL OR r.attempted_at<NOW()-INTERVAL '75 seconds')
                END
                AND (%s::text IS NULL OR a.alert_id=%s)
                ORDER BY (r.attempts<>0),a.created_at DESC,r.recipient_id LIMIT 1 FOR UPDATE OF r SKIP LOCKED""",(attention_schools(),alert_id,alert_id))
            row=cur.fetchone()
            if not row:
                break
            job=dict(row)
            # Consume a bounded attempt even if the live gate is currently closed;
            # never send an alert while a school is deactivated.
            cur.execute("""UPDATE verifyd_safety_principal_alert_recipients SET attempts=attempts+1,attempted_at=NOW()
                WHERE alert_id=%s AND recipient_id=%s""",(job["alert_id"],job["recipient_id"]))
        jobs+=1
        try:
            with get_db() as conn:
                cur=conn.cursor()
                cur.execute("""SELECT 1 FROM verifyd_safety_principal_alerts a JOIN verifyd_safety_principal_alert_recipients r ON r.alert_id=a.alert_id
                    WHERE a.alert_id=%s AND r.recipient_id=%s AND a.closed_at IS NULL
                    AND a.created_at>NOW()-INTERVAL '10 minutes' AND r.revoked_at IS NULL AND r.acknowledged_at IS NULL""",(job["alert_id"],job["recipient_id"]))
                if not cur.fetchone() or not _gate(cur,job["school_id"]):
                    continue
                if job.get("enhanced"):
                    if not attention_enabled(job["school_id"],job["category"]):continue
                    cur.execute("""SELECT 1 FROM verifyd_safety_principal_alerts WHERE alert_id=%s
                        AND attention_repeat AND closed_at IS NULL AND created_at>NOW()-INTERVAL '6 minutes'""",(job["alert_id"],))
                    if not cur.fetchone():continue
                try:
                    _sender(cur,job["school_id"],str(job["sender_id"]))
                    _school_response_authorized(cur,job["school_id"],str(job["recipient_id"]))
                except HTTPException:
                    cur.execute("""UPDATE verifyd_safety_principal_alert_recipients SET revoked_at=NOW()
                        WHERE alert_id=%s AND recipient_id=%s""",(job["alert_id"],job["recipient_id"]))
                    continue
            result=notify_identity_push(str(job["recipient_id"]),notification_type="school_safety_principal_alert",
                title="VeriFYD Safety — school emergency alert",
                body="An authorized school emergency alert requires your attention. Open VeriFYD Safety and acknowledge.",
                url="/Safety",tag="verifyd-principal-"+job["alert_id"],
                ttl=30 if job.get("enhanced") and job.get("attempts",0)>0 else 120)
            if int(result.get("sent") or 0)>0:
                with get_db() as conn:
                    conn.cursor().execute("""UPDATE verifyd_safety_principal_alert_recipients SET provider_accepted_at=COALESCE(provider_accepted_at,NOW())
                        WHERE alert_id=%s AND recipient_id=%s""",(job["alert_id"],job["recipient_id"]))
                accepted+=1
        except Exception as exc:
            log.warning("Principal alert push attempt failed (%s)",type(exc).__name__)
    return {"jobs":jobs,"provider_accepted":accepted}

"""School-scoped operational broadcasts. Default off; no automatic 911.
Separate district authorization; no conversion of training/student reports.
"""
from __future__ import annotations
import os
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_school_safety_training import _actor, _audit
from trust_voice_school_safety_consents import _school_accepted, POLICY_VERSION
from trust_voice_school_principal_alerts import _schema as _staff_schema, _auto_ready, _readiness
from trust_voice_push import notify_identity_push

router=APIRouter(prefix="/trust-voice/school-safety",tags=["School operational broadcasts"])
_ready=False
_lock=threading.Lock()
VERSION="2026-12-01.school-broadcast.v1"
AUDIENCES={"students": {"admin","staff","student"}, "staff": {"admin","staff"},
           "guardians": {"admin","staff","guardian"}, "everyone":{"admin","staff","student","guardian"}}
SENDER_ROLES={"admin","staff"}

def enabled():
    return os.getenv("VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED","false").strip().lower() in {"1","true","yes","on"}

def fail(status,code):
    raise HTTPException(status,detail={"error":code})

def schema():
    global _ready
    _staff_schema()
    if _ready:return
    with _lock:
        if _ready:return
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcast_authorizations(
                school_id TEXT PRIMARY KEY REFERENCES verifyd_safety_training_schools(school_id),
                principal_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                policy_version TEXT NOT NULL, accepted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), revoked_at TIMESTAMPTZ)""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcasts(
                alert_id TEXT PRIMARY KEY, school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
                sender_id TEXT NOT NULL REFERENCES verifyd_identities(id), client_id TEXT NOT NULL,
                audience TEXT NOT NULL CHECK(audience IN ('students','staff','guardians','everyone')),
                category TEXT NOT NULL, instructions TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), closed_at TIMESTAMPTZ,
                closed_by TEXT REFERENCES verifyd_identities(id),
                UNIQUE(school_id,sender_id,client_id))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcast_recipients(
                alert_id TEXT NOT NULL REFERENCES verifyd_safety_broadcasts(alert_id),
                recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                role_kind TEXT NOT NULL CHECK(role_kind IN ('admin','staff','student','guardian')),
                attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                provider_accepted_at TIMESTAMPTZ, acknowledged_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ,
                PRIMARY KEY(alert_id,recipient_id))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcast_replies(
                alert_id TEXT NOT NULL, recipient_id TEXT NOT NULL,
                client_id TEXT NOT NULL, body TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(alert_id,recipient_id,client_id),
                FOREIGN KEY(alert_id,recipient_id) REFERENCES verifyd_safety_broadcast_recipients(alert_id,recipient_id))""")
            cur.execute("CREATE INDEX IF NOT EXISTS safety_broadcast_queue_idx ON verifyd_safety_broadcast_recipients(next_attempt_at) WHERE revoked_at IS NULL AND acknowledged_at IS NULL")
            cur.execute("CREATE INDEX IF NOT EXISTS safety_broadcast_school_idx ON verifyd_safety_broadcasts(school_id,created_at DESC)")
        _ready=True

# A single predicate is reused for creation, reads, responses and pre-push checks.
# No pending delegation or unverified generic responder can inherit staff access.
ROLE_SQL="""SELECT m.identity_id,
    CASE WHEN m.role='principal' THEN 'admin'
         WHEN m.role='responder' AND i.email_verified AND EXISTS(
            SELECT 1 FROM verifyd_safety_school_admin_delegations d
            WHERE d.school_id=m.school_id AND d.identity_id=m.identity_id
            AND d.accepted_at IS NOT NULL AND d.revoked_at IS NULL) THEN 'admin'
         WHEN m.role='responder' AND i.email_verified AND m.staff_accepted_at IS NOT NULL THEN 'staff'
         WHEN m.role='student' AND EXISTS(
            SELECT 1 FROM verifyd_safety_training_signoffs x WHERE x.school_id=m.school_id
            AND x.actor_id=m.identity_id AND x.subject_id=m.identity_id AND x.kind='student'
            AND x.policy_version=%s AND x.revoked_at IS NULL) THEN 'student'
         WHEN m.role='guardian' AND i.email_verified AND EXISTS(
            SELECT 1 FROM verifyd_safety_training_guardians g
            JOIN verifyd_safety_training_members child ON child.school_id=g.school_id
              AND child.identity_id=g.child_id AND child.role='student'
            JOIN verifyd_identities ci ON ci.id=child.identity_id AND ci.status='active'
            JOIN verifyd_safety_training_signoffs x ON x.school_id=g.school_id
              AND x.actor_id=g.guardian_id AND x.subject_id=g.child_id AND x.kind='guardian'
              AND x.policy_version=%s AND x.revoked_at IS NULL
            WHERE g.school_id=m.school_id AND g.guardian_id=m.identity_id) THEN 'guardian'
         ELSE NULL END AS kind,m.role
    FROM verifyd_safety_training_members m JOIN verifyd_identities i ON i.id=m.identity_id
      AND i.status='active' WHERE m.school_id=%s"""

def role(cur,school_id,actor_id):
    cur.execute(ROLE_SQL+" AND m.identity_id=%s",(POLICY_VERSION,POLICY_VERSION,school_id,actor_id))
    row=cur.fetchone() or {}
    if not row.get("kind") or not _school_accepted(cur,school_id):
        fail(403,"broadcast_membership_required")
    return row["kind"],row["role"]=="principal"

def allowed_audiences(kind):
    return list(AUDIENCES) if kind=="admin" else ["students","staff"] if kind=="staff" else []

def check_audience(kind,audience):
    if audience not in allowed_audiences(kind):fail(403,"broadcast_audience_forbidden")

def acknowledged(cur,school_id):
    cur.execute("""SELECT 1 FROM verifyd_safety_broadcast_authorizations a
        JOIN verifyd_safety_training_members m ON m.school_id=a.school_id AND m.identity_id=a.principal_id AND m.role='principal'
        JOIN verifyd_identities i ON i.id=m.identity_id AND i.status='active'
        WHERE a.school_id=%s AND a.policy_version=%s AND a.revoked_at IS NULL""",(school_id,VERSION))
    return bool(cur.fetchone())

def gate(cur,school_id):
    return enabled() and _auto_ready(cur,school_id) and acknowledged(cur,school_id)

class Authorization(BaseModel):
    policy_version:Literal["2026-12-01.school-broadcast.v1"]
    district_authorized:Literal[True]
    lawful_student_guardian_delivery:Literal[True]
    controlled_delivery_verified:Literal[True]
    emergency_procedures_reviewed:Literal[True]

class Send(BaseModel):
    client_id:uuid.UUID
    audience:Literal["students","staff","guardians","everyone"]="students"
    category:Literal["lockdown","fire","shelter","medical","assembly","reunification","transport","other"]
    instructions:str=Field(default="",max_length=400)
    hold_confirmed:Literal[True]

class Confirm(BaseModel):
    confirmed:Literal[True]

class Reply(BaseModel):
    client_id:uuid.UUID
    body:str=Field(min_length=1,max_length=400)

@router.post("/schools/{school_id}/broadcasts/authorization")
def authorize(school_id:str,payload:Authorization,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        _,principal=role(cur,school_id,aid)
        if not principal:fail(403,"broadcast_principal_required")
        if not enabled() or not _auto_ready(cur,school_id):fail(409,"broadcast_staff_readiness_required")
        cur.execute("""INSERT INTO verifyd_safety_broadcast_authorizations(school_id,principal_id,policy_version)
            VALUES(%s,%s,%s) ON CONFLICT(school_id) DO UPDATE SET principal_id=EXCLUDED.principal_id,
            policy_version=EXCLUDED.policy_version,accepted_at=NOW(),revoked_at=NULL""",(school_id,aid,VERSION))
        _audit(cur,school_id,aid,"school_broadcast_authorized",VERSION)
    return {"ok":True,"recorded":True}

@router.post("/schools/{school_id}/broadcasts/withdrawal")
def withdraw(school_id:str,payload:Confirm,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        _,principal=role(cur,school_id,aid)
        if not principal:fail(403,"broadcast_principal_required")
        cur.execute("UPDATE verifyd_safety_broadcast_authorizations SET revoked_at=NOW() WHERE school_id=%s",(school_id,))
        _audit(cur,school_id,aid,"school_broadcast_withdrawn",school_id)
    return {"ok":True,"withdrawn":True}

def roster(cur,school_id,actor_id,audience):
    cur.execute("SELECT identity_id,kind FROM ("+ROLE_SQL+") q WHERE kind=ANY(%s) AND identity_id<>%s ORDER BY identity_id",
        (POLICY_VERSION,POLICY_VERSION,school_id,sorted(AUDIENCES[audience]),actor_id))
    return [dict(x) for x in cur.fetchall()]

def readiness_details(cur,school_id,kind,authorized):
    # No enrollment counts or school setup details for students or guardians.
    if kind not in SENDER_ROLES:return None
    state=_readiness(cur,school_id)
    blockers=[]
    for key,condition in (
        ("automatic_staff_activation_disabled",not state["automatic_enabled"]),
        ("school_approval_required",not state["approved"]),
        ("school_suspended",state["suspended"]),
        ("staff_authorization_required",not state["acknowledged"]),
        ("accepted_administrator_required",not state["accepted_backups"]),
        ("push_configuration_required",not state["push_configured"]),
        ("schoolwide_authorization_required",not authorized),
    ):
        if condition:blockers.append(key)
    return {"blockers":blockers,"accepted_administrators":state["accepted_backups"],
            "schoolwide_authorization_recorded":bool(authorized)}

def read_for(school_id,aid):
    if not enabled():return {"ok":True,"feature_enabled":False,"alerts":[]}
    schema()
    with get_db() as conn:
        cur=conn.cursor();kind,principal=role(cur,school_id,aid)
        authorized=acknowledged(cur,school_id)
        staff_ready=kind in SENDER_ROLES and _auto_ready(cur,school_id)
        ready=bool(staff_ready and authorized)
        can_record=bool(principal and staff_ready)
        readiness=readiness_details(cur,school_id,kind,authorized)
        cur.execute("""SELECT a.alert_id,a.category,a.audience,a.instructions,a.created_at,a.closed_at,
            a.sender_id=%s AS my_alert, CASE WHEN a.sender_id=%s THEN a.client_id ELSE NULL END AS client_id,
            i.handle AS sender_handle,r.acknowledged_at AS my_acknowledged_at,
            (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL AND r.role_kind=%s) AS assigned_to_me,
            a.created_at<=NOW()-INTERVAL '5 minutes' AS five_minutes_elapsed
            FROM verifyd_safety_broadcasts a JOIN verifyd_identities i ON i.id=a.sender_id
            LEFT JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=a.alert_id AND r.recipient_id=%s
            WHERE a.school_id=%s AND (%s='admin' OR a.sender_id=%s OR
                (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL AND r.role_kind=%s))
              AND (a.closed_at IS NULL OR a.closed_at>NOW()-INTERVAL '24 hours')
            ORDER BY (a.closed_at IS NULL) DESC,a.created_at DESC LIMIT 50""",
            (aid,aid,kind,aid,school_id,kind,aid,kind))
        alerts=[dict(x) for x in cur.fetchall()]
        for a in alerts:
            if kind=="admin" or (kind=="staff" and a["my_alert"]):
                cur.execute("""SELECT role_kind,count(*) AS recipients,
                    count(provider_accepted_at) AS provider_accepted,count(acknowledged_at) AS acknowledged,
                    count(revoked_at) AS revoked,
                    count(*) FILTER(WHERE acknowledged_at IS NULL AND revoked_at IS NULL) AS outstanding
                    FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s GROUP BY role_kind""",(a["alert_id"],))
                a["counts"]=[dict(x) for x in cur.fetchall()]
                a["staff_response_warning"]=bool(not a["closed_at"] and a["five_minutes_elapsed"] and any(
                    x["role_kind"] in ("admin","staff") and x["outstanding"] for x in a["counts"]))
                cur.execute("""SELECT q.body,q.created_at,i.handle FROM verifyd_safety_broadcast_replies q
                    JOIN verifyd_identities i ON i.id=q.recipient_id
                    JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=q.alert_id AND r.recipient_id=q.recipient_id
                    WHERE q.alert_id=%s AND r.revoked_at IS NULL ORDER BY q.created_at DESC LIMIT 100""",(a["alert_id"],))
                a["replies"]=[dict(x) for x in cur.fetchall()]
        counts={}
        if ready:
            cur.execute("SELECT kind,count(*) AS n FROM ("+ROLE_SQL+") q WHERE kind IS NOT NULL AND identity_id<>%s GROUP BY kind",
                (POLICY_VERSION,POLICY_VERSION,school_id,aid))
            role_counts={x["kind"]:int(x["n"]) for x in cur.fetchall()}
            for audience in allowed_audiences(kind):
                counts[audience]=sum(role_counts.get(k,0) for k in AUDIENCES[audience])
    return {"ok":True,"feature_enabled":True,"role":kind,"principal":principal,"authorized":authorized,
            "can_record":can_record,"send_enabled":ready and kind in SENDER_ROLES,
            "audiences":allowed_audiences(kind),"recipient_counts":counts,"alerts":alerts,
            "readiness":readiness}

@router.get("/schools/{school_id}/broadcasts")
def read(school_id:str,authorization:Optional[str]=Header(default=None)):
    return read_for(school_id,str(_actor(authorization)["id"]))

@router.post("/schools/{school_id}/broadcasts")
def send(school_id:str,payload:Send,background_tasks:BackgroundTasks,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    if not enabled():fail(503,"broadcast_disabled")
    instructions=payload.instructions.strip()
    if payload.category=="other" and not instructions:fail(422,"broadcast_instructions_required")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("broadcast:"+school_id,))
        kind,_=role(cur,school_id,aid)
        check_audience(kind,payload.audience)
        if not gate(cur,school_id):fail(409,"broadcast_school_not_ready")
        cur.execute("""SELECT alert_id,audience,category,instructions FROM verifyd_safety_broadcasts
            WHERE school_id=%s AND sender_id=%s AND client_id=%s""",(school_id,aid,str(payload.client_id)))
        old=cur.fetchone()
        if old:
            if (old["audience"],old["category"],old["instructions"])!=(payload.audience,payload.category,instructions):
                fail(409,"broadcast_id_conflict")
            return {"ok":True,"server_recorded":True,"alert_id":old["alert_id"],"duplicate":True}
        recipients=roster(cur,school_id,aid,payload.audience)
        if not recipients:fail(409,"broadcast_no_recipients")
        if len(recipients)>5000:fail(409,"broadcast_capacity_exceeded")
        alert="ssbc_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_broadcasts(alert_id,school_id,sender_id,client_id,audience,category,instructions)
            VALUES(%s,%s,%s,%s,%s,%s,%s)""",(alert,school_id,aid,str(payload.client_id),payload.audience,payload.category,instructions))
        cur.execute("""INSERT INTO verifyd_safety_broadcast_recipients(alert_id,recipient_id,role_kind)
            SELECT %s,q.identity_id,q.kind FROM unnest(%s::text[],%s::text[]) AS q(identity_id,kind)""",
            (alert,[x["identity_id"] for x in recipients],[x["kind"] for x in recipients]))
        _audit(cur,school_id,aid,"school_broadcast_created",alert)
    background_tasks.add_task(dispatch_pending,alert)
    return {"ok":True,"server_recorded":True,"alert_id":alert,"recipient_count":len(recipients),"device_delivery_confirmed":False}

def assigned(cur,school_id,aid,alert):
    kind,_=role(cur,school_id,aid)
    cur.execute("""SELECT a.closed_at FROM verifyd_safety_broadcasts a JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=a.alert_id
        WHERE a.school_id=%s AND a.alert_id=%s AND r.recipient_id=%s AND r.role_kind=%s AND r.revoked_at IS NULL FOR UPDATE OF a,r""",
        (school_id,alert,aid,kind))
    row=cur.fetchone()
    if not row:fail(404,"broadcast_not_assigned")
    return row

def ack_for(school_id,aid,alert):
    if not enabled():fail(503,"broadcast_disabled")
    schema()
    with get_db() as conn:
        cur=conn.cursor();assigned(cur,school_id,aid,alert)
        cur.execute("""UPDATE verifyd_safety_broadcast_recipients SET acknowledged_at=NOW()
            WHERE alert_id=%s AND recipient_id=%s AND acknowledged_at IS NULL""",(alert,aid))
        if cur.rowcount:_audit(cur,school_id,aid,"school_broadcast_acknowledged",alert)
    return {"ok":True,"acknowledged":True}

@router.post("/schools/{school_id}/broadcasts/{alert}/acknowledge")
def ack(school_id:str,alert:str,authorization:Optional[str]=Header(default=None)):
    return ack_for(school_id,str(_actor(authorization)["id"]),alert)

def reply_for(school_id,aid,alert,payload):
    if not enabled():fail(503,"broadcast_disabled")
    schema()
    with get_db() as conn:
        cur=conn.cursor();row=assigned(cur,school_id,aid,alert)
        if row["closed_at"]:fail(409,"broadcast_closed")
        if not payload.body.strip():fail(422,"broadcast_reply_required")
        cur.execute("""INSERT INTO verifyd_safety_broadcast_replies(alert_id,recipient_id,client_id,body)
            VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING""",(alert,aid,str(payload.client_id),payload.body.strip()))
        if cur.rowcount:_audit(cur,school_id,aid,"school_broadcast_reply_saved",alert)
    return {"ok":True,"saved":True}

@router.post("/schools/{school_id}/broadcasts/{alert}/reply")
def reply(school_id:str,alert:str,payload:Reply,authorization:Optional[str]=Header(default=None)):
    return reply_for(school_id,str(_actor(authorization)["id"]),alert,payload)

@router.post("/schools/{school_id}/broadcasts/{alert}/close")
def close(school_id:str,alert:str,payload:Confirm,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor();kind,_=role(cur,school_id,aid)
        if kind!="admin":fail(403,"broadcast_admin_required")
        cur.execute("SELECT closed_at FROM verifyd_safety_broadcasts WHERE school_id=%s AND alert_id=%s FOR UPDATE",(school_id,alert))
        row=cur.fetchone()
        if not row:fail(404,"broadcast_not_found")
        if not row["closed_at"]:
            cur.execute("UPDATE verifyd_safety_broadcasts SET closed_at=NOW(),closed_by=%s WHERE alert_id=%s",(aid,alert))
            _audit(cur,school_id,aid,"school_broadcast_closed_not_all_clear",alert)
    return {"ok":True,"closed":True,"all_clear_broadcast":False}

# Supervised student credentials never grant sender or school-admin rights.
@router.get("/student-devices/broadcasts")
def student_read(session:Optional[str]=Header(default=None,alias="X-VeriFYD-Safety-Session")):
    from trust_voice_school_student_device import _session
    ctx=_session(session)
    return read_for(ctx["school_id"],ctx["student_id"])

@router.post("/student-devices/broadcasts/{alert}/acknowledge")
def student_ack(alert:str,session:Optional[str]=Header(default=None,alias="X-VeriFYD-Safety-Session")):
    from trust_voice_school_student_device import _session
    ctx=_session(session)
    return ack_for(ctx["school_id"],ctx["student_id"],alert)

@router.post("/student-devices/broadcasts/{alert}/reply")
def student_reply(alert:str,payload:Reply,session:Optional[str]=Header(default=None,alias="X-VeriFYD-Safety-Session")):
    from trust_voice_school_student_device import _session
    ctx=_session(session)
    return reply_for(ctx["school_id"],ctx["student_id"],alert,payload)

def _deliver(job):
    try:
        with get_db() as conn:
            cur=conn.cursor()
            if not gate(cur,job["school_id"]):return 0
            try:
                sender,_=role(cur,job["school_id"],job["sender_id"])
                check_audience(sender,job["audience"])
                recipient,_=role(cur,job["school_id"],job["recipient_id"])
                if recipient!=job["role_kind"] or recipient not in AUDIENCES[job["audience"]]:
                    fail(403,"broadcast_recipient_changed")
            except HTTPException:
                cur.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at=NOW() WHERE alert_id=%s AND recipient_id=%s",
                    (job["alert_id"],job["recipient_id"]))
                return 0
            cur.execute("""SELECT 1 FROM verifyd_safety_broadcasts a JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=a.alert_id
                WHERE a.alert_id=%s AND r.recipient_id=%s AND a.closed_at IS NULL
                AND a.created_at>NOW()-INTERVAL '10 minutes' AND r.acknowledged_at IS NULL AND r.revoked_at IS NULL""",
                (job["alert_id"],job["recipient_id"]))
            if not cur.fetchone():return 0
        # Existing high-urgency notification type; details fetched only after authentication.
        result=notify_identity_push(job["recipient_id"],notification_type="school_safety_principal_alert",
            title="VeriFYD Safety — school emergency broadcast",body="Open VeriFYD Safety for school emergency instructions and acknowledge.",
            url="/Safety",tag="verifyd-broadcast-"+job["alert_id"],ttl=120)
        if int(result.get("sent") or 0)>0:
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_safety_broadcast_recipients
                    SET provider_accepted_at=COALESCE(provider_accepted_at,NOW()) WHERE alert_id=%s AND recipient_id=%s""",
                    (job["alert_id"],job["recipient_id"]))
            return 1
    except Exception:
        # Claimed retry remains durable; no private content logged.
        return 0
    return 0

def dispatch_pending(alert_id=None,limit=100):
    if not enabled():return {"jobs":0,"provider_accepted":0}
    schema()
    with get_db() as conn:
        cur=conn.cursor()
        # First delivery prioritized. Unacknowledged staff get bounded repeat
        # attempts at about 60,120,300 seconds (worker scheduling dependent).
        cur.execute("""WITH picked AS (
            SELECT r.alert_id,r.recipient_id FROM verifyd_safety_broadcast_recipients r
            JOIN verifyd_safety_broadcasts a ON a.alert_id=r.alert_id
            WHERE a.closed_at IS NULL AND a.created_at>NOW()-INTERVAL '10 minutes'
              AND r.acknowledged_at IS NULL AND r.revoked_at IS NULL AND r.attempts<4
              AND r.next_attempt_at<=NOW() AND (r.provider_accepted_at IS NULL OR r.role_kind IN ('admin','staff'))
              AND (%s::text IS NULL OR a.alert_id=%s)
            ORDER BY (r.attempts<>0),r.next_attempt_at LIMIT %s FOR UPDATE OF r SKIP LOCKED
        ) UPDATE verifyd_safety_broadcast_recipients r SET attempts=r.attempts+1,
            next_attempt_at=NOW()+CASE WHEN r.attempts=2 THEN INTERVAL '180 seconds' ELSE INTERVAL '60 seconds' END
            FROM picked p,verifyd_safety_broadcasts a WHERE r.alert_id=p.alert_id AND r.recipient_id=p.recipient_id
              AND a.alert_id=r.alert_id RETURNING r.alert_id,r.recipient_id,r.role_kind,a.school_id,a.sender_id,a.audience""",
            (alert_id,alert_id,max(1,min(100,int(limit)))))
        jobs=[dict(x) for x in cur.fetchall()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        delivered=sum(pool.map(_deliver,jobs))
    return {"jobs":len(jobs),"provider_accepted":delivered}

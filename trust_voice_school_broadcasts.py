"""School-scoped operational broadcasts. Default off; no automatic 911.
Separate district authorization; no conversion of training/student reports.
"""
from __future__ import annotations
import hashlib
import json
import os
from collections import Counter
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, Field, StrictBool
from database import get_db
from trust_voice_school_safety_training import _actor, _audit
from trust_voice_school_safety_consents import _school_accepted, POLICY_VERSION
from trust_voice_school_principal_alerts import _schema as _staff_schema, _auto_ready, _readiness
from trust_voice_push import notify_identity_push
from safety_attention_policy import attention_schools, attention_enabled
from safety_delivery_logging import delivery_logger

log = delivery_logger(__name__)

router=APIRouter(prefix="/trust-voice/school-safety",tags=["School operational broadcasts"])
_ready=False
_lock=threading.Lock()
VERSION="2026-12-01.school-broadcast.v1"
AUDIENCES={"students": {"admin","response","staff","student"}, "staff": {"admin","response","staff"},
           "guardians": {"admin","response","staff","guardian"}, "everyone":{"admin","response","staff","student","guardian"}}
COMMAND_ROLES={"admin","response"}
SENDER_ROLES=COMMAND_ROLES|{"staff"}

def enabled():
    return os.getenv("VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED","false").strip().lower() in {"1","true","yes","on"}

def extensions_enabled():
    return os.getenv("VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED","false").strip().lower() in {"1","true","yes","on"}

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
            cur.execute("ALTER TABLE verifyd_safety_training_members ADD COLUMN IF NOT EXISTS response_accepted_at TIMESTAMPTZ")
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
                role_kind TEXT NOT NULL CHECK(role_kind IN ('admin','response','staff','student','guardian')),
                attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                provider_accepted_at TIMESTAMPTZ, acknowledged_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ,
                PRIMARY KEY(alert_id,recipient_id))""")
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety_broadcast_role_schema'))")
            cur.execute("""DO $$ BEGIN
                IF EXISTS (SELECT 1 FROM pg_constraint
                    WHERE conrelid='verifyd_safety_broadcast_recipients'::regclass
                    AND conname='verifyd_safety_broadcast_recipients_role_kind_check'
                    AND pg_get_constraintdef(oid) NOT LIKE '%response%') THEN
                    ALTER TABLE verifyd_safety_broadcast_recipients DROP CONSTRAINT verifyd_safety_broadcast_recipients_role_kind_check;
                    ALTER TABLE verifyd_safety_broadcast_recipients ADD CONSTRAINT verifyd_safety_broadcast_recipients_role_kind_check
                        CHECK(role_kind IN ('admin','response','staff','student','guardian'));
                END IF; END $$""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcast_response_policies(
                school_id TEXT PRIMARY KEY REFERENCES verifyd_safety_training_schools(school_id),
                enabled BOOLEAN NOT NULL, delay_seconds INTEGER NOT NULL CHECK(delay_seconds IN (60,120,300)),
                responder_ids TEXT[] NOT NULL, updated_by TEXT NOT NULL REFERENCES verifyd_identities(id),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_broadcast_replies(
                alert_id TEXT NOT NULL, recipient_id TEXT NOT NULL,
                client_id TEXT NOT NULL, body TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(alert_id,recipient_id,client_id),
                FOREIGN KEY(alert_id,recipient_id) REFERENCES verifyd_safety_broadcast_recipients(alert_id,recipient_id))""")
            # Same roster mapping used by school communications; no new directory.
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_comms_student_groups(
                school_id TEXT NOT NULL, student_id TEXT NOT NULL,
                grade_label TEXT NOT NULL DEFAULT '', class_label TEXT NOT NULL DEFAULT '',
                PRIMARY KEY(school_id,student_id))""")
            cur.execute("""ALTER TABLE verifyd_safety_broadcasts
                ADD COLUMN IF NOT EXISTS attention_repeat BOOLEAN NOT NULL DEFAULT FALSE,
                ADD COLUMN IF NOT EXISTS district_origin_id TEXT,
                ADD COLUMN IF NOT EXISTS district_closure_reason TEXT,
                ADD COLUMN IF NOT EXISTS grade_label TEXT,
                ADD COLUMN IF NOT EXISTS class_label TEXT,
                ADD COLUMN IF NOT EXISTS parent_alert_id TEXT REFERENCES verifyd_safety_broadcasts(alert_id),
                ADD COLUMN IF NOT EXISTS backup_escalated_at TIMESTAMPTZ,
                ADD COLUMN IF NOT EXISTS coordinator_id TEXT REFERENCES verifyd_identities(id),
                ADD COLUMN IF NOT EXISTS coordinator_accepted_at TIMESTAMPTZ""")
            cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS safety_broadcast_one_all_clear
                ON verifyd_safety_broadcasts(parent_alert_id) WHERE parent_alert_id IS NOT NULL""")
            cur.execute("""ALTER TABLE verifyd_safety_broadcast_recipients
                ADD COLUMN IF NOT EXISTS backup_queued_at TIMESTAMPTZ,
                ADD COLUMN IF NOT EXISTS backup_claimed_at TIMESTAMPTZ,
                ADD COLUMN IF NOT EXISTS backup_provider_accepted_at TIMESTAMPTZ""")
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
         WHEN m.role='responder' AND i.email_verified AND m.response_accepted_at IS NOT NULL THEN 'response'
         WHEN m.role='responder' AND i.email_verified AND m.staff_accepted_at IS NOT NULL THEN 'staff'
         WHEN m.role='student' AND EXISTS(
            SELECT 1 FROM verifyd_safety_training_signoffs x WHERE x.school_id=m.school_id
            AND x.actor_id=m.identity_id AND x.subject_id=m.identity_id AND x.kind='student'
            AND x.policy_version=%s AND x.revoked_at IS NULL) THEN 'student'
         WHEN m.role='guardian' AND i.email_verified AND EXISTS(
            SELECT 1 FROM verifyd_safety_training_guardians g
            JOIN verifyd_safety_training_members child ON child.school_id=g.school_id
              AND child.identity_id=g.child_id AND child.role='student'
            JOIN verifyd_identities ci ON ci.id=child.identity_id AND ci.status IN ('active','supervised_child')
            JOIN verifyd_safety_training_signoffs x ON x.school_id=g.school_id
              AND x.actor_id=g.guardian_id AND x.subject_id=g.child_id AND x.kind='guardian'
              AND x.policy_version=%s AND x.revoked_at IS NULL
            WHERE g.school_id=m.school_id AND g.guardian_id=m.identity_id) THEN 'guardian'
         ELSE NULL END AS kind,m.role
    FROM verifyd_safety_training_members m JOIN verifyd_identities i ON i.id=m.identity_id
      AND (i.status='active' OR (m.role='student' AND i.status='supervised_child')) WHERE m.school_id=%s"""

def role(cur,school_id,actor_id):
    cur.execute(ROLE_SQL+" AND m.identity_id=%s",(POLICY_VERSION,POLICY_VERSION,school_id,actor_id))
    row=cur.fetchone() or {}
    if not row.get("kind") or not _school_accepted(cur,school_id):
        fail(403,"broadcast_membership_required")
    return row["kind"],row["role"]=="principal"

def allowed_audiences(kind):
    return list(AUDIENCES) if kind in COMMAND_ROLES else ["students","staff"] if kind=="staff" else []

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

class Classroom(BaseModel, extra="forbid"):
    grade_label:str=Field(default="",max_length=30)
    class_label:str=Field(min_length=1,max_length=50)

class BroadcastAudience(BaseModel, extra="forbid"):
    audience:Literal["students","staff","guardians","everyone"]="students"
    classroom:Optional[Classroom]=None

class Send(BroadcastAudience):
    client_id:uuid.UUID
    audience_version:Optional[str]=Field(default=None, pattern=r"^[0-9a-f]{64}$", strict=True)
    category:Literal["lockdown","fire","shelter","medical","assembly","reunification","transport","other"]
    instructions:str=Field(default="",max_length=400)
    hold_confirmed:Literal[True]

class AllClear(BaseModel, extra="forbid"):
    client_id:uuid.UUID
    instructions:str=Field(default="",max_length=400)
    hold_confirmed:Literal[True]

class Confirm(BaseModel):
    confirmed:Literal[True]

class BackupTakeover(BaseModel):
    confirmed: StrictBool
    lead_unavailable: StrictBool
    takeover_version: uuid.UUID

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

def classroom_values(payload,kind):
    if payload.classroom is None:return None,None
    if not extensions_enabled() or kind not in COMMAND_ROLES or payload.audience!="students":
        fail(403,"broadcast_classroom_forbidden")
    grade=payload.classroom.grade_label.strip();label=payload.classroom.class_label.strip()
    if not label:fail(422,"broadcast_classroom_required")
    return grade,label

def roster(cur,school_id,actor_id,audience,grade=None,label=None):
    cur.execute("SELECT identity_id,kind FROM ("+ROLE_SQL+") q WHERE kind=ANY(%s) AND identity_id<>%s ORDER BY identity_id",
        (POLICY_VERSION,POLICY_VERSION,school_id,sorted(AUDIENCES[audience]),actor_id))
    rows=[dict(x) for x in cur.fetchall()]
    if label is not None:
        cur.execute("""SELECT student_id FROM verifyd_safety_comms_student_groups
            WHERE school_id=%s AND grade_label=%s AND class_label=%s""",(school_id,grade,label))
        ids={str(x["student_id"]) for x in cur.fetchall()}
        rows=[x for x in rows if x["kind"]!="student" or str(x["identity_id"]) in ids]
        if not any(x["kind"]=="student" for x in rows):
            fail(409,"broadcast_classroom_no_eligible_students")
    return rows

def classrooms(cur,school_id):
    cur.execute("""SELECT g.grade_label,g.class_label,count(*) AS student_count
        FROM ("""+ROLE_SQL+""") q JOIN verifyd_safety_comms_student_groups g
          ON g.student_id=q.identity_id AND g.school_id=%s
        WHERE q.kind='student' AND btrim(g.class_label)<>''
        GROUP BY g.grade_label,g.class_label ORDER BY g.grade_label,g.class_label""",
        (POLICY_VERSION,POLICY_VERSION,school_id,school_id))
    return [dict(x) for x in cur.fetchall()]

# Existing configured administrator policies continue to work until explicitly
# replaced by a broadcast-only policy. Never write the legacy student-report gate.
BROADCAST_POLICY_SQL="""(SELECT p.school_id,p.enabled,p.delay_seconds,p.responder_ids AS backup_responder_ids,TRUE AS requires_coordinator
            FROM verifyd_safety_broadcast_response_policies p
            UNION ALL SELECT p.school_id,p.enabled,LEAST(p.delay_seconds,300),
                ARRAY(SELECT t.responder_id FROM verifyd_safety_school_response_team t
                    WHERE t.school_id=p.school_id AND t.responder_id=ANY(p.backup_responder_ids)),FALSE
            FROM verifyd_safety_incident_escalation_policies p
            WHERE NOT EXISTS(SELECT 1 FROM verifyd_safety_broadcast_response_policies n WHERE n.school_id=p.school_id))"""
VALID_COORDINATOR_SQL="""EXISTS(SELECT 1 FROM verifyd_safety_training_members cm
        JOIN verifyd_identities ci ON ci.id=cm.identity_id AND ci.status='active'
        WHERE cm.school_id=a.school_id AND cm.identity_id=a.coordinator_id AND
        (cm.role='principal' OR (cm.role='responder' AND ci.email_verified AND
        (cm.response_accepted_at IS NOT NULL OR EXISTS(SELECT 1 FROM verifyd_safety_school_admin_delegations cd
          WHERE cd.school_id=cm.school_id AND cd.identity_id=cm.identity_id
          AND cd.accepted_at IS NOT NULL AND cd.revoked_at IS NULL)))))"""

def backup_settings(cur,school_id):
    cur.execute("""SELECT p.enabled,LEAST(p.delay_seconds,300) AS delay_seconds,
        cardinality(p.backup_responder_ids) AS selected_count,
        p.backup_responder_ids FROM """+BROADCAST_POLICY_SQL+""" p WHERE p.school_id=%s""",(school_id,))
    p=cur.fetchone()
    if not p:return {"enabled":False,"delay_seconds":120,"eligible_backups":0,"selected_count":0}
    eligible=eligible_response_members(cur,school_id)
    return {"enabled":bool(p["enabled"]),"delay_seconds":p["delay_seconds"],
        "eligible_backups":sum(x["identity_id"] in p["backup_responder_ids"] for x in eligible),
        "selected_count":p["selected_count"]}

def eligible_response_members(cur,school_id):
    cur.execute("""SELECT q.identity_id,q.kind,i.handle,i.display_name
        FROM ("""+ROLE_SQL+""") q JOIN verifyd_identities i ON i.id=q.identity_id
        WHERE q.kind IN ('admin','response') AND q.role='responder' AND i.email_verified
        ORDER BY i.handle""",(POLICY_VERSION,POLICY_VERSION,school_id))
    return [dict(x) for x in cur.fetchall()]


def _selected_broadcast_backup(cur, school_id, aid, kind, *, lock=False):
    # A legacy student-report escalation list does not authorize replacement
    # of an active broadcast lead. Require an explicit, enabled broadcast team.
    if kind not in COMMAND_ROLES:
        return False
    cur.execute("""SELECT m.response_accepted_at
        FROM verifyd_safety_broadcast_response_policies p
        JOIN verifyd_safety_training_members m ON m.school_id=p.school_id
             AND m.identity_id=ANY(p.responder_ids) AND m.role='responder'
        JOIN verifyd_identities i ON i.id=m.identity_id AND i.status='active' AND i.email_verified
        WHERE p.school_id=%s AND p.enabled AND m.identity_id=%s"""
        + (" FOR SHARE OF p,m,i" if lock else ""), (school_id, aid))
    member = cur.fetchone()
    if not member:
        return False
    if kind == "response":
        return member["response_accepted_at"] is not None
    cur.execute("""SELECT 1 FROM verifyd_safety_school_admin_delegations
        WHERE school_id=%s AND identity_id=%s AND accepted_at IS NOT NULL AND revoked_at IS NULL"""
        + (" FOR SHARE" if lock else ""), (school_id, aid))
    return bool(cur.fetchone())


def _takeover_version(school_id, aid, row):
    # Optimistic version only. All authorization is rechecked under lock.
    state = (school_id, row["alert_id"], aid, row["coordinator_id"], str(row["coordinator_accepted_at"]))
    return uuid.uuid5(uuid.NAMESPACE_URL, repr(state))

class BroadcastResponsePolicy(BaseModel):
    enabled: bool
    delay_seconds: Literal[60,120,300]=120
    responder_ids: list[str]=Field(default_factory=list,max_length=35)
    independently_verified: Literal[True]

@router.get("/schools/{school_id}/broadcasts/response-team")
def response_team(school_id:str,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        kind,principal=role(cur,school_id,aid)
        if kind not in COMMAND_ROLES:fail(403,"broadcast_command_required")
        members=eligible_response_members(cur,school_id)
        cur.execute("SELECT enabled,delay_seconds,backup_responder_ids FROM "+BROADCAST_POLICY_SQL+" p WHERE school_id=%s",(school_id,))
        p=cur.fetchone() or {"enabled":False,"delay_seconds":120,"backup_responder_ids":[]}
        selected=set(p["backup_responder_ids"])
        return {"ok":True,"can_configure":principal,"broadcast_ready":gate(cur,school_id),
            "extensions_enabled":extensions_enabled(),"enabled":bool(p["enabled"]),
            "delay_seconds":min(int(p["delay_seconds"]),300),"members":[{**m,"selected":m["identity_id"] in selected} for m in members]}

@router.put("/schools/{school_id}/broadcasts/response-team")
def save_response_team(school_id:str,payload:BroadcastResponsePolicy,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        _,principal=role(cur,school_id,aid)
        if not principal:fail(403,"broadcast_principal_required")
        ids=payload.responder_ids
        if len(ids)!=len(set(ids)) or (payload.enabled and not ids):fail(422,"invalid_response_team_selection")
        eligible={m["identity_id"] for m in eligible_response_members(cur,school_id)}
        if not set(ids)<=eligible:fail(403,"response_members_must_be_accepted")
        cur.execute("""INSERT INTO verifyd_safety_broadcast_response_policies
            (school_id,enabled,delay_seconds,responder_ids,updated_by)
            VALUES(%s,%s,%s,%s,%s) ON CONFLICT(school_id) DO UPDATE SET
            enabled=EXCLUDED.enabled,delay_seconds=EXCLUDED.delay_seconds,
            responder_ids=EXCLUDED.responder_ids,updated_by=EXCLUDED.updated_by,updated_at=NOW()""",
            (school_id,payload.enabled,payload.delay_seconds,ids,aid))
        _audit(cur,school_id,aid,"broadcast_response_policy_saved",school_id)
    return {"ok":True,"saved":True,"notifications_sent":False}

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
    # Count only delegates who can actually receive as admins. Losing an email
    # verification must not strand an incident by disabling the principal's All Clear.
    verified=state.get("verified_backups",state["accepted_backups"])
    warnings=["no_verified_administrator"] if state["accepted_backups"] and not verified else []
    return {"blockers":blockers,"accepted_administrators":verified,"warnings":warnings,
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
        cur.execute("""SELECT a.alert_id,a.category,a.audience,
            CASE WHEN a.district_origin_id IS NOT NULL OR EXISTS(SELECT 1 FROM verifyd_safety_broadcasts original
                WHERE original.alert_id=a.parent_alert_id AND original.district_origin_id IS NOT NULL)
                THEN 'DISTRICT DRILL - '||a.instructions
                ELSE a.instructions END AS instructions,a.created_at,a.closed_at,
            a.grade_label,a.class_label,a.parent_alert_id,a.backup_escalated_at,
            CASE WHEN %s IN ('admin','response') AND """+VALID_COORDINATOR_SQL+"""
                THEN a.coordinator_id END AS coordinator_id,
            CASE WHEN %s IN ('admin','response') AND """+VALID_COORDINATOR_SQL+"""
                THEN (SELECT ci.handle FROM verifyd_identities ci WHERE ci.id=a.coordinator_id) END AS coordinator_handle,
            CASE WHEN %s IN ('admin','response') AND """+VALID_COORDINATOR_SQL+"""
                THEN a.coordinator_accepted_at END AS coordinator_accepted_at,
            (a.coordinator_id=%s AND """+VALID_COORDINATOR_SQL+""") AS my_coordination,
            a.sender_id=%s AS my_alert, CASE WHEN a.sender_id=%s THEN a.client_id ELSE NULL END AS client_id,
            i.handle AS sender_handle,r.acknowledged_at AS my_acknowledged_at,
            (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL AND r.role_kind=%s) AS assigned_to_me,
            a.attention_repeat,a.created_at<=NOW()-INTERVAL '5 minutes' AS five_minutes_elapsed
            FROM verifyd_safety_broadcasts a JOIN verifyd_identities i ON i.id=a.sender_id
            LEFT JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=a.alert_id AND r.recipient_id=%s
            WHERE a.school_id=%s AND (%s IN ('admin','response') OR a.sender_id=%s OR
                (r.recipient_id IS NOT NULL AND r.revoked_at IS NULL AND r.role_kind=%s))
              AND (a.closed_at IS NULL OR a.closed_at>NOW()-INTERVAL '24 hours')
            -- All Clear notices stay open for receipts. Keep them from displacing live incidents.
            ORDER BY (a.closed_at IS NULL AND a.category <> 'all_clear') DESC,
                     (a.closed_at IS NULL) DESC, a.created_at DESC, a.alert_id DESC LIMIT 50""",
            (kind,kind,kind,aid,aid,aid,kind,aid,school_id,kind,aid,kind))
        alerts=[dict(x) for x in cur.fetchall()]
        backup_candidate = (ready and extensions_enabled() and kind in COMMAND_ROLES
                            and _selected_broadcast_backup(cur, school_id, aid, kind))
        for a in alerts:
            if (backup_candidate and a["assigned_to_me"] and not a["closed_at"]
                    and a["category"] != "all_clear" and a["coordinator_id"]
                    and a["coordinator_id"] != aid and a["coordinator_accepted_at"]):
                a["takeover_version"] = str(_takeover_version(school_id, aid, a))
            if kind in COMMAND_ROLES or (kind=="staff" and a["my_alert"]):
                cur.execute("""SELECT role_kind,count(*) AS recipients,
                    count(provider_accepted_at) AS provider_accepted,count(acknowledged_at) AS acknowledged,
                    count(*) FILTER(WHERE attempts>0 OR backup_claimed_at IS NOT NULL) AS attempted,
                    count(*) FILTER(WHERE provider_accepted_at IS NULL AND acknowledged_at IS NULL AND revoked_at IS NULL AND attempts>=CASE WHEN %s THEN 8 ELSE 4 END) AS retry_limit_reached,
                    count(revoked_at) AS revoked,
                    count(backup_queued_at) AS backup_queued,
                    count(backup_claimed_at) AS backup_attempted,
                    count(backup_provider_accepted_at) AS backup_provider_accepted,
                    count(*) FILTER(WHERE acknowledged_at IS NULL AND revoked_at IS NULL) AS outstanding
                    FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s GROUP BY role_kind""",(bool(a["attention_repeat"] and school_id in attention_schools()),a["alert_id"]))
                a["counts"]=[dict(x) for x in cur.fetchall()]
                a["staff_response_warning"]=bool(not a["closed_at"] and a["five_minutes_elapsed"] and any(
                    x["role_kind"] in ("admin","response","staff") and x["outstanding"] for x in a["counts"]))
                cur.execute("""SELECT q.body,q.created_at,i.handle FROM verifyd_safety_broadcast_replies q
                    JOIN verifyd_identities i ON i.id=q.recipient_id
                    JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=q.alert_id AND r.recipient_id=q.recipient_id
                    WHERE q.alert_id=%s AND r.revoked_at IS NULL ORDER BY q.created_at DESC LIMIT 100""",(a["alert_id"],))
                a["replies"]=[dict(x) for x in cur.fetchall()]
                a["attention_reminders_enabled"]=bool(a["attention_repeat"] and school_id in attention_schools())
            a.pop("attention_repeat",None)
        groups=classrooms(cur,school_id) if kind in COMMAND_ROLES and extensions_enabled() else []
        backup=backup_settings(cur,school_id) if kind in SENDER_ROLES and extensions_enabled() else None
        counts={};role_counts={}
        if ready:
            cur.execute("SELECT kind,count(*) AS n FROM ("+ROLE_SQL+") q WHERE kind IS NOT NULL AND identity_id<>%s GROUP BY kind",
                (POLICY_VERSION,POLICY_VERSION,school_id,aid))
            role_counts={x["kind"]:int(x["n"]) for x in cur.fetchall()}
            for audience in allowed_audiences(kind):
                counts[audience]=sum(role_counts.get(k,0) for k in AUDIENCES[audience])
    return {"ok":True,"feature_enabled":True,"role":kind,"principal":principal,"authorized":authorized,
            "can_record":can_record,"send_enabled":ready and kind in SENDER_ROLES,
            "audiences":allowed_audiences(kind),"recipient_counts":counts,
            "recipient_role_counts":({k:v for k,v in role_counts.items() if kind in COMMAND_ROLES or k!="guardian"} if ready else {}),"alerts":alerts,
            "readiness":readiness,"extensions_enabled":extensions_enabled(),
            "classrooms":groups,"backup_policy":backup}

@router.get("/schools/{school_id}/emergency-handoff-status")
def emergency_handoff_status(school_id: str, authorization: Optional[str] = Header(default=None)):
    """Authorize manual phone actions only. Never initiate a call, text or alert."""
    from fastapi.responses import JSONResponse
    from trust_voice_school_incident_chat import _live_allowed_in_cursor
    actor_id = str(_actor(authorization)["id"])
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = role(cur, school_id, actor_id)
        if kind not in SENDER_ROLES:
            fail(403, "school_personnel_required")
        state = _readiness(cur, school_id)
        # Preserve existing owner-activated live schools. For other schools,
        # require current staff and schoolwide authorization. Neither path
        # depends on push availability or changes a notification permission.
        allowed = bool(state["approved"] and not state["suspended"] and (
            _live_allowed_in_cursor(cur, school_id) or
            (state["acknowledged"] and acknowledged(cur, school_id))
        ))
    return JSONResponse({"ok": True, "school_id": school_id, "role": kind,
                         "manual_handoff_allowed": allowed, "emergency_services_connected": False},
                        headers={"Cache-Control": "no-store"})


@router.get("/schools/{school_id}/broadcasts")
def read(school_id:str,authorization:Optional[str]=Header(default=None)):
    return read_for(school_id,str(_actor(authorization)["id"]))

def _broadcast_scope(cur,school_id,aid,payload,principal_only=False):
    kind,principal=role(cur,school_id,aid)
    if principal_only and not principal:fail(403,"broadcast_principal_required")
    check_audience(kind,payload.audience)
    grade,label=classroom_values(payload,kind)
    if not gate(cur,school_id):fail(409,"broadcast_school_not_ready")
    return grade,label


def _audience_version(school_id,aid,audience,grade,label,recipients):
    # A concurrency check, never authorization. Bind the complete set, not just totals.
    members = sorted((str(row["identity_id"]), row["kind"]) for row in recipients)
    state = ["school-broadcast-v1", school_id, aid, audience, grade, label, members]
    return hashlib.sha256(json.dumps(state, separators=(",", ":")).encode("utf-8")).hexdigest()


def _broadcast_recipients(cur,school_id,aid,payload,grade,label,expected=None):
    try:
        recipients=roster(cur,school_id,aid,payload.audience,grade,label)
    except HTTPException as exc:
        if expected is not None and exc.detail == {"error":"broadcast_classroom_no_eligible_students"}:
            fail(409,"broadcast_audience_changed")
        raise
    version=_audience_version(school_id,aid,payload.audience,grade,label,recipients)
    if expected is not None and version != expected:
        fail(409,"broadcast_audience_changed")
    if not recipients:fail(409,"broadcast_no_recipients")
    # Do not silently narrow an explicitly requested audience to staff only.
    if payload.audience=="students" and not any(x["kind"]=="student" for x in recipients):
        fail(409,"broadcast_no_eligible_students_choose_staff_only")
    if payload.audience=="guardians" and not any(x["kind"]=="guardian" for x in recipients):
        fail(409,"broadcast_no_eligible_guardians_choose_staff_only")
    if payload.audience=="everyone" and not all(any(x["kind"]==k for x in recipients) for k in ("student","guardian")):
        fail(409,"broadcast_entire_school_missing_eligible_student_or_guardian_choose_scope")
    if len(recipients)>5000:fail(409,"broadcast_capacity_exceeded")
    return recipients,version


class BroadcastPreview(BroadcastAudience):
    include_registration_gaps: StrictBool = False
    include_role_counts: StrictBool = False


class RehearsalMember(BaseModel, extra="forbid"):
    # Only existing school handles. No contact fields or identity lookup by email.
    handle: str = Field(pattern=r"^@?[A-Za-z][A-Za-z0-9_]{2,23}$", max_length=25)
    role: Literal["admin", "response", "staff", "guardian", "student"]


class BroadcastRehearsal(BroadcastAudience):
    audience: Literal["students", "staff", "guardians", "everyone"]
    members: list[RehearsalMember] = Field(min_length=1, max_length=10)


def _review_members(cur, recipients, selected):
    handles = [p.handle.lstrip("@").lower() for p in selected]
    if len(handles) != len(set(handles)):
        fail(422, "broadcast_rehearsal_duplicate_member")
    # Restrict matches to the exact would-be recipients after all scope checks.
    # Return only booleans. No linked identities, contacts, names or roles are fetched.
    cur.execute("""
        WITH roster(id, kind) AS (SELECT * FROM unnest(%s::text[], %s::text[])),
        wanted(handle, kind, n) AS (SELECT * FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY)
        SELECT EXISTS(
            SELECT 1 FROM roster r JOIN verifyd_identities i ON i.id=r.id
            WHERE i.handle_lower=w.handle AND r.kind=w.kind
        ) AS eligible FROM wanted w ORDER BY w.n
    """, ([str(x["identity_id"]) for x in recipients], [x["kind"] for x in recipients],
           handles, [p.role for p in selected]))
    return [row["eligible"] for row in cur.fetchall()]


@router.post("/schools/{school_id}/broadcasts/rehearsal")
def rehearse(school_id:str, payload:BroadcastRehearsal, authorization:Optional[str]=Header(default=None)):
    """Principal-only eligibility comparison. Members are never a sending filter."""
    from fastapi.responses import JSONResponse

    aid = str(_actor(authorization)["id"])
    if not enabled():
        fail(503, "broadcast_disabled")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        grade, label = _broadcast_scope(cur, school_id, aid, payload, principal_only=True)
        recipients, _ = _broadcast_recipients(cur, school_id, aid, payload, grade, label)
        matches = _review_members(cur, recipients, payload.members)
    return JSONResponse({
        "ok": True, "rehearsal_only": True, "notifications_sent": 0,
        "member_eligible": matches, "full_scope_count": len(recipients),
        "full_scope_role_counts": dict(Counter(x["kind"] for x in recipients)),
        "additional_recipient_count": len(recipients) - sum(matches),
    }, headers={"Cache-Control":"private, no-store", "Vary":"Authorization"})


def _registration_gaps(cur, school_id, recipients, *, include_role_counts=False):
    """Count accounts with candidate registrations, not devices or successful delivery."""
    from trust_voice_safety_native_push import enabled as native_enabled, student_enabled
    from trust_voice_push import _enabled, _configured, _student_push_enabled

    native = bool(native_enabled())
    web = bool(_enabled() and _configured())
    students = any(x["kind"] == "student" for x in recipients)
    sn = students and native and student_enabled(school_id)
    sw = students and web and _student_push_enabled(school_id)
    channels = {"native_enabled":native, "web_enabled":web,
                "supervised_native_included":sn, "supervised_web_included":sw}
    if not (native or web):
        return {"status":"disabled", **channels}

    # Reuse the dispatcher's active registration predicates in one bounded query.
    # Do not call delivery helpers: they fetch encrypted tokens and may initialize tables.
    checks = []
    args = [[str(x["identity_id"]) for x in recipients], [x["kind"] for x in recipients]]
    if native:
        checks.append("""SELECT r.id, r.kind, 'native' AS channel FROM roster r
            JOIN verifyd_safety_native_devices d ON d.identity_id=r.id
            JOIN verifyd_voice_sessions s ON s.identity_id=d.identity_id AND s.session_id=d.session_id
            WHERE s.revoked_at IS NULL AND d.transport IN ('apns-production','apns-sandbox','fcm')""")
    if web:
        checks.append("""SELECT r.id, r.kind, 'web' AS channel FROM roster r
            JOIN verifyd_voice_push_subscriptions p ON p.identity_id=r.id
            WHERE p.student_school_id IS NULL AND p.disabled_at IS NULL AND (p.session_id IS NULL OR EXISTS (
                SELECT 1 FROM verifyd_voice_sessions s
                WHERE s.identity_id=p.identity_id AND s.session_id=p.session_id AND s.revoked_at IS NULL))""")
    if sn:
        checks.append("""SELECT r.id, r.kind, 'native' AS channel FROM roster r
            JOIN verifyd_safety_student_native_devices d ON d.identity_id=r.id
            JOIN verifyd_safety_student_device_sessions s ON s.session_hash=d.session_hash
                AND s.school_id=d.school_id AND s.student_id=d.identity_id
            WHERE r.kind='student' AND d.school_id=%s AND s.revoked_at IS NULL AND s.expires_at>NOW()
                AND d.transport IN ('apns-production','apns-sandbox','fcm')""")
        args.append(school_id)
    if sw:
        checks.append("""SELECT r.id, r.kind, 'web' AS channel FROM roster r
            JOIN verifyd_voice_push_subscriptions p ON p.identity_id=r.id
            JOIN verifyd_safety_student_device_sessions s ON s.session_hash=p.student_session_hash
                AND s.school_id=p.student_school_id AND s.student_id=p.identity_id
            WHERE r.kind='student' AND p.student_school_id=%s AND p.disabled_at IS NULL
                AND s.revoked_at IS NULL AND s.expires_at>NOW()""")
        args.append(school_id)

    # Check the optional schema without passing user data. A missing table must not
    # cause a logged SQL error containing the roster, or be counted as zero devices.
    required = {"verifyd_voice_sessions":"identity_id,session_id,revoked_at"}
    if native:
        required["verifyd_safety_native_devices"]="identity_id,session_id,transport"
    if web:
        required["verifyd_voice_push_subscriptions"]="identity_id,session_id,student_school_id,disabled_at"
    if sn:
        required["verifyd_safety_student_native_devices"]="identity_id,transport,school_id,session_hash"
    if sw:
        required["verifyd_voice_push_subscriptions"]+=",student_session_hash"
    if sn or sw:
        required["verifyd_safety_student_device_sessions"]="student_id,session_hash,school_id,revoked_at,expires_at"
    cur.execute("""
        WITH needed AS (
            SELECT to_regclass(t) AS rel, unnest(string_to_array(cols,',')) AS col
            FROM unnest(%s::text[], %s::text[]) AS names(t,cols)
        ) SELECT NOT EXISTS (
            SELECT 1 FROM needed n WHERE NOT EXISTS (
                SELECT 1 FROM pg_catalog.pg_attribute a
                WHERE a.attrelid=n.rel AND a.attname=n.col AND NOT a.attisdropped
                    AND has_column_privilege(a.attrelid, a.attnum, 'SELECT')
            )
        ) AS available
    """, (list(required), list(required.values())))
    if not cur.fetchone()["available"]:
        return {"status":"unavailable", **channels}

    # Count distinct accounts across all routes once per group. Keep individual
    # registration status, identities, channel ownership and devices private.
    role_columns = """
        , count(DISTINCT id) FILTER (WHERE kind IN ('admin','response','staff')) AS staff_registered
        , count(DISTINCT id) FILTER (WHERE kind='student') AS student_registered
        , count(DISTINCT id) FILTER (WHERE kind='guardian') AS guardian_registered
    """ if include_role_counts else ""
    cur.execute("""
        WITH roster(id,kind) AS (SELECT * FROM unnest(%s::text[], %s::text[])), routes AS (
    """ + " UNION ALL ".join(checks) + """
        ) SELECT count(DISTINCT id) AS any_count,
                 count(DISTINCT id) FILTER (WHERE channel='native') AS native_count,
                 count(DISTINCT id) FILTER (WHERE channel='web') AS web_count
    """ + role_columns + """
            FROM routes
    """, tuple(args))
    row = cur.fetchone()
    total = len(recipients)
    result = {"status":"counted", **channels,
            "accounts_with_native": row["native_count"] if native else None,
            "accounts_without_native": total-row["native_count"] if native else None,
            "accounts_with_web": row["web_count"] if web else None,
            "accounts_with_any": row["any_count"],
            "accounts_without_any": total-row["any_count"]}
    if include_role_counts:
        eligible = Counter("staff" if x["kind"] in SENDER_ROLES else x["kind"] for x in recipients)
        result["by_role"] = {}
        for group in ("staff", "student", "guardian"):
            registered = row[group + "_registered"]
            result["by_role"][group] = {"eligible":eligible[group], "registered":registered,
                                        "missing":eligible[group]-registered}
    return result


@router.post("/schools/{school_id}/broadcasts/preview")
def preview(school_id:str,payload:BroadcastPreview,authorization:Optional[str]=Header(default=None)):
    """Count eligible accounts only. This does not check device delivery or send a notification."""
    from fastapi.responses import JSONResponse

    aid=str(_actor(authorization)["id"])
    if not enabled():fail(503,"broadcast_disabled")
    # Do not call schema() here: it performs DDL. Use a consistent, read-only snapshot.
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        include_gaps = getattr(payload, "include_registration_gaps", False)
        include_roles = getattr(payload, "include_role_counts", False)
        grade,label=_broadcast_scope(cur,school_id,aid,payload,principal_only=include_gaps or include_roles)
        if include_roles and not include_gaps:
            fail(422,"broadcast_role_counts_require_registration_gaps")
        recipients,version=_broadcast_recipients(cur,school_id,aid,payload,grade,label)
        extra = {"registration_gaps": _registration_gaps(
            cur,school_id,recipients,include_role_counts=include_roles)} if include_gaps else {}
    return JSONResponse({
        "ok": True, "recipient_count": len(recipients),
        "recipient_role_counts": dict(Counter(row["kind"] for row in recipients)),
        "audience_version": version, **extra,
    }, headers={"Cache-Control":"private, no-store" if extra else "no-store", "Vary":"Authorization"})


@router.post("/schools/{school_id}/broadcasts")
def send(school_id:str,payload:Send,background_tasks:BackgroundTasks,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    if not enabled():fail(503,"broadcast_disabled")
    instructions=payload.instructions.strip()
    if payload.category=="other" and not instructions:fail(422,"broadcast_instructions_required")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("broadcast:"+school_id,))
        grade,label=_broadcast_scope(cur,school_id,aid,payload)
        cur.execute("""SELECT alert_id,audience,category,instructions,grade_label,class_label FROM verifyd_safety_broadcasts
            WHERE school_id=%s AND sender_id=%s AND client_id=%s""",(school_id,aid,str(payload.client_id)))
        old=cur.fetchone()
        if old:
            if (old["audience"],old["category"],old["instructions"],old["grade_label"],old["class_label"])!=(payload.audience,payload.category,instructions,grade,label):
                fail(409,"broadcast_id_conflict")
            return {"ok":True,"server_recorded":True,"alert_id":old["alert_id"],"duplicate":True}
        # An idempotent retry must return the original receipt even after roster changes.
        recipients,_=_broadcast_recipients(cur,school_id,aid,payload,grade,label,payload.audience_version)
        alert="ssbc_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_broadcasts(alert_id,school_id,sender_id,client_id,audience,category,instructions,grade_label,class_label,attention_repeat)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",(alert,school_id,aid,str(payload.client_id),payload.audience,payload.category,instructions,grade,label,attention_enabled(school_id,payload.category)))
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

@router.post("/schools/{school_id}/broadcasts/{alert}/coordination")
def coordinate(school_id:str,alert:str,payload:Confirm,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        kind,_=role(cur,school_id,aid)
        if kind not in COMMAND_ROLES:fail(403,"broadcast_command_required")
        if not gate(cur,school_id) or not extensions_enabled():fail(409,"broadcast_school_not_ready")
        cur.execute("""SELECT a.coordinator_id,a.closed_at,a.category,
            """+VALID_COORDINATOR_SQL+""" AS coordinator_valid FROM verifyd_safety_broadcasts a
            WHERE a.school_id=%s AND a.alert_id=%s FOR UPDATE OF a""",(school_id,alert))
        row=cur.fetchone()
        if not row or row["closed_at"] or row["category"]=="all_clear":fail(409,"broadcast_not_active")
        if row["coordinator_valid"] and row["coordinator_id"]!=aid:fail(409,"broadcast_coordinator_already_assigned")
        if not row["coordinator_valid"]:
            cur.execute("""UPDATE verifyd_safety_broadcasts SET coordinator_id=%s,coordinator_accepted_at=NOW()
                WHERE school_id=%s AND alert_id=%s""",(aid,school_id,alert))
            _audit(cur,school_id,aid,"broadcast_response_responsibility_accepted",alert)
    return {"ok":True,"coordination_accepted":True}


@router.post("/schools/{school_id}/broadcasts/{alert}/coordination/takeover")
def take_over_coordination(school_id: str, alert: str, payload: BackupTakeover,
                           authorization: Optional[str] = Header(default=None)):
    """Accept responsibility for exactly the displayed lead assignment. Never send or close."""
    aid = str(_actor(authorization)["id"])
    if not payload.confirmed or not payload.lead_unavailable:
        fail(422, "broadcast_unavailable_lead_confirmation_required")
    if not enabled() or not extensions_enabled():
        fail(409, "broadcast_school_not_ready")
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = role(cur, school_id, aid)
        if kind not in COMMAND_ROLES:
            fail(403, "broadcast_command_required")
        # Serialize with acceptance, release, closure and All Clear. A second
        # backup or a replay must refresh once the displayed assignment changes.
        cur.execute("""SELECT a.alert_id,a.coordinator_id,a.coordinator_accepted_at,a.category,a.closed_at,
                """ + VALID_COORDINATOR_SQL + """ AS coordinator_valid
            FROM verifyd_safety_broadcasts a WHERE a.school_id=%s AND a.alert_id=%s FOR UPDATE OF a""",
            (school_id, alert))
        row = cur.fetchone()
        if not row or row["closed_at"] or row["category"] == "all_clear":
            fail(409, "broadcast_not_active")
        if not gate(cur, school_id):
            fail(409, "broadcast_school_not_ready")
        if not _selected_broadcast_backup(cur, school_id, aid, kind, lock=True):
            fail(403, "broadcast_designated_backup_required")
        cur.execute("""SELECT 1 FROM verifyd_safety_broadcast_recipients
            WHERE alert_id=%s AND recipient_id=%s AND role_kind=%s AND revoked_at IS NULL FOR SHARE""",
            (alert, aid, kind))
        if not cur.fetchone():
            fail(403, "broadcast_designated_backup_required")
        # The row locks above can wait on other transactions. Confirm the
        # designation still corresponds to the current accepted school role.
        if role(cur, school_id, aid)[0] != kind:
            fail(403, "broadcast_designated_backup_required")
        if (not row["coordinator_valid"] or not row["coordinator_accepted_at"]
                or row["coordinator_id"] == aid
                or _takeover_version(school_id, aid, row) != payload.takeover_version):
            fail(409, "broadcast_coordination_changed")
        cur.execute("""UPDATE verifyd_safety_broadcasts AS a
            SET coordinator_id=%s,coordinator_accepted_at=clock_timestamp()
            WHERE school_id=%s AND alert_id=%s AND closed_at IS NULL
              AND coordinator_id=%s AND coordinator_accepted_at=%s AND """
            + VALID_COORDINATOR_SQL + " RETURNING alert_id",
            (aid, school_id, alert, row["coordinator_id"], row["coordinator_accepted_at"]))
        if not cur.fetchone():
            fail(409, "broadcast_coordination_changed")
        _audit(cur, school_id, aid, "broadcast_unavailable_lead_taken_over", alert)
    return {"ok": True, "coordination_accepted": True, "notifications_sent": False}


@router.post("/schools/{school_id}/broadcasts/{alert}/coordination/release")
def release_coordination(school_id:str,alert:str,payload:Confirm,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor()
        kind,_=role(cur,school_id,aid)
        if kind not in COMMAND_ROLES:fail(403,"broadcast_command_required")
        cur.execute("""UPDATE verifyd_safety_broadcasts SET coordinator_id=NULL,coordinator_accepted_at=NULL
            WHERE school_id=%s AND alert_id=%s AND coordinator_id=%s AND closed_at IS NULL
            AND category<>'all_clear' RETURNING alert_id""",(school_id,alert,aid))
        if not cur.fetchone():fail(409,"broadcast_not_my_active_coordination")
        _audit(cur,school_id,aid,"broadcast_response_responsibility_released",alert)
    return {"ok":True,"coordination_released":True}

@router.post("/schools/{school_id}/broadcasts/{alert}/close")
def close(school_id:str,alert:str,payload:Confirm,authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    with get_db() as conn:
        cur=conn.cursor();kind,_=role(cur,school_id,aid)
        if kind not in COMMAND_ROLES:fail(403,"broadcast_admin_required")
        cur.execute("SELECT closed_at FROM verifyd_safety_broadcasts WHERE school_id=%s AND alert_id=%s FOR UPDATE",(school_id,alert))
        row=cur.fetchone()
        if not row:fail(404,"broadcast_not_found")
        if not row["closed_at"]:
            cur.execute("UPDATE verifyd_safety_broadcasts SET closed_at=NOW(),closed_by=%s WHERE alert_id=%s",(aid,alert))
            _audit(cur,school_id,aid,"school_broadcast_closed_not_all_clear",alert)
    return {"ok":True,"closed":True,"all_clear_broadcast":False}

@router.post("/schools/{school_id}/broadcasts/{alert}/all-clear")
def all_clear(school_id:str,alert:str,payload:AllClear,background_tasks:BackgroundTasks,
              authorization:Optional[str]=Header(default=None)):
    aid=str(_actor(authorization)["id"]);schema()
    if not extensions_enabled():fail(503,"broadcast_extensions_disabled")
    instructions=payload.instructions.strip()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("broadcast:"+school_id,))
        kind,_=role(cur,school_id,aid)
        if kind not in COMMAND_ROLES:fail(403,"broadcast_admin_required")
        if not gate(cur,school_id):fail(409,"broadcast_school_not_ready")
        cur.execute("SELECT * FROM verifyd_safety_broadcasts WHERE school_id=%s AND alert_id=%s FOR UPDATE",(school_id,alert))
        original=cur.fetchone()
        if not original or original["category"]=="all_clear":fail(404,"broadcast_not_found")
        cur.execute("SELECT alert_id,sender_id,client_id,instructions FROM verifyd_safety_broadcasts WHERE parent_alert_id=%s",(alert,))
        old=cur.fetchone()
        if old:
            if old["sender_id"]==aid and old["client_id"]==str(payload.client_id) and old["instructions"]==instructions:
                return {"ok":True,"server_recorded":True,"alert_id":old["alert_id"],"duplicate":True}
            fail(409,"broadcast_all_clear_already_recorded")
        if original["closed_at"]:fail(409,"broadcast_closed")
        # The unique request key is scoped to the school and sender, not to
        # the incident. Reject reuse on another record under the school lock.
        cur.execute("""SELECT 1 FROM verifyd_safety_broadcasts
            WHERE school_id=%s AND sender_id=%s AND client_id=%s""",
            (school_id,aid,str(payload.client_id)))
        if cur.fetchone():fail(409,"broadcast_id_conflict")
        # Intersect the original snapshot with current authorized members. Include
        # the original sender (e.g. a teacher) if still authorized. Never expand to a new class.
        current={str(x["identity_id"]):x["kind"] for x in roster(cur,school_id,aid,original["audience"])}
        cur.execute("""SELECT recipient_id,role_kind FROM verifyd_safety_broadcast_recipients
            WHERE alert_id=%s AND revoked_at IS NULL""",(alert,))
        ids={str(x["recipient_id"]):x["role_kind"] for x in cur.fetchall()
             if current.get(str(x["recipient_id"]))==x["role_kind"]}
        sender=str(original["sender_id"])
        if current.get(sender) in SENDER_ROLES:ids[sender]=current[sender]
        if not ids:fail(409,"broadcast_no_recipients")
        new="ssbc_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_broadcasts(alert_id,school_id,sender_id,client_id,audience,category,instructions,grade_label,class_label,parent_alert_id)
            VALUES(%s,%s,%s,%s,%s,'all_clear',%s,%s,%s,%s)""",
            (new,school_id,aid,str(payload.client_id),original["audience"],instructions,original["grade_label"],original["class_label"],alert))
        cur.execute("""INSERT INTO verifyd_safety_broadcast_recipients(alert_id,recipient_id,role_kind)
            SELECT %s,q.identity_id,q.kind FROM unnest(%s::text[],%s::text[]) AS q(identity_id,kind)""",
            (new,list(ids),list(ids.values())))
        cur.execute("UPDATE verifyd_safety_broadcasts SET closed_at=NOW(),closed_by=%s WHERE alert_id=%s",(aid,alert))
        _audit(cur,school_id,aid,"school_broadcast_all_clear_created",new)
    background_tasks.add_task(dispatch_pending,new)
    return {"ok":True,"server_recorded":True,"alert_id":new,"recipient_count":len(ids),"device_delivery_confirmed":False}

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
    stage="eligibility"
    try:
        district_test=bool(job.get("district_origin_id"))
        with get_db() as conn:
            cur=conn.cursor()
            if not gate(cur,job["school_id"]):return 0
            if job.get("parent_alert_id") and not district_test:
                cur.execute("SELECT district_origin_id FROM verifyd_safety_broadcasts WHERE alert_id=%s AND school_id=%s",
                    (job["parent_alert_id"],job["school_id"]))
                district_test=bool((cur.fetchone() or {}).get("district_origin_id"))
            try:
                if job.get("district_origin_id"):
                    district_broadcast_scope(cur,job["district_origin_id"],job["school_id"],job["sender_id"])
                    sender="admin"  # audience policy only; never impersonate a school member
                else:
                    sender,_=role(cur,job["school_id"],job["sender_id"])
                check_audience(sender,job["audience"])
                recipient,_=role(cur,job["school_id"],job["recipient_id"])
                if recipient!=job["role_kind"] or recipient not in AUDIENCES[job["audience"]]:
                    fail(403,"broadcast_recipient_changed")
                if job["category"]=="all_clear" and (not extensions_enabled() or sender not in COMMAND_ROLES):
                    fail(403,"broadcast_all_clear_forbidden")
                if job["class_label"] is not None and job["category"]!="all_clear":
                    if not extensions_enabled() or sender not in COMMAND_ROLES:fail(403,"broadcast_classroom_forbidden")
                    if recipient=="student":
                        cur.execute("""SELECT 1 FROM verifyd_safety_comms_student_groups
                            WHERE school_id=%s AND student_id=%s AND grade_label=%s AND class_label=%s""",
                            (job["school_id"],job["recipient_id"],job["grade_label"],job["class_label"]))
                        if not cur.fetchone():fail(403,"broadcast_classroom_membership_changed")
            except HTTPException:
                cur.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at=NOW() WHERE alert_id=%s AND recipient_id=%s",
                    (job["alert_id"],job["recipient_id"]))
                return 0
            cur.execute("""SELECT 1 FROM verifyd_safety_broadcasts a JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=a.alert_id
                WHERE a.alert_id=%s AND r.recipient_id=%s AND a.closed_at IS NULL
                AND a.created_at>NOW()-INTERVAL '10 minutes' AND (%s OR r.acknowledged_at IS NULL) AND r.revoked_at IS NULL""",
                (job["alert_id"],job["recipient_id"],bool(job.get("backup"))))
            if not cur.fetchone():return 0
            if job.get("enhanced"):
                if not attention_enabled(job["school_id"],job["category"]):return 0
                cur.execute("""SELECT 1 FROM verifyd_safety_broadcasts WHERE alert_id=%s
                    AND attention_repeat AND closed_at IS NULL AND created_at>NOW()-INTERVAL '6 minutes'""",(job["alert_id"],))
                if not cur.fetchone():return 0
            if job.get("backup"):
                if not extensions_enabled():return 0
                cur.execute("""SELECT 1 FROM """+BROADCAST_POLICY_SQL+""" p
                    JOIN verifyd_safety_broadcasts a ON a.school_id=p.school_id
                    WHERE %s=ANY(p.backup_responder_ids) AND p.school_id=%s AND p.enabled
                    AND a.alert_id=%s AND
                    ((p.requires_coordinator AND NOT """+VALID_COORDINATOR_SQL+""")
                    OR (NOT p.requires_coordinator AND NOT EXISTS(SELECT 1 FROM verifyd_safety_broadcast_recipients r
                        WHERE r.alert_id=a.alert_id AND r.role_kind IN ('admin','response','staff')
                        AND r.revoked_at IS NULL AND r.acknowledged_at IS NOT NULL)))""",
                    (job["recipient_id"],job["school_id"],job["alert_id"]))
                if not cur.fetchone() or recipient not in COMMAND_ROLES:return 0
        # Existing high-urgency notification type; details fetched only after authentication.
        stage="notify"
        result=notify_identity_push(job["recipient_id"],notification_type="school_safety_principal_alert",
            title=("VeriFYD Safety — DISTRICT DRILL" if district_test else "VeriFYD Safety — ALL-CLEAR" if job["category"]=="all_clear" else
                "VeriFYD Safety — designated backup response required" if job.get("backup") else
                "VeriFYD Safety — school emergency broadcast"),
            body=("District drill. Open VeriFYD Safety for the exercise instructions and acknowledge." if district_test else "Open VeriFYD Safety for the authorized all-clear and acknowledge." if job["category"]=="all_clear" else
                "Designated backup response requested. Open VeriFYD Safety and follow school response procedures." if job.get("backup") else
                "Open VeriFYD Safety for school emergency instructions and acknowledge."),
            url="/Safety/student" if job["role_kind"]=="student" else "/Safety",tag="verifyd-broadcast-"+(job["parent_alert_id"] or job["alert_id"]),
            data={"safety_notice":"all_clear" if job["category"]=="all_clear" else "backup" if job.get("backup") else "broadcast", "district_drill":district_test},
            ttl=30 if job.get("enhanced") and job.get("attempts",0)>1 else 120,
            **({"student_school_id":job["school_id"]} if job["role_kind"]=="student" else {}))
        if int(result.get("sent") or 0)>0:
            stage="record"
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_safety_broadcast_recipients
                    SET provider_accepted_at=COALESCE(provider_accepted_at,NOW()),
                    backup_provider_accepted_at=CASE WHEN %s THEN COALESCE(backup_provider_accepted_at,NOW()) ELSE backup_provider_accepted_at END
                    WHERE alert_id=%s AND recipient_id=%s""",
                    (bool(job.get("backup")),job["alert_id"],job["recipient_id"]))
            return 1
    except Exception as exc:
        # Claimed retry remains durable. Never log job data or exception messages.
        log.warning("School broadcast delivery failed stage=%s error=%s",stage,type(exc).__name__)
        return 0
    return 0

def queue_backups(cur,alert_id=None):
    # Reuse the district's configured accepted backup team; broadcast deadline
    # capped at five minutes so it remains within the ten-minute delivery window.
    cur.execute("""SELECT a.alert_id,a.school_id FROM verifyd_safety_broadcasts a
        JOIN """+BROADCAST_POLICY_SQL+""" p ON p.school_id=a.school_id
        WHERE a.closed_at IS NULL AND a.category<>'all_clear' AND a.backup_escalated_at IS NULL
          AND p.enabled AND cardinality(p.backup_responder_ids)>0
          AND a.created_at>NOW()-INTERVAL '10 minutes'
          AND a.created_at<=NOW()-LEAST(p.delay_seconds,300)*INTERVAL '1 second'
          AND (%s::text IS NULL OR a.alert_id=%s)
          AND ((p.requires_coordinator AND NOT """+VALID_COORDINATOR_SQL+""")
            OR (NOT p.requires_coordinator AND NOT EXISTS(SELECT 1 FROM verifyd_safety_broadcast_recipients r
                WHERE r.alert_id=a.alert_id AND r.role_kind IN ('admin','response','staff')
                AND r.revoked_at IS NULL AND r.acknowledged_at IS NOT NULL)))
        ORDER BY a.created_at LIMIT 20 FOR UPDATE OF a SKIP LOCKED""",(alert_id,alert_id))
    for item in cur.fetchall():
        if not gate(cur,item["school_id"]):continue
        cur.execute("""UPDATE verifyd_safety_broadcast_recipients r SET backup_queued_at=NOW()
            FROM """+BROADCAST_POLICY_SQL+""" p
            JOIN verifyd_safety_training_members m ON m.school_id=p.school_id
                AND m.identity_id=ANY(p.backup_responder_ids) AND m.role='responder'
            JOIN verifyd_identities i ON i.id=m.identity_id AND i.status='active' AND i.email_verified
            WHERE p.school_id=%s AND p.enabled AND r.alert_id=%s AND r.recipient_id=m.identity_id
                AND (m.response_accepted_at IS NOT NULL OR EXISTS(SELECT 1 FROM verifyd_safety_school_admin_delegations d
                    WHERE d.school_id=m.school_id AND d.identity_id=m.identity_id AND d.accepted_at IS NOT NULL AND d.revoked_at IS NULL))
                AND r.role_kind IN ('admin','response') AND r.revoked_at IS NULL AND (p.requires_coordinator OR r.acknowledged_at IS NULL) AND r.backup_queued_at IS NULL""",
            (item["school_id"],item["alert_id"]))
        if cur.rowcount:
            cur.execute("UPDATE verifyd_safety_broadcasts SET backup_escalated_at=NOW() WHERE alert_id=%s",(item["alert_id"],))

def dispatch_pending(alert_id=None,limit=100):
    if not enabled():return {"jobs":0,"provider_accepted":0}
    schema()
    with get_db() as conn:
        cur=conn.cursor()
        backups=[]
        if extensions_enabled():
            queue_backups(cur,alert_id)
            cur.execute("""WITH picked AS (
                SELECT r.alert_id,r.recipient_id FROM verifyd_safety_broadcast_recipients r
                JOIN verifyd_safety_broadcasts a ON a.alert_id=r.alert_id
                WHERE a.closed_at IS NULL AND a.created_at>NOW()-INTERVAL '10 minutes'
                  AND r.backup_queued_at IS NOT NULL AND r.backup_claimed_at IS NULL
                  AND r.revoked_at IS NULL
                  AND (%s::text IS NULL OR a.alert_id=%s)
                ORDER BY r.backup_queued_at LIMIT 20 FOR UPDATE OF r SKIP LOCKED
            ) UPDATE verifyd_safety_broadcast_recipients r SET backup_claimed_at=NOW(),
                next_attempt_at=GREATEST(r.next_attempt_at,NOW()+INTERVAL '60 seconds')
                FROM picked p,verifyd_safety_broadcasts a WHERE r.alert_id=p.alert_id AND r.recipient_id=p.recipient_id
                AND a.alert_id=r.alert_id RETURNING r.alert_id,r.recipient_id,r.role_kind,a.school_id,a.sender_id,a.audience,
                a.category,a.grade_label,a.class_label,a.parent_alert_id,a.district_origin_id,TRUE AS backup""",(alert_id,alert_id))
            backups=[dict(x) for x in cur.fetchall()]
        # First delivery prioritized. Legacy retry behavior remains unchanged.
        # Newly authorized pilot alerts may repeat for every assigned role,
        # including supervised students and guardians, even after provider acceptance.
        cur.execute("""WITH picked AS (
            SELECT r.alert_id,r.recipient_id,
                (a.attention_repeat AND a.school_id=ANY(cfg.schools)
                 AND a.category IN ('lockdown','fire','shelter','medical','other')
                 AND a.district_origin_id IS NULL) AS enhanced
            FROM verifyd_safety_broadcast_recipients r
            JOIN verifyd_safety_broadcasts a ON a.alert_id=r.alert_id
            CROSS JOIN (SELECT %s::text[] AS schools) cfg
            WHERE a.closed_at IS NULL AND a.created_at>NOW()-INTERVAL '10 minutes'
              AND r.acknowledged_at IS NULL AND r.revoked_at IS NULL
              AND r.next_attempt_at<=NOW()
              AND CASE WHEN a.attention_repeat AND a.school_id=ANY(cfg.schools) THEN
                  a.category IN ('lockdown','fire','shelter','medical','other')
                  AND a.district_origin_id IS NULL AND r.attempts<8 AND a.created_at>NOW()-INTERVAL '6 minutes'
                ELSE r.attempts<4 AND (r.provider_accepted_at IS NULL OR
                  (NOT a.attention_repeat AND r.role_kind IN ('admin','response','staff') AND a.category<>'all_clear'))
              END
              AND (%s::text IS NULL OR a.alert_id=%s)
            ORDER BY (r.attempts<>0),r.next_attempt_at LIMIT %s FOR UPDATE OF r SKIP LOCKED
        ) UPDATE verifyd_safety_broadcast_recipients r SET attempts=r.attempts+1,
            next_attempt_at=NOW()+CASE WHEN p.enhanced THEN
                CASE WHEN r.attempts<2 THEN INTERVAL '15 seconds'
                     WHEN r.attempts=2 THEN INTERVAL '30 seconds' ELSE INTERVAL '60 seconds' END
                WHEN r.attempts=2 THEN INTERVAL '180 seconds' ELSE INTERVAL '60 seconds' END
            FROM picked p,verifyd_safety_broadcasts a WHERE r.alert_id=p.alert_id AND r.recipient_id=p.recipient_id
              AND a.alert_id=r.alert_id RETURNING r.alert_id,r.recipient_id,r.role_kind,a.school_id,a.sender_id,a.audience,
            a.category,a.grade_label,a.class_label,a.parent_alert_id,a.district_origin_id,p.enhanced,r.attempts""",
            (attention_schools(),alert_id,alert_id,max(1,min(100,int(limit)))))
        jobs=backups+[dict(x) for x in cur.fetchall()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        delivered=sum(pool.map(_deliver,jobs))
    if jobs or alert_id:
        log.info("School broadcast dispatch source=%s jobs=%d recipients_with_provider_acceptance=%d",
                 "immediate" if alert_id else "scheduler",len(jobs),delivered)
    return {"jobs":len(jobs),"provider_accepted":delivered}


# Independent, default-off district emergency routing. Initial activation is
# restricted to explicitly allowlisted synthetic Test School records.
def district_broadcast_enabled():
    return enabled() and os.getenv("VERIFYD_SAFETY_TEST_DISTRICT_BROADCASTS_ENABLED")=="1"


def district_leader(cur,district_id,aid):
    cur.execute("""SELECT 1 FROM verifyd_safety_district_members m
        JOIN verifyd_safety_districts d USING(district_id)
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE m.district_id=%s AND m.identity_id=%s AND m.role IN ('superintendent','deputy')
        AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL AND m.accepted_at IS NOT NULL
        AND m.revoked_at IS NULL AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL
        AND d.revoked_at IS NULL AND i.status='active' AND i.email_verified""",(district_id,aid))
    return bool(cur.fetchone())


def district_school_ready(cur,school_id):
    from trust_voice_school_comms_extensions_policy import enabled as extension_enabled
    allowlist={s.strip() for s in os.getenv("VERIFYD_SAFETY_TEST_DISTRICT_BROADCAST_SCHOOL_IDS","").split(",") if s.strip()}
    if not district_broadcast_enabled() or school_id not in allowlist or not extension_enabled(school_id,"district_connect"):
        return False
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school_id,))
    row=cur.fetchone()
    return bool(row and row["school_name"].strip().casefold()=="test school"
        and _school_accepted(cur,school_id) and gate(cur,school_id))


def district_broadcast_scope(cur,district_id,school_id,aid):
    from trust_voice_school_district_store import dashboard_schools
    if not district_leader(cur,district_id,aid) or school_id not in dashboard_schools(cur,district_id,aid):
        fail(403,"district_broadcast_scope_forbidden")
    if not district_school_ready(cur,school_id):
        fail(409,"district_broadcast_school_not_ready")


def district_broadcast_actor(authorization):
    from trust_voice_school_district_dashboard import dashboard_enabled
    from trust_voice_school_district_store import ensure_schema
    if not dashboard_enabled():
        fail(404,"not_found")
    aid=str(_actor(authorization)["id"])
    schema()
    ensure_schema()
    return aid


@router.get("/districts/{district_id}/broadcasts")
def district_broadcast_read(district_id:str,authorization:Optional[str]=Header(default=None)):
    from trust_voice_school_district_store import dashboard_schools
    aid=district_broadcast_actor(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        if not district_leader(cur,district_id,aid):
            fail(403,"district_leadership_required")
        schools=[]
        for sid in dashboard_schools(cur,district_id,aid):
            cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(sid,))
            row=cur.fetchone()
            if row:
                schools.append({"school_id":sid,"school_name":row["school_name"],"send_enabled":district_school_ready(cur,sid)})
        # Report recorded active broadcasts, not actual emergency conditions.
        # A synthetic school's records are never represented as live incidents.
        from trust_voice_school_comms_extensions_policy import enabled as extension_enabled
        for school in schools:
            sid=school["school_id"]
            school["emergency_status_available"]=bool(extension_enabled(sid,"district_connect")
                and _school_accepted(cur,sid))
            school["broadcast_routing_ready"]=bool(school["emergency_status_available"] and gate(cur,sid))
            school["active_broadcasts"]=None
            school["test_only"]=school["school_name"].strip().casefold()=="test school"
            if school["emergency_status_available"]:
                cur.execute("""SELECT count(*) AS active FROM verifyd_safety_broadcasts
                    WHERE school_id=%s AND closed_at IS NULL AND category<>'all_clear'""",(sid,))
                school["active_broadcasts"]=int(cur.fetchone()["active"])
        ids=[s["school_id"] for s in schools]
        cur.execute("""SELECT a.alert_id,a.school_id,a.audience,a.category,a.created_at,a.closed_at,a.district_closure_reason AS closure_reason,
            count(r.recipient_id) AS recipients,count(r.provider_accepted_at) AS provider_accepted,
            count(r.acknowledged_at) AS acknowledged,count(r.revoked_at) AS revoked
            FROM verifyd_safety_broadcasts a LEFT JOIN verifyd_safety_broadcast_recipients r USING(alert_id)
            WHERE a.district_origin_id=%s AND a.sender_id=%s AND a.school_id=ANY(%s)
            AND (a.closed_at IS NULL OR a.closed_at>NOW()-interval '24 hours')
            GROUP BY a.alert_id ORDER BY a.created_at DESC LIMIT 50""",(district_id,aid,ids))
        alerts=[dict(row) for row in cur.fetchall()]
        closeable={x["school_id"] for x in schools if x["test_only"] and x["emergency_status_available"]}
        for row in alerts:
            row["can_close"]=row["closed_at"] is None and row["category"]!="all_clear" and row["school_id"] in closeable
    return {"ok":True,"schools":schools,"audiences":list(AUDIENCES),"alerts":alerts,
        "send_enabled":district_broadcast_enabled() and any(s["send_enabled"] for s in schools),
        "test_only":True,"automatic_911_dispatch":False}


class DistrictSend(BaseModel,extra="forbid"):
    client_id:uuid.UUID
    school_ids:list[str]=Field(min_length=1,max_length=50)
    all_schools:bool=False
    audience:Literal["students","staff","guardians","everyone"]="students"
    category:Literal["lockdown","fire","shelter","medical","assembly","reunification","transport","other"]
    instructions:str=Field(default="",max_length=400)
    hold_confirmed:Literal[True]
    confirmed_test_scope:Literal[True]


def district_recipients(cur,sid,aid,audience):
    recipients=roster(cur,sid,aid,audience)
    if not recipients:
        fail(409,"broadcast_no_recipients")
    required={"students":{"student"},"guardians":{"guardian"},"everyone":{"student","guardian"},"staff":set()}[audience]
    if not required.issubset({x["kind"] for x in recipients}):
        fail(409,"broadcast_selected_audience_unavailable")
    if len(recipients)>5000:
        fail(409,"broadcast_capacity_exceeded")
    return recipients


@router.post("/districts/{district_id}/broadcasts")
def district_broadcast_send(district_id:str,payload:DistrictSend,background_tasks:BackgroundTasks,
                            authorization:Optional[str]=Header(default=None)):
    from trust_voice_school_district_store import dashboard_schools
    aid=district_broadcast_actor(authorization)
    if not district_broadcast_enabled():
        fail(503,"district_broadcast_disabled")
    instructions=payload.instructions.strip()
    if payload.category=="other" and not instructions:
        fail(422,"broadcast_instructions_required")
    schools=sorted(set(payload.school_ids))
    if len(schools)!=len(payload.school_ids) or any(not s or len(s)>128 for s in schools):
        fail(422,"invalid_school_selection")
    created=[]
    with get_db() as conn:
        cur=conn.cursor()
        if not district_leader(cur,district_id,aid):
            fail(403,"district_leadership_required")
        authorized=set(dashboard_schools(cur,district_id,aid))
        if not set(schools).issubset(authorized) or (payload.all_schools and set(schools)!=authorized):
            fail(409,"district_school_selection_changed")
        # Lock in canonical order; the whole batch commits or rolls back.
        for sid in schools:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("broadcast:"+sid,))
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_broadcast:"+district_id+":"+aid,))
        for sid in schools:
            district_broadcast_scope(cur,district_id,sid,aid)
        cur.execute("""SELECT alert_id,school_id,audience,category,instructions
            FROM verifyd_safety_broadcasts WHERE district_origin_id=%s AND sender_id=%s AND client_id=%s
            ORDER BY school_id""",(district_id,aid,str(payload.client_id)))
        old=cur.fetchall()
        if old:
            if [r["school_id"] for r in old]!=schools or any((r["audience"],r["category"],r["instructions"])!=(payload.audience,payload.category,instructions) for r in old):
                fail(409,"broadcast_id_conflict")
            return {"ok":True,"server_recorded":True,"duplicate":True,"alerts":[{"school_id":r["school_id"],"alert_id":r["alert_id"]} for r in old],"device_delivery_confirmed":False,"test_only":True}
        snapshots={sid:district_recipients(cur,sid,aid,payload.audience) for sid in schools}
        for sid in schools:
            alert="ssbc_"+uuid.uuid4().hex
            recipients=snapshots[sid]
            cur.execute("""INSERT INTO verifyd_safety_broadcasts
                (alert_id,school_id,sender_id,client_id,audience,category,instructions,district_origin_id)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s)""",(alert,sid,aid,str(payload.client_id),payload.audience,payload.category,instructions,district_id))
            cur.execute("""INSERT INTO verifyd_safety_broadcast_recipients(alert_id,recipient_id,role_kind)
                SELECT %s,q.identity_id,q.kind FROM unnest(%s::text[],%s::text[]) AS q(identity_id,kind)""",
                (alert,[x["identity_id"] for x in recipients],[x["kind"] for x in recipients]))
            _audit(cur,sid,aid,"district_broadcast_created",alert)
            created.append({"school_id":sid,"alert_id":alert,"recipient_count":len(recipients)})
    for alert in created:
        background_tasks.add_task(dispatch_pending,alert["alert_id"])
    return {"ok":True,"server_recorded":True,"duplicate":False,"alerts":created,
        "device_delivery_confirmed":False,"test_only":True}


class DistrictClose(BaseModel,extra="forbid"):
    confirmed:Literal[True]
    hold_confirmed:Literal[True]
    closure_reason:str=Field(min_length=1,max_length=400)


@router.post("/districts/{district_id}/broadcasts/{alert_id}/close")
def district_broadcast_close(district_id:str,alert_id:str,payload:DistrictClose,
                             authorization:Optional[str]=Header(default=None)):
    """Close only the caller's district exercise record; never issue an all-clear."""
    from trust_voice_school_district_store import dashboard_schools
    from trust_voice_school_comms_extensions_policy import enabled as extension_enabled
    aid=district_broadcast_actor(authorization)
    reason=payload.closure_reason.strip()
    if not reason:
        fail(422,"district_closure_reason_required")
    with get_db() as conn:
        cur=conn.cursor()
        if not district_leader(cur,district_id,aid):
            fail(403,"district_leadership_required")
        cur.execute("""SELECT a.school_id FROM verifyd_safety_broadcasts a
            WHERE a.alert_id=%s AND a.district_origin_id=%s AND a.sender_id=%s
            AND a.category<>'all_clear'""",(alert_id,district_id,aid))
        target=cur.fetchone()
        if not target:
            fail(404,"district_broadcast_not_found")
        sid=target["school_id"]
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("broadcast:"+sid,))
        if not district_leader(cur,district_id,aid) or sid not in dashboard_schools(cur,district_id,aid):
            fail(403,"district_broadcast_scope_forbidden")
        cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(sid,))
        school=cur.fetchone()
        if not school or school["school_name"].strip().casefold()!="test school" or not extension_enabled(sid,"district_connect") or not _school_accepted(cur,sid):
            fail(403,"current_test_school_connection_required")
        # Closure remains possible if the send feature or push routing is disabled.
        # Never close another sender's or a school's own alert.
        cur.execute("""SELECT closed_at,district_closure_reason FROM verifyd_safety_broadcasts
            WHERE alert_id=%s AND school_id=%s AND district_origin_id=%s AND sender_id=%s
            AND category<>'all_clear' FOR UPDATE""",(alert_id,sid,district_id,aid))
        row=cur.fetchone()
        if not row:
            fail(404,"district_broadcast_not_found")
        if row["closed_at"] is None:
            cur.execute("""UPDATE verifyd_safety_broadcasts SET closed_at=NOW(),closed_by=%s,district_closure_reason=%s
                WHERE alert_id=%s RETURNING closed_at""",(aid,reason,alert_id))
            closed_at=cur.fetchone()["closed_at"]
            _audit(cur,sid,aid,"district_broadcast_closed_not_all_clear",alert_id)
        else:
            closed_at=row["closed_at"]
            # Preserve the original closure, including historical null reasons.
            if row["district_closure_reason"] is not None and row["district_closure_reason"]!=reason:
                fail(409,"district_closure_reason_conflict")
            reason=row["district_closure_reason"]
    return {"ok":True,"closed":True,"alert_id":alert_id,"closed_at":closed_at,
        "closure_reason":reason,"all_clear_broadcast":False,"test_only":True}


# School-scoped foreground/web distress sound preference only.
# Never use this setting in APNs/FCM, lock-screen, all-clear, drill or dispatch paths.
_DISTRESS_SOUNDS = (
    ("original", "Current distress alert (default)"),
    ("double_pulse", "Double pulse"),
    ("rising_sweep", "Rising sweep"),
    ("triple_pulse", "Triple pulse"),
    ("alternating_tone", "Alternating tone"),
)
_DISTRESS_SOUND_IDS = frozenset(key for key, _ in _DISTRESS_SOUNDS)
_distress_sound_ready = False
_distress_sound_lock = threading.Lock()


def _distress_sound_schema():
    """Independent, additive preference storage; never alter live alert tables."""
    global _distress_sound_ready
    if _distress_sound_ready:
        return
    with _distress_sound_lock:
        if _distress_sound_ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety_distress_sound_settings_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_distress_sound_settings(
                school_id TEXT PRIMARY KEY REFERENCES verifyd_safety_training_schools(school_id),
                sound_id TEXT NOT NULL DEFAULT 'original'
                    CHECK(sound_id IN ('original','double_pulse','rising_sweep','triple_pulse','alternating_tone')),
                updated_by TEXT NOT NULL REFERENCES verifyd_identities(id),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")
        _distress_sound_ready = True


class DistressSoundPreference(BaseModel):
    sound_id: Literal["original", "double_pulse", "rising_sweep", "triple_pulse", "alternating_tone"]

    class Config:
        extra = "forbid"


def _distress_sound_response(sound_id, principal):
    return {
        "sound_id": sound_id if sound_id in _DISTRESS_SOUND_IDS else "original",
        "choices": [{"id": key, "label": label} for key, label in _DISTRESS_SOUNDS],
        "can_change": bool(principal),
        "scope": "foreground_web_only",
    }


@router.get("/schools/{school_id}/distress-sound")
def get_distress_sound(school_id: str, authorization: Optional[str] = Header(default=None)):
    aid = str(_actor(authorization)["id"])
    schema()
    _distress_sound_schema()
    with get_db() as conn:
        cur = conn.cursor()
        _, principal = role(cur, school_id, aid)
        cur.execute("SELECT sound_id FROM verifyd_safety_distress_sound_settings WHERE school_id=%s",
                    (school_id,))
        saved = (cur.fetchone() or {}).get("sound_id")
    return _distress_sound_response(saved, principal)


@router.put("/schools/{school_id}/distress-sound")
def set_distress_sound(school_id: str, payload: DistressSoundPreference,
                       authorization: Optional[str] = Header(default=None)):
    aid = str(_actor(authorization)["id"])
    schema()
    _distress_sound_schema()
    with get_db() as conn:
        cur = conn.cursor()
        _, principal = role(cur, school_id, aid)
        if not principal:
            fail(403, "distress_sound_principal_required")
        cur.execute("""INSERT INTO verifyd_safety_distress_sound_settings(school_id,sound_id,updated_by)
            VALUES(%s,%s,%s)
            ON CONFLICT(school_id) DO UPDATE SET sound_id=EXCLUDED.sound_id,
                updated_by=EXCLUDED.updated_by,updated_at=NOW()""",
                    (school_id, payload.sound_id, aid))
        _audit(cur, school_id, aid, "school_distress_sound_preference_saved", school_id)
    return _distress_sound_response(payload.sound_id, True)

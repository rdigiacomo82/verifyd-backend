"""Private Therapy calendars and non-emergency Safety scheduling.
Opt-in separately; no real alerts, outbound email, clinical details in push, or new hosting.
"""
from __future__ import annotations

import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from database import get_db
from trust_voice_messages import _identity_from_bearer
from trust_voice_blocking import identities_blocked

router = APIRouter(prefix="/trust-voice/calendar", tags=["Therapy and Safety calendars"])
log = logging.getLogger(__name__)
_FLAGS = {"therapy": "VERIFYD_THERAPY_CALENDAR_ENABLED", "safety": "VERIFYD_SAFETY_CALENDAR_ENABLED"}
AUDIENCES = {
    "students": ("student",),
    "students_guardians": ("student", "guardian"),
    "guardians": ("guardian",),
    "staff": ("staff", "response"),
    "administrators": ("admin",),
    "everyone": ("student", "guardian", "staff", "response", "admin"),
}
_LOCK = threading.Lock()
_READY = False


def _flag(name):
    return os.getenv(name, "0").lower().strip() in {"1", "true", "yes", "on"}


def pilot_enabled(product):
    return _flag(f"VERIFYD_{product.upper()}_CALENDAR_PILOT_ENABLED")


def enabled(product):
    return _flag(_FLAGS[product]) or pilot_enabled(product)


def _pilot_set(product, suffix):
    # Exact internal identifiers only; no handle/name matching and no wildcard.
    return {x.strip() for x in os.getenv(f"VERIFYD_{product.upper()}_CALENDAR_PILOT_{suffix}", "").split(",") if x.strip()}


def _pilot_allows(product, uid, *, school=None, program=None):
    if not pilot_enabled(product):
        return True
    if str(uid) not in _pilot_set(product, "IDENTITIES"):
        return False
    if school is not None and str(school) not in _pilot_set(product, "SCHOOLS"):
        return False
    if program is not None and str(program) not in _pilot_set(product, "PROGRAMS"):
        return False
    return True


def _pilot_actor(product, uid, *, school=None, program=None):
    if not _pilot_allows(product, uid, school=school, program=program):
        fail(404, "calendar_unavailable")


def _pilot_recipients(product, identities, *, school=None, program=None):
    if not all(_pilot_allows(product, uid, school=school, program=program) for uid in identities):
        fail(409, "calendar_pilot_audience_unavailable")


def _pilot_job_sql(alias="", *, recipient=False):
    # Filter the worker in SQL so unapproved due jobs do not starve pilot jobs.
    prefix = alias + "." if alias else ""
    clauses, params = [], []
    for product, kinds in (("therapy", ("appointment", "assignment")), ("safety", ("school_notice", "school_test"))):
        if not pilot_enabled(product):
            continue
        part = [f"{prefix}owner_id=ANY(%s)"]
        values = [list(_pilot_set(product, "IDENTITIES"))]
        if product == "therapy":
            part.append(f"({prefix}kind<>'assignment' OR {prefix}program_id=ANY(%s))")
            values.append(list(_pilot_set(product, "PROGRAMS")))
        else:
            part.append(f"{prefix}school_id=ANY(%s)")
            values.append(list(_pilot_set(product, "SCHOOLS")))
        if recipient:
            part.append("n.recipient_id=ANY(%s)")
            values.append(list(_pilot_set(product, "IDENTITIES")))
        clauses.append(f"({prefix}kind<>ALL(%s) OR (" + " AND ".join(part) + "))")
        params.extend([list(kinds), *values])
    return (" AND " + " AND ".join(clauses) if clauses else ""), params


def _pilot_job_allowed(job):
    product = "therapy" if job["kind"] in ("appointment", "assignment") else "safety"
    return _pilot_allows(product, job["owner_id"], school=job.get("school_id"), program=job.get("program_id"))


def fail(code, reason):
    raise HTTPException(code, detail={"error": reason})


def require(product):
    if not enabled(product):
        fail(404, "calendar_unavailable")


def now():
    return datetime.now(timezone.utc)


def future(value, *, at=None):
    if value.tzinfo is None or value.utcoffset() is None:
        fail(422, "calendar_timezone_required")
    value = value.astimezone(timezone.utc)
    at = at or now()
    if value <= at or value > at + timedelta(days=366):
        fail(422, "calendar_future_date_required")
    return value


def clean(value):
    value = value.strip()
    if not value:
        fail(422, "calendar_text_required")
    return value


def identity(authorization):
    a = _identity_from_bearer(authorization)
    if a.get("status") != "active":
        fail(401, "session_required")
    return str(a["id"])


def schema():
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_product_calendars_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_calendar_jobs(
                job_id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('appointment','assignment','school_notice','school_test')),
                owner_id TEXT NOT NULL, school_id TEXT, program_id TEXT, task_id TEXT,
                title TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '', audience TEXT,
                start_at TIMESTAMPTZ NOT NULL, run_at TIMESTAMPTZ NOT NULL, reminder_minutes INTEGER,
                state TEXT NOT NULL DEFAULT 'scheduled' CHECK(state IN ('scheduled','released','cancelled','blocked','expired')),
                reason TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), resolved_at TIMESTAMPTZ)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_product_calendar_due
                ON verifyd_calendar_jobs(run_at) WHERE state='scheduled'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_product_calendar_owner
                ON verifyd_calendar_jobs(owner_id,start_at)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_product_calendar_school
                ON verifyd_calendar_jobs(school_id,start_at) WHERE school_id IS NOT NULL""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_calendar_targets(
                job_id TEXT NOT NULL REFERENCES verifyd_calendar_jobs(job_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL, role_kind TEXT NOT NULL,
                PRIMARY KEY(job_id,recipient_id,role_kind))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_calendar_notices(
                notice_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES verifyd_calendar_jobs(job_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL, role_kind TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), read_at TIMESTAMPTZ,
                push_state TEXT NOT NULL DEFAULT 'pending' CHECK(push_state IN
                    ('pending','claimed','accepted','unavailable','uncertain','revoked')),
                claimed_at TIMESTAMPTZ, provider_count INT NOT NULL DEFAULT 0,
                UNIQUE(job_id,recipient_id))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_product_calendar_push
                ON verifyd_calendar_notices(created_at) WHERE push_state='pending'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_product_calendar_inbox
                ON verifyd_calendar_notices(recipient_id,created_at DESC)""")
        _READY = True


def prepare(product, *, assignments=False):
    require(product)
    if product == "safety":
        from trust_voice_school_broadcasts import schema as school_schema
        school_schema()
    if assignments:
        from trust_voice_therapy_practice import _require, _schema
        _require()
        _schema()
    schema()


class Appointment(BaseModel, extra="forbid"):
    request_id: uuid.UUID
    title: str = Field(min_length=1, max_length=160)
    start_at: datetime
    reminder_minutes: Literal[0,5,15,30,60,120,1440] = 15


class AssignmentSchedule(BaseModel, extra="forbid"):
    program_id: str = Field(min_length=1,max_length=100)
    release_at: datetime


class SchoolEvent(BaseModel, extra="forbid"):
    request_id: uuid.UUID
    kind: Literal["school_notice","school_test"]
    audience: Literal["students","students_guardians","guardians","staff","administrators","everyone"]
    title: str = Field(min_length=1,max_length=160)
    body: str = Field(min_length=1,max_length=1500)
    start_at: datetime
    confirmed: Literal[True]


def _insert_job(cur, fields):
    """Idempotent by user request, with explicit conflict on changed payload."""
    cur.execute("""INSERT INTO verifyd_calendar_jobs
        (job_id,kind,owner_id,school_id,program_id,task_id,title,body,audience,start_at,run_at,reminder_minutes)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(job_id) DO NOTHING RETURNING job_id""", fields)
    if cur.fetchone():
        return True
    cur.execute("""SELECT job_id,kind,owner_id,school_id,program_id,task_id,title,body,audience,start_at,run_at,reminder_minutes
        FROM verifyd_calendar_jobs WHERE job_id=%s""", (fields[0],))
    row = cur.fetchone()
    if not row or tuple(row.values()) != tuple(fields):
        fail(409, "calendar_id_conflict")
    return False


def _job_view(cur, job_id):
    cur.execute("""SELECT j.job_id,j.kind,j.title,j.body,j.audience,j.start_at,j.run_at,j.reminder_minutes,
      j.state,j.reason,j.program_id,j.task_id,j.school_id,
      (SELECT count(*) FROM verifyd_calendar_targets x WHERE x.job_id=j.job_id)::int AS planned_recipients,
      (SELECT count(*) FROM verifyd_calendar_notices n WHERE n.job_id=j.job_id)::int AS notice_count,
      (SELECT count(*) FROM verifyd_calendar_notices n WHERE n.job_id=j.job_id AND n.push_state='accepted')::int AS provider_accepted,
      (SELECT count(*) FROM verifyd_calendar_notices n WHERE n.job_id=j.job_id AND n.read_at IS NOT NULL)::int AS read_count
      FROM verifyd_calendar_jobs j WHERE j.job_id=%s""", (job_id,))
    return dict(cur.fetchone())


def _therapy_user(authorization):
    require("therapy")
    uid = identity(authorization)
    _pilot_actor("therapy", uid)
    return uid


@router.get("/therapy/appointments")
def list_appointments(authorization: Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT job_id,title,start_at,run_at,reminder_minutes,state,reason
            FROM verifyd_calendar_jobs WHERE owner_id=%s AND kind='appointment'
            AND start_at>NOW()-INTERVAL '90 days' ORDER BY start_at LIMIT 500""",(uid,))
        return {"events":[dict(r) for r in cur.fetchall()]}


@router.post("/therapy/appointments")
def add_appointment(payload: Appointment, authorization: Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy")
    start = future(payload.start_at)
    run = start - timedelta(minutes=payload.reminder_minutes)
    if run <= now():
        fail(422, "calendar_reminder_must_be_future")
    jid = "appointment_" + payload.request_id.hex
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("calendar-owner:"+uid,))
        cur.execute("SELECT count(*) AS n FROM verifyd_calendar_jobs WHERE owner_id=%s AND kind='appointment' AND state='scheduled'",(uid,))
        if cur.fetchone()["n"] >= 200:
            fail(429,"calendar_limit")
        _insert_job(cur,(jid,"appointment",uid,None,None,None,clean(payload.title),"",None,start,run,payload.reminder_minutes))
        return _job_view(cur,jid)



@router.put("/therapy/appointments/{job_id}")
def edit_appointment(job_id: str,payload: Appointment,authorization:Optional[str]=Header(None)):
    uid=_therapy_user(authorization); prepare("therapy")
    if job_id!="appointment_"+payload.request_id.hex: fail(409,"calendar_id_conflict")
    start=future(payload.start_at); run=start-timedelta(minutes=payload.reminder_minutes)
    if run<=now(): fail(422,"calendar_reminder_must_be_future")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_calendar_jobs SET title=%s,start_at=%s,run_at=%s,reminder_minutes=%s
          WHERE job_id=%s AND kind='appointment' AND owner_id=%s AND state='scheduled' RETURNING job_id""",
          (clean(payload.title),start,run,payload.reminder_minutes,job_id,uid))
        if not cur.fetchone(): fail(409,"calendar_not_pending")
        return _job_view(cur,job_id)

@router.delete("/therapy/appointments/{job_id}")
def cancel_appointment(job_id: str, authorization: Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_calendar_jobs SET state='cancelled',resolved_at=NOW()
          WHERE job_id=%s AND owner_id=%s AND kind='appointment' AND state IN ('scheduled','released') AND start_at>NOW() RETURNING job_id""",(job_id,uid))
        if not cur.fetchone(): fail(409,"calendar_not_pending")
        return {"cancelled":True}


def _professional_owner(cur, program, uid):
    from trust_voice_therapy_practice import _owner, _professional
    _pilot_actor("therapy", uid, program=program)
    _professional(uid)
    rec = _owner(cur,program,uid)
    if rec.get("organizer_role") is not None:
        fail(403,"calendar_therapist_only")


@router.get("/therapy/assignments")
def list_assignments(authorization:Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy",assignments=True)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT job_id,program_id,task_id,title,start_at,state,reason
            FROM verifyd_calendar_jobs WHERE owner_id=%s AND kind='assignment'
            ORDER BY start_at LIMIT 500""",(uid,))
        candidates = [dict(r) for r in cur.fetchall()]
        result = []
        for r in candidates:
            try:
                _professional_owner(cur,r["program_id"],uid)
                result.append(r)
            except HTTPException:
                continue
        return {"events":result}


@router.put("/therapy/assignments/{task_id}/schedule")
def schedule_assignment(task_id:str,payload:AssignmentSchedule,authorization:Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy",assignments=True)
    release = future(payload.release_at)
    jid = "assignment_"+task_id
    with get_db() as conn:
        cur=conn.cursor()
        _professional_owner(cur,payload.program_id,uid)
        cur.execute("""SELECT title,due_at,status,scheduled_release_at FROM verifyd_therapy_tasks
          WHERE task_id=%s AND program_id=%s AND author_id=%s FOR UPDATE""",(task_id,payload.program_id,uid))
        task=cur.fetchone()
        if not task or task["status"]!="draft":
            fail(409,"calendar_assignment_not_draft")
        if task["due_at"] and task["due_at"] <= release:
            fail(422,"calendar_release_must_precede_due")
        recipients = _assignment_recipients(cur,task_id,payload.program_id,uid)
        if not recipients:
            fail(409,"no_active_recipients")
        _pilot_recipients("therapy", recipients, program=payload.program_id)
        cur.execute("""INSERT INTO verifyd_calendar_jobs(job_id,kind,owner_id,program_id,task_id,title,start_at,run_at)
            VALUES(%s,'assignment',%s,%s,%s,%s,%s,%s)
            ON CONFLICT(job_id) DO UPDATE SET start_at=EXCLUDED.start_at,run_at=EXCLUDED.run_at,title=EXCLUDED.title,
            state='scheduled',reason=NULL,resolved_at=NULL WHERE verifyd_calendar_jobs.owner_id=EXCLUDED.owner_id
              AND verifyd_calendar_jobs.program_id=EXCLUDED.program_id AND verifyd_calendar_jobs.state IN ('scheduled','cancelled','blocked')
            RETURNING job_id""",(jid,uid,payload.program_id,task_id,task["title"],release,release))
        if not cur.fetchone(): fail(409,"calendar_assignment_conflict")
        cur.execute("UPDATE verifyd_therapy_tasks SET scheduled_release_at=%s WHERE task_id=%s",(release,task_id))
        return _job_view(cur,jid)


@router.delete("/therapy/assignments/{task_id}/schedule")
def cancel_assignment(task_id:str,authorization:Optional[str]=Header(None)):
    uid = _therapy_user(authorization); prepare("therapy",assignments=True)
    jid = "assignment_"+task_id
    with get_db() as conn:
        cur=conn.cursor()
        # Lock task before job, matching schedule and publish operations.
        cur.execute("""SELECT program_id FROM verifyd_therapy_tasks
            WHERE task_id=%s AND author_id=%s AND status='draft' FOR UPDATE""",(task_id,uid))
        r=cur.fetchone()
        if not r: fail(409,"calendar_assignment_not_draft")
        _professional_owner(cur,r["program_id"],uid)
        cur.execute("""UPDATE verifyd_calendar_jobs SET state='cancelled',resolved_at=NOW()
            WHERE job_id=%s AND owner_id=%s AND state IN ('scheduled','blocked') RETURNING job_id""",(jid,uid))
        if not cur.fetchone(): fail(409,"calendar_not_pending")
        cur.execute("UPDATE verifyd_therapy_tasks SET scheduled_release_at=NULL WHERE task_id=%s",(task_id,))
        return {"cancelled":True,"assignment_status":"draft"}


def _school_admin(cur,school,uid):
    _pilot_actor("safety", uid, school=school)
    from trust_voice_school_broadcasts import role
    kind,_=role(cur,school,uid)
    if kind!="admin":
        fail(403,"calendar_admin_required")


def _school_roster(cur,school,audience):
    from trust_voice_school_broadcasts import ROLE_SQL, POLICY_VERSION
    cur.execute("SELECT identity_id,kind FROM ("+ROLE_SQL+") q WHERE kind=ANY(%s)",
                (POLICY_VERSION,POLICY_VERSION,school,list(AUDIENCES[audience])))
    return {(str(r["identity_id"]),r["kind"]) for r in cur.fetchall()}


def _adequate_targets(audience,targets):
    roles={r for _,r in targets}
    return bool(roles) and (audience not in {"students_guardians","everyone"} or {"student","guardian"}<=roles)


@router.get("/safety/schools/{school_id}/events")
def list_school_events(school_id:str,authorization:Optional[str]=Header(None)):
    require("safety")
    from trust_voice_school_safety_training import _actor
    uid=str(_actor(authorization)["id"]); prepare("safety")
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        pilot_sql, pilot_params = _pilot_job_sql()
        cur.execute("""SELECT job_id FROM verifyd_calendar_jobs WHERE school_id=%s""" + pilot_sql +
            " ORDER BY start_at DESC LIMIT 300",(school_id,*pilot_params))
        return {"events":[_job_view(cur,x["job_id"]) for x in cur.fetchall()]}


@router.post("/safety/schools/{school_id}/events")
def add_school_event(school_id:str,payload:SchoolEvent,authorization:Optional[str]=Header(None)):
    require("safety")
    from trust_voice_school_safety_training import _actor, _audit
    from trust_voice_school_communications import _BLOCKED
    from trust_voice_school_broadcasts import gate
    uid=str(_actor(authorization)["id"]); prepare("safety")
    start=future(payload.start_at); title=clean(payload.title); body=clean(payload.body)
    if any(s in (title+" "+body).lower() for s in _BLOCKED):
        fail(422,"calendar_use_official_emergency_channels")
    jid="school_calendar_"+payload.request_id.hex
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        if payload.kind=="school_test" and not gate(cur,school_id):
            fail(409,"calendar_test_school_not_ready")
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-calendar:"+school_id,))
        cur.execute("SELECT count(*) AS n FROM verifyd_calendar_jobs WHERE school_id=%s AND state='scheduled'",(school_id,))
        if cur.fetchone()["n"]>=100: fail(429,"calendar_limit")
        targets=_school_roster(cur,school_id,payload.audience)
        _pilot_recipients("safety", (uid for uid, _ in targets), school=school_id)
        if not _adequate_targets(payload.audience,targets):
            fail(409,"calendar_audience_unavailable")
        if len(targets)>5000: fail(409,"calendar_capacity")
        if _insert_job(cur,(jid,payload.kind,uid,school_id,None,None,title,body,payload.audience,start,start,None)):
            ordered=sorted(targets)
            cur.execute("""INSERT INTO verifyd_calendar_targets(job_id,recipient_id,role_kind)
                SELECT %s,recipient,kind FROM unnest(%s::text[],%s::text[]) AS t(recipient,kind)""",
                (jid,[x[0] for x in ordered],[x[1] for x in ordered]))
            _audit(cur,school_id,uid,"school_calendar_event_scheduled",jid)
        return _job_view(cur,jid)


@router.delete("/safety/schools/{school_id}/events/{job_id}")
def cancel_school_event(school_id:str,job_id:str,authorization:Optional[str]=Header(None)):
    require("safety")
    from trust_voice_school_safety_training import _actor,_audit
    uid=str(_actor(authorization)["id"]); prepare("safety")
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        pilot_sql, pilot_params = _pilot_job_sql()
        cur.execute("""UPDATE verifyd_calendar_jobs SET state='cancelled',resolved_at=NOW()
          WHERE job_id=%s AND school_id=%s AND state='scheduled'""" + pilot_sql + " RETURNING job_id",(job_id,school_id,*pilot_params))
        if not cur.fetchone(): fail(409,"calendar_not_pending")
        _audit(cur,school_id,uid,"school_calendar_event_cancelled",job_id)
        return {"cancelled":True}


def _assignment_recipients(cur,task,program,owner):
    cur.execute("""SELECT r.client_id FROM verifyd_therapy_task_recipients r
         JOIN verifyd_therapy_members m ON m.client_id=r.client_id AND m.program_id=%s AND m.status='active'
         JOIN verifyd_identities i ON i.id=r.client_id AND i.status='active'
         WHERE r.task_id=%s""",(program,task))
    return {str(r["client_id"]) for r in cur.fetchall() if not identities_blocked(owner,str(r["client_id"]))}


def _active(cur,uid):
    cur.execute("SELECT 1 FROM verifyd_identities WHERE id=%s AND status='active'",(uid,))
    return bool(cur.fetchone())


def _visible(cur,row,uid,student_school=None):
    if row["state"]!="released": return False
    kind=row["kind"]
    product="therapy" if kind in ("appointment","assignment") else "safety"
    if not _pilot_job_allowed(row) or not _pilot_allows(product, uid, school=row.get("school_id"), program=row.get("program_id")):
        return False
    if kind=="appointment":
        return uid==row["owner_id"] and _active(cur,uid)
    try:
        if kind=="assignment":
            from trust_voice_therapy_practice import _require,_membership,_visible_task
            _require()
            _membership(cur,row["program_id"],uid)
            _visible_task(cur,row["program_id"],row["task_id"],uid)
            return True
        from trust_voice_school_broadcasts import role
        actual,_=role(cur,row["school_id"],uid)
        return (student_school is None or (student_school==row["school_id"] and actual=="student")) and actual==row["role_kind"] and actual in AUDIENCES[row["audience"]]
    except HTTPException:
        return False


def _school_viewer(authorization,session):
    require("safety")
    if session:
        from trust_voice_school_student_device import _session
        ctx=_session(session)
        uid, school = str(ctx["student_id"]),str(ctx["school_id"])
        _pilot_actor("safety", uid, school=school)
        return uid, school
    from trust_voice_school_safety_training import _actor
    uid = str(_actor(authorization)["id"])
    _pilot_actor("safety", uid)
    return uid,None


def _notice_select(cur,uid,product,notice=None,student_school=None):
    kinds=("appointment","assignment") if product=="therapy" else ("school_notice","school_test")
    cur.execute("""SELECT j.*,n.notice_id,n.role_kind,n.read_at,n.push_state,n.created_at AS notice_at
        FROM verifyd_calendar_notices n JOIN verifyd_calendar_jobs j USING(job_id)
        WHERE n.recipient_id=%s AND j.kind=ANY(%s) AND (%s::text IS NULL OR n.notice_id=%s)
        AND (%s::text IS NULL OR j.school_id=%s) ORDER BY n.created_at DESC LIMIT 200""",
        (uid,list(kinds),notice,notice,student_school,student_school))
    return [dict(r) for r in cur.fetchall() if _visible(cur,r,uid,student_school)]


def _inbox(product,uid,school=None,notice=None):
    with get_db() as conn:
        cur=conn.cursor()
        rows=_notice_select(cur,uid,product,notice,school)
        if notice:
            if not rows: fail(404,"calendar_notice_unavailable")
            cur.execute("UPDATE verifyd_calendar_notices SET read_at=COALESCE(read_at,NOW()) WHERE notice_id=%s AND recipient_id=%s",(notice,uid))
            return {"read":True}
        # No patient or school identifier appears in the unauthenticated push payload.
        result=[{k:r[k] for k in ("notice_id","job_id","kind","title","body","start_at","school_id","program_id","task_id","read_at","push_state","notice_at")} for r in rows]
        return {"notices":result,"unread_count":sum(r["read_at"] is None for r in rows)}


@router.get("/therapy/notices")
def therapy_notices(authorization:Optional[str]=Header(None)):
    uid=_therapy_user(authorization); prepare("therapy")
    # Assignment routes and schema may be disabled; personal appointments remain usable.
    from trust_voice_therapy_practice import enabled as practice_enabled
    if practice_enabled(): prepare("therapy",assignments=True)
    return _inbox("therapy",uid)


@router.post("/therapy/notices/{notice_id}/read")
def therapy_read(notice_id:str,authorization:Optional[str]=Header(None)):
    uid=_therapy_user(authorization); prepare("therapy")
    from trust_voice_therapy_practice import enabled as practice_enabled
    if practice_enabled(): prepare("therapy",assignments=True)
    return _inbox("therapy",uid,notice=notice_id)


@router.get("/safety/notices")
def safety_notices(authorization:Optional[str]=Header(None),session:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    uid,school=_school_viewer(authorization,session); prepare("safety")
    return _inbox("safety",uid,school)


@router.post("/safety/notices/{notice_id}/read")
def safety_read(notice_id:str,authorization:Optional[str]=Header(None),session:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    uid,school=_school_viewer(authorization,session); prepare("safety")
    return _inbox("safety",uid,school,notice_id)


def _resolve(cur,job,state,reason=None):
    cur.execute("UPDATE verifyd_calendar_jobs SET state=%s,reason=%s,resolved_at=NOW() WHERE job_id=%s",(state,reason,job["job_id"]))


def _make_notices(cur,job,targets):
    ordered=sorted(targets)
    cur.execute("""INSERT INTO verifyd_calendar_notices(notice_id,job_id,recipient_id,role_kind)
        SELECT notice,%s,recipient,kind FROM unnest(%s::text[],%s::text[],%s::text[]) AS t(notice,recipient,kind)
        ON CONFLICT(job_id,recipient_id) DO NOTHING""",
        (job["job_id"],["notice_"+uuid.uuid4().hex for _ in ordered],[x[0] for x in ordered],[x[1] for x in ordered]))
    _resolve(cur,job,"released")


def _release(cur,job):
    # Recheck against current pilot settings before any release or provider IO.
    if not _pilot_job_allowed(job): return
    kind=job["kind"]
    if kind=="appointment":
        if not _active(cur,job["owner_id"]):
            return _resolve(cur,job,"blocked","owner_inactive")
        if now()>job["start_at"]+timedelta(minutes=15):
            return _resolve(cur,job,"expired","appointment_elapsed")
        return _make_notices(cur,job,{(job["owner_id"],"self")})
    if kind=="assignment":
        try:
            _professional_owner(cur,job["program_id"],job["owner_id"])
            targets=_assignment_recipients(cur,job["task_id"],job["program_id"],job["owner_id"])
            if not targets: fail(409,"no_active_recipients")
            _pilot_recipients("therapy", targets, program=job["program_id"])
        except HTTPException:
            return _resolve(cur,job,"blocked","assignment_authority_or_recipients_changed")
        cur.execute("""UPDATE verifyd_therapy_tasks SET status='published'
          WHERE task_id=%s AND program_id=%s AND author_id=%s AND status='draft'
          AND scheduled_release_at=%s AND (due_at IS NULL OR due_at>NOW()) RETURNING task_id""",
          (job["task_id"],job["program_id"],job["owner_id"],job["run_at"]))
        if not cur.fetchone(): return _resolve(cur,job,"blocked","assignment_changed_or_due")
        return _make_notices(cur,job,{(x,"client") for x in targets})
    from trust_voice_school_broadcasts import gate
    # Never emit a late school test or an obsolete notification after an outage.
    if now()>job["start_at"]+timedelta(minutes=15):
        return _resolve(cur,job,"expired","school_notice_elapsed")
    try:
        _school_admin(cur,job["school_id"],job["owner_id"])
        if job["kind"]=="school_test" and not gate(cur,job["school_id"]):
            fail(403,"calendar_test_school_not_ready")
        live=_school_roster(cur,job["school_id"],job["audience"])
        _pilot_recipients("safety", (uid for uid, _ in live), school=job["school_id"])
        cur.execute("SELECT recipient_id,role_kind FROM verifyd_calendar_targets WHERE job_id=%s",(job["job_id"],))
        targets=live & {(r["recipient_id"],r["role_kind"]) for r in cur.fetchall()}
        if not _adequate_targets(job["audience"],targets):
            fail(409,"calendar_audience_unavailable")
    except HTTPException:
        return _resolve(cur,job,"blocked","school_authority_or_audience_changed")
    _make_notices(cur,job,targets)


def _dispatch_due(kinds,limit=12):
    with get_db() as conn:
        cur=conn.cursor()
        pilot_sql, pilot_params = _pilot_job_sql()
        cur.execute("""SELECT job_id,kind,task_id FROM verifyd_calendar_jobs
           WHERE kind=ANY(%s) AND state='scheduled' AND run_at<=NOW()""" + pilot_sql + " ORDER BY run_at LIMIT %s",(kinds,*pilot_params,limit))
        candidates=[dict(r) for r in cur.fetchall()]
    for candidate in candidates:
        try:
            with get_db() as conn:
                cur=conn.cursor()
                if candidate["kind"]=="assignment":
                    cur.execute("SELECT task_id FROM verifyd_therapy_tasks WHERE task_id=%s FOR UPDATE SKIP LOCKED",(candidate["task_id"],))
                    if not cur.fetchone():
                        # Skip a concurrent edit, but resolve a genuinely deleted task.
                        cur.execute("SELECT 1 FROM verifyd_therapy_tasks WHERE task_id=%s",(candidate["task_id"],))
                        if cur.fetchone(): continue
                        cur.execute("""UPDATE verifyd_calendar_jobs SET state='blocked',
                            reason='assignment_deleted',resolved_at=NOW()
                            WHERE job_id=%s AND state='scheduled'""",(candidate["job_id"],))
                        continue
                cur.execute("""SELECT * FROM verifyd_calendar_jobs WHERE job_id=%s
                  AND state='scheduled' AND run_at<=NOW() FOR UPDATE SKIP LOCKED""",(candidate["job_id"],))
                job=cur.fetchone()
                if job: _release(cur,job)
        except Exception as exc:
            log.warning("Calendar release deferred (%s)",type(exc).__name__)


def _push_one(kinds):
    from trust_voice_push import notify_identity_push
    with get_db() as conn:
        cur=conn.cursor()
        pilot_sql, pilot_params = _pilot_job_sql("j", recipient=True)
        cur.execute("""UPDATE verifyd_calendar_notices n SET push_state='uncertain'
            FROM verifyd_calendar_jobs j WHERE n.job_id=j.job_id AND n.push_state='claimed'
            AND n.claimed_at<NOW()-INTERVAL '10 minutes' AND j.kind=ANY(%s)""" + pilot_sql,(kinds,*pilot_params))
        cur.execute("""SELECT j.*,n.notice_id,n.recipient_id,n.role_kind,n.push_state,n.created_at AS notice_at
            FROM verifyd_calendar_notices n JOIN verifyd_calendar_jobs j USING(job_id)
            WHERE n.push_state='pending' AND j.kind=ANY(%s)""" + pilot_sql +
            " ORDER BY n.created_at FOR UPDATE OF n SKIP LOCKED LIMIT 1",(kinds,*pilot_params))
        row=cur.fetchone()
        if not row: return False
        jid=row["notice_id"]; uid=row["recipient_id"]
        if not _visible(cur,row,uid):
            cur.execute("UPDATE verifyd_calendar_notices SET push_state='revoked' WHERE notice_id=%s",(jid,))
            return True
        if now()>row["notice_at"]+timedelta(minutes=15):
            cur.execute("UPDATE verifyd_calendar_notices SET push_state='unavailable' WHERE notice_id=%s",(jid,))
            return True
        # Claim durably before provider I/O. Never retry an uncertain push.
        cur.execute("UPDATE verifyd_calendar_notices SET push_state='claimed',claimed_at=NOW() WHERE notice_id=%s",(jid,))
    state="uncertain"; accepted=0
    try:
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT state FROM verifyd_calendar_jobs WHERE job_id=%s",(row["job_id"],))
            newest=cur.fetchone()
            if not newest or newest["state"]!="released" or not _visible(cur,row,uid):
                state="revoked"
            else:
                state="claimed"
                if row["kind"] in ("school_notice","school_test"):
                    try:
                        _school_admin(cur,row["school_id"],row["owner_id"])
                        if row["kind"]=="school_test":
                            from trust_voice_school_broadcasts import gate
                            if not gate(cur,row["school_id"]): fail(403,"calendar_test_school_not_ready")
                    except HTTPException:
                        state="revoked"
        if state=="claimed":
            safety=row["kind"] in ("school_notice","school_test")
            if safety:
                kind="school_safety_scheduled_notice"
                title="VeriFYD Safety — TEST" if row["kind"]=="school_test" else "VeriFYD Safety"
                body="Scheduled test only. Open Safety for the exercise notice." if row["kind"]=="school_test" else "Open Safety for a school update."
                url="/Safety/student" if row["role_kind"]=="student" else "/Safety"
                kw={"student_school_id": row["school_id"]} if row["role_kind"]=="student" else {}
                if row["kind"]=="school_test": kw["data"]={"scheduled_test": True}
            else:
                kind="therapy_calendar_notice"; title="VeriFYD Therapy"
                body="An assignment is ready." if row["kind"]=="assignment" else "You have an appointment reminder."
                url="/therapy"; kw={"data":{"calendar_kind":row["kind"]}}
            r=notify_identity_push(uid,notification_type=kind,title=title,body=body,url=url,tag=jid,ttl=600,**kw)
            accepted=int(r.get("sent") or 0)
            state="accepted" if accepted else "unavailable"
    except Exception:
        state="uncertain"
    with get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_calendar_notices SET push_state=%s,provider_count=%s WHERE notice_id=%s AND push_state='claimed'",(state,accepted,jid))
    return True


def tick():
    kinds=[]
    if enabled("therapy"):
        try:
            schema(); kinds.append("appointment")
            from trust_voice_therapy_practice import enabled as practice_enabled,_schema
            if practice_enabled(): _schema(); kinds.append("assignment")
        except Exception as exc:
            log.warning("Therapy calendar preparation deferred (%s)",type(exc).__name__)
    if enabled("safety"):
        try:
            prepare("safety"); kinds.extend(("school_notice","school_test"))
        except Exception as exc:
            log.warning("Safety calendar preparation deferred (%s)",type(exc).__name__)
    if not kinds: return
    _dispatch_due(kinds)
    # At most eight concurrent provider operations. Atomic row claims prevent
    # duplicate delivery across replicas and keep the emergency workers separate.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(8):
            if not any(list(pool.map(lambda _: _push_one(kinds), range(8)))): break


def start_worker():
    stop=threading.Event()
    def loop():
        while not stop.wait(30):
            try:
                tick()
            except Exception as exc:
                log.warning("Product calendar scheduler unavailable (%s)",type(exc).__name__)
    if any(enabled(p) for p in _FLAGS):
        threading.Thread(target=loop,daemon=True,name="verifyd-product-calendars").start()
    return stop

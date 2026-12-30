"""School-only scheduled inbox updates. Never invoke an emergency channel."""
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

router = APIRouter(prefix="/trust-voice/calendar", tags=["Safety calendar"])
log = logging.getLogger(__name__)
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


def enabled():
    return os.getenv("VERIFYD_SAFETY_CALENDAR_ENABLED","1").lower().strip() in {"1","true","yes","on"}


def fail(code, reason):
    raise HTTPException(code, detail={"error": reason})


def require():
    if not enabled():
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


def schema():
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_calendars_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_calendar_jobs(
                job_id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('school_notice','school_test')),
                owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE, school_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '', audience TEXT,
                start_at TIMESTAMPTZ NOT NULL, run_at TIMESTAMPTZ NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'scheduled' CHECK(state IN ('scheduled','released','cancelled','blocked','expired')),
                reason TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), resolved_at TIMESTAMPTZ)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_safety_calendar_due
                ON verifyd_safety_calendar_jobs(run_at) WHERE state='scheduled'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_safety_calendar_owner
                ON verifyd_safety_calendar_jobs(owner_id,start_at)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_safety_calendar_school
                ON verifyd_safety_calendar_jobs(school_id,start_at) WHERE school_id IS NOT NULL""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_calendar_targets(
                job_id TEXT NOT NULL REFERENCES verifyd_safety_calendar_jobs(job_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE, role_kind TEXT NOT NULL,
                PRIMARY KEY(job_id,recipient_id,role_kind))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_calendar_notices(
                notice_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES verifyd_safety_calendar_jobs(job_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE, role_kind TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), read_at TIMESTAMPTZ,
                push_state TEXT NOT NULL DEFAULT 'pending' CHECK(push_state IN
                    ('pending','claimed','accepted','unavailable','uncertain','revoked')),
                claimed_at TIMESTAMPTZ, provider_count INT NOT NULL DEFAULT 0,
                UNIQUE(job_id,recipient_id))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_safety_calendar_push
                ON verifyd_safety_calendar_notices(created_at) WHERE push_state='pending'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_safety_calendar_inbox
                ON verifyd_safety_calendar_notices(recipient_id,created_at DESC)""")
        _READY = True



def prepare():
    require()
    from trust_voice_school_broadcasts import schema as school_schema
    school_schema()
    schema()


class SchoolEvent(BaseModel, extra="forbid"):
    request_id: uuid.UUID
    kind: Literal["school_notice","school_test"]
    audience: Literal["students","students_guardians","guardians","staff","administrators","everyone"]
    title: str = Field(min_length=1,max_length=160)
    body: str = Field(min_length=1,max_length=1500)
    start_at: datetime
    confirmed: Literal[True]


class EditEvent(SchoolEvent):
    revision: int = Field(ge=1)


def _insert_job(cur, fields):
    """Idempotent by user request, with explicit conflict on changed payload."""
    cur.execute("""INSERT INTO verifyd_safety_calendar_jobs
        (job_id,kind,owner_id,school_id,title,body,audience,start_at,run_at)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(job_id) DO NOTHING RETURNING job_id""", fields)
    if cur.fetchone():
        return True
    cur.execute("""SELECT job_id,kind,owner_id,school_id,title,body,audience,start_at,run_at
        FROM verifyd_safety_calendar_jobs WHERE job_id=%s""", (fields[0],))
    row = cur.fetchone()
    if not row or tuple(row.values()) != tuple(fields):
        fail(409, "calendar_id_conflict")
    return False


VIEW_SQL = """SELECT j.job_id,j.kind,j.title,j.body,j.audience,j.start_at,j.run_at,j.revision,
      j.state,j.reason,j.school_id,
      (SELECT count(*) FROM verifyd_safety_calendar_targets x WHERE x.job_id=j.job_id)::int AS planned_recipients,
      (SELECT count(*) FROM verifyd_safety_calendar_notices n WHERE n.job_id=j.job_id)::int AS notice_count,
      (SELECT count(*) FROM verifyd_safety_calendar_notices n WHERE n.job_id=j.job_id AND n.push_state='accepted')::int AS provider_accepted,
      (SELECT count(*) FROM verifyd_safety_calendar_notices n WHERE n.job_id=j.job_id AND n.read_at IS NOT NULL)::int AS read_count
      FROM verifyd_safety_calendar_jobs j """


def _job_view(cur, job_id):
    cur.execute(VIEW_SQL+" WHERE j.job_id=%s", (job_id,))
    return dict(cur.fetchone())


def _school_admin(cur,school,uid):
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
    require()
    from trust_voice_school_safety_training import _actor
    uid=str(_actor(authorization)["id"]); prepare()
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        cur.execute(VIEW_SQL+" WHERE j.school_id=%s ORDER BY (j.state='scheduled') DESC,j.start_at DESC LIMIT 300",(school_id,))
        return {"events":[dict(x) for x in cur.fetchall()]}


@router.post("/safety/schools/{school_id}/events")
def add_school_event(school_id:str,payload:SchoolEvent,authorization:Optional[str]=Header(None)):
    return _save(school_id,payload,authorization)


@router.put("/safety/schools/{school_id}/events/{job_id}")
def edit_school_event(school_id:str,job_id:str,payload:EditEvent,authorization:Optional[str]=Header(None)):
    return _save(school_id,payload,authorization,job_id)


def _save(school_id,payload,authorization,job_id=None):
    require()
    from trust_voice_school_safety_training import _actor, _audit
    from trust_voice_school_communications import _BLOCKED
    from trust_voice_school_broadcasts import gate
    uid=str(_actor(authorization)["id"]); prepare()
    start=future(payload.start_at); title=clean(payload.title); body=clean(payload.body)
    if any(s in (title+" "+body).lower() for s in _BLOCKED):
        fail(422,"calendar_use_official_emergency_channels")
    jid="school_calendar_"+payload.request_id.hex
    if job_id is not None and jid!=job_id:
        fail(409,"calendar_id_conflict")
    if payload.kind=="school_test" and not title.upper().startswith("TEST — "):
        title="TEST — "+title
    if len(title)>160: fail(422,"calendar_title_too_long")
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        if payload.kind=="school_test" and not gate(cur,school_id):
            fail(409,"calendar_test_school_not_ready")
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-calendar:"+school_id,))
        targets=_school_roster(cur,school_id,payload.audience)
        if not _adequate_targets(payload.audience,targets):
            fail(409,"calendar_audience_unavailable")
        if len(targets)>5000: fail(409,"calendar_capacity")
        if job_id is None:
            if not _insert_job(cur,(jid,payload.kind,uid,school_id,title,body,payload.audience,start,start)):
                return _job_view(cur,jid)
            cur.execute("SELECT count(*) AS n FROM verifyd_safety_calendar_jobs WHERE school_id=%s AND state='scheduled'",(school_id,))
            if cur.fetchone()["n"]>100: fail(429,"calendar_limit")
            action="school_calendar_event_scheduled"
        else:
            # The release worker and the editor compete for the same row. A failed
            # edit rolls back all changes, including any new recipient snapshot.
            cur.execute("""UPDATE verifyd_safety_calendar_jobs SET title=%s,body=%s,start_at=%s,run_at=%s,
                audience=%s,revision=revision+1,owner_id=%s
                WHERE job_id=%s AND school_id=%s AND kind=%s AND revision=%s AND state='scheduled'
                AND run_at>clock_timestamp() AND %s>clock_timestamp() RETURNING job_id""",
                (title,body,start,start,payload.audience,uid,jid,school_id,payload.kind,payload.revision,start))
            if not cur.fetchone(): fail(409,"calendar_changed_or_not_pending")
            cur.execute("DELETE FROM verifyd_safety_calendar_targets WHERE job_id=%s",(jid,))
            action="school_calendar_event_updated"
        ordered=sorted(targets)
        cur.execute("""INSERT INTO verifyd_safety_calendar_targets(job_id,recipient_id,role_kind)
            SELECT %s,recipient,kind FROM unnest(%s::text[],%s::text[]) AS t(recipient,kind)""",
            (jid,[x[0] for x in ordered],[x[1] for x in ordered]))
        _audit(cur,school_id,uid,action,jid)
        return _job_view(cur,jid)


@router.delete("/safety/schools/{school_id}/events/{job_id}")
def cancel_school_event(school_id:str,job_id:str,authorization:Optional[str]=Header(None),revision:Optional[int]=None):
    require()
    from trust_voice_school_safety_training import _actor,_audit
    uid=str(_actor(authorization)["id"]); prepare()
    with get_db() as conn:
        cur=conn.cursor(); _school_admin(cur,school_id,uid)
        cur.execute("""UPDATE verifyd_safety_calendar_jobs SET state='cancelled',resolved_at=NOW()
          WHERE job_id=%s AND school_id=%s AND state='scheduled' AND run_at>clock_timestamp()
          AND (%s::int IS NULL OR revision=%s) RETURNING job_id""",(job_id,school_id,revision,revision))
        if not cur.fetchone(): fail(409,"calendar_not_pending")
        _audit(cur,school_id,uid,"school_calendar_event_cancelled",job_id)
        return {"cancelled":True}


def _visible(cur,row,uid,student_school=None):
    if row["state"]!="released": return False
    try:
        from trust_voice_school_broadcasts import role
        actual,_=role(cur,row["school_id"],uid)
        return (student_school is None or (student_school==row["school_id"] and actual=="student")) and actual==row["role_kind"] and actual in AUDIENCES[row["audience"]]
    except HTTPException:
        return False


def _school_viewer(authorization,session):
    require()
    if session:
        from trust_voice_school_student_device import _session
        ctx=_session(session)
        uid, school = str(ctx["student_id"]),str(ctx["school_id"])
        return uid, school
    from trust_voice_school_safety_training import _actor
    uid = str(_actor(authorization)["id"])
    return uid,None


def _notice_select(cur,uid,notice=None,student_school=None):
    cur.execute("""SELECT j.*,n.notice_id,n.role_kind,n.read_at,n.push_state,n.created_at AS notice_at
        FROM verifyd_safety_calendar_notices n JOIN verifyd_safety_calendar_jobs j USING(job_id)
        WHERE n.recipient_id=%s AND (%s::text IS NULL OR n.notice_id=%s)
        AND (%s::text IS NULL OR j.school_id=%s) ORDER BY n.created_at DESC LIMIT 200""",
        (uid,notice,notice,student_school,student_school))
    return [dict(r) for r in cur.fetchall() if _visible(cur,r,uid,student_school)]


def _inbox(uid,school=None,notice=None):
    with get_db() as conn:
        cur=conn.cursor()
        rows=_notice_select(cur,uid,notice,school)
        if notice:
            if not rows: fail(404,"calendar_notice_unavailable")
            cur.execute("UPDATE verifyd_safety_calendar_notices SET read_at=COALESCE(read_at,NOW()) WHERE notice_id=%s AND recipient_id=%s",(notice,uid))
            return {"read":True}
        # No student or school identifier appears in the unauthenticated push payload.
        result=[{k:r[k] for k in ("notice_id","job_id","kind","title","body","start_at","school_id","read_at","push_state","notice_at")} for r in rows]
        return {"notices":result,"unread_count":sum(r["read_at"] is None for r in rows)}


@router.get("/safety/notices")
def safety_notices(authorization:Optional[str]=Header(None),session:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    uid,school=_school_viewer(authorization,session); prepare()
    return _inbox(uid,school)


@router.post("/safety/notices/{notice_id}/read")
def safety_read(notice_id:str,authorization:Optional[str]=Header(None),session:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    uid,school=_school_viewer(authorization,session); prepare()
    return _inbox(uid,school,notice_id)


def _resolve(cur,job,state,reason=None):
    cur.execute("UPDATE verifyd_safety_calendar_jobs SET state=%s,reason=%s,resolved_at=NOW() WHERE job_id=%s",(state,reason,job["job_id"]))


def _make_notices(cur,job,targets):
    ordered=sorted(targets)
    cur.execute("""INSERT INTO verifyd_safety_calendar_notices(notice_id,job_id,recipient_id,role_kind,push_state)
        SELECT notice,%s,recipient,kind,%s FROM unnest(%s::text[],%s::text[],%s::text[]) AS t(notice,recipient,kind)
        ON CONFLICT(job_id,recipient_id) DO NOTHING""",
        (job["job_id"],"pending" if _flag("VERIFYD_SAFETY_CALENDAR_PUSH_ENABLED") else "unavailable",["notice_"+uuid.uuid4().hex for _ in ordered],[x[0] for x in ordered],[x[1] for x in ordered]))
    _resolve(cur,job,"released")


def _release(cur,job):
    from trust_voice_school_broadcasts import gate
    # Never emit a late school test or an obsolete notification after an outage.
    if now()>job["start_at"]+timedelta(minutes=15):
        return _resolve(cur,job,"expired","school_notice_elapsed")
    try:
        _school_admin(cur,job["school_id"],job["owner_id"])
        if job["kind"]=="school_test" and not gate(cur,job["school_id"]):
            fail(403,"calendar_test_school_not_ready")
        live=_school_roster(cur,job["school_id"],job["audience"])
        cur.execute("SELECT recipient_id,role_kind FROM verifyd_safety_calendar_targets WHERE job_id=%s",(job["job_id"],))
        targets=live & {(r["recipient_id"],r["role_kind"]) for r in cur.fetchall()}
        if not _adequate_targets(job["audience"],targets):
            fail(409,"calendar_audience_unavailable")
    except HTTPException:
        return _resolve(cur,job,"blocked","school_authority_or_audience_changed")
    _make_notices(cur,job,targets)


def _dispatch_due(kinds,limit=12):
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT job_id,kind FROM verifyd_safety_calendar_jobs
           WHERE kind=ANY(%s) AND state='scheduled' AND run_at<=NOW() ORDER BY run_at LIMIT %s""",(kinds,limit))
        candidates=[dict(r) for r in cur.fetchall()]
    for candidate in candidates:
        try:
            with get_db() as conn:
                cur=conn.cursor()
                cur.execute("""SELECT * FROM verifyd_safety_calendar_jobs WHERE job_id=%s
                  AND state='scheduled' AND run_at<=NOW() FOR UPDATE SKIP LOCKED""",(candidate["job_id"],))
                job=cur.fetchone()
                if job: _release(cur,job)
        except Exception as exc:
            log.warning("Calendar release deferred (%s)",type(exc).__name__)


def _push_one(kinds):
    from trust_voice_push import notify_identity_push
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_safety_calendar_notices n SET push_state='uncertain'
            FROM verifyd_safety_calendar_jobs j WHERE n.job_id=j.job_id AND n.push_state='claimed'
            AND n.claimed_at<NOW()-INTERVAL '10 minutes' AND j.kind=ANY(%s)""",(kinds,))
        cur.execute("""SELECT j.*,n.notice_id,n.recipient_id,n.role_kind,n.push_state,n.created_at AS notice_at
            FROM verifyd_safety_calendar_notices n JOIN verifyd_safety_calendar_jobs j USING(job_id)
            WHERE n.push_state='pending' AND j.kind=ANY(%s)
            ORDER BY n.created_at FOR UPDATE OF n SKIP LOCKED LIMIT 1""",(kinds,))
        row=cur.fetchone()
        if not row: return False
        jid=row["notice_id"]; uid=row["recipient_id"]
        if not _visible(cur,row,uid):
            cur.execute("UPDATE verifyd_safety_calendar_notices SET push_state='revoked' WHERE notice_id=%s",(jid,))
            return True
        if now()>row["notice_at"]+timedelta(minutes=15):
            cur.execute("UPDATE verifyd_safety_calendar_notices SET push_state='unavailable' WHERE notice_id=%s",(jid,))
            return True
        # Claim durably before provider I/O. Never retry an uncertain push.
        cur.execute("UPDATE verifyd_safety_calendar_notices SET push_state='claimed',claimed_at=NOW() WHERE notice_id=%s",(jid,))
    state="uncertain"; accepted=0
    try:
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT state FROM verifyd_safety_calendar_jobs WHERE job_id=%s",(row["job_id"],))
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
            kind="school_safety_scheduled_notice"
            title="VeriFYD Safety — TEST" if row["kind"]=="school_test" else "VeriFYD Safety"
            body="Scheduled test only. Open Safety for the exercise notice." if row["kind"]=="school_test" else "Open Safety for a school update."
            url="/Safety/student" if row["role_kind"]=="student" else "/Safety"
            kw={"student_school_id": row["school_id"]} if row["role_kind"]=="student" else {}
            if row["kind"]=="school_test": kw["data"]={"scheduled_test": True}
            r=notify_identity_push(uid,notification_type=kind,title=title,body=body,url=url,tag=jid,ttl=600,**kw)
            accepted=int(r.get("sent") or 0)
            state="accepted" if accepted else "unavailable"
    except Exception:
        state="uncertain"
    with get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_safety_calendar_notices SET push_state=%s,provider_count=%s WHERE notice_id=%s AND push_state='claimed'",(state,accepted,jid))
    return True


def tick():
    if not enabled(): return
    prepare()
    kinds=["school_notice","school_test"]
    _dispatch_due(kinds)
    if _flag("VERIFYD_SAFETY_CALENDAR_PUSH_ENABLED"):
        for _ in range(64):
            if not _push_one(kinds): break


def start_worker():
    stop=threading.Event()
    def loop():
        while not stop.wait(30):
            try:
                tick()
            except Exception as exc:
                log.warning("Safety calendar scheduler unavailable (%s)",type(exc).__name__)
    if enabled():
        threading.Thread(target=loop,daemon=True,name="verifyd-safety-calendar").start()
    return stop

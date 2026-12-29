"""Private Therapy appointments, deferred task release and in-app notices.

The in-app inbox is always delivered first. An isolated, opt-in native worker
can send generic reminders to enrolled Therapy installations.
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
import trust_voice_therapy_calendar_native as native
from trust_voice_messages import _identity_from_bearer
from trust_voice_blocking import identities_blocked

calendar_routes = APIRouter(prefix="/trust-voice/calendar", tags=["Therapy calendar"])
log = logging.getLogger(__name__)
_LOCK = threading.Lock()
_READY = False


def enabled():
    return os.getenv("VERIFYD_THERAPY_CALENDAR_ENABLED", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def fail(code, reason):
    raise HTTPException(code, detail={"error": reason})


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


def _therapy_user(authorization):
    if not enabled():
        fail(404, "calendar_unavailable")
    account = _identity_from_bearer(authorization)
    if account.get("status") != "active":
        fail(401, "session_required")
    schema()
    return str(account["id"])


def schema():
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_therapy_calendar_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_jobs(
                job_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK(kind IN ('appointment','assignment')),
                owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                program_id TEXT, task_id TEXT, title TEXT NOT NULL,
                start_at TIMESTAMPTZ NOT NULL, run_at TIMESTAMPTZ NOT NULL,
                reminder_minutes INTEGER,
                state TEXT NOT NULL DEFAULT 'scheduled' CHECK(state IN
                   ('scheduled','released','cancelled','blocked','expired')),
                reason TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                resolved_at TIMESTAMPTZ)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_due
                ON verifyd_therapy_calendar_jobs(run_at) WHERE state='scheduled'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_owner
                ON verifyd_therapy_calendar_jobs(owner_id,kind,start_at)""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_notices(
                notice_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES verifyd_therapy_calendar_jobs(job_id) ON DELETE CASCADE,
                recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), read_at TIMESTAMPTZ,
                UNIQUE(job_id,recipient_id))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_inbox
                ON verifyd_therapy_calendar_notices(recipient_id,created_at DESC)""")
        _READY = True


def _prepare_assignments():
    from trust_voice_therapy_practice import _require, _schema

    _require()
    _schema()


class Appointment(BaseModel, extra="forbid"):
    request_id: uuid.UUID
    title: str = Field(min_length=1, max_length=160)
    start_at: datetime
    reminder_minutes: Literal[0, 5, 15, 30, 60, 120, 1440] = 15


class AssignmentSchedule(BaseModel, extra="forbid"):
    program_id: str = Field(min_length=1, max_length=100)
    release_at: datetime


def _job_view(cur, job_id):
    cur.execute(
        """SELECT job_id, kind, title, start_at, run_at, reminder_minutes,
        state, reason, program_id, task_id, 0 AS provider_accepted,
        (SELECT count(*) FROM verifyd_therapy_calendar_notices n WHERE n.job_id=j.job_id) AS notice_count,
        (SELECT count(*) FROM verifyd_therapy_calendar_notices n WHERE n.job_id=j.job_id
            AND n.read_at IS NOT NULL) AS read_count
        FROM verifyd_therapy_calendar_jobs j WHERE j.job_id=%s""",
        (job_id,),
    )
    return dict(cur.fetchone())


@calendar_routes.get("/therapy/appointments")
def list_appointments(authorization: Optional[str] = Header(None)):
    uid = _therapy_user(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT job_id,title,start_at,run_at,reminder_minutes,state,reason
            FROM verifyd_therapy_calendar_jobs WHERE owner_id=%s AND kind='appointment'
            AND start_at>NOW()-INTERVAL '90 days' ORDER BY (state='scheduled') DESC, start_at DESC LIMIT 500""",
            (uid,),
        )
        return {"events": [dict(r) for r in cur.fetchall()]}


@calendar_routes.post("/therapy/appointments")
def add_appointment(payload: Appointment, authorization: Optional[str] = Header(None)):
    uid = _therapy_user(authorization)
    start = future(payload.start_at)
    run = start - timedelta(minutes=payload.reminder_minutes)
    if run <= now():
        fail(422, "calendar_reminder_must_be_future")
    jid = "appointment_" + payload.request_id.hex
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("calendar-owner:" + uid,))

        title = clean(payload.title)
        # A retry at the quota still gets its original receipt. Never revive a
        # cancelled appointment or return a different account's data on collision.
        cur.execute(
            """SELECT owner_id, title, start_at, reminder_minutes, state
            FROM verifyd_therapy_calendar_jobs WHERE job_id=%s FOR UPDATE""",
            (jid,),
        )
        existing = cur.fetchone()
        if existing:
            if (
                existing["owner_id"] != uid
                or existing["title"] != title
                or existing["start_at"] != start
                or existing["reminder_minutes"] != payload.reminder_minutes
                or existing["state"] != "scheduled"
            ):
                fail(409, "calendar_id_conflict")
            return _job_view(cur, jid)
        cur.execute(
            """SELECT count(*) AS n FROM verifyd_therapy_calendar_jobs
            WHERE owner_id=%s AND kind='appointment' AND state='scheduled'""",
            (uid,),
        )
        if cur.fetchone()["n"] >= 200:
            fail(429, "calendar_limit")
        cur.execute(
            """INSERT INTO verifyd_therapy_calendar_jobs
            (job_id,kind,owner_id,title,start_at,run_at,reminder_minutes)
            VALUES(%s,'appointment',%s,%s,%s,%s,%s)
            ON CONFLICT(job_id) DO NOTHING RETURNING job_id""",
            (jid, uid, title, start, run, payload.reminder_minutes),
        )
        if not cur.fetchone():
            fail(409, "calendar_id_conflict")
        return _job_view(cur, jid)


@calendar_routes.put("/therapy/appointments/{job_id}")
def edit_appointment(
    job_id: str, payload: Appointment, authorization: Optional[str] = Header(None)
):
    uid = _therapy_user(authorization)
    if job_id != "appointment_" + payload.request_id.hex:
        fail(409, "calendar_id_conflict")
    start = future(payload.start_at)
    run = start - timedelta(minutes=payload.reminder_minutes)
    if run <= now():
        fail(422, "calendar_reminder_must_be_future")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """UPDATE verifyd_therapy_calendar_jobs SET title=%s,start_at=%s,run_at=%s,reminder_minutes=%s
          WHERE job_id=%s AND kind='appointment' AND owner_id=%s AND state='scheduled' RETURNING job_id""",
            (clean(payload.title), start, run, payload.reminder_minutes, job_id, uid),
        )
        if not cur.fetchone():
            fail(409, "calendar_not_pending")
        return _job_view(cur, job_id)


@calendar_routes.delete("/therapy/appointments/{job_id}")
def cancel_appointment(job_id: str, authorization: Optional[str] = Header(None)):
    uid = _therapy_user(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """UPDATE verifyd_therapy_calendar_jobs SET state='cancelled',resolved_at=NOW()
          WHERE job_id=%s AND owner_id=%s AND kind='appointment' AND state IN ('scheduled','released') AND start_at>NOW() RETURNING job_id""",
            (job_id, uid),
        )
        if not cur.fetchone():
            fail(409, "calendar_not_pending")
        return {"cancelled": True}


def _schedule_owner(cur, program, uid):
    # A schedule defers the same action as publishing directly. Recheck the
    # group's actual owner and current eligibility again at delivery. Credential
    # review remains a separate requirement for professional-only groups.
    from trust_voice_therapy_practice import _owner

    _owner(cur, program, uid)


@calendar_routes.get("/therapy/assignments")
def list_assignments(authorization: Optional[str] = Header(None)):
    uid = _therapy_user(authorization)
    _prepare_assignments()
    from trust_voice_therapy_practice import _eligible_educator, _is_professional

    professional = _is_professional(uid)
    with get_db() as conn:
        cur = conn.cursor()
        educational = _eligible_educator(cur, uid)
        if not (professional or educational):
            fail(403, "calendar_organizer_required")
        cur.execute(
            """SELECT j.job_id,j.program_id,j.task_id,j.title,j.start_at,j.state,j.reason
            FROM verifyd_therapy_calendar_jobs j
            JOIN verifyd_therapy_programs p ON p.program_id=j.program_id AND p.professional_id=j.owner_id
            LEFT JOIN verifyd_therapy_educational_groups g ON g.program_id=p.program_id
            WHERE j.owner_id=%s AND j.kind='assignment'
              AND ((g.program_id IS NULL AND %s)
                OR (g.program_id IS NOT NULL AND NOT g.suspended AND %s))
            ORDER BY (j.state='scheduled') DESC, j.start_at DESC LIMIT 500""",
            (uid, professional, educational),
        )
        return {"events": [dict(r) for r in cur.fetchall()]}


@calendar_routes.put("/therapy/assignments/{task_id}/schedule")
def schedule_assignment(
    task_id: str, payload: AssignmentSchedule, authorization: Optional[str] = Header(None)
):
    uid = _therapy_user(authorization)
    _prepare_assignments()
    release = future(payload.release_at)
    jid = "assignment_" + task_id
    with get_db() as conn:
        cur = conn.cursor()
        _schedule_owner(cur, payload.program_id, uid)
        cur.execute(
            """SELECT title,due_at,status,scheduled_release_at FROM verifyd_therapy_tasks
          WHERE task_id=%s AND program_id=%s AND author_id=%s FOR UPDATE""",
            (task_id, payload.program_id, uid),
        )
        task = cur.fetchone()
        if not task or task["status"] != "draft":
            fail(409, "calendar_assignment_not_draft")
        if task["due_at"] and task["due_at"] <= release:
            fail(422, "calendar_release_must_precede_due")
        recipients = _assignment_recipients(cur, task_id, payload.program_id, uid)
        if not recipients:
            fail(409, "no_active_recipients")
        cur.execute(
            """INSERT INTO verifyd_therapy_calendar_jobs(job_id,kind,owner_id,program_id,task_id,title,start_at,run_at)
            VALUES(%s,'assignment',%s,%s,%s,%s,%s,%s)
            ON CONFLICT(job_id) DO UPDATE SET start_at=EXCLUDED.start_at,run_at=EXCLUDED.run_at,title=EXCLUDED.title,
            state='scheduled',reason=NULL,resolved_at=NULL WHERE verifyd_therapy_calendar_jobs.owner_id=EXCLUDED.owner_id
              AND verifyd_therapy_calendar_jobs.program_id=EXCLUDED.program_id AND verifyd_therapy_calendar_jobs.state IN ('scheduled','cancelled','blocked')
            RETURNING job_id""",
            (jid, uid, payload.program_id, task_id, task["title"], release, release),
        )
        if not cur.fetchone():
            fail(409, "calendar_assignment_conflict")
        cur.execute(
            "UPDATE verifyd_therapy_tasks SET scheduled_release_at=%s WHERE task_id=%s",
            (release, task_id),
        )
        return _job_view(cur, jid)


@calendar_routes.delete("/therapy/assignments/{task_id}/schedule")
def cancel_assignment(task_id: str, authorization: Optional[str] = Header(None)):
    uid = _therapy_user(authorization)
    _prepare_assignments()
    jid = "assignment_" + task_id
    with get_db() as conn:
        cur = conn.cursor()
        # Lock task before job, matching schedule and publish operations.
        cur.execute(
            """SELECT program_id FROM verifyd_therapy_tasks
            WHERE task_id=%s AND author_id=%s AND status='draft' FOR UPDATE""",
            (task_id, uid),
        )
        r = cur.fetchone()
        if not r:
            fail(409, "calendar_assignment_not_draft")
        _schedule_owner(cur, r["program_id"], uid)
        cur.execute(
            """UPDATE verifyd_therapy_calendar_jobs SET state='cancelled',resolved_at=NOW()
            WHERE job_id=%s AND owner_id=%s AND state IN ('scheduled','blocked') RETURNING job_id""",
            (jid, uid),
        )
        if not cur.fetchone():
            fail(409, "calendar_not_pending")
        cur.execute(
            "UPDATE verifyd_therapy_tasks SET scheduled_release_at=NULL WHERE task_id=%s",
            (task_id,),
        )
        return {"cancelled": True, "assignment_status": "draft"}


def _assignment_recipients(cur, task, program, owner):
    cur.execute(
        """SELECT r.client_id FROM verifyd_therapy_task_recipients r
         JOIN verifyd_therapy_members m ON m.client_id=r.client_id AND m.program_id=%s AND m.status='active'
         JOIN verifyd_identities i ON i.id=r.client_id AND i.status='active'
         WHERE r.task_id=%s""",
        (program, task),
    )
    return {
        str(r["client_id"])
        for r in cur.fetchall()
        if not identities_blocked(owner, str(r["client_id"]))
    }


def _active(cur, uid):
    cur.execute("SELECT 1 FROM verifyd_identities WHERE id=%s AND status='active'", (uid,))
    return bool(cur.fetchone())


def _inbox(uid, notice=None):
    from trust_voice_therapy_practice import enabled as practice_enabled, _membership, _schema

    assignments = practice_enabled()
    if assignments:
        _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT j.job_id,j.kind,j.title,j.start_at,j.program_id,j.task_id,
            n.notice_id,n.read_at,n.created_at AS notice_at
            FROM verifyd_therapy_calendar_notices n JOIN verifyd_therapy_calendar_jobs j USING(job_id)
            WHERE n.recipient_id=%s AND j.state='released'
            AND (j.kind='assignment' OR j.owner_id=%s)
            AND (%s::text IS NULL OR n.notice_id=%s)
            ORDER BY n.created_at DESC LIMIT 200""",
            (uid, uid, notice, notice),
        )
        candidates = cur.fetchall()
        allowed = {}
        rows = []
        for row in candidates:
            if row["kind"] == "assignment":
                if not assignments:
                    continue
                program = row["program_id"]
                if program not in allowed:
                    try:
                        _membership(cur, program, uid)
                        allowed[program] = True
                    except HTTPException:
                        allowed[program] = False
                if not allowed[program]:
                    continue
                from trust_voice_therapy_practice import _visible_task

                try:
                    _visible_task(cur, program, row["task_id"], uid)
                except HTTPException:
                    continue
            rows.append(dict(row, push_state="unavailable"))
        if notice:
            if not rows:
                fail(404, "calendar_notice_unavailable")
            cur.execute(
                """UPDATE verifyd_therapy_calendar_notices SET read_at=COALESCE(read_at,NOW())
               WHERE notice_id=%s AND recipient_id=%s""",
                (notice, uid),
            )
            return {"read": True}
        native.statuses(cur, rows)
        return {"notices": rows, "unread_count": sum(r["read_at"] is None for r in rows)}


@calendar_routes.get("/therapy/notices")
def therapy_notices(authorization: Optional[str] = Header(None)):
    return _inbox(_therapy_user(authorization))


@calendar_routes.post("/therapy/notices/{notice_id}/read")
def therapy_read(notice_id: str, authorization: Optional[str] = Header(None)):
    return _inbox(_therapy_user(authorization), notice=notice_id)


def _resolve(cur, job, state, reason=None):
    cur.execute(
        """UPDATE verifyd_therapy_calendar_jobs SET state=%s,reason=%s,resolved_at=NOW()
        WHERE job_id=%s""",
        (state, reason, job["job_id"]),
    )


def _make_notices(cur, job, targets):
    # Publish and write recipient inboxes in the same transaction.
    ordered = sorted(targets)
    cur.execute(
        """INSERT INTO verifyd_therapy_calendar_notices(notice_id,job_id,recipient_id)
        SELECT notice,%s,recipient FROM unnest(%s::text[],%s::text[]) AS t(notice,recipient)
        ON CONFLICT(job_id,recipient_id) DO NOTHING""",
        (job["job_id"], ["notice_" + uuid.uuid4().hex for _ in ordered], ordered),
    )
    _resolve(cur, job, "released")


def _release(cur, job):
    if not _active(cur, job["owner_id"]):
        return _resolve(cur, job, "blocked", "owner_inactive")
    if job["kind"] == "appointment":
        if now() > job["start_at"] + timedelta(minutes=15):
            return _resolve(cur, job, "expired", "appointment_elapsed")
        return _make_notices(cur, job, {job["owner_id"]})
    if job["kind"] == "assignment":
        try:
            _schedule_owner(cur, job["program_id"], job["owner_id"])
            targets = _assignment_recipients(
                cur, job["task_id"], job["program_id"], job["owner_id"]
            )
            if not targets:
                fail(409, "no_active_recipients")
        except HTTPException:
            return _resolve(cur, job, "blocked", "assignment_authority_or_recipients_changed")
        cur.execute(
            """UPDATE verifyd_therapy_tasks SET status='published'
          WHERE task_id=%s AND program_id=%s AND author_id=%s AND status='draft'
          AND scheduled_release_at=%s AND (due_at IS NULL OR due_at>NOW()) RETURNING task_id""",
            (job["task_id"], job["program_id"], job["owner_id"], job["run_at"]),
        )
        if not cur.fetchone():
            return _resolve(cur, job, "blocked", "assignment_changed_or_due")
        return _make_notices(cur, job, targets)


def _dispatch_due(kinds, limit=32):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT job_id,kind,task_id FROM verifyd_therapy_calendar_jobs
            WHERE kind=ANY(%s) AND state='scheduled' AND run_at<=NOW()
            ORDER BY run_at LIMIT %s""",
            (kinds, limit),
        )
        candidates = [dict(r) for r in cur.fetchall()]
    for candidate in candidates:
        try:
            with get_db() as conn:
                cur = conn.cursor()
                if candidate["kind"] == "assignment":
                    cur.execute(
                        "SELECT task_id FROM verifyd_therapy_tasks WHERE task_id=%s FOR UPDATE SKIP LOCKED",
                        (candidate["task_id"],),
                    )
                    if not cur.fetchone():
                        # Skip a concurrent edit, but resolve a genuinely deleted task.
                        cur.execute(
                            "SELECT 1 FROM verifyd_therapy_tasks WHERE task_id=%s",
                            (candidate["task_id"],),
                        )
                        if cur.fetchone():
                            continue
                        cur.execute(
                            """UPDATE verifyd_therapy_calendar_jobs SET state='blocked',
                            reason='assignment_deleted',resolved_at=NOW()
                            WHERE job_id=%s AND state='scheduled'""",
                            (candidate["job_id"],),
                        )
                        continue
                cur.execute(
                    """SELECT * FROM verifyd_therapy_calendar_jobs WHERE job_id=%s
                  AND state='scheduled' AND run_at<=NOW() FOR UPDATE SKIP LOCKED""",
                    (candidate["job_id"],),
                )
                job = cur.fetchone()
                if job:
                    _release(cur, job)
        except Exception as exc:
            log.warning("Calendar release deferred (%s)", type(exc).__name__)


def tick():
    if not enabled():
        return
    schema()
    kinds = ["appointment"]
    from trust_voice_therapy_practice import enabled as practice_enabled, _schema

    if practice_enabled():
        try:
            _schema()
            kinds.append("assignment")
        except Exception as exc:
            log.warning("Therapy assignment calendar unavailable (%s)", type(exc).__name__)
    _dispatch_due(kinds)


def start_worker():
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                tick()
            except Exception as exc:
                log.warning("Therapy calendar scheduler unavailable (%s)", type(exc).__name__)
            stop.wait(15)

    if enabled():
        threading.Thread(target=loop, daemon=True, name="therapy-calendar").start()
        log.info("Therapy calendar in-app scheduler started")
        native.start_worker(stop)
    return stop


router = APIRouter()
router.include_router(calendar_routes)
router.include_router(native.router)

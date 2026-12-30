"""Opt-in Safety family pilot. No access to leadership, alerts, groups or partner demos."""
import os
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import trust_voice_school_call_invites as calls

PREFIX = "/trust-voice/school-safety/schools/{school}"
router = APIRouter(prefix=PREFIX, tags=["School family line"])
NO = "family_access_unavailable"
DEFAULT = dict(mode="text", minutes=10, starts=None, ends=None, zone="America/New_York",
               approval=False, revision=0)
HHMM = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"


def enabled(school):
    # This pilot supports one fictional Test School. Never inherit access
    # from native calling being enabled globally, or from a wildcard.
    selected=os.getenv("VERIFYD_SAFETY_FAMILY_SCHOOL_IDS", "").strip()
    return bool(school and school==selected and "," not in selected and "*" not in selected
                and calls.test_call_school(school))


def require_test_school(cur, school):
    guard(school)
    # Keep live-school consent and enrollment completely separate. The test
    # name alone or an accidental ID in an operator list cannot open access.
    cur.execute("""SELECT s.school_name FROM verifyd_safety_training_schools s
        WHERE s.school_id=%s AND NOT EXISTS (
            SELECT 1 FROM verifyd_safety_live_school_activation a
            WHERE a.school_id=s.school_id AND a.active IS TRUE)
        FOR SHARE OF s""", (school,))
    row=cur.fetchone()
    if not row or (row["school_name"] or "").strip().casefold()!="test school":
        calls.fail(403,NO)


def guard(school):
    if not enabled(school):
        calls.fail(404, "not_found")


def no_cache(response: Response):
    response.headers["Cache-Control"] = "no-store, private"


router.dependencies.extend([Depends(guard), Depends(no_cache)])


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["text", "voice", "video", "urgent"]
    minutes: int = Field(ge=1, le=30)
    starts: Optional[str] = Field(pattern=HHMM)
    ends: Optional[str] = Field(pattern=HHMM)
    zone: str = Field(min_length=1, max_length=64)
    approval: bool
    revision: int = Field(ge=0, le=2**31-2)

    @model_validator(mode="after")
    def valid(self):
        if self.mode=="urgent" and (not self.approval or self.starts or self.ends or self.minutes>15):
            raise ValueError("Emergency access needs per-call approval and a 15 minute maximum")
        if bool(self.starts) != bool(self.ends) or (self.starts and self.starts >= self.ends):
            raise ValueError("Use a same-day start and end")
        try:
            ZoneInfo(self.zone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Use a valid time zone")
        return self


class Ask(BaseModel, extra="forbid"):
    peer: str = Field(min_length=1, max_length=128)
    media: Literal["audio", "video"]


class Review(BaseModel, extra="forbid"):
    approve: bool = Field(strict=True)


class Note(BaseModel, extra="forbid"):
    request_id: UUID
    peer: str = Field(min_length=1, max_length=128)
    body: str = Field(min_length=1, max_length=500)

    @field_validator("body")
    @classmethod
    def check_text(cls, text):
        if not text.strip():
            raise ValueError("Enter a message")
        return text.strip()


def schema(cur):
    cur.execute("SELECT to_regclass('verifyd_safety_line_config') AS present")
    if cur.fetchone()["present"]:
        return
    calls.schema(cur)
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety_line_v1'))")
    cur.execute("SET LOCAL lock_timeout = '2s'")
    cur.execute("""ALTER TABLE verifyd_school_call_invites
        ADD COLUMN IF NOT EXISTS family_revision INTEGER,
        ADD COLUMN IF NOT EXISTS family_until TIMESTAMPTZ,
        ADD COLUMN IF NOT EXISTS family_cleanup TIMESTAMPTZ,
        ADD COLUMN IF NOT EXISTS family_answered BOOLEAN""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_line_calls_recent ON verifyd_school_call_invites
        (school_id,expires_at) WHERE family_revision IS NOT NULL""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_line_config(
        school TEXT PRIMARY KEY, revision INTEGER NOT NULL, mode TEXT NOT NULL,
        starts TEXT, ends TEXT, zone TEXT NOT NULL, minutes INTEGER NOT NULL,
        approval BOOLEAN NOT NULL, urgent_until TIMESTAMPTZ,
        CHECK(mode IN ('voice','video','text','urgent')),
        CHECK((mode='urgent')=(urgent_until IS NOT NULL)),
        CHECK(minutes BETWEEN 1 AND 30))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_line_requests(
        id UUID PRIMARY KEY,school TEXT NOT NULL,student TEXT NOT NULL,guardian TEXT NOT NULL,
        caller TEXT NOT NULL,media TEXT NOT NULL,revision INTEGER NOT NULL,until_at TIMESTAMPTZ NOT NULL,
        state TEXT NOT NULL DEFAULT 'pending',call_id UUID UNIQUE,
        created_at TIMESTAMPTZ DEFAULT now())""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_requests_school
        ON verifyd_safety_line_requests(school,until_at)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_line_notes(
        school TEXT NOT NULL,student TEXT NOT NULL,guardian TEXT NOT NULL,author TEXT NOT NULL,
        request_id UUID NOT NULL,body TEXT NOT NULL CHECK(char_length(body) BETWEEN 1 AND 500),
        created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(), PRIMARY KEY(school,author,request_id))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_line_notes_thread
        ON verifyd_safety_line_notes(school,student,guardian,created_at)""")


def settings(cur, school, write=False, lock=True):
    require_test_school(cur,school)
    schema(cur)
    if write:
        cur.execute("INSERT INTO verifyd_safety_line_config(school,mode,minutes,zone,approval,revision) "
                    "VALUES(%s,'text',10,'America/New_York',false,0) ON CONFLICT DO NOTHING", (school,))
    cur.execute("SELECT mode,starts,ends,zone,minutes,approval,revision,urgent_until FROM verifyd_safety_line_config "
                "WHERE school=%s " + ("FOR UPDATE" if write else "FOR SHARE" if lock else ""), (school,))
    p=dict(cur.fetchone() or DEFAULT)
    cutoff=p.pop("urgent_until",None)
    if p["mode"]=="urgent":
        if not cutoff or cutoff<=datetime.now(timezone.utc):
            return dict(DEFAULT, revision=p["revision"], zone=p["zone"])
        p["urgent_until"]=cutoff
    return p


def admin(cur, school, who):
    guard(school)
    kind, _ = calls.authorized_call_role(cur, school, who)
    if kind != "admin":
        calls.fail(403, NO)


def allowed(p, media, now=None):
    if media not in ("audio","video") or p["mode"] not in ("voice","video","urgent"):
        return False
    if p["mode"]=="urgent":
        return bool(media=="audio" and p["approval"] and p.get("urgent_until") and
                    (now or datetime.now(timezone.utc))<p["urgent_until"])
    if media == "video" and p["mode"] != "video":
        return False
    if p["starts"] is None and p["ends"] is None:
        return True
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(p["zone"])).strftime("%H:%M")
    return bool(p["starts"] and p["ends"] and p["starts"] <= local < p["ends"])


def pair(cur, school, who, peer):
    from trust_voice_school_broadcasts import role, POLICY_VERSION
    from trust_voice_blocking import identities_blocked
    require_test_school(cur,school)
    first = calls.authorized_call_role(cur, school, who)[0]
    second = role(cur, school, peer)[0]
    if who == peer or {first, second} != {"student", "guardian"}:
        calls.fail(403, NO)
    student, guardian = (who, peer) if first == "student" else (peer, who)
    # The guardian's role alone might refer to a different child.
    cur.execute("""SELECT g.created_at FROM verifyd_safety_training_guardians g
        JOIN verifyd_safety_training_signoffs a ON a.school_id=g.school_id
        AND a.actor_id=g.guardian_id AND a.subject_id=g.child_id
        AND a.kind='guardian' AND a.policy_version=%s AND a.revoked_at IS NULL
        WHERE g.school_id=%s AND g.child_id=%s AND g.guardian_id=%s
        AND g.verified_by IS NOT NULL FOR SHARE OF g,a""", (POLICY_VERSION,school,student,guardian))
    link = cur.fetchone()
    if not link or identities_blocked(student, guardian):
        calls.fail(403, NO)
    return student, guardian, link["created_at"]


def verify(cur, school, row):
    guard(school)
    p = settings(cur, school, lock=False)
    if (not calls.native_call_enabled(school) or row["response_room_id"] is not None
            or p["revision"] != row["family_revision"] or not allowed(p,row["media"])
            or not row["family_until"] or row["family_until"] <= datetime.now(timezone.utc)):
        calls.fail(403, NO)
    _, _, linked = pair(cur,school,row["caller"],row["recipient"])
    if linked > row["expires_at"] - timedelta(seconds=calls.RING_SECONDS):
        calls.fail(403, NO)


def prepare(cur, school, who, peer, body):
    if body.response_room_id is not None or body.recipient_id.startswith(("network:", "@")):
        calls.fail(403, NO)
    p = settings(cur,school)
    if not allowed(p,body.media):
        calls.fail(403, NO)
    student,guardian,linked = pair(cur,school,who,peer)
    # Serialization also covers two family members calling in opposite directions.
    for ident in sorted([student,guardian]):
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("family/"+school+"/"+ident,))
    cur.execute("""SELECT 1 FROM verifyd_school_call_invites WHERE school_id=%s
         AND (caller IN (%s,%s) OR recipient IN (%s,%s)) AND family_revision IS NOT NULL
         AND (caller<>%s OR request_id<>%s) AND ((state='ringing' AND expires_at>clock_timestamp())
         OR (state='accepted' AND family_until>clock_timestamp())) LIMIT 1""",
         (school,student,guardian,student,guardian,who,str(body.request_id)))
    if cur.fetchone():
        calls.fail(409, "family_busy")
    return p, student, guardian, linked


def attach(cur, school, ctx, who, body, call_id):
    p, student, guardian, linked = ctx
    if p["approval"]:
        cur.execute("""UPDATE verifyd_safety_line_requests SET state='used',call_id=%s WHERE id=(
            SELECT id FROM verifyd_safety_line_requests WHERE school=%s AND caller=%s AND student=%s
            AND guardian=%s AND media=%s AND revision=%s AND state='approved' AND created_at>=%s
            AND until_at>clock_timestamp() ORDER BY created_at LIMIT 1 FOR UPDATE)""",
            (str(call_id),school,who,student,guardian,body.media,p["revision"],linked))
        if cur.rowcount != 1:
            calls.fail(403,"staff_approval_required")
    cur.execute("""UPDATE verifyd_school_call_invites SET family_revision=%s,
        family_until=clock_timestamp()+make_interval(mins=>%s) WHERE id=%s AND school_id=%s RETURNING *""",
        (p["revision"],p["minutes"],str(call_id),school))
    return cur.fetchone()


def directory(cur, school, who):
    from trust_voice_group_video import _configured
    role = calls.authorized_call_role(cur, school, who)[0]
    if role not in ("student","guardian"):
        calls.fail(403, NO)
    p = settings(cur,school)
    cur.execute("""SELECT i.id,i.handle FROM verifyd_safety_training_guardians g
       JOIN verifyd_identities i ON i.id=CASE WHEN g.child_id=%s THEN g.guardian_id ELSE g.child_id END
       WHERE g.school_id=%s AND (g.child_id=%s OR g.guardian_id=%s) ORDER BY i.handle LIMIT 50""",
       (who,school,who,who))
    contacts=[]
    for r in cur.fetchall():
        peer = str(r["id"])
        try:
            student,guardian,linked = pair(cur,school,who,peer)
        except HTTPException as exc:
            if exc.status_code == 403:
                continue
            raise
        cur.execute("""SELECT media,state FROM verifyd_safety_line_requests
           WHERE school=%s AND student=%s AND guardian=%s AND caller=%s AND revision=%s
           AND created_at>=%s AND until_at>now() AND state IN ('pending','approved')""",
           (school,student,guardian,who,p["revision"],linked))
        approvals={v["media"]:v["state"] for v in cur.fetchall()}
        contacts.append(dict(id=peer,handle=r["handle"],role="guardian" if role=="student" else "student",
                             approvals=approvals))
    return dict(ok=True, school_id=school, contacts=contacts, family_call=True,
                mode="voice" if p["mode"]=="urgent" else p["mode"], urgent_until=p.get("urgent_until"),
                approval=p["approval"], minutes=p["minutes"],
                available=allowed(p,"audio"), media_configured=bool(_configured()))


@router.get("/family-settings")
def get_policy(school: str, who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        admin(cur,school,who)
        return settings(cur,school)


@router.put("/family-settings")
def set_policy(school: str, body: Settings, who: str=Depends(calls.actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    with get_db() as conn:
        cur=conn.cursor()
        admin(cur,school,who)
        p=settings(cur,school,True)
        if p["revision"]!=body.revision:
            calls.fail(409,"settings_changed")
        result=body.model_dump()
        if body.mode=="text":
            result.update(approval=False,starts=None,ends=None)
        if p["mode"]=="urgent" and body.mode!="text":
            calls.fail(409,"end_emergency_access_first")
        if result==p:
            return result
        result["revision"]+=1
        cur.execute("""UPDATE verifyd_safety_line_config SET mode=%(mode)s,minutes=%(minutes)s,
            zone=%(zone)s,starts=%(starts)s,ends=%(ends)s,approval=%(approval)s,
            urgent_until=CASE WHEN %(mode)s='urgent' THEN clock_timestamp()+interval '15 minutes' END,
            revision=%(revision)s WHERE school=%(school)s""",dict(result,school=school))
        _audit(cur,school,who,"family_line_"+body.mode,str(result["revision"]))
        # Only end family calls. Cleanup is independent of browser sign-out.
        cur.execute("""UPDATE verifyd_school_call_invites SET state='ended',family_until=now(),
            family_cleanup=CASE WHEN state='accepted' THEN now() END
            WHERE school_id=%s AND family_revision IS NOT NULL AND state IN ('accepted','ringing')""",(school,))
        return settings(cur,school,lock=False)


@router.get("/family-line")
def home(school: str,who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        return directory(conn.cursor(),school,who)


@router.post("/family-line/requests")
def ask(school: str, body: Ask, who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        p=settings(cur,school)
        if not p["approval"] or not allowed(p,body.media):
            calls.fail(403,NO)
        child,adult,linked=pair(cur,school,who,body.peer)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("family/"+school+"/"+who,))
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_line_requests
            WHERE school=%s AND caller=%s AND created_at>now()-interval '10 minutes'""",(school,who))
        if cur.fetchone()["n"]>=8:
            calls.fail(429,"slow_down")
        cur.execute("""INSERT INTO verifyd_safety_line_requests(id,school,student,guardian,caller,media,revision,until_at)
            SELECT %s,%s,%s,%s,%s,%s,%s,now()+interval '10 minutes' WHERE NOT EXISTS(
            SELECT 1 FROM verifyd_safety_line_requests WHERE school=%s AND caller=%s AND student=%s AND guardian=%s
            AND media=%s AND revision=%s AND created_at>=%s AND until_at>now() AND state IN ('pending','approved'))""",
            (str(uuid4()),school,child,adult,who,body.media,p["revision"],school,who,child,adult,body.media,p["revision"],linked))
        return {"ok":True}


@router.get("/family-settings/requests")
def pending(school: str,who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        admin(cur,school,who)
        p=settings(cur,school)
        if not p["approval"] or not allowed(p,"audio"):
            return {"requests":[]}
        cur.execute("""SELECT r.id,r.media,s.handle AS student,g.handle AS guardian,
            CASE WHEN r.caller=r.student THEN 'student' ELSE 'guardian' END AS requested_by FROM verifyd_safety_line_requests r
            JOIN verifyd_safety_training_guardians l ON l.school_id=r.school AND l.child_id=r.student
            AND l.guardian_id=r.guardian AND l.created_at<=r.created_at
            JOIN verifyd_identities s ON s.id=r.student JOIN verifyd_identities g ON g.id=r.guardian
            WHERE r.school=%s AND r.state='pending' AND r.revision=%s AND r.until_at>now()
            ORDER BY r.created_at LIMIT 100""",(school,p["revision"]))
        return dict(requests=cur.fetchall())


@router.post("/family-settings/requests/{request_id}")
def decide(school: str,request_id: UUID,body: Review,who: str=Depends(calls.actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    with get_db() as conn:
        cur=conn.cursor()
        admin(cur,school,who)
        p=settings(cur,school)
        cur.execute("""SELECT * FROM verifyd_safety_line_requests WHERE id=%s AND school=%s
          AND state='pending' AND until_at>now() AND revision=%s FOR UPDATE""",(str(request_id),school,p["revision"]))
        row=cur.fetchone()
        if not row:
            calls.fail(409,"request_unavailable")
        if body.approve:
            _,_,link=pair(cur,school,row["student"],row["guardian"])
            if row["created_at"]<link or not p["approval"] or not allowed(p,row["media"]):
                calls.fail(403,NO)
        state="approved" if body.approve else "denied"
        cur.execute("UPDATE verifyd_safety_line_requests SET state=%s WHERE id=%s",(state,str(request_id)))
        _audit(cur,school,who,"family_request_"+state,str(request_id))
        return dict(ok=True)


@router.get("/family-line/messages")
def messages(school: str,peer: str,who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        student,guardian,linked=pair(cur,school,who,peer)
        schema(cur)
        cur.execute("""SELECT body,created_at,author=%s AS mine FROM verifyd_safety_line_notes
            WHERE school=%s AND student=%s AND guardian=%s AND created_at>=greatest(%s,now()-interval '24 hours')
            ORDER BY created_at DESC LIMIT 50""",(who,school,student,guardian,linked))
        notes=list(reversed(cur.fetchall()))
        cur.execute("""SELECT media,caller=%s AS outgoing,CASE
            WHEN state='ended' AND family_answered IS NOT TRUE THEN 'unanswered'
            WHEN state='ringing' AND expires_at<=now() THEN 'unanswered' ELSE state END AS state,expires_at-interval '30 seconds' AS started
            FROM verifyd_school_call_invites WHERE school_id=%s AND family_revision IS NOT NULL
            AND ((caller=%s AND recipient=%s) OR (caller=%s AND recipient=%s))
            AND expires_at-interval '30 seconds'>=greatest(%s,now()-interval '24 hours')
            ORDER BY expires_at DESC LIMIT 8""",(who,school,who,peer,peer,who,linked))
        return dict(messages=notes,history=cur.fetchall())


@router.post("/family-line/messages")
def post(school: str,body: Note,who: str=Depends(calls.actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        student,guardian,_=pair(cur,school,who,body.peer)
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("family/"+school+"/"+who,))
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_line_notes
          WHERE school=%s AND author=%s AND created_at>now()-interval '1 minute'""",(school,who))
        if cur.fetchone()["n"]>=20:
            calls.fail(429,"slow_down")
        cur.execute("""INSERT INTO verifyd_safety_line_notes(school,student,guardian,author,request_id,body)
           VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
           (school,student,guardian,who,str(body.request_id),body.body))
        if cur.rowcount==0:
            cur.execute("""SELECT 1 FROM verifyd_safety_line_notes WHERE school=%s AND student=%s AND guardian=%s
             AND author=%s AND request_id=%s AND body=%s""",(school,student,guardian,who,str(body.request_id),body.body))
            if not cur.fetchone():
                calls.fail(409,"request_id_conflict")
        return dict(ok=True)


# Only synthetic/authorized pilot calls ever receive a non-null family_revision.
# Never end leadership calls or trust the client's clock to enforce a cutoff.
def reconcile_once():
    from database import get_db
    import asyncio
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_line_config') AS present")
        if not cur.fetchone()["present"]:
            return {}
        cur.execute("""SELECT * FROM verifyd_school_call_invites
          WHERE family_revision IS NOT NULL AND state IN ('ringing','accepted')
          ORDER BY expires_at FOR UPDATE SKIP LOCKED""")
        ended=0
        for row in cur.fetchall():
            expired=row["state"]=="ringing" and row["expires_at"]<=datetime.now(timezone.utc)
            if not expired:
                try:
                    verify(cur,row["school_id"],row)
                    continue
                except HTTPException:
                    pass
            cur.execute("""UPDATE verifyd_school_call_invites SET state='ended',
                family_until=now(),family_cleanup=CASE WHEN state='accepted' THEN now() END WHERE id=%s""",(str(row["id"]),))
            ended+=1
        cur.execute("""SELECT school_id,id FROM verifyd_school_call_invites WHERE family_revision IS NOT NULL
            AND family_cleanup<=now() ORDER BY family_cleanup LIMIT 40 FOR UPDATE SKIP LOCKED""")
        due=cur.fetchall()
        for row in due:
            cur.execute("UPDATE verifyd_school_call_invites SET family_cleanup=now()+interval '15 seconds' WHERE id=%s",
                        (str(row["id"]),))
        cur.execute("DELETE FROM verifyd_safety_line_notes WHERE created_at<now()-interval '24 hours'")
        cur.execute("DELETE FROM verifyd_safety_line_requests WHERE until_at<now()-interval '24 hours'")
    if due:
        # A short-lived grant could still join after the first room deletion.
        # Retry room closure until the last possible 30s join token has expired.
        closed=asyncio.run(close_rooms(due))
        if closed:
            with get_db() as conn:
                cur=conn.cursor()
                for cid in closed:
                    cur.execute("""UPDATE verifyd_school_call_invites SET family_cleanup=NULL WHERE id=%s
                        AND family_revision IS NOT NULL AND family_until < now()-interval '35 seconds'""",(cid,))
    return {"ended":ended,"cleanup":len(due)}


async def close_rooms(rows):
    import asyncio
    from livekit import api
    from trust_voice_group_video import _livekit_api_url, _livekit_key, _livekit_secret
    async with api.LiveKitAPI(_livekit_api_url(),api_key=_livekit_key(),api_secret=_livekit_secret()) as client:
        async def close(row):
            room=calls.media_room_name(row["school_id"],row["id"],None)
            try:
                await asyncio.wait_for(client.room.delete_room(api.DeleteRoomRequest(room=room)),timeout=3)
            except Exception as exc:
                if getattr(exc, "code", None) != "not_found":
                    return None
            return str(row["id"])
        return [cid for cid in await asyncio.gather(*(close(row) for row in rows)) if cid]


def start_worker():
    import logging
    import threading
    from scheduler_coordination import run_coordinated
    stop=threading.Event()
    def worker():
        while not stop.wait(4):
            try:
                run_coordinated("school-family-line",reconcile_once)
            except Exception as exc:
                logging.getLogger(__name__).warning("Family cleanup pending (%s)",type(exc).__name__)
    if os.getenv("VERIFYD_SAFETY_FAMILY_SCHOOL_IDS","").strip() or os.getenv("VERIFYD_SAFETY_FAMILY_DRAIN")=="1":
        threading.Thread(target=worker,daemon=True,name="school-family-cleanup").start()
    return stop

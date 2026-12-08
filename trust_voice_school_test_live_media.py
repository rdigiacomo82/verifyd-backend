"""Restricted synthetic-school pilot for announcements and leadership rooms.

Disabled by default, separate from live emergency activation and Circle media.
Do not enable before isolated media, revocation, and device delivery tests.
"""
import os
import uuid
from datetime import timedelta
from hashlib import sha256
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, model_validator

from database import get_db
from trust_voice_school_call_invites import actor, authorized_call_role, fail, test_call_school
from trust_voice_school_broadcasts import ROLE_SQL, POLICY_VERSION

router = APIRouter()
MODES = {"announcement", "response_room"}
SESSION_MINUTES = 15
WORKER_MAX_AGE_SECONDS = 15
GRANT_TTL_SECONDS = 30
CLEANUP_REPLAY_WINDOW_SECONDS = 60


class PilotRequest(BaseModel, extra="forbid"):
    mode: Literal["announcement", "response_room"]
    client_id: uuid.UUID
    written_instruction: str = Field(default="", max_length=1500)

    @model_validator(mode="after")
    def require_instruction(self):
        if self.mode == "announcement" and not self.written_instruction.strip():
            raise ValueError("Written instructions are required")
        return self


def pilot_enabled(school):
    return os.getenv("VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED") == "1" and test_call_school(school)


def prepare(school, authorization):
    if not pilot_enabled(school):
        fail(404, "not_found")
    return actor(school, authorization, None)


def authorize(cur, school, identity):
    # Verify the synthetic school name even if a school happens to be live activated.
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s", (school,))
    row = cur.fetchone()
    if not row or row["school_name"].strip().casefold() != "test school":
        fail(403, "synthetic_school_required")
    kind, principal = authorized_call_role(cur, school, identity)
    if kind != "admin":
        fail(403, "school_administrator_required")
    return principal


def ensure(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_test_live_media_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media (
      school_id TEXT NOT NULL, session_id UUID PRIMARY KEY, creator_id TEXT NOT NULL,
      client_id UUID NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('announcement','response_room')),
      written_instruction TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
      closed_at TIMESTAMPTZ, UNIQUE(school_id,creator_id,client_id), UNIQUE(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media_members (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      acknowledged_at TIMESTAMPTZ, PRIMARY KEY(session_id,identity_id),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS cleanup_verified_at TIMESTAMPTZ""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media_grants (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      session_ref TEXT NOT NULL, PRIMARY KEY(session_id,identity_id,session_ref),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media_worker (
      singleton BOOLEAN PRIMARY KEY CHECK(singleton), healthy_at TIMESTAMPTZ NOT NULL)""")


def worker_ready(cur):
    cur.execute("""SELECT healthy_at>clock_timestamp()-(%s*interval '1 second') AS healthy
      FROM verifyd_safety_test_live_media_worker WHERE singleton""",(WORKER_MAX_AGE_SECONDS,))
    return bool((cur.fetchone() or {}).get("healthy"))


def require_worker(cur):
    if not worker_ready(cur):
        fail(503, "media_lifecycle_worker_unavailable")


def session_ref(authorization, identity):
    from trust_voice_native_calls import _auth
    user, payload = _auth(authorization, require_pilot=False)
    if str(user.get("id")) != identity or payload.get("purpose") != "trust_voice_session":
        fail(403,"persistent_school_session_required")
    return str(payload["session_id"])


def record_grant(cur, school, sid, identity, ref):
    cur.execute("""SELECT 1 FROM verifyd_voice_sessions WHERE session_id=%s
      AND identity_id=%s AND revoked_at IS NULL""",(ref,identity))
    if not cur.fetchone():
        fail(403,"persistent_school_session_required")
    cur.execute("""INSERT INTO verifyd_safety_test_live_media_grants
      (school_id,session_id,identity_id,session_ref) VALUES (%s,%s,%s,%s)
      ON CONFLICT DO NOTHING""",(school,str(sid),identity,ref))


def invalid_room(cur, row):
    if not pilot_enabled(row["school_id"]) or row["expired"]:
        return True
    school, sid = row["school_id"], str(row["session_id"])
    try:
        creator_principal = authorize(cur, school, row["creator_id"])
        if row["mode"] == "announcement" and not creator_principal:
            return True
        cur.execute("""SELECT identity_id FROM verifyd_safety_test_live_media_members
          WHERE school_id=%s AND session_id=%s""",(school,sid))
        members=cur.fetchall()
        for member in members:
            authorize(cur,school,member["identity_id"])
    except HTTPException as exc:
        if exc.status_code in (401,403,404):
            return True
        raise
    cur.execute("""SELECT 1 FROM verifyd_safety_test_live_media_grants g
      WHERE g.school_id=%s AND g.session_id=%s AND NOT EXISTS (
        SELECT 1 FROM verifyd_voice_sessions v WHERE v.session_id=g.session_ref
          AND v.identity_id=g.identity_id AND v.revoked_at IS NULL) LIMIT 1""",(school,sid))
    return bool(cur.fetchone())


async def delete_and_verify(room):
    """Do not use the existing quiet-delete helper: provider errors must be visible."""
    from livekit import api
    from trust_voice_group_video import _livekit_api_url, _livekit_key, _livekit_secret
    async with api.LiveKitAPI(_livekit_api_url(),api_key=_livekit_key(),api_secret=_livekit_secret()) as client:
        response=await client.room.list_rooms(api.ListRoomsRequest(names=[room]))
        if any(r.name==room for r in response.rooms):
            await client.room.delete_room(api.DeleteRoomRequest(room=room))
        response=await client.room.list_rooms(api.ListRoomsRequest(names=[room]))
        return not any(r.name==room for r in response.rooms)


def reconcile_once():
    """Bounded worker; caller serializes ticks across web instances.

    End the entire synthetic room on any member/session revocation, and
    retry deletion throughout the unexpired token replay window.
    """
    import asyncio
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_test_live_media') AS registry")
        registry=bool((cur.fetchone() or {}).get("registry"))
        if not registry and os.getenv("VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED")!="1":
            return {"closed":0,"pending":0}
        ensure(cur)
        cur.execute("""SELECT *,expires_at<=clock_timestamp() AS expired
          FROM verifyd_safety_test_live_media WHERE closed_at IS NULL
          ORDER BY expires_at LIMIT 20 FOR UPDATE""")
        for row in cur.fetchall():
            if invalid_room(cur,row):
                cur.execute("""UPDATE verifyd_safety_test_live_media SET closed_at=clock_timestamp()
                  WHERE session_id=%s AND closed_at IS NULL""",(str(row["session_id"]),))
        cur.execute("""SELECT school_id,session_id,closed_at,
          closed_at<=clock_timestamp()-(%s*interval '1 second') AS replay_elapsed
          FROM verifyd_safety_test_live_media WHERE closed_at IS NOT NULL
          AND cleanup_verified_at IS NULL ORDER BY closed_at LIMIT 20""",(CLEANUP_REPLAY_WINDOW_SECONDS,))
        pending=cur.fetchall()
    failed=False
    for row in pending:
        try:
            absent=asyncio.run(asyncio.wait_for(delete_and_verify(room_name(row["school_id"],row["session_id"])),timeout=8))
        except Exception:
            absent=False
        if not absent:
            failed=True
        elif row["replay_elapsed"]:
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_safety_test_live_media SET cleanup_verified_at=clock_timestamp()
                  WHERE session_id=%s AND closed_at IS NOT NULL""",(str(row["session_id"]),))
    with get_db() as conn:
        cur=conn.cursor()
        if failed:
            cur.execute("DELETE FROM verifyd_safety_test_live_media_worker WHERE singleton")
        else:
            cur.execute("""INSERT INTO verifyd_safety_test_live_media_worker(singleton,healthy_at)
              VALUES(TRUE,clock_timestamp()) ON CONFLICT(singleton) DO UPDATE SET healthy_at=EXCLUDED.healthy_at""")
    return {"pending":len(pending),"healthy":not failed}


def room_name(school, session_id):
    return "safety-test-live-" + sha256((school + "/" + str(session_id)).encode()).hexdigest()


def permissions(mode, creator):
    if mode not in MODES:
        fail(403, "unknown_mode")
    # Announcement recipients cannot publish microphone, camera, or data.
    sources = ["microphone"] if mode == "announcement" and creator else (
        ["microphone", "camera"] if mode == "response_room" else [])
    return {"can_subscribe": True, "can_publish": bool(sources),
            "can_publish_data": False, "can_publish_sources": sources}


def public(row, identity):
    return {"session_id": str(row["session_id"]), "mode": row["mode"],
            "written_instruction": row["written_instruction"], "expires_at": row["expires_at"],
            "closed_at": row["closed_at"], "is_creator": row["creator_id"] == identity,
            "test_only": True}


def member_session(cur, school, sid, identity):
    cur.execute("""SELECT s.* FROM verifyd_safety_test_live_media s
        JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
        WHERE s.school_id=%s AND s.session_id=%s AND m.identity_id=%s
        AND s.closed_at IS NULL AND s.expires_at>clock_timestamp() FOR SHARE OF s""",
        (school,str(sid),identity))
    row = cur.fetchone()
    if not row:
        fail(404, "active_pilot_session_required")
    # Creator revocation also stops issuing grants to every recipient.
    authorize(cur, school, row["creator_id"])
    return row


def json_response(obj):
    return JSONResponse(jsonable_encoder(obj), headers={"Cache-Control":"no-store"})


@router.get("/schools/{school}/test-live-media/sessions")
def list_pilot(school: str, authorization: Optional[str] = Header(None)):
    from trust_voice_group_video import _configured
    identity = prepare(school, authorization)
    with get_db() as conn:
        cur = conn.cursor()
        principal = authorize(cur, school, identity)
        ensure(cur)
        lifecycle_ready=worker_ready(cur)
        cur.execute("""SELECT s.* FROM verifyd_safety_test_live_media s
          JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
          WHERE s.school_id=%s AND m.identity_id=%s AND s.closed_at IS NULL
          AND s.expires_at>clock_timestamp() ORDER BY s.expires_at LIMIT 10""",(school,identity))
        rows = cur.fetchall()
        sessions = []
        from fastapi import HTTPException
        for row in rows:
            try:
                authorize(cur,school,row["creator_id"])
            except HTTPException as exc:
                if exc.status_code == 403:
                    continue
                raise
            sessions.append(public(row,identity))
    return json_response({"ok":True,"test_only":True,"media_configured":bool(_configured() and lifecycle_ready),
        "can_announce":principal and lifecycle_ready,"can_start_room":lifecycle_ready,"sessions":sessions,
        "native_delivery_verified":False,"revocation_verified":False})


@router.post("/schools/{school}/test-live-media/sessions")
def start_pilot(school: str, body: PilotRequest, authorization: Optional[str] = Header(None)):
    from trust_voice_group_video import _configured
    identity = prepare(school, authorization)
    ref=session_ref(authorization,identity)
    with get_db() as conn:
        cur = conn.cursor()
        principal = authorize(cur,school,identity)
        if body.mode == "announcement" and not principal:
            fail(403,"principal_required")
        if not _configured():
            fail(503,"school_call_media_unavailable")
        ensure(cur)
        require_worker(cur)
        cur.execute("""SELECT * FROM verifyd_safety_test_live_media
            WHERE school_id=%s AND creator_id=%s AND client_id=%s""",
            (school,identity,str(body.client_id)))
        row=cur.fetchone()
        if row:
            if row["mode"] != body.mode or row["written_instruction"] != body.written_instruction:
                fail(409,"client_id_conflict")
            return json_response({"ok":True,"session":public(row,identity),"created":False})
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_test_live_media
            WHERE school_id=%s AND closed_at IS NULL AND expires_at>clock_timestamp()""",(school,))
        if cur.fetchone()["n"] >= 2:
            fail(409,"pilot_session_limit")
        cur.execute("SELECT identity_id FROM ("+ROLE_SQL+") q WHERE q.kind='admin'",
                    (POLICY_VERSION,POLICY_VERSION,school))
        recipients={str(r["identity_id"]) for r in cur.fetchall()}
        if identity not in recipients or len(recipients)>10:
            fail(409,"pilot_administrator_roster_limit")
        sid=str(uuid.uuid4())
        cur.execute("""INSERT INTO verifyd_safety_test_live_media
            (school_id,session_id,creator_id,client_id,mode,written_instruction,expires_at)
            VALUES (%s,%s,%s,%s,%s,%s,clock_timestamp()+%s) RETURNING *""",
            (school,sid,identity,str(body.client_id),body.mode,body.written_instruction,
             timedelta(minutes=SESSION_MINUTES)))
        row=cur.fetchone()
        for member in sorted(recipients):
            cur.execute("""INSERT INTO verifyd_safety_test_live_media_members
                (school_id,session_id,identity_id) VALUES (%s,%s,%s)""",(school,sid,member))
        record_grant(cur,school,sid,identity,ref)
    return json_response({"ok":True,"session":public(row,identity),"created":True})


@router.post("/schools/{school}/test-live-media/sessions/{sid}/acknowledge")
def acknowledge(school: str, sid: uuid.UUID, authorization: Optional[str] = Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        authorize(cur,school,identity)
        ensure(cur)
        member_session(cur,school,sid,identity)
        cur.execute("""UPDATE verifyd_safety_test_live_media_members
          SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp())
          WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,str(sid),identity))
    return json_response({"ok":True,"acknowledged":True})


@router.post("/schools/{school}/test-live-media/sessions/{sid}/media/connection")
def connect(school: str, sid: uuid.UUID, authorization: Optional[str] = Header(None)):
    from livekit import api
    from trust_voice_group_video import _configured, _livekit_url, _livekit_key, _livekit_secret
    identity=prepare(school,authorization)
    ref=session_ref(authorization,identity)
    with get_db() as conn:
        cur=conn.cursor()
        authorize(cur,school,identity)
        ensure(cur)
        require_worker(cur)
        row=member_session(cur,school,sid,identity)
        record_grant(cur,school,sid,identity,ref)
        if not _configured():
            fail(503,"school_call_media_unavailable")
        room=room_name(school,sid)
        rights=permissions(row["mode"],row["creator_id"]==identity)
        grant=api.VideoGrants(room_join=True,room=room,**rights)
        participant=sha256((room+"/"+identity).encode()).hexdigest()
        token=(api.AccessToken(_livekit_key(),_livekit_secret()).with_identity(participant)
            .with_grants(grant).with_ttl(timedelta(seconds=GRANT_TTL_SECONDS)).to_jwt())
    return json_response({"ok":True,"server_url":_livekit_url(),"participant_token":token,
                          "permissions":rights,"expires_at":row["expires_at"]})


@router.post("/schools/{school}/test-live-media/sessions/{sid}/close")
def close(school: str, sid: uuid.UUID, tasks: BackgroundTasks, authorization: Optional[str] = Header(None)):
    from trust_voice_group_video import _delete_room_quietly
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        principal=authorize(cur,school,identity)
        ensure(cur)
        cur.execute("""SELECT * FROM verifyd_safety_test_live_media WHERE school_id=%s
            AND session_id=%s FOR UPDATE""",(school,str(sid)))
        row=cur.fetchone()
        if not row or (not principal and row["creator_id"]!=identity):
            fail(404,"pilot_session_not_found")
        cur.execute("""UPDATE verifyd_safety_test_live_media
            SET closed_at=COALESCE(closed_at,clock_timestamp()) WHERE school_id=%s AND session_id=%s""",
            (school,str(sid)))
    tasks.add_task(_delete_room_quietly,room_name(school,sid))
    return json_response({"ok":True,"closed":True,"media_disconnection_verified":False,
                          "emergency_status_changed":False})

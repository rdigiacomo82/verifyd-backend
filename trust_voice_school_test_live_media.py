"""Restricted synthetic-school pilot for announcements and leadership rooms.

Disabled by default, separate from live emergency activation and Circle media.
Do not enable before isolated media, revocation, and device delivery tests.
"""
import os
import logging
import uuid
from datetime import datetime, timedelta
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
MODES = {"announcement", "response_room", "radio", "intercom", "trip"}
SESSION_MINUTES = 15
TRIP_MAX_HOURS = 12
WORKER_MAX_AGE_SECONDS = 15
GRANT_TTL_SECONDS = 30
RADIO_LEASE_SECONDS = 15
CLEANUP_REPLAY_WINDOW_SECONDS = 60


class PilotRequest(BaseModel, extra="forbid"):
    mode: Literal["announcement", "response_room", "radio", "intercom", "trip"]
    client_id: uuid.UUID
    written_instruction: str = Field(default="", max_length=1500)
    endpoint_label: str = Field(default="", max_length=100)

    @model_validator(mode="after")
    def require_instruction(self):
        if self.mode == "announcement" and not self.written_instruction.strip():
            raise ValueError("Written instructions are required")
        if (self.mode == "intercom") != bool(self.endpoint_label.strip()):
            raise ValueError("Intercom requires an assigned endpoint")
        return self


def mode_enabled(mode):
    return mode in {"announcement","response_room"} or (mode in {"radio","intercom","trip"} and os.getenv("VERIFYD_SAFETY_TEST_"+mode.upper()+"_ENABLED")=="1")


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


def extended_intercom_enabled():
    return mode_enabled("intercom") and os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_ADULT_ROLES_ENABLED")=="1"


def student_intercom_enabled():
    return mode_enabled("intercom") and os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_STUDENT_RECEIVE_ENABLED")=="1"


def student_intercom_member(cur,school,identity):
    if not student_intercom_enabled():
        fail(404,"not_found")
    from trust_voice_school_student_device import _supervised, _guardian_ready
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school,))
    row=cur.fetchone()
    if not row or row["school_name"].strip().casefold()!="test school":
        fail(403,"synthetic_school_required")
    kind,_=authorized_call_role(cur,school,identity)
    if kind!="student":
        fail(403,"intercom_student_membership_required")
    _supervised(cur,school,identity)
    _guardian_ready(cur,school,identity)
    return "student",False


def intercom_member_role(cur, school, identity):
    # This is a narrow receiving permission, not general school calling access.
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school,))
    record=cur.fetchone()
    if not record or record["school_name"].strip().casefold()!="test school":
        fail(403,"synthetic_school_required")
    kind,principal=authorized_call_role(cur,school,identity)
    if kind=="admin" or (extended_intercom_enabled() and kind in {"staff","response"}):
        return kind,principal
    fail(403,"intercom_adult_membership_required")


def authorize_media_member(cur,school,identity,mode,allow_student=False):
    if mode=="intercom":
        try:
            return intercom_member_role(cur,school,identity)
        except HTTPException as exc:
            if not allow_student or exc.status_code!=403:
                raise
            return student_intercom_member(cur,school,identity)
    return "admin",authorize(cur,school,identity)


def intercom_adults(cur,school):
    kinds=["admin","staff","response"] if extended_intercom_enabled() else ["admin"]
    cur.execute("SELECT identity_id FROM ("+ROLE_SQL+") q WHERE q.kind=ANY(%s)",
                (POLICY_VERSION,POLICY_VERSION,school,kinds))
    return {str(r["identity_id"]) for r in cur.fetchall()}


def intercom_targets(cur,school,label):
    adults=intercom_adults(cur,school)
    if not student_intercom_enabled():
        return adults
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        return adults
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
      WHERE school_id=%s AND channel='school' AND tool='intercom'""",(school,))
    assignments=((cur.fetchone() or {}).get("settings") or {}).get("assignments",[])
    matches=[a.get("staff_id") for a in assignments if a.get("label")==label]
    if len(matches)!=1 or not matches[0] or matches[0] in adults:
        return adults
    try:
        student_intercom_member(cur,school,matches[0])
    except HTTPException as exc:
        if exc.status_code not in (401,403,404,409):
            raise
    else:
        adults.add(matches[0])
    return adults

def ensure(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_test_live_media_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media (
      school_id TEXT NOT NULL, session_id UUID PRIMARY KEY, creator_id TEXT NOT NULL,
      client_id UUID NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('announcement','response_room','radio','intercom','trip')),
      written_instruction TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
      closed_at TIMESTAMPTZ, UNIQUE(school_id,creator_id,client_id), UNIQUE(school_id,session_id))""")
    cur.execute("""ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS endpoint_label TEXT NOT NULL DEFAULT ''""")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS network_group_id UUID")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS district_id TEXT")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS district_recipient_id TEXT")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS district_initiated BOOLEAN NOT NULL DEFAULT FALSE")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS floor_owner TEXT")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS floor_expires_at TIMESTAMPTZ")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS floor_id UUID")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS floor_session_ref TEXT")
    cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS floor_ready BOOLEAN NOT NULL DEFAULT FALSE")
    cur.execute("""SELECT pg_get_constraintdef(oid) AS definition FROM pg_constraint WHERE conrelid='verifyd_safety_test_live_media'::regclass AND conname='verifyd_safety_test_live_media_mode_check'""")
    constraint=cur.fetchone()
    if constraint and "trip" not in constraint["definition"]:
        cur.execute("ALTER TABLE verifyd_safety_test_live_media DROP CONSTRAINT verifyd_safety_test_live_media_mode_check")
        cur.execute("ALTER TABLE verifyd_safety_test_live_media ADD CONSTRAINT verifyd_safety_test_live_media_mode_check CHECK(mode IN ('announcement','response_room','radio','intercom','trip'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media_members (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      acknowledged_at TIMESTAMPTZ, PRIMARY KEY(session_id,identity_id),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_trip_attendance (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, student_id TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'unconfirmed' CHECK(status IN ('unconfirmed','present','needs_followup')),
      updated_by TEXT, updated_at TIMESTAMPTZ, PRIMARY KEY(session_id,student_id),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_trip_location (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      session_ref TEXT NOT NULL, latitude DOUBLE PRECISION NOT NULL CHECK(latitude BETWEEN -90 AND 90),
      longitude DOUBLE PRECISION NOT NULL CHECK(longitude BETWEEN -180 AND 180),
      accuracy_m DOUBLE PRECISION NOT NULL CHECK(accuracy_m BETWEEN 0 AND 100000),
      shared_at TIMESTAMPTZ NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
      PRIMARY KEY(session_id,identity_id),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""ALTER TABLE verifyd_safety_test_live_media ADD COLUMN IF NOT EXISTS cleanup_verified_at TIMESTAMPTZ""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_live_media_grants (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      session_ref TEXT NOT NULL, PRIMARY KEY(session_id,identity_id,session_ref),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_student_media_grants (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      device_session_hash TEXT NOT NULL, PRIMARY KEY(session_id,identity_id,device_session_hash),
      FOREIGN KEY(school_id,session_id) REFERENCES verifyd_safety_test_live_media(school_id,session_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_ptt_channels (
      school_id TEXT NOT NULL, device_hash TEXT NOT NULL, identity_id TEXT NOT NULL,
      channel_id UUID NOT NULL, ciphertext TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
      PRIMARY KEY(school_id,device_hash))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_native_media_grants (
      school_id TEXT NOT NULL, session_id UUID NOT NULL, identity_id TEXT NOT NULL,
      device_hash TEXT NOT NULL, PRIMARY KEY(session_id,identity_id,device_hash),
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
    if not pilot_enabled(row["school_id"]) or row["expired"] or not mode_enabled(row.get("mode","response_room")):
        return True
    school, sid = row["school_id"], str(row["session_id"])
    if row["mode"]=="radio" and row.get("floor_owner") and row.get("floor_expired"):
        return True
    try:
        creator_principal = (False if row.get("district_id") and row.get("district_initiated") else authorize(cur, school, row["creator_id"]))
        if row["mode"] in {"announcement","trip"} and not creator_principal:
            return True
        cur.execute("""SELECT identity_id FROM verifyd_safety_test_live_media_members
          WHERE school_id=%s AND session_id=%s""",(school,sid))
        members=cur.fetchall()
        if row.get("network_group_id"):
            from trust_voice_school_call_groups import conference_valid
            if row["mode"]!="response_room" or row.get("district_id") or not conference_valid(
                    cur,school,row["network_group_id"],row["creator_id"],{str(m["identity_id"]) for m in members}):
                return True
        if row.get("district_id"):
            if row["mode"]!="intercom" or not district_media_enabled() or {m["identity_id"] for m in members}!={row["creator_id"],row["district_recipient_id"]}:
                return True
            if row.get("district_initiated"):
                district_pair(cur,school,row["district_id"],row["creator_id"],row["district_recipient_id"],True)
            else:
                if not creator_principal:
                    return True
                district_contact(cur,school,row["district_id"],row["district_recipient_id"])
        else:
            for member in members:
                kind,_=authorize_media_member(cur,school,member["identity_id"],row["mode"],allow_student=True)
                if kind=="student" and not creator_principal:
                    return True
        if row["mode"]=="trip":
            ids={m["identity_id"] for m in members}
            staff,students,deadline=trip_roster(cur,school,row["creator_id"],ids)
            cur.execute("SELECT student_id FROM verifyd_safety_test_trip_attendance WHERE school_id=%s AND session_id=%s",(school,sid))
            if staff!=ids or students!={m["student_id"] for m in cur.fetchall()} or row["expires_at"]>deadline:
                return True
        if row["mode"] in {"intercom","radio"} and not row.get("district_id"):
            ids={m["identity_id"] for m in members}
            expected=(intercom_recipients(cur,school,row["creator_id"],row["endpoint_label"],intercom_targets(cur,school,row["endpoint_label"]))
                      if row["mode"]=="intercom" else radio_recipients(cur,school,row["creator_id"],ids))
            if expected!=ids:
                return True
    except HTTPException as exc:
        if exc.status_code in (401,403,404,409):
            return True
        raise
    cur.execute("""SELECT 1 FROM verifyd_safety_test_live_media_grants g
      WHERE g.school_id=%s AND g.session_id=%s AND NOT EXISTS (
        SELECT 1 FROM verifyd_voice_sessions v WHERE v.session_id=g.session_ref
          AND v.identity_id=g.identity_id AND v.revoked_at IS NULL) LIMIT 1""",(school,sid))
    if cur.fetchone():
        return True
    if row["mode"] in {"announcement","radio","intercom"}:
        cur.execute("""SELECT identity_id,device_hash FROM verifyd_safety_test_native_media_grants
          WHERE school_id=%s AND session_id=%s""",(school,sid))
        native_grants=cur.fetchall()
        if native_grants:
            from trust_voice_school_native_media import native_listen_enabled, native_device_valid
            if not native_listen_enabled(school) or any(not native_device_valid(cur,school,g["identity_id"],g["device_hash"]) for g in native_grants):
                return True
    if row["mode"]=="intercom":
        cur.execute("""SELECT identity_id,device_session_hash FROM verifyd_safety_test_student_media_grants
          WHERE school_id=%s AND session_id=%s""",(school,sid))
        grants=cur.fetchall()
        if grants and not student_intercom_enabled():
            return True
        if grants:
            from trust_voice_school_student_device import _session_by_digest
            for grant in grants:
                try:
                    current=_session_by_digest(grant["device_session_hash"])
                    if current["school_id"]!=school or current["student_id"]!=grant["identity_id"]:
                        return True
                except HTTPException as exc:
                    if exc.status_code in (401,403,404,409,503):
                        return True
                    raise
    return False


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
        cur.execute("""SELECT *,expires_at<=clock_timestamp() AS expired,floor_expires_at<=clock_timestamp() AS floor_expired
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
        # Keep only an adult's latest short-lived check-in, never a location history.
        cur.execute("""DELETE FROM verifyd_safety_test_trip_location l
          WHERE l.expires_at<=clock_timestamp() OR NOT EXISTS(
            SELECT 1 FROM verifyd_safety_test_live_media s WHERE s.school_id=l.school_id
              AND s.session_id=l.session_id AND s.mode='trip' AND s.closed_at IS NULL
              AND s.expires_at>clock_timestamp())
          OR NOT EXISTS(SELECT 1 FROM verifyd_voice_sessions v WHERE v.session_id=l.session_ref
            AND v.identity_id=l.identity_id AND v.revoked_at IS NULL)""")
        if not trip_location_enabled():
            cur.execute("DELETE FROM verifyd_safety_test_trip_location")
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
        ["microphone", "camera"] if mode == "response_room" else ["microphone"] if mode in {"intercom","trip"} else [])
    return {"can_subscribe": True, "can_publish": bool(sources),
            "can_publish_data": False, "can_publish_sources": sources}


def public(row, identity):
    return {"session_id": str(row["session_id"]), "mode": row["mode"],
            "written_instruction": row["written_instruction"], "expires_at": row["expires_at"],
            "closed_at": row["closed_at"], "is_creator": row["creator_id"] == identity,
            "network_group_id":str(row["network_group_id"]) if row.get("network_group_id") else None,
            "test_only": True, "endpoint_label":row.get("endpoint_label",""), "floor_held":bool(row.get("floor_owner")), "floor_is_mine":row.get("floor_owner")==identity, "floor_speaker":row.get("floor_speaker") if row.get("floor_owner") else None, "trip_membership_accepted":bool(row.get("acknowledged_at"))}


def member_session(cur, school, sid, identity, *, student_device=False):
    cur.execute("""SELECT s.*,m.acknowledged_at, s.floor_expires_at<=clock_timestamp() AS floor_expired FROM verifyd_safety_test_live_media s
        JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
        WHERE s.school_id=%s AND s.session_id=%s AND m.identity_id=%s
        AND s.closed_at IS NULL AND s.expires_at>clock_timestamp() FOR SHARE OF s""",
        (school,str(sid),identity))
    row = cur.fetchone()
    if not row:
        fail(404, "active_pilot_session_required")
    if not mode_enabled(row["mode"]) or row.get("district_id"):
        fail(404,"not_found")
    # Creator revocation also stops issuing grants to every recipient.
    if student_device:
        if row["mode"]!="intercom":
            fail(403,"student_intercom_only")
        student_intercom_member(cur,school,identity)
    else:
        authorize_media_member(cur,school,identity,row["mode"])
    principal=authorize(cur, school, row["creator_id"])
    if row["mode"] in {"announcement","trip"} and not principal:
        fail(403,"principal_required")
    if (row["mode"] in {"radio","intercom","trip"} or row.get("network_group_id")) and invalid_room(cur,{**row,"expired":False}):
        fail(409,"current_media_scope_changed")
    return row


def available_intercom_endpoints(cur,school,identity,principal):
    if not mode_enabled("intercom"):
        return []
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        return []
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
        WHERE school_id=%s AND channel='school' AND tool='intercom'""",(school,))
    assignments=((cur.fetchone() or {}).get("settings") or {}).get("assignments",[])
    adults=intercom_adults(cur,school)
    result=[]
    seen=set()
    for assignment in assignments:
        label=assignment.get("label","")
        target=assignment.get("staff_id")
        if not label or label in seen or target==identity or sum(a.get("label")==label for a in assignments)!=1:
            continue
        seen.add(label)
        try:
            if target in adults:
                kind,_=intercom_member_role(cur,school,target)
            elif principal and student_intercom_enabled():
                kind,_=student_intercom_member(cur,school,target)
            else:
                continue
        except HTTPException as exc:
            if exc.status_code in (401,403,404,409):
                continue
            raise
        result.append({"label":label,"recipient_role":kind,"receive_only":kind=="student"})
    return result


def json_response(obj):
    return JSONResponse(jsonable_encoder(obj), headers={"Cache-Control":"no-store"})


def trip_duration(mode):
    # A scheduled day trip can remain active while staff switch networks.
    # Other communication rooms retain their existing 15-minute limit.
    return timedelta(hours=TRIP_MAX_HOURS) if mode=="trip" else timedelta(minutes=SESSION_MINUTES)


def trip_start_readiness(cur,school,identity):
    cur.execute("SELECT identity_id FROM ("+ROLE_SQL+") q WHERE q.kind='admin'",
                (POLICY_VERSION,POLICY_VERSION,school))
    admins={str(r["identity_id"]) for r in cur.fetchall()}
    try:
        staff,students,end=trip_roster(cur,school,identity,admins)
    except HTTPException as exc:
        if exc.status_code!=409:
            raise
        return {"ready":False,"reason":exc.detail.get("error","trip_setup_required") if isinstance(exc.detail,dict) else "trip_setup_required"}
    if len(staff)>10:
        return {"ready":False,"reason":"pilot_administrator_roster_limit"}
    return {"ready":True,"adult_count":len(staff),"student_count":len(students),"return_at":end}


def trip_assignment(cur,school,identity):
    # Only called for a currently authorized administrator. A saved roster
    # does not grant a media connection or disclose other students/adults.
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        return False
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
      WHERE school_id=%s AND channel='school' AND tool='trip'""",(school,))
    settings=(cur.fetchone() or {}).get("settings") or {}
    return identity in settings.get("staff_ids",[]) and bool(settings.get("name","").strip())


@router.get("/schools/{school}/test-live-media/sessions")
def list_pilot(school: str, authorization: Optional[str] = Header(None)):
    from trust_voice_group_video import _configured
    identity = prepare(school, authorization)
    with get_db() as conn:
        cur = conn.cursor()
        kind,principal = intercom_member_role(cur,school,identity) if extended_intercom_enabled() else ("admin",authorize(cur, school, identity))
        admin=kind=="admin"
        ensure(cur)
        lifecycle_ready=worker_ready(cur)
        cur.execute("""SELECT s.*,m.acknowledged_at,(SELECT i.handle FROM verifyd_identities i WHERE i.id=s.floor_owner) AS floor_speaker FROM verifyd_safety_test_live_media s
          JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
          WHERE s.school_id=%s AND m.identity_id=%s AND s.closed_at IS NULL
          AND s.expires_at>clock_timestamp() ORDER BY s.expires_at LIMIT 10""",(school,identity))
        rows = cur.fetchall()
        sessions = []
        from fastapi import HTTPException
        for row in rows:
            if row.get("district_id") or not mode_enabled(row["mode"]) or (not admin and row["mode"]!="intercom"):
                continue
            try:
                authorize(cur,school,row["creator_id"])
                if (row["mode"] in {"intercom","trip"} or row.get("network_group_id")) and invalid_room(cur,{**row,"expired":False}):
                    continue
            except HTTPException as exc:
                if exc.status_code in (401,403,404,409):
                    continue
                raise
            sessions.append(public(row,identity))
        endpoints=available_intercom_endpoints(cur,school,identity,principal) if admin and lifecycle_ready else []
        trip_ready=trip_start_readiness(cur,school,identity) if principal and lifecycle_ready and mode_enabled("trip") else {"ready":False,"reason":"trip_not_enabled_or_authorized"}
        trip_assigned=admin and mode_enabled("trip") and trip_assignment(cur,school,identity)
        trip_join=admin and lifecycle_ready and mode_enabled("trip") and any(s["mode"]=="trip" and not s["is_creator"] for s in sessions)
    return json_response({"ok":True,"test_only":True,"media_configured":bool(_configured() and lifecycle_ready),
        "can_announce":admin and principal and lifecycle_ready,"can_start_room":admin and lifecycle_ready,"sessions":sessions,
        "can_start_radio":admin and lifecycle_ready and mode_enabled("radio"),"radio_floor_renewal":True,"can_start_intercom":admin and lifecycle_ready and mode_enabled("intercom"),
        "can_receive_intercom":lifecycle_ready and mode_enabled("intercom"),"intercom_auto_listen_available":True,"intercom_endpoints":endpoints,"intercom_student_receive_available":student_intercom_enabled(),"intercom_adult_roles_enabled":extended_intercom_enabled(),"intercom_recipient_only":not admin,
        "can_start_trip":principal and lifecycle_ready and mode_enabled("trip"),"trip_assigned":trip_assigned,"can_join_trip":bool(trip_join and _configured()),"trip_auto_listen_available":bool(trip_join and _configured()),"trip_readiness":trip_ready,"trip_max_hours":TRIP_MAX_HOURS,"trip_location_available":admin and lifecycle_ready and mode_enabled("trip") and trip_location_enabled(),
        "native_delivery_verified":False,"revocation_verified":False})


@router.post("/schools/{school}/test-live-media/sessions")
def start_pilot(school: str, body: PilotRequest, authorization: Optional[str] = Header(None), tasks: BackgroundTasks = None):
    from trust_voice_group_video import _configured
    identity = prepare(school, authorization)
    ref=session_ref(authorization,identity)
    if not mode_enabled(body.mode):
        fail(404,"not_found")
    with get_db() as conn:
        cur = conn.cursor()
        principal = authorize(cur,school,identity)
        if body.mode in {"announcement","trip"} and not principal:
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
            if row["mode"] != body.mode or row["written_instruction"] != body.written_instruction or row.get("endpoint_label","") != body.endpoint_label:
                fail(409,"client_id_conflict")
            return json_response({"ok":True,"session":public(row,identity),"created":False})
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_test_live_media
            WHERE school_id=%s AND closed_at IS NULL AND expires_at>clock_timestamp()""",(school,))
        if cur.fetchone()["n"] >= 2:
            fail(409,"pilot_session_limit")
        cur.execute("SELECT identity_id FROM ("+ROLE_SQL+") q WHERE q.kind='admin'",
                    (POLICY_VERSION,POLICY_VERSION,school))
        recipients={str(r["identity_id"]) for r in cur.fetchall()}
        students=set()
        deadline=None
        if body.mode=="trip":
            recipients,students,deadline=trip_roster(cur,school,identity,recipients)
        if body.mode=="intercom":
            recipients=intercom_recipients(cur,school,identity,body.endpoint_label,intercom_targets(cur,school,body.endpoint_label))
            for target in recipients-{identity}:
                try:
                    intercom_member_role(cur,school,target)
                except HTTPException as exc:
                    if exc.status_code!=403 or not principal:
                        raise
                    student_intercom_member(cur,school,target)
        elif body.mode=="radio":
            recipients=radio_recipients(cur,school,identity,recipients)
        if identity not in recipients or len(recipients)>10:
            fail(409,"pilot_administrator_roster_limit")
        sid=str(uuid.uuid4())
        cur.execute("""INSERT INTO verifyd_safety_test_live_media
            (school_id,session_id,creator_id,client_id,mode,written_instruction,expires_at,endpoint_label)
            VALUES (%s,%s,%s,%s,%s,%s,LEAST(clock_timestamp()+%s,COALESCE(%s,clock_timestamp()+interval '15 minutes')),%s) RETURNING *""",
            (school,sid,identity,str(body.client_id),body.mode,body.written_instruction,
             trip_duration(body.mode),deadline,body.endpoint_label))
        row=cur.fetchone()
        for member in sorted(recipients):
            cur.execute("""INSERT INTO verifyd_safety_test_live_media_members
                (school_id,session_id,identity_id) VALUES (%s,%s,%s)""",(school,sid,member))
        if body.mode=="trip":
            cur.execute("""UPDATE verifyd_safety_test_live_media_members SET acknowledged_at=clock_timestamp()
              WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,sid,identity))
            for student in sorted(students):
                cur.execute("""INSERT INTO verifyd_safety_test_trip_attendance(school_id,session_id,student_id)
                  VALUES (%s,%s,%s)""",(school,sid,student))
            row=dict(row)
            row["acknowledged_at"]=True
        record_grant(cur,school,sid,identity,ref)
    if body.mode in {"announcement","radio","intercom","response_room","trip"}:
        from trust_voice_school_native_media import dispatch_native_notice, native_listen_enabled
        enabled=native_listen_enabled(school)
        logging.getLogger(__name__).warning("native_school_media schedule mode=%s tasks=%s enabled=%s",body.mode,tasks is not None,enabled)
        if tasks is not None and enabled:
            tasks.add_task(dispatch_native_notice,school,sid,identity)
    return json_response({"ok":True,"session":public(row,identity),"created":True})


@router.post("/schools/{school}/test-live-media/sessions/{sid}/acknowledge")
def acknowledge(school: str, sid: uuid.UUID, authorization: Optional[str] = Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        ensure(cur)
        member_session(cur,school,sid,identity)
        cur.execute("""UPDATE verifyd_safety_test_live_media_members
          SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp())
          WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,str(sid),identity))
    return json_response({"ok":True,"acknowledged":True})


def intercom_connection_rights(row,identity,listen_only):
    if listen_only:
        if row["mode"]!="intercom" or row["creator_id"]==identity:
            fail(403,"intercom_recipient_listen_only")
        return student_receive_permissions()
    return permissions(row["mode"],row["creator_id"]==identity)


def trip_connection_rights(row,identity,listen_only=False,trip_listen_only=False):
    if trip_listen_only:
        if listen_only or row["mode"]!="trip" or row["creator_id"]==identity:
            fail(403,"trip_recipient_listen_only")
        # member_session already checked current assigned adult membership and
        # creator authorization. Listening does not accept attendance assignment.
        return student_receive_permissions()
    return intercom_connection_rights(row,identity,listen_only)


@router.post("/schools/{school}/test-live-media/sessions/{sid}/media/connection")
def connect(school: str, sid: uuid.UUID, authorization: Optional[str] = Header(None), listen_only: bool = False, trip_listen_only: bool = False):
    from livekit import api
    from trust_voice_group_video import _configured, _livekit_url, _livekit_key, _livekit_secret
    identity=prepare(school,authorization)
    ref=session_ref(authorization,identity)
    with get_db() as conn:
        cur=conn.cursor()
        ensure(cur)
        require_worker(cur)
        row=member_session(cur,school,sid,identity)
        rights=trip_connection_rights(row,identity,listen_only,trip_listen_only)
        if row["mode"]=="intercom" and row["creator_id"]!=identity and not row.get("acknowledged_at") and not listen_only:
            kind,_=intercom_member_role(cur,school,identity)
            if kind!="admin":
                fail(403,"intercom_answer_required")
        if row["mode"]=="trip" and not row.get("acknowledged_at") and not trip_listen_only:
            fail(403,"trip_membership_acceptance_required")
        record_grant(cur,school,sid,identity,ref)
        if not _configured():
            fail(503,"school_call_media_unavailable")
        room=room_name(school,sid)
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
        if row.get("network_group_id"):
            cur.execute("SELECT 1 FROM verifyd_safety_test_live_media_members WHERE school_id=%s AND session_id=%s AND identity_id=%s",(school,str(sid),identity))
            if not cur.fetchone():fail(404,"pilot_session_not_found")
        cur.execute("""UPDATE verifyd_safety_test_live_media
            SET closed_at=COALESCE(closed_at,clock_timestamp()) WHERE school_id=%s AND session_id=%s""",
            (school,str(sid)))
        if row["mode"]=="trip":
            cur.execute("DELETE FROM verifyd_safety_test_trip_location WHERE school_id=%s AND session_id=%s",(school,str(sid)))
    tasks.add_task(_delete_room_quietly,room_name(school,sid))
    return json_response({"ok":True,"closed":True,"media_disconnection_verified":False,
                          "emergency_status_changed":False})


def radio_recipients(cur,school,identity,admins):
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        fail(409,"radio_roster_required")
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
      WHERE school_id=%s AND channel='school' AND tool='radio'""",(school,))
    settings=(cur.fetchone() or {}).get("settings") or {}
    selected=set(settings.get("individuals",[]))
    for group in settings.get("groups",[]):
        selected.update(group.get("members",[]))
    if not selected or not selected.issubset(admins):
        fail(409,"radio_administrator_roster_required")
    result=selected|{identity}
    if len(result)<2 or identity not in admins:
        fail(409,"radio_administrator_roster_required")
    return result


def intercom_recipients(cur, school, identity, label, admins):
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        fail(409,"intercom_assignment_required")
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
      WHERE school_id=%s AND channel='school' AND tool='intercom'""",(school,))
    matches=[a for a in ((cur.fetchone() or {}).get("settings") or {}).get("assignments",[]) if a.get("label")==label]
    if len(matches)!=1:
        fail(409,"intercom_assignment_required")
    target=matches[0].get("staff_id")
    if target not in admins or target==identity:
        fail(403,"intercom_target_not_authorized")
    return {identity,target}


async def set_radio_floor(room, target=None):
    from livekit import api
    from trust_voice_group_video import _livekit_api_url, _livekit_key, _livekit_secret
    async with api.LiveKitAPI(_livekit_api_url(),api_key=_livekit_key(),api_secret=_livekit_secret()) as client:
        async def people():
            return (await client.room.list_participants(api.ListParticipantsRequest(room=room))).participants
        for p in await people():
            if p.permission.can_publish or p.permission.can_publish_data or p.permission.can_publish_sources:
                await client.room.update_participant(api.UpdateParticipantRequest(room=room,identity=p.identity,
                    permission=api.ParticipantPermission(can_subscribe=True,can_publish=False,can_publish_data=False,can_publish_sources=[])))
        current=await people()
        if any(p.permission.can_publish or p.permission.can_publish_data or p.permission.can_publish_sources for p in current):
            return False
        if target is None:
            return True
        if not any(p.identity==target for p in current):
            return False
        await client.room.update_participant(api.UpdateParticipantRequest(room=room,identity=target,
            permission=api.ParticipantPermission(can_subscribe=True,can_publish=True,can_publish_data=False,can_publish_sources=[api.TrackSource.MICROPHONE])))
        current=await people()
        publishers=[p for p in current if p.permission.can_publish or p.permission.can_publish_sources]
        return len(publishers)==1 and publishers[0].identity==target and list(publishers[0].permission.can_publish_sources)==[api.TrackSource.MICROPHONE] and not any(p.permission.can_publish_data for p in current)


class FloorRequest(BaseModel, extra="forbid"):
    lease_id: uuid.UUID


@router.post("/schools/{school}/test-live-media/sessions/{sid}/floor/{action}")
def radio_floor(school:str,sid:uuid.UUID,action:Literal["acquire","renew","release"],body:FloorRequest,authorization:Optional[str]=Header(None),tasks:BackgroundTasks=None):
    import asyncio
    identity=prepare(school,authorization)
    ref=session_ref(authorization,identity)
    lease=str(body.lease_id)
    def checked(cur):
        authorize(cur,school,identity)
        ensure(cur)
        require_worker(cur)
        row=member_session(cur,school,sid,identity)
        if row["mode"]!="radio":
            fail(403,"radio_session_required")
        record_grant(cur,school,sid,identity,ref)
        return row
    # Persist a bounded reservation before any provider side effect. If the
    # process dies mid-promotion, the worker still finds the lease and closes
    # the room. Renew only an already verified, unexpired lease.
    if action=="acquire":
        with get_db() as conn:
            cur=conn.cursor()
            row=checked(cur)
            if row.get("floor_owner"):
                fail(409,"radio_floor_busy")
            cur.execute("""UPDATE verifyd_safety_test_live_media SET floor_owner=%s,
              floor_id=%s,floor_session_ref=%s,floor_ready=FALSE,
              floor_expires_at=clock_timestamp()+(%s*interval '1 second')
              WHERE session_id=%s""",(identity,lease,ref,RADIO_LEASE_SECONDS,str(sid)))
    failed=False
    with get_db() as conn:
        cur=conn.cursor()
        row=checked(cur)
        if row.get("floor_owner")!=identity or str(row.get("floor_id"))!=lease or row.get("floor_session_ref")!=ref:
            fail(409,"radio_lease_changed")
        cur.execute("""SELECT floor_expires_at>clock_timestamp() AS fresh
          FROM verifyd_safety_test_live_media WHERE session_id=%s""",(str(sid),))
        fresh=bool(cur.fetchone()["fresh"])
        if action=="renew":
            if not fresh or not row.get("floor_ready"):
                fail(409,"radio_lease_expired_or_not_ready")
            cur.execute("""UPDATE verifyd_safety_test_live_media SET floor_expires_at=LEAST(expires_at,
                clock_timestamp()+(%s*interval '1 second')) WHERE session_id=%s""",(RADIO_LEASE_SECONDS,str(sid)))
            return json_response({"ok":True,"granted":True,"lease_id":lease,"lease_seconds":RADIO_LEASE_SECONDS})
        room=room_name(school,sid)
        target=sha256((room+"/"+identity).encode()).hexdigest() if action=="acquire" else None
        try:
            verified=asyncio.run(asyncio.wait_for(set_radio_floor(room,target),timeout=5)) if fresh else False
        except Exception:
            verified=False
        if not verified:
            cur.execute("UPDATE verifyd_safety_test_live_media SET closed_at=clock_timestamp() WHERE session_id=%s",(str(sid),))
            failed=True
        elif action=="release":
            cur.execute("UPDATE verifyd_safety_test_live_media SET floor_owner=NULL,floor_id=NULL,floor_expires_at=NULL,floor_session_ref=NULL,floor_ready=FALSE WHERE session_id=%s",(str(sid),))
        else:
            cur.execute("""UPDATE verifyd_safety_test_live_media SET floor_ready=TRUE,
              floor_expires_at=LEAST(expires_at,clock_timestamp()+(%s*interval '1 second')) WHERE session_id=%s""",(RADIO_LEASE_SECONDS,str(sid)))
    if failed:
        fail(503,"radio_floor_failed_room_closed")
    if action=="acquire" and tasks is not None:
        from trust_voice_school_native_media import dispatch_native_notice,native_listen_enabled
        if native_listen_enabled(school):
            tasks.add_task(dispatch_native_notice,school,str(sid),identity,True)
        from trust_voice_school_native_media import dispatch_ptt_radio, ptt_enabled
        if ptt_enabled(school):
            tasks.add_task(dispatch_ptt_radio,school,str(sid),identity,lease)
    return json_response({"ok":True,"granted":action=="acquire","lease_id":lease,"lease_seconds":RADIO_LEASE_SECONDS if action=="acquire" else 0})


def student_media_actor(device):
    if not student_intercom_enabled() or not device:
        fail(404,"not_found")
    from trust_voice_school_student_device import _session
    session=_session(device)
    school=session["school_id"]
    if not pilot_enabled(school):
        fail(404,"not_found")
    return school,session["student_id"],sha256(device.encode("utf-8")).hexdigest()


def student_receive_permissions():
    return {"can_subscribe":True,"can_publish":False,"can_publish_data":False,"can_publish_sources":[]}


@router.get("/student-devices/intercom/sessions")
def student_intercom_sessions(device:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    school,identity,_=student_media_actor(device)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);student_intercom_member(cur,school,identity)
        if not worker_ready(cur):
            return json_response({"ok":True,"sessions":[],"media_configured":False})
        cur.execute("""SELECT s.*,m.acknowledged_at FROM verifyd_safety_test_live_media s
            JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
            WHERE s.school_id=%s AND m.identity_id=%s AND s.mode='intercom'
            AND s.district_id IS NULL AND s.closed_at IS NULL AND s.expires_at>clock_timestamp() ORDER BY s.expires_at LIMIT 2""",(school,identity))
        sessions=[]
        for row in cur.fetchall():
            if not invalid_room(cur,{**row,"expired":False}):
                sessions.append({"session_id":str(row["session_id"]),"expires_at":row["expires_at"],"endpoint_label":row["endpoint_label"],"receive_only":True})
    return json_response({"ok":True,"sessions":sessions,"media_configured":True})


@router.post("/student-devices/intercom/sessions/{sid}/listen")
def student_intercom_listen(sid:uuid.UUID,device:Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    from livekit import api
    from trust_voice_group_video import _configured,_livekit_url,_livekit_key,_livekit_secret
    school,identity,digest=student_media_actor(device)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);require_worker(cur)
        row=member_session(cur,school,sid,identity,student_device=True)
        if not _configured():
            fail(503,"school_call_media_unavailable")
        # The user's explicit listen action is the only media entry point.
        cur.execute("""UPDATE verifyd_safety_test_live_media_members SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp())
            WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,str(sid),identity))
        cur.execute("""INSERT INTO verifyd_safety_test_student_media_grants(school_id,session_id,identity_id,device_session_hash)
            VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING""",(school,str(sid),identity,digest))
        room=room_name(school,sid)
        rights=student_receive_permissions()
        participant=sha256((room+"/"+identity).encode()).hexdigest()
        token=(api.AccessToken(_livekit_key(),_livekit_secret()).with_identity(participant)
               .with_grants(api.VideoGrants(room_join=True,room=room,**rights)).with_ttl(timedelta(seconds=GRANT_TTL_SECONDS)).to_jwt())
    return json_response({"ok":True,"server_url":_livekit_url(),"participant_token":token,"permissions":rights,"expires_at":row["expires_at"]})


def district_media_enabled():
    return mode_enabled("intercom") and os.getenv("VERIFYD_SAFETY_TEST_DISTRICT_MEDIA_ENABLED")=="1"


def district_contact(cur,school,district_id,identity):
    # Dashboard permission is necessary, but never sufficient for an audio
    # connection. A named principal invite and explicit per-call answer follow.
    if not district_media_enabled() or not pilot_enabled(school):
        fail(404,"not_found")
    from trust_voice_school_district_store import dashboard_schools
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school,))
    row=cur.fetchone()
    if not row or row["school_name"].strip().casefold()!="test school":
        fail(403,"synthetic_school_required")
    if school not in dashboard_schools(cur,district_id,identity):
        fail(403,"verified_district_relationship_required")
    cur.execute("""SELECT m.role,i.handle FROM verifyd_safety_district_members m
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE m.district_id=%s AND m.identity_id=%s AND m.revoked_at IS NULL
          AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
          AND m.accepted_at IS NOT NULL AND i.email_verified AND i.status='active'""",(district_id,identity))
    contact=cur.fetchone()
    if not contact:
        fail(403,"verified_district_contact_required")
    return dict(contact)


def district_outgoing_enabled():
    return district_media_enabled() and os.getenv("VERIFYD_SAFETY_TEST_DISTRICT_OUTGOING_ENABLED")=="1"


def district_pair(cur,school,district_id,creator,recipient,reverse=False):
    if creator==recipient:
        fail(403,"distinct_district_contact_required")
    if reverse:
        if not district_outgoing_enabled():
            fail(404,"not_found")
        contact=district_contact(cur,school,district_id,creator)
        if contact["role"] not in {"superintendent","deputy"}:
            fail(403,"district_leadership_required")
        if not authorize(cur,school,recipient):
            fail(403,"principal_required")
    else:
        if not authorize(cur,school,creator):
            fail(403,"principal_required")
        district_contact(cur,school,district_id,recipient)


def district_media_actor(school,authorization):
    if not district_media_enabled():
        fail(404,"not_found")
    identity=prepare(school,authorization)
    return identity,session_ref(authorization,identity)


def district_session(cur,school,sid,identity):
    cur.execute("""SELECT s.*,m.acknowledged_at FROM verifyd_safety_test_live_media s
        JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
        WHERE s.school_id=%s AND s.session_id=%s AND m.identity_id=%s
          AND s.district_id IS NOT NULL AND s.mode='intercom' AND s.closed_at IS NULL
          AND s.expires_at>clock_timestamp() FOR SHARE OF s""",(school,str(sid),identity))
    row=cur.fetchone()
    if not row or identity not in {row["creator_id"],row["district_recipient_id"]}:
        fail(404,"active_district_call_required")
    district_pair(cur,school,row["district_id"],row["creator_id"],row["district_recipient_id"],bool(row.get("district_initiated")))
    if invalid_room(cur,{**row,"expired":False}):
        fail(409,"district_media_scope_changed")
    return row


class DistrictCallRequest(BaseModel,extra="forbid"):
    client_id:uuid.UUID
    district_id:str=Field(min_length=1,max_length=128)
    recipient_id:str=Field(min_length=1,max_length=128)
    district_initiated:bool=False


def district_public(row,identity):
    return {"session_id":str(row["session_id"]),"expires_at":row["expires_at"],
            "is_creator":row["creator_id"]==identity,"answered":bool(row.get("recipient_answered_at",row.get("acknowledged_at"))),
            "audio_only":True,"test_only":True,"district_initiated":bool(row.get("district_initiated"))}


@router.get("/schools/{school}/district-intercom/sessions")
def district_media_list(school:str,authorization:Optional[str]=Header(None)):
    identity,_=district_media_actor(school,authorization)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);require_worker(cur)
        cur.execute("""SELECT s.*,m.acknowledged_at,(SELECT a.acknowledged_at FROM verifyd_safety_test_live_media_members a WHERE a.school_id=s.school_id AND a.session_id=s.session_id AND a.identity_id=s.district_recipient_id) AS recipient_answered_at FROM verifyd_safety_test_live_media s
          JOIN verifyd_safety_test_live_media_members m USING(school_id,session_id)
          WHERE s.school_id=%s AND m.identity_id=%s AND s.district_id IS NOT NULL
            AND s.mode='intercom' AND s.closed_at IS NULL AND s.expires_at>clock_timestamp()
          ORDER BY s.expires_at LIMIT 2""",(school,identity))
        sessions=[]
        for row in cur.fetchall():
            if identity in {row["creator_id"],row["district_recipient_id"]} and not invalid_room(cur,{**row,"expired":False}):
                sessions.append(district_public(row,identity))
    return json_response({"ok":True,"sessions":sessions,"test_only":True})


@router.post("/schools/{school}/district-intercom/sessions")
def district_media_start(school:str,body:DistrictCallRequest,tasks:BackgroundTasks,authorization:Optional[str]=Header(None)):
    from trust_voice_group_video import _configured
    identity,ref=district_media_actor(school,authorization)
    if identity==body.recipient_id:
        fail(403,"distinct_district_contact_required")
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);require_worker(cur)
        district_pair(cur,school,body.district_id,identity,body.recipient_id,body.district_initiated)
        if not _configured():
            fail(503,"school_call_media_unavailable")
        cur.execute("""SELECT * FROM verifyd_safety_test_live_media
            WHERE school_id=%s AND creator_id=%s AND client_id=%s""",(school,identity,str(body.client_id)))
        existing=cur.fetchone()
        if existing:
            if existing.get("district_id")!=body.district_id or existing.get("district_recipient_id")!=body.recipient_id or bool(existing.get("district_initiated"))!=body.district_initiated:
                fail(409,"client_id_conflict")
            # An idempotent retry must still enforce current membership, expiry
            # and revocable login, and report the recipient's actual answer.
            current=district_session(cur,school,existing["session_id"],identity)
            record_grant(cur,school,existing["session_id"],identity,ref)
            current={**current,"recipient_answered_at":district_recipient_answer(cur,school,existing["session_id"],body.recipient_id)}
            return json_response({"ok":True,"session":district_public(current,identity),"created":False})
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_test_live_media
            WHERE school_id=%s AND closed_at IS NULL AND expires_at>clock_timestamp()""",(school,))
        if cur.fetchone()["n"]>=2:
            fail(409,"pilot_session_limit")
        sid=str(uuid.uuid4())
        cur.execute("""INSERT INTO verifyd_safety_test_live_media(school_id,session_id,creator_id,client_id,mode,
           written_instruction,expires_at,district_id,district_recipient_id,district_initiated)
           VALUES(%s,%s,%s,%s,'intercom','',clock_timestamp()+interval '15 minutes',%s,%s,%s) RETURNING *""",
           (school,sid,identity,str(body.client_id),body.district_id,body.recipient_id,body.district_initiated))
        row=cur.fetchone()
        for participant in (identity,body.recipient_id):
            cur.execute("""INSERT INTO verifyd_safety_test_live_media_members(school_id,session_id,identity_id)
              VALUES(%s,%s,%s)""",(school,sid,participant))
        record_grant(cur,school,sid,identity,ref)
    from trust_voice_school_native_media import dispatch_native_notice, native_listen_enabled
    if native_listen_enabled(school):
        tasks.add_task(dispatch_native_notice,school,sid,identity)
    return json_response({"ok":True,"session":district_public(row,identity),"created":True})


@router.post("/schools/{school}/district-intercom/sessions/{sid}/answer")
def district_media_answer(school:str,sid:uuid.UUID,authorization:Optional[str]=Header(None)):
    identity,ref=district_media_actor(school,authorization)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);require_worker(cur)
        row=district_session(cur,school,sid,identity)
        if identity!=row["district_recipient_id"]:
            fail(403,"district_recipient_required")
        record_grant(cur,school,sid,identity,ref)
        cur.execute("""UPDATE verifyd_safety_test_live_media_members SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp())
            WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,str(sid),identity))
    return json_response({"ok":True,"answered":True})


def district_recipient_answer(cur,school,sid,recipient):
    cur.execute("""SELECT acknowledged_at FROM verifyd_safety_test_live_media_members
        WHERE school_id=%s AND session_id=%s AND identity_id=%s""",(school,str(sid),recipient))
    return (cur.fetchone() or {}).get("acknowledged_at")


@router.post("/schools/{school}/district-intercom/sessions/{sid}/media/connection")
def district_media_connect(school:str,sid:uuid.UUID,authorization:Optional[str]=Header(None)):
    from livekit import api
    from trust_voice_group_video import _configured,_livekit_url,_livekit_key,_livekit_secret
    identity,ref=district_media_actor(school,authorization)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur);require_worker(cur)
        row=district_session(cur,school,sid,identity)
        if not district_recipient_answer(cur,school,sid,row["district_recipient_id"]):
            fail(409,"district_answer_required")
        record_grant(cur,school,sid,identity,ref)
        if not _configured():
            fail(503,"school_call_media_unavailable")
        room=room_name(school,sid);rights=permissions("intercom",identity==row["creator_id"])
        token=(api.AccessToken(_livekit_key(),_livekit_secret())
               .with_identity(sha256((room+"/"+identity).encode()).hexdigest())
               .with_grants(api.VideoGrants(room_join=True,room=room,**rights))
               .with_ttl(timedelta(seconds=GRANT_TTL_SECONDS)).to_jwt())
    return json_response({"ok":True,"server_url":_livekit_url(),"participant_token":token,"permissions":rights,"expires_at":row["expires_at"]})


@router.post("/schools/{school}/district-intercom/sessions/{sid}/close")
def district_media_close(school:str,sid:uuid.UUID,tasks:BackgroundTasks,authorization:Optional[str]=Header(None)):
    from trust_voice_group_video import _delete_room_quietly
    identity,_=district_media_actor(school,authorization)
    with get_db() as conn:
        cur=conn.cursor();ensure(cur)
        district_session(cur,school,sid,identity)
        cur.execute("UPDATE verifyd_safety_test_live_media SET closed_at=clock_timestamp() WHERE school_id=%s AND session_id=%s",(school,str(sid)))
    tasks.add_task(_delete_room_quietly,room_name(school,sid))
    return json_response({"ok":True,"closed":True,"emergency_status_changed":False})


def trip_roster(cur,school,identity,admins):
    """Only current test-school administrators and approved student records.
    The student snapshot is for attendance; it never grants room membership.
    """
    cur.execute("SELECT to_regclass('verifyd_safety_comms_setup') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        fail(409,"trip_setup_required")
    cur.execute("""SELECT settings FROM verifyd_safety_comms_setup
      WHERE school_id=%s AND channel='school' AND tool='trip'""",(school,))
    settings=(cur.fetchone() or {}).get("settings") or {}
    try:
        start=datetime.fromisoformat(settings["departure"])
        end=datetime.fromisoformat(settings["return_at"])
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError()
    except (KeyError,TypeError,ValueError):
        fail(409,"trip_schedule_required")
    cur.execute("SELECT clock_timestamp() AS now")
    now=cur.fetchone()["now"]
    if not settings.get("name","").strip() or not start<=now<end:
        fail(409,"trip_not_in_scheduled_window")
    if end-start>timedelta(hours=TRIP_MAX_HOURS):
        fail(409,"trip_schedule_exceeds_day_limit")
    staff=set(settings.get("staff_ids",[]))
    students=set(settings.get("student_ids",[]))
    if not staff or not staff.issubset(admins) or identity not in admins or not students or len(students)>250:
        fail(409,"trip_authorized_roster_required")
    cur.execute("SELECT identity_id FROM ("+ROLE_SQL+") q WHERE q.kind='student'",
                (POLICY_VERSION,POLICY_VERSION,school))
    approved={str(r["identity_id"]) for r in cur.fetchall()}
    if not students.issubset(approved):
        fail(409,"trip_student_roster_changed")
    return staff|{identity},students,end


class AttendanceUpdate(BaseModel, extra="forbid"):
    status: Literal["present","needs_followup","unconfirmed"]


def attendance_scope(cur,school,sid,identity):
    authorize(cur,school,identity)
    ensure(cur)
    require_worker(cur)
    row=member_session(cur,school,sid,identity)
    if row["mode"]!="trip" or not row.get("acknowledged_at"):
        fail(403,"accepted_trip_membership_required")
    # Revalidate current scope before reading or writing an attendance row.
    if invalid_room(cur,{**row,"expired":False}):
        fail(409,"trip_scope_changed")


@router.get("/schools/{school}/test-live-media/sessions/{sid}/attendance")
def trip_attendance(school:str,sid:uuid.UUID,authorization:Optional[str]=Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        attendance_scope(cur,school,sid,identity)
        cur.execute("""SELECT a.student_id,i.handle,a.status,a.updated_at
          FROM verifyd_safety_test_trip_attendance a JOIN verifyd_identities i ON i.id=a.student_id
          WHERE a.school_id=%s AND a.session_id=%s ORDER BY i.handle""",(school,str(sid)))
        rows=[dict(r) for r in cur.fetchall()]
    return json_response({"ok":True,"attendance":rows,"test_only":True})


@router.put("/schools/{school}/test-live-media/sessions/{sid}/attendance/{student_id}")
def update_trip_attendance(school:str,sid:uuid.UUID,student_id:str,body:AttendanceUpdate,authorization:Optional[str]=Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        attendance_scope(cur,school,sid,identity)
        cur.execute("""UPDATE verifyd_safety_test_trip_attendance SET status=%s,
          updated_by=%s,updated_at=clock_timestamp() WHERE school_id=%s AND session_id=%s AND student_id=%s
          RETURNING student_id,status,updated_at""",(body.status,identity,school,str(sid),student_id))
        row=cur.fetchone()
        if not row:
            fail(404,"trip_student_not_found")
    return json_response({"ok":True,"attendance":dict(row),"emergency_status_changed":False})


def trip_location_enabled():
    return os.getenv("VERIFYD_SAFETY_TEST_TRIP_LOCATION_ENABLED")=="1"


class TripLocationCheckIn(BaseModel,extra="forbid"):
    latitude:float=Field(ge=-90,le=90,allow_inf_nan=False)
    longitude:float=Field(ge=-180,le=180,allow_inf_nan=False)
    accuracy_m:float=Field(ge=0,le=100000,allow_inf_nan=False)


def trip_location_scope(cur,school,sid,identity,authorization):
    if not trip_location_enabled():
        fail(404,"not_found")
    attendance_scope(cur,school,sid,identity)
    ref=session_ref(authorization,identity)
    cur.execute("SELECT 1 FROM verifyd_voice_sessions WHERE session_id=%s AND identity_id=%s AND revoked_at IS NULL",(ref,identity))
    if not cur.fetchone():
        fail(403,"persistent_school_session_required")
    return ref,authorize(cur,school,identity)


@router.get("/schools/{school}/test-live-media/sessions/{sid}/location")
def trip_location_get(school:str,sid:uuid.UUID,authorization:Optional[str]=Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        _,principal=trip_location_scope(cur,school,sid,identity,authorization)
        cur.execute("""SELECT l.identity_id,i.handle,l.latitude,l.longitude,l.accuracy_m,l.shared_at,l.expires_at
           FROM verifyd_safety_test_trip_location l JOIN verifyd_identities i ON i.id=l.identity_id
           WHERE l.school_id=%s AND l.session_id=%s AND l.expires_at>clock_timestamp()
           AND (%s OR l.identity_id=%s)
           AND EXISTS(SELECT 1 FROM verifyd_voice_sessions v WHERE v.session_id=l.session_ref
              AND v.identity_id=l.identity_id AND v.revoked_at IS NULL)
           ORDER BY l.shared_at DESC LIMIT 10""",(school,str(sid),principal,identity))
        locations=[{**dict(row),"own":row["identity_id"]==identity} for row in cur.fetchall()]
    return json_response({"ok":True,"principal_view":principal,"locations":locations,"retention_minutes":15})


@router.put("/schools/{school}/test-live-media/sessions/{sid}/location")
def trip_location_share(school:str,sid:uuid.UUID,body:TripLocationCheckIn,authorization:Optional[str]=Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        ref,_=trip_location_scope(cur,school,sid,identity,authorization)
        # Store no device identifier, route history or student location. Round
        # to four decimal places (~11 m latitude); accuracy is a reported estimate.
        cur.execute("""INSERT INTO verifyd_safety_test_trip_location
          (school_id,session_id,identity_id,session_ref,latitude,longitude,accuracy_m,shared_at,expires_at)
          SELECT school_id,session_id,%s,%s,%s,%s,%s,clock_timestamp(),
            LEAST(expires_at,clock_timestamp()+interval '15 minutes')
          FROM verifyd_safety_test_live_media WHERE school_id=%s AND session_id=%s
          ON CONFLICT(session_id,identity_id) DO UPDATE SET session_ref=EXCLUDED.session_ref,
            latitude=EXCLUDED.latitude,longitude=EXCLUDED.longitude,accuracy_m=EXCLUDED.accuracy_m,
            shared_at=EXCLUDED.shared_at,expires_at=EXCLUDED.expires_at
          RETURNING shared_at,expires_at""",
          (identity,ref,round(body.latitude,4),round(body.longitude,4),max(15,round(body.accuracy_m)),school,str(sid)))
        row=cur.fetchone()
        if not row:
            fail(404,"active_trip_required")
    return json_response({"ok":True,"shared":True,**dict(row)})


@router.delete("/schools/{school}/test-live-media/sessions/{sid}/location")
def trip_location_remove(school:str,sid:uuid.UUID,authorization:Optional[str]=Header(None)):
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        # Withdrawal works even if the trip ended or location feature was disabled.
        ensure(cur)
        cur.execute("DELETE FROM verifyd_safety_test_trip_location WHERE school_id=%s AND session_id=%s AND identity_id=%s",(school,str(sid),identity))
    return json_response({"ok":True,"removed":True})


def district_transport_readiness(cur,linked,eligible):
    """Do not advertise a callable district contact until transport is ready."""
    activated=district_media_enabled()
    configured=False
    lifecycle_ready=False
    if activated:
        from trust_voice_group_video import _configured
        configured=bool(_configured())
        cur.execute("SELECT to_regclass('verifyd_safety_test_live_media_worker') AS registry")
        if (cur.fetchone() or {}).get("registry"):
            lifecycle_ready=worker_ready(cur)
    blockers=[]
    if not linked:
        blockers.append("verified_school_link_required")
    if not eligible:
        blockers.append("verified_district_contact_required")
    if not activated:
        blockers.append("district_media_disabled")
    else:
        if not configured:
            blockers.append("school_call_media_unavailable")
        if not lifecycle_ready:
            blockers.append("media_lifecycle_worker_unavailable")
    return {"communications_available":not blockers,
        "district_media_enabled":activated,"media_configured":configured,
        "lifecycle_worker_ready":lifecycle_ready,"blockers":blockers}


@router.get("/schools/{school}/test-live-media/district-readiness")
def district_readiness(school:str,authorization:Optional[str]=Header(None)):
    """Read-only diagnostics. Does not create or approve a district relationship."""
    from trust_voice_school_district_store import dashboard_schools
    identity=prepare(school,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        if not authorize(cur,school,identity):
            fail(403,"principal_required")
        cur.execute("""SELECT to_regclass('verifyd_safety_district_school_links') AS links,
            to_regclass('verifyd_safety_district_invitations') AS invitations,
            to_regclass('verifyd_safety_district_members') AS members,
            to_regclass('verifyd_safety_districts') AS districts""")
        registry=cur.fetchone()
        linked=False
        eligible=[]
        if all(registry.values()):
            cur.execute("""SELECT l.district_id FROM verifyd_safety_district_school_links l
                JOIN verifyd_safety_districts d USING(district_id)
                WHERE l.school_id=%s AND l.verified_at IS NOT NULL AND l.verified_by IS NOT NULL
                AND l.revoked_at IS NULL AND l.dashboard_allowed AND l.school_accepted_at IS NOT NULL
                AND l.district_accepted_at IS NOT NULL AND d.verified_at IS NOT NULL
                AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL""",(school,))
            link=cur.fetchone()
            if link:
                linked=True
                cur.execute("""SELECT m.identity_id,m.role,i.handle FROM verifyd_safety_district_members m
                    JOIN verifyd_identities i ON i.id=m.identity_id
                    WHERE m.district_id=%s AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
                    AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL AND i.status='active'
                    AND i.email_verified ORDER BY i.handle LIMIT 100""",(link["district_id"],))
                for candidate in cur.fetchall():
                    if candidate["identity_id"]!=identity and school in dashboard_schools(cur,link["district_id"],candidate["identity_id"]):
                        eligible.append({"role":candidate["role"],"handle":candidate["handle"],"identity_id":candidate["identity_id"],"district_id":link["district_id"]})
        transport=district_transport_readiness(cur,linked,eligible)
    return json_response({"ok":True,"verified_school_link":linked,"verified_contacts":eligible,
        **transport,"incident_invitation_required":True,"individual_answer_required":True,
        "test_only":True})

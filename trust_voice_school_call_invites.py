"""School-scoped, short-lived invitations for genuine audio/video conversations."""
import os
import logging
from datetime import timedelta
from hashlib import sha256
from typing import Literal, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Response
from pydantic import BaseModel, Field

from trust_voice_school_live_comms_policy import AUDIENCES, enabled

router = APIRouter()
RING_SECONDS = 30


class CallRequest(BaseModel, extra="forbid"):
    family_call: bool = Field(default=False, strict=True)
    request_id: UUID
    recipient_id: str = Field(min_length=1, max_length=128)
    media: Literal["audio", "video"]
    # Omitting the room requests a private one-to-one call.
    response_room_id: Optional[str] = Field(default=None, pattern=r"^scomms_[0-9a-f]{32}$")


def fail(status, code):
    raise HTTPException(status, detail={"error": code})


def schema(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_school_call_invites_schema'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_school_call_invites (
        id UUID PRIMARY KEY, school_id TEXT NOT NULL, request_id UUID NOT NULL,
        caller TEXT NOT NULL, recipient TEXT NOT NULL, media TEXT NOT NULL,
        response_room_id TEXT, state TEXT NOT NULL DEFAULT 'ringing',
        expires_at TIMESTAMPTZ NOT NULL, UNIQUE(school_id,caller,request_id),
        CHECK(caller<>recipient), CHECK(media IN ('audio','video')),
        CHECK(state IN ('ringing','accepted','declined','ended')))""")


def test_call_school(school: str) -> bool:
    """Explicit operator allowlist for synthetic direct-call demonstrations only."""
    return bool(school and school in {
        value.strip() for value in os.getenv("VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS", "").split(",")
        if value.strip()
    })


def native_call_enabled(school: str) -> bool:
    return os.getenv("VERIFYD_SAFETY_NATIVE_CALLS_ENABLED") == "1" or test_call_school(school)


def actor(school: str, authorization: Optional[str] = Header(None),
          device: Optional[str] = Header(None, alias="X-VeriFYD-Safety-Session"),
          credential: Optional[str] = Header(None, alias="X-VeriFYD-Call-Device")):
    if isinstance(credential, str) and credential:
        fail(400, "ambiguous_session")
    if not native_call_enabled(school):
        fail(404, "not_found")
    if device:
        if authorization:
            fail(400, "ambiguous_session")
        from trust_voice_school_student_device import _session
        session = _session(device)
        if session["school_id"] != school:
            fail(403, "school_call_forbidden")
        return str(session["student_id"])
    from trust_voice_school_safety_training import _actor
    from trust_voice_school_broadcasts import schema as ensure_memberships
    identity = _actor(authorization)
    ensure_memberships()
    return str(identity["id"])


def call_actor(school: str, authorization: Optional[str] = Header(None),
               device: Optional[str] = Header(None, alias="X-VeriFYD-Safety-Session"),
               credential: Optional[str] = Header(None, alias="X-VeriFYD-Call-Device")):
    if credential:
        if authorization or device or not native_call_enabled(school):
            fail(403,"school_call_forbidden")
        from trust_voice_school_call_delivery import device_identity
        return device_identity(school, credential)
    return actor(school, authorization, device)


def authorized_call_role(cur, school, identity):
    from trust_voice_school_broadcasts import role
    cur.execute("SELECT active FROM verifyd_safety_live_school_activation WHERE school_id=%s", (school,))
    approval = cur.fetchone()
    if not approval or not approval["active"]:
        if not test_call_school(school):
            fail(403,"live_school_authorization_required")
        # Never use the test allowlist to activate general school service.
        # The exact school ID AND its designated synthetic-school name must
        # match; role() below still verifies current membership/signoff.
        cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s", (school,))
        record = cur.fetchone()
        if not record or record["school_name"].strip().casefold() != "test school":
            fail(403,"live_school_authorization_required")
    # Native device enrollment and membership validation are separate from
    # conversation permission. All current authorized school roles retain
    # device registration; check_participants enforces administrator-only
    # interactive calls and readiness restricts the callable directory.
    return role(cur,school,identity)


def check_participants(cur, school, caller, recipient, room):
    from trust_voice_school_broadcasts import role
    from trust_voice_blocking import identities_blocked
    first, _ = authorized_call_role(cur,school,caller)
    second, _ = role(cur, school, recipient)
    # Safety is a closed school leadership channel, not general family calling.
    # Apply on invite, status, accept, delivery and media grants; a school
    # role or existing device registration alone is not an authorization.
    if first != "admin" or second != "admin" or caller == recipient:
        fail(403, "school_call_forbidden")
    if identities_blocked(caller, recipient):
        fail(403, "school_call_forbidden")
    if not room:
        return
    if room:
        if test_call_school(school):
            fail(403, "test_school_direct_calls_only")
        if not enabled(school, "response_room"):
            fail(403, "school_response_room_disabled")
        cur.execute("""SELECT s.audience FROM verifyd_safety_live_comms_sessions s
            JOIN verifyd_safety_live_comms_members a USING(school_id,session_id)
            JOIN verifyd_safety_live_comms_members b USING(school_id,session_id)
            WHERE s.school_id=%s AND s.session_id=%s AND s.mode='response_room'
            AND s.closed_at IS NULL AND a.identity_id=%s AND b.identity_id=%s
            AND a.revoked_at IS NULL AND b.revoked_at IS NULL FOR SHARE OF s,a,b""",
            (school,room,caller,recipient))
        record = cur.fetchone()
        audience = AUDIENCES.get(record["audience"], ()) if record else ()
        if first not in audience or second not in audience:
            fail(403, "response_room_membership_required")


def check_row(cur, school, row):
    if row.get("family_revision") is not None:
        from trust_voice_family_line import verify
        verify(cur, school, row)
    else:
        check_participants(cur, school, row["caller"], row["recipient"], row["response_room_id"])


def public(row):
    base = {k: row[k] for k in ("id","media","response_room_id","state","expires_at")}
    if row.get("family_revision") is not None:
        base["family_call"] = True
    return base


@router.get("/schools/{school}/calls/readiness")
def direct_call_readiness(school: str, caller: str = Depends(actor), family: bool = False):
    """Current authorization and registered destinations, not physical delivery proof."""
    from database import get_db
    from fastapi.responses import JSONResponse
    from trust_voice_school_broadcasts import ROLE_SQL, POLICY_VERSION
    from trust_voice_group_video import _configured
    contacts = []
    with get_db() as conn:
        cur = conn.cursor()
        if family:
            from trust_voice_family_line import directory
            from fastapi.encoders import jsonable_encoder
            return JSONResponse(jsonable_encoder(directory(cur,school,caller)),headers={"Cache-Control":"no-store"})
        kind, _ = authorized_call_role(cur, school, caller)
        if kind != "admin":
            fail(403, "school_administrator_calling_required")
        cur.execute("SELECT to_regclass('verifyd_school_call_devices') AS registry")
        registry_exists = bool((cur.fetchone() or {}).get("registry"))
        cur.execute("SELECT q.identity_id,q.kind,i.handle FROM (" + ROLE_SQL + ") q "
                    "JOIN verifyd_identities i ON i.id=q.identity_id "
                    "WHERE q.identity_id<>%s AND q.kind='admin' "
                    "ORDER BY i.handle LIMIT 250",
                    (POLICY_VERSION, POLICY_VERSION, school, caller))
        candidates = cur.fetchall()
        for person in candidates:
            if person["kind"] != "admin":
                continue
            peer = str(person["identity_id"])
            try:
                check_participants(cur, school, caller, peer, None)
            except HTTPException:
                continue
            # Only return registration presence for a currently authorized adult
            # destination. Never return device tokens, emails or session references.
            transports = set()
            if registry_exists:
                cur.execute("""SELECT DISTINCT d.transport FROM verifyd_school_call_devices d
                    JOIN verifyd_voice_sessions v ON v.identity_id=d.identity_id
                        AND v.session_id=d.session_ref AND v.revoked_at IS NULL
                    WHERE d.school=%s AND d.identity_id=%s AND NOT d.student""", (school, peer))
                transports = {r["transport"] for r in cur.fetchall()}
            fcm = bool(os.getenv("VERIFYD_SAFETY_FCM_PROJECT_ID"))
            apns = bool(os.getenv("VERIFYD_APNS_TEAM_ID") and os.getenv("VERIFYD_APNS_KEY_ID")
                        and os.getenv("VERIFYD_APNS_PRIVATE_KEY_FILE"))
            contacts.append({"handle": person["handle"], "role": person["kind"],
                             "native_registered": bool(transports),
                             "provider_configuration_present": bool(
                                 ("fcm" in transports and fcm) or
                                 ({"voip-production", "voip-sandbox"} & transports and apns))})
        from trust_voice_school_call_network import callable_destinations
        try:
            contacts.extend(callable_destinations(cur,school,caller,contacts))
        except HTTPException:
            # A disabled or unauthorized network cannot break ordinary direct calling.
            pass
    return JSONResponse({"ok": True, "school_id": school, "media_configured": bool(_configured()),
                         "contacts": contacts, "test_call_scope": test_call_school(school), "physical_delivery_verified": False},
                        headers={"Cache-Control": "no-store"})


@router.post("/schools/{school}/calls")
def invite(school: str, body: CallRequest, tasks: BackgroundTasks, caller: str = Depends(call_actor)):
    from database import get_db
    with get_db() as conn:
        cur = conn.cursor()
        recipient = body.recipient_id
        family_ctx = None
        if body.family_call:
            from trust_voice_family_line import prepare
            family_ctx = prepare(cur, school, caller, recipient, body)
        elif recipient.startswith("network:"):
            from trust_voice_school_call_network import resolve
            recipient = resolve(cur,school,caller,recipient,body.response_room_id)
        elif recipient.startswith("@"):
            cur.execute("""SELECT i.id FROM verifyd_identities i JOIN verifyd_safety_training_members m
                    ON i.id=m.identity_id WHERE m.school_id=%s AND i.handle_lower=lower(%s)
                    AND i.status IN ('active','supervised_child') LIMIT 1""",(school,recipient.lstrip("@")))
            result = cur.fetchone()
            if not result:
                fail(403,"school_call_forbidden")
            recipient = str(result["id"])
        if not body.family_call:
            check_participants(cur, school, caller, recipient, body.response_room_id)
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (school + "/" + caller,))
        cur.execute("""SELECT count(*) AS n FROM verifyd_school_call_invites
            WHERE school_id=%s AND caller=%s AND expires_at > now()-interval '30 seconds' AND request_id<>%s""",
            (school, caller, str(body.request_id)))
        if cur.fetchone()["n"] >= 12:
            fail(429, "too_many_school_calls")
        cur.execute("""INSERT INTO verifyd_school_call_invites
            (id,school_id,request_id,caller,recipient,media,response_room_id,expires_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,now() + %s) ON CONFLICT DO NOTHING""",
            (str(uuid4()),school,str(body.request_id),caller,recipient,body.media,
             body.response_room_id,timedelta(seconds=RING_SECONDS)))
        created = cur.rowcount == 1
        cur.execute("""SELECT * FROM verifyd_school_call_invites
            WHERE school_id=%s AND caller=%s AND request_id=%s""",(school,caller,str(body.request_id)))
        row = cur.fetchone()
        if (row["recipient"],row["media"],row["response_room_id"]) != (
                recipient,body.media,body.response_room_id):
            fail(409, "request_id_conflict")
        if created and family_ctx:
            from trust_voice_family_line import attach
            row = attach(cur,school,family_ctx,caller,body,row["id"])
        elif (row.get("family_revision") is not None) != body.family_call:
            fail(409, "request_id_conflict")
        if created:
            from trust_voice_school_call_delivery import deliver
            tasks.add_task(deliver, school, row["id"])
        logging.getLogger(__name__).info(
            "safety_call_trace call_id=%s stage=%s", str(row["id"]),
            "delivery_scheduled" if created else "idempotent_replay_no_new_delivery")
        return public(row)


@router.post("/schools/{school}/calls/{call_id}/{action}")
def respond(school: str, call_id: UUID, action: Literal["accept","decline","end"], tasks: BackgroundTasks,
            identity: str = Depends(call_actor)):
    from database import get_db
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""SELECT *,expires_at>clock_timestamp() AS fresh FROM verifyd_school_call_invites
            WHERE school_id=%s AND id=%s AND (caller=%s OR recipient=%s) FOR UPDATE""",
            (school,str(call_id),identity,identity))
        row = cur.fetchone()
        if not row:
            fail(404, "not_found")
        if action != "end" and identity != row["recipient"]:
            fail(403, "callee_required")
        state = {"accept":"accepted","decline":"declined","end":"ended"}[action]
        if action == "accept":
            check_row(cur,school,row)
        if row["state"] == state:
            return public(row)
        if action != "end" and (row["state"] != "ringing" or not row["fresh"]):
            fail(409, "invite_unavailable")
        if row.get("family_revision") is not None:
            cur.execute("""UPDATE verifyd_school_call_invites SET state=%s,
                family_answered=CASE WHEN %s='accepted' THEN TRUE ELSE family_answered END,
                family_until=CASE WHEN %s='ended' THEN clock_timestamp() ELSE family_until END,
                family_cleanup=CASE WHEN %s='ended' AND state='accepted' THEN now() ELSE family_cleanup END
                WHERE id=%s RETURNING *""",(state,state,state,state,str(call_id)))
        else:
            cur.execute("UPDATE verifyd_school_call_invites SET state=%s WHERE id=%s RETURNING *",
                        (state,str(call_id)))
        updated = cur.fetchone()
        if action == "end" and row["state"] == "accepted":
            name = media_room_name(school, call_id, row["response_room_id"])
            if not row["response_room_id"]:
                from trust_voice_group_video import _delete_room_quietly
                tasks.add_task(_delete_room_quietly,name)
            else:
                tasks.add_task(remove_participant,name,identity)
        return public(updated)


def media_room_name(school, call_id, response_room):
    target = response_room or str(call_id)
    return "safety-" + sha256((school + "/" + target).encode()).hexdigest()


def media_identity(room, identity):
    return sha256((room + "/" + identity).encode()).hexdigest()


async def remove_participant(room, identity):
    from livekit import api
    from trust_voice_group_video import _livekit_api_url, _livekit_key, _livekit_secret
    async with api.LiveKitAPI(_livekit_api_url(), api_key=_livekit_key(), api_secret=_livekit_secret()) as client:
        await client.room.remove_participant(api.RoomParticipantIdentity(room=room,identity=media_identity(room,identity)))


@router.post("/schools/{school}/calls/{call_id}/media/connection")
def media_connection(school: str, call_id: UUID, identity: str = Depends(call_actor),
                     screen_share: bool = False,
                     device_key: Optional[str] = Header(None,alias="X-VeriFYD-Call-Device"),
                     capability: Optional[str] = Header(None,alias="X-VeriFYD-Family-Media")):
    from database import get_db
    from fastapi.responses import JSONResponse
    from livekit import api
    from trust_voice_group_video import _configured, _livekit_url, _livekit_key, _livekit_secret

    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""SELECT * FROM verifyd_school_call_invites
            WHERE id=%s AND school_id=%s AND (caller=%s OR recipient=%s)
              AND state='accepted' AND expires_at + interval '1 hour' > now() FOR SHARE""",
            (str(call_id), school, identity, identity))
        row = cur.fetchone()
        if not row:
            fail(404, "active_school_call_required")
        check_row(cur,school,row)
        family = row.get("family_revision") is not None
        if family and row["media"]=="video" and isinstance(device_key,str) and device_key and capability!="1":
            fail(403, "family_camera_update_required")
        if not _configured():
            fail(503, "school_call_media_unavailable")
        room_name = media_room_name(school,call_id,row["response_room_id"])
        participant = media_identity(room_name,identity)
        sources = ["microphone", "camera"] if row["media"] == "video" else ["microphone"]
        # check_participants above validates the activated school, both current
        # administrators and any block before issuing this room-bound grant.
        # Only direct video clients may request the additional video source.
        # Keep legacy clients, audio, emergency rooms and screen audio unchanged.
        if not family and screen_share and row["media"] == "video" and row["response_room_id"] is None:
            sources.append("screen_share")
        grants = api.VideoGrants(room_join=True, room=room_name, can_subscribe=True,
                                 can_publish=True, can_publish_data=False, can_publish_sources=sources)
        token = (api.AccessToken(_livekit_key(), _livekit_secret())
                 .with_identity(participant).with_grants(grants)
                 .with_ttl(timedelta(seconds=30)).to_jwt())
        result = {"server_url": _livekit_url(), "participant_token": token}
        if family:
            result["family_call"] = True
        if screen_share:
            result["permissions"] = {"can_publish": True, "can_publish_sources": sources,
                                     "can_subscribe": True, "can_publish_data": False}
        return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.get("/schools/{school}/calls/incoming")
def incoming_calls(school: str, identity: str = Depends(actor), family: bool = False):
    """Read-only foreground browser discovery; not a push delivery receipt."""
    from database import get_db
    from fastapi.responses import JSONResponse
    from fastapi.encoders import jsonable_encoder
    invitations = []
    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = authorized_call_role(cur, school, identity)
        if family and kind in ("student","guardian"):
            from trust_voice_family_line import require_test_school
            require_test_school(cur,school)
        elif family or kind != "admin":
            fail(403, "school_administrator_calling_required")
        cur.execute("SELECT to_regclass('verifyd_school_call_invites') AS registry")
        if (cur.fetchone() or {}).get("registry"):
            cur.execute("""SELECT * FROM verifyd_school_call_invites
                WHERE school_id=%s AND recipient=%s AND state='ringing'
                AND response_room_id IS NULL AND expires_at>clock_timestamp()
                ORDER BY expires_at ASC LIMIT 20""", (school, identity))
            for row in cur.fetchall():
                try:
                    if family != (row.get("family_revision") is not None):
                        continue
                    if family:
                        check_row(cur,school,row)
                    else:
                        check_participants(cur, school, row["caller"], identity, None)
                except HTTPException as exc:
                    if exc.status_code == 403:
                        continue
                    raise
                invitations.append(public(row))
                if test_call_school(school):
                    import logging
                    logging.getLogger(__name__).info("safety_call_trace call_id=%s stage=recipient_poll_returned", str(row['id']))
    return JSONResponse(jsonable_encoder({"ok": True, "invitations": invitations}),
                        headers={"Cache-Control": "no-store"})


@router.get("/schools/{school}/calls/{call_id}")
def status(school: str, call_id: UUID, identity: str = Depends(call_actor), response: Response = None):
    from database import get_db
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""SELECT * FROM verifyd_school_call_invites WHERE school_id=%s AND id=%s
            AND (caller=%s OR recipient=%s)""",(school,str(call_id),identity,identity))
        row = cur.fetchone()
        if not row:
            fail(404,"not_found")
        if row.get("family_revision") is None or row["state"] not in ("declined","ended"):
            check_row(cur,school,row)
        result = public(row)
        # Optional display data must never break the existing call status contract.
        if not result.get("family_call") and str(identity) == str(row["recipient"]) and row["state"] == "ringing" and row["response_room_id"] is None:
            cur.execute("SAVEPOINT safety_caller_display")
            try:
                cur.execute("""SELECT i.handle,i.display_name,m.role,s.school_name
                    FROM verifyd_identities i
                    JOIN verifyd_safety_training_members m ON m.identity_id=i.id
                    JOIN verifyd_safety_training_schools s ON s.school_id=m.school_id
                    WHERE i.id=%s AND m.school_id=%s AND %s>clock_timestamp()""",
                    (row["caller"],school,row["expires_at"]))
                caller = cur.fetchone()
                if caller and caller.get("handle"):
                    result.update(caller_handle=caller["handle"],
                        caller_name=caller.get("display_name") or caller["handle"],
                        caller_role="Principal" if caller["role"]=="principal" else "School administrator",
                        caller_school=caller.get("school_name") or "")
            except Exception:
                cur.execute("ROLLBACK TO SAVEPOINT safety_caller_display")
                logging.getLogger(__name__).warning("Safety optional caller display unavailable")
            finally:
                cur.execute("RELEASE SAVEPOINT safety_caller_display")
        if response is not None:
            response.headers["Cache-Control"] = "no-store"
        return result

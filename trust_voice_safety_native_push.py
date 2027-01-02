"""Remote alert notifications for com.verifyd.safety, isolated from VoIP tokens."""
import asyncio
import hashlib
import secrets
from fastapi.responses import JSONResponse
from safety_delivery_logging import delivery_logger
import android_delivery_timing as delivery_timing
import safety_live_activity as live_activity
import os
import re
import time
from typing import Literal, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from database import get_db
from safety_notification_policy import native_payloads

router = APIRouter(prefix="/safety-native")
router.include_router(live_activity.router)
log = delivery_logger(__name__)


class Registration(BaseModel):
    background_refresh: bool = False
    installation: UUID
    transport: Literal["apns-production", "apns-sandbox", "fcm"]
    token: str = Field(min_length=32, max_length=4096)


def enabled():
    return os.getenv("VERIFYD_SAFETY_NATIVE_PUSH_ENABLED", "").lower() == "true"


def _apple_reference(installation, day):
    value = f"verifyd-safety-diag-v1:{day}:{str(UUID(str(installation))).lower()}"
    return hashlib.sha256(value.encode("ascii")).hexdigest()[:8].upper()


def _apple_match_code(transport, installation):
    """Daily UTC diagnostic only. Never use for authorization or routing."""
    if transport not in ("apns-production", "apns-sandbox"):
        return ""
    try:
        return _apple_reference(installation, int(time.time()) // 86400)
    except (TypeError, ValueError, AttributeError):
        return ""


def _log_apple_registration(body):
    code = _apple_match_code(body.transport, body.installation)
    if code:
        log.info("Safety native registered transport=%s match=%s", body.transport, code)


def schema(cur):
    _grants(cur)
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_native_devices (
        installation UUID NOT NULL, transport TEXT NOT NULL, identity_id TEXT NOT NULL,
        session_id TEXT NOT NULL, digest TEXT NOT NULL, ciphertext TEXT NOT NULL,
        PRIMARY KEY(installation,transport), UNIQUE(transport,digest))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_native_identity
                   ON verifyd_safety_native_devices(identity_id)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_student_native_devices (
        installation UUID NOT NULL, transport TEXT NOT NULL, identity_id TEXT NOT NULL,
        school_id TEXT NOT NULL, session_hash TEXT NOT NULL, digest TEXT NOT NULL, ciphertext TEXT NOT NULL,
        PRIMARY KEY(installation,transport), UNIQUE(transport,digest))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_student_native_identity
        ON verifyd_safety_student_native_devices(school_id,identity_id)""")


def _token_details(body):
    from trust_voice_native_calls import _token_cipher
    token = body.token
    if body.transport.startswith("apns"):
        if not re.fullmatch(r"(?:[0-9a-fA-F]{2}){16,128}", token):
            raise HTTPException(422, "Invalid APNs token")
        token = token.lower()
    elif not re.fullmatch(r"[A-Za-z0-9_:.-]+", token):
        raise HTTPException(422, "Invalid Firebase token")
    digest = hashlib.sha256(token.encode()).hexdigest()
    ciphertext = _token_cipher().encrypt(token.encode()).decode()
    return digest, ciphertext


def _installation_lock(cur, body, digest):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("safety-token:"+digest,))
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("safety-installation:"+str(body.installation),))


def _grants(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_push_renewals (
        installation UUID PRIMARY KEY, identity_id TEXT NOT NULL, session_ref TEXT NOT NULL,
        school_id TEXT, grant_hash TEXT UNIQUE NOT NULL, expires_at TIMESTAMPTZ NOT NULL)""")


def _clear_renewal(cur,installation):
    cur.execute("DELETE FROM verifyd_safety_push_renewals WHERE installation=%s",(str(installation),))


def _receipt(cur,body,identity,session,school,digest):
    secret=secrets.token_hex(32)
    cur.execute("""INSERT INTO verifyd_safety_push_renewals
        (installation,identity_id,session_ref,school_id,grant_hash,expires_at)
        VALUES(%s,%s,%s,%s,%s,now()+interval '30 days')
        ON CONFLICT(installation) DO UPDATE SET identity_id=EXCLUDED.identity_id,
        session_ref=EXCLUDED.session_ref,school_id=EXCLUDED.school_id,
        grant_hash=EXCLUDED.grant_hash,expires_at=EXCLUDED.expires_at""",
        (str(body.installation),identity,session,school,hashlib.sha256(secret.encode()).hexdigest()))
    return JSONResponse({"registered":True,"refresh_device":secret,"token_digest":digest},
                        headers={"Cache-Control":"no-store"})


class Renewal(BaseModel,extra="forbid"):
    previous_digest: str=Field(pattern=r"^[a-f0-9]{64}$")
    token: str=Field(min_length=32,max_length=4096,pattern=r"^[A-Za-z0-9_:.-]+$")


@router.put("/devices/{installation}/fcm-refresh")
def renew(installation:UUID, body:Renewal, secret:Optional[str]=Header(None,alias="X-VeriFYD-FCM-Refresh")):
    """Refresh an existing FCM binding only. Never authorize, insert or restore a removed device."""
    if not enabled():
        raise HTTPException(503,"Safety push enrollment unavailable")
    invalid=HTTPException(401,"Enrollment required")
    if not secret or not re.fullmatch("[a-f0-9]{64}",secret):
        raise invalid
    from trust_voice_school_call_delivery import ensure_devices,check_fcm_registration
    key=str(installation)
    token=Registration(installation=installation,transport="fcm",token=body.token)
    digest=hashlib.sha256(body.token.encode()).hexdigest()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_push_renewals') AS grants")
        if not cur.fetchone()["grants"]:
            raise invalid
        _installation_lock(cur,token,digest)
        cur.execute("""SELECT * FROM verifyd_safety_push_renewals WHERE installation=%s
            AND grant_hash=%s AND expires_at>now() FOR UPDATE""",(key,hashlib.sha256(secret.encode()).hexdigest()))
        g=cur.fetchone()
        if not g:
            raise invalid
        who,session,school=g["identity_id"],g["session_ref"],g["school_id"]
        if school is not None:
            if not student_enabled(school):
                raise invalid
            from trust_voice_school_student_device import _session_by_digest
            ctx=_session_by_digest(session)
            if ctx["student_id"]!=who or ctx["school_id"]!=school:
                raise invalid
            cur.execute("""SELECT digest FROM verifyd_safety_student_native_devices WHERE installation=%s
                AND transport='fcm' AND identity_id=%s AND session_hash=%s AND school_id=%s FOR UPDATE""",
                (key,who,session,school))
        else:
            cur.execute("""SELECT d.digest FROM verifyd_safety_native_devices d
                JOIN verifyd_voice_sessions s USING(identity_id,session_id)
                WHERE d.installation=%s AND d.transport='fcm' AND d.identity_id=%s
                AND d.session_id=%s AND s.revoked_at IS NULL FOR UPDATE OF d""",(key,who,session))
        row=cur.fetchone()
        if not row:
            raise invalid
        old=row["digest"]
        if old not in (body.previous_digest,digest):
            raise HTTPException(409,"Stale enrollment")
        ensure_devices(cur)
        check_fcm_registration(cur,digest)
        if old!=digest:
            cur.execute("""SELECT 1 FROM verifyd_safety_native_devices WHERE transport='fcm' AND digest=%s
                UNION ALL SELECT 1 FROM verifyd_safety_student_native_devices WHERE transport='fcm' AND digest=%s
                UNION ALL SELECT 1 FROM verifyd_school_call_devices WHERE transport='fcm' AND digest=%s
                AND (installation<>%s OR identity_id<>%s OR session_ref<>%s) LIMIT 1""",(digest,digest,digest,key,who,session))
            if cur.fetchone():
                raise HTTPException(409,"Registration conflict")
            _,ciphertext=_token_details(token)
            if school is not None:
                cur.execute("""UPDATE verifyd_safety_student_native_devices SET digest=%s,ciphertext=%s
                    WHERE installation=%s AND transport='fcm' AND digest=%s AND identity_id=%s
                    AND session_hash=%s AND school_id=%s""",(digest,ciphertext,key,old,who,session,school))
            else:
                cur.execute("""UPDATE verifyd_safety_native_devices SET digest=%s,ciphertext=%s
                    WHERE installation=%s AND transport='fcm' AND digest=%s AND identity_id=%s
                    AND session_id=%s""",(digest,ciphertext,key,old,who,session))
            # Preserve existing call authorization and handset credential. Never add a school or role.
            cur.execute("""UPDATE verifyd_school_call_devices SET digest=%s,ciphertext=%s
                WHERE installation=%s AND transport='fcm' AND digest=%s AND identity_id=%s
                AND session_ref=%s AND student=%s AND (%s::text IS NULL OR school=%s)""",
                (digest,ciphertext,key,old,who,session,school is not None,school,school))
    log.info("Safety FCM renewal succeeded changed=%s",old!=digest)
    return JSONResponse({"registered":True,"token_digest":digest},headers={"Cache-Control":"no-store"})


@router.put("/devices")
def register(body: Registration, authorization: Optional[str] = Header(None)):
    if not enabled():
        raise HTTPException(503, "Safety push enrollment unavailable")
    from trust_voice_native_calls import _auth
    identity, session = _auth(authorization, require_pilot=False)
    digest, ciphertext = _token_details(body)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (str(identity["id"]),))
        _installation_lock(cur,body,digest)
        # Remove only registrations whose owning session is explicitly revoked.
        # Permanent trusted sessions must not be expired by age.
        cur.execute("""DELETE FROM verifyd_safety_native_devices d USING verifyd_voice_sessions s
            WHERE d.identity_id=%s AND d.identity_id=s.identity_id
            AND d.session_id=s.session_id AND s.revoked_at IS NOT NULL""", (identity["id"],))
        # Both Safety registries send through VERIFYD_SAFETY_FCM_PROJECT_ID.
        # Only explicit provider UNREGISTERED tombstones are eligible for cleanup.
        from trust_voice_school_call_delivery import ensure_invalid_fcm
        ensure_invalid_fcm(cur)
        cur.execute("""DELETE FROM verifyd_safety_native_devices d
            USING verifyd_school_call_invalid_fcm f
            WHERE d.identity_id=%s AND d.transport='fcm'
            AND d.digest=f.digest AND f.expires_at>now()""", (identity["id"],))
        if cur.rowcount:
            log.info("Safety native obsolete registrations removed count=%d", cur.rowcount)
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_native_devices d
            JOIN verifyd_voice_sessions s USING (session_id,identity_id)
            WHERE d.identity_id=%s AND s.revoked_at IS NULL AND installation<>%s
            AND digest<>%s""", (identity["id"], str(body.installation), digest))
        if cur.fetchone()["n"] >= 8:
            log.warning("Safety native enrollment rejected reason=device_limit transport=%s", body.transport)
            raise HTTPException(409, "Device limit reached")
        cur.execute("DELETE FROM verifyd_safety_native_devices WHERE digest=%s AND transport=%s AND installation<>%s",
                    (digest, body.transport, str(body.installation)))
        cur.execute("""DELETE FROM verifyd_safety_student_native_devices WHERE transport=%s
            AND (installation=%s OR digest=%s)""",(body.transport,str(body.installation),digest))
        cur.execute("""INSERT INTO verifyd_safety_native_devices
            (installation,transport,identity_id,session_id,digest,ciphertext)
            VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(installation,transport) DO UPDATE SET
            identity_id=EXCLUDED.identity_id,session_id=EXCLUDED.session_id,
            digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext""",
                    (str(body.installation), body.transport, identity["id"], session["session_id"], digest, ciphertext))
        if body.background_refresh and body.transport=="fcm":
            return _receipt(cur,body,identity["id"],session["session_id"],None,digest)
        if body.transport=="fcm":
            _clear_renewal(cur,body.installation)
    _log_apple_registration(body)
    return {"registered": True}


# Private TestFlight diagnostic. Never enqueue a school event, call deliver(),
# or search for other phones belonging to the same person.
_TEST_HANDLE = "robert22"
_TEST_REFERENCE = "858C66AD"
_TEST_DELAY = 15


class AppleTestDevice(BaseModel, extra="forbid"):
    installation: UUID
    token_digest: str = Field(strict=True, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class AppleTest(AppleTestDevice):
    kind: Literal["urgent", "all_clear"]


def _apple_test_owner(authorization, body):
    if not enabled():
        raise HTTPException(503, "Safety push unavailable")
    from trust_voice_native_calls import _auth
    identity, session = _auth(authorization, require_pilot=False)
    handle = str(identity.get("handle_lower") or identity.get("handle") or "").strip().lower().lstrip("@")
    # The displayed code rotates. Use the original 2026-12-30 UTC reference
    # only to narrow the pilot. It is neither a credential nor a recipient.
    if (session.get("purpose") != "trust_voice_session" or handle != _TEST_HANDLE
            or _apple_reference(body.installation, 20817) != _TEST_REFERENCE):
        raise HTTPException(403, "Private test unavailable")
    return str(identity["id"]), str(session["session_id"])


def _apple_test_binding(cur, body, identity_id, session_id):
    # Both installation + transport and transport + token digest are unique.
    # Resolve one current registration by all four credentials, including the
    # session that enrolled it. Fail closed on revocation, account or token changes.
    cur.execute("""SELECT d.ciphertext FROM verifyd_safety_native_devices d
        JOIN verifyd_voice_sessions s USING (session_id,identity_id)
        JOIN verifyd_identities i ON CAST(i.id AS TEXT)=d.identity_id
        WHERE d.transport='apns-production' AND d.installation=%s AND d.digest=%s
        AND d.identity_id=%s AND d.session_id=%s AND s.revoked_at IS NULL
        AND i.status='active' AND lower(ltrim(i.handle_lower, '@'))=%s""",
        (str(body.installation), body.token_digest, identity_id, session_id, _TEST_HANDLE))
    return cur.fetchone()


def _apple_test_reserve(cur, body):
    # Shared between workers. Pin the first validated full installation across
    # token refreshes. An alternate device cannot reuse even a colliding code.
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety-testflight-apple-test'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_apple_test_limit (
        pilot TEXT PRIMARY KEY, binding TEXT NOT NULL, queued_at TIMESTAMPTZ NOT NULL)""")
    binding = hashlib.sha256(body.installation.bytes).hexdigest()
    cur.execute("""INSERT INTO verifyd_safety_apple_test_limit AS t (pilot,binding,queued_at)
        VALUES ('ios14',%s,CURRENT_TIMESTAMP)
        ON CONFLICT(pilot) DO UPDATE SET queued_at=EXCLUDED.queued_at
        WHERE t.binding=EXCLUDED.binding AND t.queued_at <= CURRENT_TIMESTAMP - INTERVAL '30 seconds'
        RETURNING pilot""", (binding,))
    if not cur.fetchone():
        raise HTTPException(429, "Wait before testing again", headers={"Retry-After": "30"})


@router.post("/apple-test/eligibility")
def apple_test_eligibility(body: AppleTestDevice, authorization: Optional[str] = Header(None)):
    owner = _apple_test_owner(authorization, body)
    with get_db() as conn:
        if not _apple_test_binding(conn.cursor(), body, *owner):
            raise HTTPException(409, "Check this device's registration")
    return JSONResponse({"eligible": True}, headers={"Cache-Control": "no-store"})


@router.post("/apple-test", status_code=202)
def queue_apple_test(body: AppleTest, background: BackgroundTasks, authorization: Optional[str] = Header(None)):
    owner = _apple_test_owner(authorization, body)
    with get_db() as conn:
        cur = conn.cursor()
        if not _apple_test_binding(cur, body, *owner):
            raise HTTPException(409, "Check this device's registration")
        _apple_test_reserve(cur, body)
    test_id = str(uuid4())
    background.add_task(_delayed_apple_test, body, owner, test_id, time.monotonic())
    log.info("Safety private Apple test queued id=%s kind=%s", test_id, body.kind)
    return JSONResponse({"queued": True, "delay_seconds": _TEST_DELAY, "test_id": test_id},
                        status_code=202, headers={"Cache-Control": "no-store"})


async def _delayed_apple_test(body, owner, test_id, queued_at):
    # Allow the tester to lock the iPhone without holding a thread or database connection.
    await asyncio.sleep(_TEST_DELAY)
    await run_in_threadpool(_send_apple_test, body, owner, test_id, queued_at)


def _send_apple_test(body, owner, test_id, queued_at):
    try:
        import httpx
        from trust_voice_native_calls import _provider_token, _token_cipher
        if not enabled() or time.monotonic() - queued_at > 30:
            log.info("Safety private Apple test cancelled id=%s reason=disabled_or_stale", test_id)
            return
        with httpx.Client(http2=True, timeout=3, follow_redirects=False) as client:
            bearer = _provider_token()
            with get_db() as conn:
                row = _apple_test_binding(conn.cursor(), body, *owner)
            if not row or time.monotonic() - queued_at > 30:
                log.info("Safety private Apple test cancelled id=%s reason=registration_or_delay", test_id)
                return
            token = _token_cipher().decrypt(row["ciphertext"].encode()).decode("ascii")
            if (not re.fullmatch(r"(?:[0-9a-f]{2}){16,128}", token)
                    or not secrets.compare_digest(hashlib.sha256(token.encode()).hexdigest(), body.token_digest)):
                log.warning("Safety private Apple test cancelled id=%s reason=token_mismatch", test_id)
                return
            ttl = 90
            expires = str(int(time.time()) + ttl)
            tag = "safety-test-" + test_id
            # Reuse the production category, sound and interruption level, but
            # never include incident keys, clear links or live alert language.
            production, _ = native_payloads(body.kind, tag, ttl, int(expires))
            aps = production["aps"]
            label = "emergency" if body.kind == "urgent" else "All Clear"
            aps["alert"] = {"title": f"TEST ONLY · Safety {label} sound",
                            "body": "This is a test on this device. No school alert was sent."}
            aps["content-available"] = 1
            payload = {"aps": aps, "verifyd_safety": {"type": "remote_test", "kind": body.kind,
                       "test_id": test_id, "expires_at": expires}}
            # Give each private test its own banner. ActivityKit still limits
            # a test All Clear to private cards on the same installation.
            headers = {"authorization": "bearer " + bearer, "apns-push-type": "alert",
                       "apns-topic": "com.verifyd.safety", "apns-priority": "10",
                       "apns-id": test_id, "apns-expiration": "0", "apns-collapse-id": tag}
            response = client.post(f"https://api.push.apple.com/3/device/{token}", headers=headers, json=payload)
            log.info("Safety private Apple test APNs id=%s kind=%s status=%d result=%s",
                     test_id, body.kind, response.status_code, "accepted" if response.is_success else "rejected")
            if response.is_success:
                # Only this device-bound diagnostic asks ActivityKit to play the same
                # bundled tone. Keep the ordinary Watch alert and its sound intact.
                live_activity.after_alert(body.installation, *owner, body.token_digest, body.kind, tag,
                                          private=True, test_sound=aps["sound"])
    except Exception as exc:
        # No URLs, tokens, APNs response body, handles or school data in logs.
        log.warning("Safety private Apple test failed id=%s error=%s", test_id, type(exc).__name__)



def student_enabled(school_id):
    return (enabled() and os.getenv("VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED","").strip().lower()=="true"
            and str(school_id) in {s.strip() for s in os.getenv("VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS","").split(",") if s.strip() and s.strip()!="*"})

def _student_context(session):
    from trust_voice_school_student_device import _session, _digest
    ctx=_session(session)
    if not student_enabled(ctx["school_id"]):
        raise HTTPException(503,"Supervised native alert enrollment unavailable")
    return ctx,_digest(session)

@router.put("/student-devices")
def register_student(body: Registration, session: Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    ctx,session_hash=_student_context(session)
    digest,ciphertext=_token_details(body)
    with get_db() as conn:
        cur=conn.cursor()
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",(str(ctx["student_id"]),))
        _installation_lock(cur,body,digest)
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_student_native_devices d
            JOIN verifyd_safety_student_device_sessions s ON s.session_hash=d.session_hash
                AND s.school_id=d.school_id AND s.student_id=d.identity_id
            WHERE d.identity_id=%s AND d.school_id=%s AND s.revoked_at IS NULL AND s.expires_at>NOW()
                AND d.installation<>%s AND d.digest<>%s""",
            (ctx["student_id"],ctx["school_id"],str(body.installation),digest))
        if cur.fetchone()["n"]>=8:
            raise HTTPException(409,"Student device limit reached")
        cur.execute("""DELETE FROM verifyd_safety_native_devices WHERE transport=%s
            AND (installation=%s OR digest=%s)""",(body.transport,str(body.installation),digest))
        cur.execute("""DELETE FROM verifyd_safety_student_native_devices WHERE transport=%s
            AND digest=%s AND installation<>%s""",(body.transport,digest,str(body.installation)))
        cur.execute("""INSERT INTO verifyd_safety_student_native_devices
            (installation,transport,identity_id,school_id,session_hash,digest,ciphertext)
            VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(installation,transport) DO UPDATE SET
            identity_id=EXCLUDED.identity_id,school_id=EXCLUDED.school_id,session_hash=EXCLUDED.session_hash,
            digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext""",
            (str(body.installation),body.transport,ctx["student_id"],ctx["school_id"],session_hash,digest,ciphertext))
        if body.background_refresh and body.transport=="fcm":
            return _receipt(cur,body,ctx["student_id"],session_hash,ctx["school_id"],digest)
        if body.transport=="fcm":
            _clear_renewal(cur,body.installation)
    _log_apple_registration(body)
    return {"registered":True}

@router.delete("/student-devices/{installation}")
def unregister_student(installation: UUID,session: Optional[str]=Header(None,alias="X-VeriFYD-Safety-Session")):
    ctx,session_hash=_student_context(session)
    with get_db() as conn:
        cur=conn.cursor()
        schema(cur)
        cur.execute("""DELETE FROM verifyd_safety_student_native_devices WHERE installation=%s
            AND school_id=%s AND identity_id=%s AND session_hash=%s""",
            (str(installation),ctx["school_id"],ctx["student_id"],session_hash))
        if cur.rowcount:
            _clear_renewal(cur,installation)
    return {"registered":False}

def _student_devices(identity_id,school_id):
    if not student_enabled(school_id):return []
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_student_native_devices') AS devices")
        if not cur.fetchone()["devices"]:return []
        cur.execute("""SELECT d.* FROM verifyd_safety_student_native_devices d
            JOIN verifyd_safety_student_device_sessions s ON s.session_hash=d.session_hash
                AND s.school_id=d.school_id AND s.student_id=d.identity_id
            WHERE d.identity_id=%s AND d.school_id=%s AND s.revoked_at IS NULL AND s.expires_at>NOW()
            ORDER BY d.installation LIMIT 8""",(identity_id,school_id))
        return [dict(d) for d in cur.fetchall()]

def _current_device(device,identity_id,student_school_id=None, *, urgent_parent=None, reminder=False):
    # A shared device may have switched accounts since the initial lookup.
    # Re-encrypting an unchanged registration rotates ciphertext. Match the token
    # digest and the exact session instead, including on a shared installation.
    # Revalidate restricted session/consent and ownership immediately before push.
    try:
        if "session_hash" in device:
            if not student_school_id or not student_enabled(student_school_id):return False
            from trust_voice_school_student_device import _session_by_digest
            ctx=_session_by_digest(device["session_hash"])
            if ctx["school_id"]!=student_school_id or ctx["student_id"]!=identity_id:return False
            sql="""SELECT 1 FROM verifyd_safety_student_native_devices WHERE installation=%s
                AND transport=%s AND digest=%s AND identity_id=%s AND school_id=%s AND session_hash=%s"""
            args=(device["installation"],device["transport"],device["digest"],identity_id,student_school_id,device["session_hash"])
        else:
            sql="""SELECT 1 FROM verifyd_safety_native_devices d JOIN verifyd_voice_sessions s USING(session_id,identity_id)
                WHERE d.installation=%s AND d.transport=%s AND d.digest=%s AND d.identity_id=%s AND d.session_id=%s AND s.revoked_at IS NULL"""
            args=(device["installation"],device["transport"],device["digest"],identity_id,device["session_id"])
        if urgent_parent is not None:
            # A queued alert may have waited behind other deliveries while
            # the incident closed. Only repeats require an unacknowledged
            # recipient here, since authorized backups may already have read it.
            sql += """ AND EXISTS (
                SELECT 1 FROM verifyd_safety_broadcasts b
                JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=b.alert_id
                WHERE b.alert_id=%s AND b.closed_at IS NULL AND b.district_origin_id IS NULL
                AND b.category<>'all_clear' AND r.recipient_id=%s AND r.revoked_at IS NULL
                AND (%s OR r.acknowledged_at IS NULL))"""
            args += (urgent_parent, identity_id, not reminder)
        with get_db() as conn:
            cur=conn.cursor();cur.execute(sql,args);return bool(cur.fetchone())
    except Exception as exc:
        log.warning("Safety native revalidation failed (%s)", type(exc).__name__)
        return False

def has_active_registration(identity_id):
    """A native-only recipient must not be skipped by the web push outbox.
    A registration is not a receipt or proof of a physical device's readiness.
    """
    if not enabled():
        return False
    try:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('verifyd_safety_native_devices') AS devices")
            if not cur.fetchone()["devices"]:
                return False
            cur.execute("""SELECT 1 FROM verifyd_safety_native_devices d
                JOIN verifyd_voice_sessions s USING (session_id,identity_id)
                WHERE d.identity_id=%s AND s.revoked_at IS NULL LIMIT 1""", (str(identity_id),))
            return bool(cur.fetchone())
    except Exception:
        log.warning("Safety native registration lookup unavailable")
        return False


def deliver(identity_id, category, tag, ttl, *, apns_only=False, student_school_id=None):
    urgent = category in ("urgent", "all_clear")
    if not enabled():
        if urgent:
            log.info("Safety native skipped category=%s reason=disabled", category)
        return 0, 0
    accepted = attempted = 0
    apple_attempted = apple_accepted = 0
    started = time.monotonic()
    try:
        import httpx
        from trust_voice_native_calls import _provider_token, _token_cipher
        from trust_voice_android_calls import _access_token, _fcm_error_code
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('verifyd_safety_native_devices') AS devices")
            if not cur.fetchone()["devices"]:
                if urgent:
                    log.info("Safety native skipped category=%s reason=registry_missing", category)
                return 0, 0
            cur.execute("""SELECT d.* FROM verifyd_safety_native_devices d
                JOIN verifyd_voice_sessions s USING (session_id,identity_id)
                WHERE d.identity_id=%s AND s.revoked_at IS NULL LIMIT 8""", (identity_id,))
            devices = [d for d in cur.fetchall() if not apns_only or d["transport"].startswith("apns-")]
        if student_school_id and (category in {"urgent","all_clear"} or
                                  (category in {"routine","scheduled_test"} and tag.startswith("notice_"))):
            try:
                devices.extend(d for d in _student_devices(identity_id,student_school_id)
                               if not apns_only or d["transport"].startswith("apns-"))
            except Exception:
                log.warning("Supervised native alert lookup unavailable")
        if not devices and urgent:
            log.info("Safety native skipped category=%s reason=no_matching_devices", category)
            return 0, 0
        ttl = max(0, min(int(ttl), 86400))
        expires = int(time.time()) + ttl
        apns, android = native_payloads(category, tag, ttl, expires)
        # The dispatcher gives enhanced repeats 30 seconds and initial
        # alerts or backup requests 120 seconds. Recheck both before APNs.
        urgent_parent = (tag.removeprefix("verifyd-broadcast-") if category == "urgent"
                         and re.fullmatch(r"verifyd-broadcast-ssbc_[0-9a-f]{32}", tag) else None)
        # A slow Apple request must not delay Android dispatch.
        devices.sort(key=lambda d: d["transport"] != "fcm")
        with httpx.Client(http2=True, timeout=3) as client:
            for device in devices:
                # Support both mapping cursors and named database rows. A
                # missing diagnostic field must never suppress a delivery.
                code = ""
                if device["transport"] in ("apns-production", "apns-sandbox"):
                    try:
                        code = _apple_match_code(device["transport"], device["installation"])
                    except (IndexError, KeyError, TypeError):
                        pass
                match = f" match={code}" if code else ""
                parent = urgent_parent if device["transport"].startswith("apns-") else None
                if not _current_device(device, identity_id, student_school_id,
                                       urgent_parent=parent, reminder=ttl == 30):
                    log.warning("Safety native skipped transport=%s reason=binding_not_current%s", device["transport"], match)
                    continue
                attempted += 1
                apple = device["transport"] != "fcm"
                apple_attempted += int(apple)
                wait_ms = int((time.monotonic() - started) * 1000)
                stage = "device"
                try:
                    token = _token_cipher().decrypt(device["ciphertext"].encode()).decode()
                    if device["transport"] == "fcm":
                        stage = "fcm"
                        project = os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]
                        timed = delivery_timing.timed_data(android["data"],"A") if category in ("urgent","all_clear") else android["data"]
                        response = client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                            headers={"Authorization": "Bearer " + _access_token()},
                            json={"message": {"token": token, "android": {**android,"data":timed}}})
                        delivery_timing.provider_result(timed,response.status_code)
                        invalid = _fcm_error_code(response) == "UNREGISTERED" if not response.is_success else False
                    else:
                        stage = "apns_signing"
                        bearer = _provider_token()
                        stage = "apns_request"
                        host = "api.sandbox.push.apple.com" if device["transport"] == "apns-sandbox" else "api.push.apple.com"
                        # Group retries of the same event only. All Clear has its
                        # own banner and sound. The original tag still selects
                        # the Live Activity, and clears_key links the in-app alert.
                        headers = {"authorization": "bearer " + bearer, "apns-push-type": "alert",
                                   "apns-topic": "com.verifyd.safety", "apns-expiration": str(expires),
                                   "apns-collapse-id": android["data"]["key"]}
                        if category in {"urgent", "all_clear"}:
                            headers["apns-priority"] = "10"
                        response = client.post(f"https://{host}/3/device/{token}", headers=headers, json=apns)
                        if urgent:
                            log.info("Safety native APNs category=%s status=%d result=%s transport=%s wait_ms=%d elapsed_ms=%d%s",
                                     category, response.status_code, "accepted" if response.is_success else "rejected",
                                     device["transport"], wait_ms, int((time.monotonic() - started) * 1000), match)
                        invalid = response.status_code == 410
                        if response.is_success and urgent and device["transport"] == "apns-production" and "session_hash" not in device:
                            try:
                                live_activity.after_alert(device["installation"], identity_id, device["session_id"],
                                                          device["digest"], category, tag)
                            except (IndexError, KeyError, TypeError):
                                pass
                    if stage == "fcm":
                        log.info("Safety native FCM category=%s status=%d result=%s", category, response.status_code,
                                 "accepted" if response.is_success else _fcm_error_code(response))
                    if not response.is_success:
                        log.warning("Safety native provider rejection stage=%s status=%s%s", stage, response.status_code, match)
                    accepted += int(response.is_success)
                    apple_accepted += int(apple and response.is_success)
                    if invalid:
                        log.info("Safety native provider rejected obsolete registration transport=%s%s", device["transport"], match)
                        table="verifyd_safety_student_native_devices" if "session_hash" in device else "verifyd_safety_native_devices"
                        with get_db() as conn:
                            conn.cursor().execute("DELETE FROM "+table+" WHERE installation=%s AND transport=%s AND ciphertext=%s",
                                (device["installation"],device["transport"],device["ciphertext"]))
                except Exception as exc:
                    log.warning("Safety native delivery failed (%s) stage=%s transport=%s category=%s%s",
                                type(exc).__name__, stage, device["transport"], category, match)
    except Exception as exc:
        log.warning("Safety native dispatch unavailable (%s)", type(exc).__name__)
    if attempted:
        log.info("Safety native provider summary category=%s attempted=%d accepted=%d apns_attempted=%d apns_accepted=%d fcm_attempted=%d fcm_accepted=%d",
                 category, attempted, accepted, apple_attempted, apple_accepted, attempted-apple_attempted, accepted-apple_accepted)
    return attempted, accepted


@router.delete("/devices/{installation}")
def unregister(installation: UUID, authorization: Optional[str] = Header(None)):
    from trust_voice_native_calls import _auth
    identity, session = _auth(authorization, require_pilot=False)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""DELETE FROM verifyd_safety_native_devices WHERE installation=%s
                    AND identity_id=%s AND session_id=%s""",
                    (str(installation), identity["id"], session["session_id"]))
        if cur.rowcount:
            _clear_renewal(cur,installation)
    return {"registered": False}

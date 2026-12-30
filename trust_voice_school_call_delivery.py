"""Device registrations for Safety conversations. Ordinary school alerts use a different registry."""
import hashlib
import hmac
import logging
import android_delivery_timing as delivery_timing
import os
from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import UUID

import httpx
from fastapi import Depends, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from trust_voice_school_call_invites import actor, check_participants, fail, router


class CallDevice(BaseModel, extra="forbid"):
    transport: Literal["fcm", "voip-production", "voip-sandbox"]
    token: str = Field(min_length=32, max_length=4096, pattern=r"^[A-Za-z0-9_:.-]+$")
    background_refresh: bool = False
    client_build: Optional[int] = Field(default=None,ge=1,le=1000000)

    @model_validator(mode="after")
    def validate_apns(self):
        if self.transport.startswith("voip-"):
            try:
                decoded = bytes.fromhex(self.token)
            except ValueError:
                fail(422, "invalid_voip_token")
            if not 16 <= len(decoded) <= 128:
                fail(422, "invalid_voip_token")
            self.token = self.token.lower()
        return self


def ensure_devices(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('school_call_devices_1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_school_call_devices (
        school TEXT NOT NULL, installation UUID NOT NULL, transport TEXT NOT NULL,
        identity_id TEXT NOT NULL, session_ref TEXT NOT NULL, student BOOLEAN NOT NULL,
        digest TEXT NOT NULL, ciphertext TEXT NOT NULL,
        credential_hash TEXT NOT NULL UNIQUE,
        PRIMARY KEY(school, installation, transport), UNIQUE(school, transport, digest))""")


def ensure_invalid_fcm(cur):
    # Same transaction lock as enroll/delete; retain only a digest and expiry.
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_school_call_invalid_fcm (
        digest TEXT PRIMARY KEY, expires_at TIMESTAMPTZ NOT NULL)""")


def check_fcm_registration(cur, digest):
    ensure_invalid_fcm(cur)
    cur.execute("SELECT 1 FROM verifyd_school_call_invalid_fcm WHERE digest=%s AND expires_at>now()", (digest,))
    if cur.fetchone():
        fail(409, "school_call_fcm_token_unregistered")


def ensure_refresh_grants(cur):
    # Independent of delivery rows: provider invalidation removes only the
    # dead delivery registration, never the session-bound recovery grant.
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_school_call_refresh_grants (
        school TEXT NOT NULL, installation UUID NOT NULL, identity_id TEXT NOT NULL,
        session_ref TEXT NOT NULL, secret_hash TEXT NOT NULL UNIQUE,
        digest TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY(school,installation))""")


def _call_credential(school, installation, transport, identity, session_ref, digest):
    message = "\x00".join((school, str(installation), transport, identity, str(session_ref), digest))
    key = os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"].encode()
    return hmac.new(key, b"safety-call-device-v1\0" + message.encode(), hashlib.sha256).hexdigest()


def _refresh_credential(school, installation, identity, session_ref):
    message = "\x00".join((school, str(installation), identity, str(session_ref)))
    key = os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"].encode()
    return hmac.new(key, b"safety-fcm-refresh-v1\0" + message.encode(), hashlib.sha256).hexdigest()


def _secret_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


@router.put("/schools/{school}/call-devices/{installation}")
def enroll(school: str, installation: UUID, body: CallDevice, identity: str = Depends(actor),
           authorization: Optional[str] = Header(None),
           student: Optional[str] = Header(None, alias="X-VeriFYD-Safety-Session")):
    from database import get_db
    from trust_voice_native_calls import _auth, _token_cipher
    from trust_voice_school_student_device import _digest
    from trust_voice_school_call_invites import authorized_call_role, test_call_school
    session_ref = _digest(student) if student else _auth(authorization, require_pilot=False)[1]["session_id"]
    digest = hashlib.sha256(body.token.encode()).hexdigest()
    ciphertext = _token_cipher().encrypt(body.token.encode()).decode()
    credential = _call_credential(school, installation, body.transport, identity, session_ref, digest)
    credential_hash = _secret_hash(credential)
    refresh = None
    needs_recovery = False
    pilot = test_call_school(school)
    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = authorized_call_role(cur, school, identity)
        ensure_devices(cur)
        if body.transport == "fcm":
            # A current authorized pilot administrator can bootstrap a limited
            # recovery grant even when the provider has already rejected the
            # initial token. Never create a delivery row for a rejected token.
            can_bootstrap = (body.background_refresh and body.client_build is not None
                             and body.client_build>=23 and not student and kind=="admin" and pilot)
            try:
                check_fcm_registration(cur, digest)
            except HTTPException as exc:
                if not can_bootstrap or exc.status_code!=409 or exc.detail.get("error")!="school_call_fcm_token_unregistered":
                    raise
                needs_recovery = True
                # Do not take over another installation/account's registration.
                cur.execute("""SELECT 1 FROM verifyd_school_call_devices
                    WHERE transport='fcm' AND (installation=%s OR digest=%s)
                    AND identity_id<>%s LIMIT 1""",(str(installation),digest,identity))
                if cur.fetchone():
                    fail(409,"fcm_refresh_conflict")
            ensure_refresh_grants(cur)
            if needs_recovery:
                cur.execute("""SELECT 1 FROM verifyd_school_call_refresh_grants
                    WHERE (installation=%s OR digest=%s) AND identity_id<>%s
                    AND expires_at>now() LIMIT 1""",(str(installation),digest,identity))
                if cur.fetchone():
                    fail(409,"fcm_refresh_conflict")
            cur.execute("""DELETE FROM verifyd_school_call_refresh_grants WHERE expires_at<=now()
                OR ((installation=%s OR digest=%s) AND identity_id<>%s)
                OR (school=%s AND digest=%s AND installation<>%s)""",
                (str(installation),digest,identity,school,digest,str(installation)))
            # Explicitly opt in only for the Android Test School administrator pilot.
            # An older client or explicit non-opt-in cannot leave a recovery grant active.
            if body.background_refresh and not student and kind=="admin" and pilot:
                refresh = _refresh_credential(school, installation, identity, session_ref)
                cur.execute("""INSERT INTO verifyd_school_call_refresh_grants
                    (school,installation,identity_id,session_ref,secret_hash,digest,expires_at)
                    VALUES (%s,%s,%s,%s,%s,%s,now()+interval '30 days')
                    ON CONFLICT(school,installation) DO UPDATE SET identity_id=EXCLUDED.identity_id,
                    session_ref=EXCLUDED.session_ref,secret_hash=EXCLUDED.secret_hash,
                    digest=EXCLUDED.digest,expires_at=EXCLUDED.expires_at""",
                    (school,str(installation),identity,session_ref,_secret_hash(refresh),digest))
            else:
                cur.execute("DELETE FROM verifyd_school_call_refresh_grants WHERE school=%s AND installation=%s",
                            (school,str(installation)))
        if needs_recovery:
            # Remove only an exact obsolete row owned by this same session;
            # leave a newer token untouched. Recovery credentials cannot answer calls.
            cur.execute("""DELETE FROM verifyd_school_call_devices
                WHERE school=%s AND installation=%s AND transport='fcm'
                AND identity_id=%s AND session_ref=%s AND digest=%s""",
                (school,str(installation),identity,session_ref,digest))
            from fastapi.responses import JSONResponse
            logging.getLogger(__name__).warning(
                "safety_fcm_enrollment build=%s stage=recovery_bootstrapped",body.client_build)
            return JSONResponse({"registered":False,"recovery_required":True,
                "refresh_device":refresh,"token_digest":digest},headers={"Cache-Control":"no-store"})
        cur.execute("""DELETE FROM verifyd_school_call_devices
            WHERE transport=%s AND (digest=%s OR installation=%s) AND identity_id<>%s""",
            (body.transport,digest,str(installation),identity))
        cur.execute("""DELETE FROM verifyd_school_call_devices
            WHERE school=%s AND transport=%s AND digest=%s AND installation<>%s""",
            (school,body.transport,digest,str(installation)))
        cur.execute("""INSERT INTO verifyd_school_call_devices VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(school,installation,transport) DO UPDATE SET identity_id=EXCLUDED.identity_id,
            session_ref=EXCLUDED.session_ref,student=EXCLUDED.student,digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext,credential_hash=EXCLUDED.credential_hash""",
            (school,str(installation),body.transport,identity,session_ref,bool(student),digest,ciphertext,credential_hash))
    from fastapi.responses import JSONResponse
    result = {"registered": True, "call_device": credential}
    if refresh:
        result.update(refresh_device=refresh, token_digest=digest)
    if pilot and body.transport=="fcm":
        logging.getLogger(__name__).warning(
            "safety_fcm_enrollment build=%s stage=registered refresh_requested=%s refresh_granted=%s role=%s",
            body.client_build or "unreported",body.background_refresh,bool(refresh),kind)
    return JSONResponse(result,headers={"Cache-Control":"no-store"})


@router.delete("/schools/{school}/call-devices/{installation}")
def unregister(school: str, installation: UUID, identity: str = Depends(actor)):
    from database import get_db
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        cur.execute("DELETE FROM verifyd_school_call_devices WHERE school=%s AND installation=%s AND identity_id=%s",
                    (school,str(installation),identity))
        ensure_refresh_grants(cur)
        cur.execute("DELETE FROM verifyd_school_call_refresh_grants WHERE school=%s AND installation=%s AND identity_id=%s",
                    (school,str(installation),identity))
    return {"registered":False}


@router.delete("/schools/{school}/call-devices/{installation}/self", status_code=204)
def revoke_this_call_device(school: str, installation: UUID,
                            credential: Optional[str] = Header(None, alias="X-VeriFYD-Call-Device")):
    """Allow a signed-out install to drop only its exact previous registration."""
    from database import get_db
    from fastapi.responses import Response
    if not credential or len(credential) != 64:
        fail(401, "invalid_call_device")
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        ensure_refresh_grants(cur)
        # Do not delete a replacement account or refresh grant on the same phone.
        cur.execute("""WITH removed AS (
            DELETE FROM verifyd_school_call_devices
             WHERE school=%s AND installation=%s AND credential_hash=%s
             RETURNING school,installation,transport,identity_id,session_ref,digest
            )
            DELETE FROM verifyd_school_call_refresh_grants g USING removed d
             WHERE d.transport='fcm' AND g.school=d.school AND g.installation=d.installation
               AND g.identity_id=d.identity_id AND g.session_ref=d.session_ref AND g.digest=d.digest""",
                    (school, str(installation), _secret_hash(credential)))
    return Response(status_code=204,headers={"Cache-Control":"no-store"})


class BackgroundFcmRefresh(BaseModel, extra="forbid"):
    token: str = Field(min_length=32, max_length=4096, pattern=r"^[A-Za-z0-9_:.-]+$")
    previous_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.put("/schools/{school}/call-devices/{installation}/fcm-refresh")
def refresh_fcm(school: str, installation: UUID, body: BackgroundFcmRefresh,
                secret: Optional[str] = Header(None, alias="X-VeriFYD-FCM-Refresh")):
    from database import get_db
    from trust_voice_native_calls import _token_cipher
    from trust_voice_school_call_invites import authorized_call_role, test_call_school
    from fastapi.responses import JSONResponse
    if not test_call_school(school):
        fail(404,"not_found")
    if not secret or len(secret)!=64 or any(c not in "0123456789abcdef" for c in secret):
        fail(401,"invalid_fcm_refresh")
    digest = _secret_hash(body.token)
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        ensure_refresh_grants(cur)
        cur.execute("""SELECT g.* FROM verifyd_school_call_refresh_grants g
            WHERE g.school=%s AND g.installation=%s AND g.secret_hash=%s AND g.expires_at>now()
            AND EXISTS(SELECT 1 FROM verifyd_voice_sessions v WHERE v.identity_id=g.identity_id
                AND v.session_id=g.session_ref AND v.revoked_at IS NULL)""",
            (school,str(installation),_secret_hash(secret)))
        grant = cur.fetchone()
        if not grant:
            fail(401,"invalid_fcm_refresh")
        identity, session_ref = grant["identity_id"], grant["session_ref"]
        kind, _ = authorized_call_role(cur,school,identity)
        if kind!="admin":
            fail(403,"school_call_forbidden")
        # CAS prevents a delayed worker from replacing a newer foreground token.
        # Repeating the same successful token is idempotent after a lost response.
        if grant["digest"] not in (body.previous_digest,digest):
            fail(409,"fcm_refresh_stale")
        check_fcm_registration(cur,digest)
        cur.execute("""SELECT 1 FROM verifyd_school_call_devices WHERE transport='fcm'
            AND ((school=%s AND installation=%s AND (identity_id<>%s OR session_ref<>%s))
            OR (digest=%s AND (installation<>%s OR identity_id<>%s))) LIMIT 1""",
            (school,str(installation),identity,session_ref,digest,str(installation),identity))
        if cur.fetchone():
            fail(409,"fcm_refresh_conflict")
        cur.execute("""SELECT 1 FROM verifyd_school_call_refresh_grants
            WHERE digest=%s AND expires_at>now() AND (installation<>%s OR identity_id<>%s) LIMIT 1""",
            (digest,str(installation),identity))
        if cur.fetchone():
            fail(409,"fcm_refresh_conflict")
        credential = _call_credential(school,installation,"fcm",identity,session_ref,digest)
        ciphertext = _token_cipher().encrypt(body.token.encode()).decode()
        cur.execute("""INSERT INTO verifyd_school_call_devices
            (school,installation,transport,identity_id,session_ref,student,digest,ciphertext,credential_hash)
            VALUES (%s,%s,'fcm',%s,%s,false,%s,%s,%s)
            ON CONFLICT(school,installation,transport) DO UPDATE SET
            digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext,credential_hash=EXCLUDED.credential_hash""",
            (school,str(installation),identity,session_ref,digest,ciphertext,_secret_hash(credential)))
        cur.execute("""UPDATE verifyd_school_call_refresh_grants SET digest=%s
            WHERE school=%s AND installation=%s""",(digest,school,str(installation)))
    logging.getLogger(__name__).info("safety_fcm_refresh stage=registered changed=%s",grant["digest"]!=digest)
    return JSONResponse({"registered":True,"call_device":credential,"token_digest":digest},
                        headers={"Cache-Control":"no-store"})


def fcm_error_category(response):
    """Allowlisted provider codes only: never log response text, token or credentials."""
    allowed = {"UNREGISTERED", "SENDER_ID_MISMATCH", "INVALID_ARGUMENT",
               "QUOTA_EXCEEDED", "UNAVAILABLE", "INTERNAL", "THIRD_PARTY_AUTH_ERROR"}
    statuses = {"NOT_FOUND", "PERMISSION_DENIED", "UNAUTHENTICATED",
                "INVALID_ARGUMENT", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL"}
    try:
        error = response.json().get("error", {})
        for detail in error.get("details", []):
            if isinstance(detail, dict) and detail.get("@type") == "type.googleapis.com/google.firebase.fcm.v1.FcmError":
                code = detail.get("errorCode")
                if isinstance(code, str) and code in allowed:
                    return code
        status = error.get("status")
        if isinstance(status, str) and status in statuses:
            return status
    except (ValueError, AttributeError, TypeError):
        pass
    return "UNKNOWN"


def _fcm_unregistered(response):
    # HTTP 404 alone can indicate a project or endpoint error. Revoke only
    # explicit FCM UNREGISTERED, never quota/auth/transient/ambiguous errors.
    if response.status_code != 404:
        return False
    try:
        details = response.json().get("error", {}).get("details", [])
        return any(isinstance(d, dict) and
                   d.get("@type") == "type.googleapis.com/google.firebase.fcm.v1.FcmError" and
                   d.get("errorCode") == "UNREGISTERED" for d in details)
    except (ValueError, AttributeError, TypeError):
        return False


def _remove_unregistered_fcm(school, device):
    from database import get_db
    # Match exact installation, token digest, credential and session snapshot.
    # A new registration or rotated token must survive a delayed response.
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        ensure_invalid_fcm(cur)
        cur.execute("""DELETE FROM verifyd_school_call_devices
            WHERE school=%s AND installation=%s AND transport='fcm'
            AND identity_id=%s AND session_ref=%s AND digest=%s AND credential_hash=%s""",
            (school, str(device["installation"]), device["identity_id"],
             device["session_ref"], device["digest"], device["credential_hash"]))
        removed = cur.rowcount == 1
        if removed:
            cur.execute("DELETE FROM verifyd_school_call_invalid_fcm WHERE expires_at<=now()")
            cur.execute("""INSERT INTO verifyd_school_call_invalid_fcm(digest,expires_at)
                VALUES (%s,now()+interval '7 days') ON CONFLICT(digest) DO UPDATE
                SET expires_at=EXCLUDED.expires_at""", (device["digest"],))
        return removed


def deliver(school, call_id):
    log = logging.getLogger(__name__)
    log.info("safety_call_trace call_id=%s stage=delivery_started", str(call_id))
    try:
        return _deliver(school, call_id)
    except Exception as exc:
        log.warning("safety_call_trace call_id=%s stage=delivery_failed_before_completion error_type=%s",
                    str(call_id), type(exc).__name__)
        raise


def _deliver(school, call_id):
    from database import get_db
    from trust_voice_native_calls import _provider_token, _token_cipher
    from trust_voice_android_calls import _access_token
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        cur.execute("""SELECT * FROM verifyd_school_call_invites WHERE school_id=%s AND id=%s
            AND state='ringing' AND expires_at>now()""",(school,str(call_id)))
        call = cur.fetchone()
        if not call:
            logging.getLogger(__name__).info(
                "safety_call_trace call_id=%s stage=delivery_skipped_not_ringing_or_expired", str(call_id))
            return
        if call.get("family_revision") is not None:
            from trust_voice_family_line import verify
            verify(cur, school, call)
        else:
            check_participants(cur, school, call["caller"], call["recipient"], call["response_room_id"])
        cur.execute("""SELECT d.* FROM verifyd_school_call_devices d WHERE school=%s AND identity_id=%s AND
            ((NOT student AND EXISTS(SELECT 1 FROM verifyd_voice_sessions v WHERE v.identity_id=d.identity_id
                AND v.session_id=d.session_ref AND v.revoked_at IS NULL))
            OR (student AND EXISTS(SELECT 1 FROM verifyd_safety_student_device_sessions s WHERE s.school_id=d.school
                AND s.student_id=d.identity_id AND s.session_hash=d.session_ref AND s.revoked_at IS NULL AND s.expires_at>now())))""",
            (school,call["recipient"]))
        devices = cur.fetchall()
    logging.getLogger(__name__).info("safety_call_trace call_id=%s stage=eligible_native_devices count=%d", str(call_id), len(devices))
    expires = int(call["expires_at"].timestamp())
    data = {"type":"school_call","school":school,"call_id":str(call_id),"media":call["media"],"expires_at":str(expires)}
    with httpx.Client(http2=True,timeout=3) as client:
        for device in devices:
            ttl = expires - int(datetime.now(timezone.utc).timestamp())
            if ttl <= 0:
                logging.getLogger(__name__).info(
                    "safety_call_trace call_id=%s stage=delivery_stopped_expired", str(call_id))
                return
            try:
                if device["student"]:
                    from trust_voice_school_student_device import _session_by_digest
                    ctx = _session_by_digest(device["session_ref"])
                    if ctx["school_id"] != school or ctx["student_id"] != call["recipient"]:
                        continue
                token = _token_cipher().decrypt(device["ciphertext"].encode()).decode()
                if device["transport"] == "fcm":
                    project = os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]
                    timed = delivery_timing.timed_data(data,"S")
                    response = client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                        headers={"Authorization":"Bearer "+_access_token()},
                        json={"message":{"token":token,"android":{"priority":"HIGH","ttl":f"{ttl}s","restricted_package_name":"com.verifyd.safety"},"data":timed}})
                    delivery_timing.provider_result(timed,response.status_code)
                else:
                    host = "api.sandbox.push.apple.com" if device["transport"]=="voip-sandbox" else "api.push.apple.com"
                    response = client.post(f"https://{host}/3/device/{token}",
                        headers={"authorization":"bearer "+_provider_token(),"apns-push-type":"voip",
                                 "apns-topic":"com.verifyd.safety.voip","apns-priority":"10","apns-expiration":"0"},
                        json={"aps":{},**data})
                if response.is_success:
                    logging.getLogger(__name__).info("safety_call_trace call_id=%s transport=%s provider_accepted=true",
                        str(call_id), device["transport"])
                else:
                    logging.getLogger(__name__).warning("safety_call_trace call_id=%s transport=%s provider_accepted=false status=%s", str(call_id), device["transport"], response.status_code)
                    if device["transport"] == "fcm":
                        logging.getLogger(__name__).warning(
                            "safety_call_trace call_id=%s stage=fcm_rejected category=%s",
                            str(call_id), fcm_error_category(response))
                        if _fcm_unregistered(response):
                            removed = _remove_unregistered_fcm(school, device)
                            logging.getLogger(__name__).info(
                                "safety_call_trace call_id=%s stage=unregistered_fcm_cleanup removed=%s",
                                str(call_id), removed)
            except Exception as exc:
                logging.getLogger(__name__).warning("safety_call_trace call_id=%s transport=%s provider_error=%s", str(call_id), device["transport"], type(exc).__name__)

class NativeCallReceipt(BaseModel, extra="forbid"):
    stage: Literal["fcm_received_high", "fcm_received_normal", "telecom_submitted",
                   "telecom_denied", "telecom_busy", "telecom_failed",
                   "notifications_disabled", "notification_posted_fullscreen",
                   "notification_posted_standard", "fallback_posted", "notification_failed"]


@router.post("/schools/{school}/native-call-receipts/{call_id}")
def native_call_receipt(school: str, call_id: UUID, body: NativeCallReceipt,
                        credential: Optional[str] = Header(None, alias="X-VeriFYD-Call-Device")):
    # Pilot diagnostics only. The native credential must still belong to
    # the current recipient and a current authorized school session.
    from trust_voice_school_call_invites import test_call_school
    from database import get_db
    if not test_call_school(school):
        fail(404, "not_found")
    identity = device_identity(school, credential)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT * FROM verifyd_school_call_invites
            WHERE school_id=%s AND id=%s AND recipient=%s
            AND expires_at>clock_timestamp()-interval '2 minutes'""",
            (school, str(call_id), identity))
        row = cur.fetchone()
        if not row:
            fail(404, "not_found")
        if row.get("family_revision") is not None:
            from trust_voice_family_line import verify
            verify(cur, school, row)
        else:
            check_participants(cur, school, row["caller"], identity, row["response_room_id"])
        # No token, credential, name, handle, or device identifier is retained.
        # A bounded per-call stage record is idempotent across Render instances.
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_school_call_native_receipts (
            call_id UUID NOT NULL, stage TEXT NOT NULL, received_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
            PRIMARY KEY(call_id,stage))""")
        cur.execute("""INSERT INTO verifyd_school_call_native_receipts(call_id,stage)
            VALUES (%s,%s) ON CONFLICT DO NOTHING""",(str(call_id),body.stage))
        created = cur.rowcount == 1
        cur.execute("""DELETE FROM verifyd_school_call_native_receipts
            WHERE received_at<clock_timestamp()-interval '7 days'""")
    if created:
        logging.getLogger(__name__).warning("safety_call_trace call_id=%s stage=native_%s",
                                            str(call_id), body.stage)
    return {"ok": True}


def device_identity(school, credential):
    from database import get_db
    if not credential or len(credential) != 64:
        fail(401, "invalid_call_device")
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        cur.execute("""SELECT d.identity_id,d.student,d.session_ref FROM verifyd_school_call_devices d
            WHERE d.school=%s AND d.credential_hash=%s AND
            ((NOT student AND EXISTS(SELECT 1 FROM verifyd_voice_sessions v WHERE v.identity_id=d.identity_id
                AND v.session_id=d.session_ref AND v.revoked_at IS NULL))
            OR (student AND EXISTS(SELECT 1 FROM verifyd_safety_student_device_sessions s WHERE s.school_id=d.school
                AND s.student_id=d.identity_id AND s.session_hash=d.session_ref AND s.revoked_at IS NULL AND s.expires_at>now())))""",
            (school,hashlib.sha256(credential.encode()).hexdigest()))
        row = cur.fetchone()
        if not row:
            fail(401, "invalid_call_device")
    if row["student"]:
        from trust_voice_school_student_device import _session_by_digest
        session = _session_by_digest(row["session_ref"])
        if session["school_id"] != school or session["student_id"] != row["identity_id"]:
            fail(401,"invalid_call_device")
    return str(row["identity_id"])

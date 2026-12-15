"""Device registrations for Safety conversations. Ordinary school alerts use a different registry."""
import hashlib
import hmac
import logging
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


@router.put("/schools/{school}/call-devices/{installation}")
def enroll(school: str, installation: UUID, body: CallDevice, identity: str = Depends(actor),
           authorization: Optional[str] = Header(None),
           student: Optional[str] = Header(None, alias="X-VeriFYD-Safety-Session")):
    from database import get_db
    from trust_voice_native_calls import _auth, _token_cipher
    from trust_voice_school_student_device import _digest
    from trust_voice_school_call_invites import authorized_call_role
    session_ref = _digest(student) if student else _auth(authorization, require_pilot=False)[1]["session_id"]
    digest = hashlib.sha256(body.token.encode()).hexdigest()
    ciphertext = _token_cipher().encrypt(body.token.encode()).decode()
    message = "\x00".join((school, str(installation), body.transport, identity, str(session_ref), digest))
    key = os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"].encode()
    credential = hmac.new(key, b"safety-call-device-v1\0" + message.encode(), hashlib.sha256).hexdigest()
    credential_hash = hashlib.sha256(credential.encode()).hexdigest()
    with get_db() as conn:
        cur = conn.cursor()
        authorized_call_role(cur, school, identity)
        ensure_devices(cur)
        if body.transport == "fcm":
            check_fcm_registration(cur, digest)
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
    return JSONResponse({"registered": True, "call_device": credential},headers={"Cache-Control":"no-store"})


@router.delete("/schools/{school}/call-devices/{installation}")
def unregister(school: str, installation: UUID, identity: str = Depends(actor)):
    from database import get_db
    with get_db() as conn:
        cur = conn.cursor()
        ensure_devices(cur)
        cur.execute("DELETE FROM verifyd_school_call_devices WHERE school=%s AND installation=%s AND identity_id=%s",
                    (school,str(installation),identity))
    return {"registered":False}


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
                    response = client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                        headers={"Authorization":"Bearer "+_access_token()},
                        json={"message":{"token":token,"android":{"priority":"HIGH","ttl":f"{ttl}s","restricted_package_name":"com.verifyd.safety"},"data":data}})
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
        cur.execute("""SELECT caller,recipient,response_room_id FROM verifyd_school_call_invites
            WHERE school_id=%s AND id=%s AND recipient=%s
            AND expires_at>clock_timestamp()-interval '2 minutes'""",
            (school, str(call_id), identity))
        row = cur.fetchone()
        if not row:
            fail(404, "not_found")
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

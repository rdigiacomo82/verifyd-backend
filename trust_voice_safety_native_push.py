"""Remote alert notifications for com.verifyd.safety, isolated from VoIP tokens."""
import hashlib
import logging
import os
import re
import time
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from database import get_db
from safety_notification_policy import native_payloads

router = APIRouter(prefix="/safety-native")
log = logging.getLogger(__name__)


class Registration(BaseModel):
    installation: UUID
    transport: Literal["apns-production", "apns-sandbox", "fcm"]
    token: str = Field(min_length=32, max_length=4096)


def enabled():
    return os.getenv("VERIFYD_SAFETY_NATIVE_PUSH_ENABLED", "").lower() == "true"


def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_native_devices (
        installation UUID NOT NULL, transport TEXT NOT NULL, identity_id TEXT NOT NULL,
        session_id TEXT NOT NULL, digest TEXT NOT NULL, ciphertext TEXT NOT NULL,
        PRIMARY KEY(installation,transport), UNIQUE(transport,digest))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_native_identity
                   ON verifyd_safety_native_devices(identity_id)""")


@router.put("/devices")
def register(body: Registration, authorization: Optional[str] = Header(None)):
    if not enabled():
        raise HTTPException(503, "Safety push enrollment unavailable")
    from trust_voice_native_calls import _auth, _token_cipher
    identity, session = _auth(authorization, require_pilot=False)
    token = body.token
    if body.transport.startswith("apns"):
        if not re.fullmatch(r"(?:[0-9a-fA-F]{2}){16,128}", token):
            raise HTTPException(422, "Invalid APNs token")
        token = token.lower()
    elif not re.fullmatch(r"[A-Za-z0-9_:.-]+", token):
        raise HTTPException(422, "Invalid Firebase token")
    digest = hashlib.sha256(token.encode()).hexdigest()
    ciphertext = _token_cipher().encrypt(token.encode()).decode()
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (str(identity["id"]),))
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("safety-token:"+digest,))
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_native_devices d
            JOIN verifyd_voice_sessions s USING (session_id,identity_id)
            WHERE d.identity_id=%s AND s.revoked_at IS NULL AND installation<>%s
            AND digest<>%s""", (identity["id"], str(body.installation), digest))
        if cur.fetchone()["n"] >= 8:
            raise HTTPException(409, "Device limit reached")
        cur.execute("DELETE FROM verifyd_safety_native_devices WHERE digest=%s AND transport=%s AND installation<>%s",
                    (digest, body.transport, str(body.installation)))
        cur.execute("""INSERT INTO verifyd_safety_native_devices
            (installation,transport,identity_id,session_id,digest,ciphertext)
            VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(installation,transport) DO UPDATE SET
            identity_id=EXCLUDED.identity_id,session_id=EXCLUDED.session_id,
            digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext""",
                    (str(body.installation), body.transport, identity["id"], session["session_id"], digest, ciphertext))
    return {"registered": True}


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


def deliver(identity_id, category, tag, ttl, *, apns_only=False):
    if not enabled():
        return 0, 0
    accepted = attempted = 0
    try:
        import httpx
        from trust_voice_native_calls import _provider_token, _token_cipher
        from trust_voice_android_calls import _access_token, _fcm_error_code
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('verifyd_safety_native_devices') AS devices")
            if not cur.fetchone()["devices"]:
                return 0, 0
            cur.execute("""SELECT d.* FROM verifyd_safety_native_devices d
                JOIN verifyd_voice_sessions s USING (session_id,identity_id)
                WHERE d.identity_id=%s AND s.revoked_at IS NULL LIMIT 8""", (identity_id,))
            devices = [d for d in cur.fetchall() if not apns_only or d["transport"].startswith("apns-")]
        ttl = max(0, min(int(ttl), 86400))
        expires = int(time.time()) + ttl
        apns, android = native_payloads(category, tag, ttl, expires)
        with httpx.Client(http2=True, timeout=3) as client:
            for device in devices:
                attempted += 1
                try:
                    token = _token_cipher().decrypt(device["ciphertext"].encode()).decode()
                    if device["transport"] == "fcm":
                        project = os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]
                        response = client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                            headers={"Authorization": "Bearer " + _access_token()},
                            json={"message": {"token": token, "android": android}})
                        invalid = _fcm_error_code(response) == "UNREGISTERED" if not response.is_success else False
                    else:
                        host = "api.sandbox.push.apple.com" if device["transport"] == "apns-sandbox" else "api.push.apple.com"
                        response = client.post(f"https://{host}/3/device/{token}",
                            headers={"authorization": "bearer " + _provider_token(), "apns-push-type": "alert",
                                     "apns-topic": "com.verifyd.safety", "apns-expiration": str(expires),
                                     "apns-collapse-id": android["data"]["key"]}, json=apns)
                        invalid = response.status_code == 410
                    accepted += int(response.is_success)
                    if invalid:
                        with get_db() as conn:
                            conn.cursor().execute("""DELETE FROM verifyd_safety_native_devices WHERE installation=%s
                                AND transport=%s AND ciphertext=%s""",
                                (device["installation"], device["transport"], device["ciphertext"]))
                except Exception as exc:
                    log.warning("Safety native delivery failed (%s)", type(exc).__name__)
    except Exception as exc:
        log.warning("Safety native dispatch unavailable (%s)", type(exc).__name__)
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
    return {"registered": False}

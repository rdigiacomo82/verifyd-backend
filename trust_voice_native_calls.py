"""Session-bound iOS VoIP registration and bounded APNs delivery.

Disabled until an explicit pilot allowlist and APNs signing settings exist.
APNs acceptance is not evidence of ringing or media connection.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal, Optional
from uuid import UUID

import httpx
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from fastapi import APIRouter, Header, HTTPException, WebSocket
from pydantic import BaseModel, Field

from database import get_db
from native_call_contract import apns_voip_payload, build_invite

router = APIRouter(prefix="/trust-voice", tags=["Native Calls"])
log = logging.getLogger("verifyd.native_calls")
BUNDLE_ID = "com.verifyd.videoauth"
_schema_ready = False
_schema_lock = threading.Lock()
_jwt_lock = threading.Lock()
_jwt_cache: tuple | None = None


class DeviceRegistration(BaseModel):
    installation_id: UUID
    token: str = Field(min_length=64, max_length=512, pattern=r"^[0-9a-f]+$")
    environment: Literal["sandbox", "production"]
    bundle_id: str = Field(min_length=3, max_length=255,
                           pattern=r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
    alert_token: Optional[str] = Field(default=None, min_length=32, max_length=512, pattern=r"^(?:[0-9a-f]{2})+$")
    critical_alerts_allowed: bool = False
    opted_in: Literal[True]
    resume_credential: Optional[str] = Field(default=None, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


def enabled() -> bool:
    return os.getenv("VERIFYD_NATIVE_CALLS_ENABLED", "0").lower().strip() in {"1", "true", "on", "yes"}


def allowed_bundle_ids() -> set[str]:
    # Keep the existing app as the default. Additional store apps require an
    # explicit server setting; never accept a client-supplied APNs topic.
    return {value.strip() for value in
            os.getenv("VERIFYD_NATIVE_CALLS_ALLOWED_BUNDLE_IDS", BUNDLE_ID).split(",")
            if re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", value.strip())}


def pilot_allowed(identity: dict) -> bool:
    """Explicit pilot or, once enabled, all signed-in iOS VoIP opt-ins.

    APNs device delivery additionally requires a registered token bound to an
    unrevoked session, a permitted signed bundle ID and APNs credentials.
    """
    if not enabled():
        return False
    handle = str(identity.get("handle_lower") or identity.get("handle") or "").strip().lower().lstrip("@")
    if not handle:
        return False
    if os.getenv("VERIFYD_NATIVE_CALLS_ALL_OPTED_IN_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    handles = {h.strip().lower().lstrip("@") for h in
               os.getenv("VERIFYD_NATIVE_CALLS_PILOT_HANDLES", "").split(",") if h.strip()}
    return handle in handles


def _require_enabled() -> None:
    from trust_voice_signaling import _require_enabled as signaling_required
    signaling_required()
    if not enabled():
        raise HTTPException(404, detail={"error": "not_found"})


def _auth(authorization: Optional[str], *, require_pilot: bool = True) -> tuple[dict, dict]:
    from trust_voice_signaling import _identity_by_id, _token_from_authorization, _verify_token
    payload = _verify_token(_token_from_authorization(authorization))
    if not payload.get("session_id"):
        raise HTTPException(401, detail={"error": "persistent_session_required"})
    identity = _identity_by_id(str(payload.get("identity_id") or ""))
    if not identity:
        raise HTTPException(401, detail={"error": "invalid_session"})
    if require_pilot and not pilot_allowed(identity):
        raise HTTPException(403, detail={"error": "native_call_pilot_required"})
    return identity, payload


def ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    from trust_voice_signaling import ensure_persistent_session_schema
    ensure_persistent_session_schema()
    with _schema_lock:
        if _schema_ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_native_call_devices (
                installation_id TEXT NOT NULL,
                environment TEXT NOT NULL CHECK(environment IN ('sandbox','production')),
                bundle_id TEXT NOT NULL,
                identity_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                token_hash TEXT NOT NULL,
                token_ciphertext TEXT NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL,
                disabled_at DOUBLE PRECISION,
                PRIMARY KEY(installation_id, environment, bundle_id),
                UNIQUE(token_hash, environment, bundle_id)
            )""")
            cur.execute("""ALTER TABLE verifyd_native_call_devices
                ADD COLUMN IF NOT EXISTS alert_token_cipher TEXT,
                ADD COLUMN IF NOT EXISTS alert_token_hash TEXT,
                ADD COLUMN IF NOT EXISTS critical_allowed BOOLEAN NOT NULL DEFAULT FALSE""")
            cur.execute("""ALTER TABLE verifyd_native_call_devices
                ADD COLUMN IF NOT EXISTS resume_credential_hash TEXT""")
            cur.execute("""CREATE INDEX IF NOT EXISTS native_resume_credential_owner
                ON verifyd_native_call_devices(identity_id,session_id,resume_credential_hash)
                WHERE resume_credential_hash IS NOT NULL""")
            cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS native_alert_token_owner
                ON verifyd_native_call_devices(environment,bundle_id,alert_token_hash)
                WHERE alert_token_hash IS NOT NULL""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_native_call_identity
                ON verifyd_native_call_devices(identity_id, disabled_at)""")
        _schema_ready = True


@router.post("/native-call-devices")
def register_device(body: DeviceRegistration, authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    identity, session = _auth(authorization)
    from trust_voice_call_resume import native_enabled
    # Candidate clients may be installed before server activation. Preserve
    # ordinary VoIP registration while scoped recovery is off.
    if body.resume_credential and body.bundle_id != "com.verifyd.circle":
        raise HTTPException(422, detail={"error": "native_resume_unavailable"})
    scoped_credential = bool(body.resume_credential and native_enabled("ios"))
    if body.bundle_id not in allowed_bundle_ids():
        raise HTTPException(422, detail={"error": "unsupported_bundle_id"})
    if len(body.token) % 2:
        raise HTTPException(422, detail={"error": "invalid_token"})
    if body.alert_token and (body.bundle_id != "com.verifyd.circle" or body.alert_token == body.token):
        raise HTTPException(422, detail={"error": "invalid_alert_registration"})
    cipher = _token_cipher()
    token_hash = hashlib.sha256(body.token.encode()).hexdigest()
    encrypted = cipher.encrypt(body.token.encode()).decode()
    ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        # Serialize registrations for this account to enforce the device cap.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (str(identity["id"]),))
        cur.execute("""SELECT COUNT(*) AS n FROM verifyd_native_call_devices d
            JOIN verifyd_voice_sessions s ON s.session_id=d.session_id
                AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
            WHERE d.identity_id=%s AND d.disabled_at IS NULL
              AND d.installation_id<>%s""", (str(identity["id"]), str(body.installation_id)))
        if int(cur.fetchone()["n"]) >= 8:
            raise HTTPException(409, detail={"error": "native_device_limit"})
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("native-token:" + token_hash,))
        # Rotation/account switching: a token has exactly one current owner.
        cur.execute("""DELETE FROM verifyd_native_call_devices
            WHERE token_hash=%s AND environment=%s AND bundle_id=%s
              AND installation_id<>%s""",
                    (token_hash, body.environment, body.bundle_id, str(body.installation_id)))
        cur.execute("""INSERT INTO verifyd_native_call_devices
            (installation_id,environment,bundle_id,identity_id,session_id,token_hash,token_ciphertext,updated_at,disabled_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL)
            ON CONFLICT(installation_id,environment,bundle_id) DO UPDATE SET
                identity_id=EXCLUDED.identity_id, session_id=EXCLUDED.session_id,
                token_hash=EXCLUDED.token_hash, token_ciphertext=EXCLUDED.token_ciphertext,
                updated_at=EXCLUDED.updated_at, disabled_at=NULL,
                resume_credential_hash=NULL""",
                    (str(body.installation_id), body.environment, body.bundle_id,
                     str(identity["id"]), session["session_id"], token_hash, encrypted, time.time()))
        digest = hashlib.sha256(body.alert_token.encode()).hexdigest() if body.alert_token else None
        if digest:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("circle-alert:" + digest,))
            cur.execute("""UPDATE verifyd_native_call_devices SET alert_token_hash=NULL, alert_token_cipher=NULL,
                critical_allowed=FALSE WHERE bundle_id=%s AND environment=%s AND alert_token_hash=%s
                AND installation_id<>%s""", (body.bundle_id, body.environment, digest, str(body.installation_id)))
        cur.execute("""UPDATE verifyd_native_call_devices SET alert_token_hash=%s, alert_token_cipher=%s,
            critical_allowed=%s WHERE installation_id=%s AND environment=%s AND bundle_id=%s""",
            (digest, cipher.encrypt(body.alert_token.encode()).decode() if digest else None,
             bool(digest and body.critical_alerts_allowed), str(body.installation_id), body.environment, body.bundle_id))
        if scoped_credential:
            credential_hash = hashlib.sha256(body.resume_credential.encode("ascii")).hexdigest()
            cur.execute("""UPDATE verifyd_native_call_devices SET resume_credential_hash=%s
                WHERE installation_id=%s AND environment=%s AND bundle_id=%s AND identity_id=%s AND session_id=%s""",
                (credential_hash,str(body.installation_id),body.environment,body.bundle_id,str(identity["id"]),session["session_id"]))
    result = {"ok": True, "installation_id": str(body.installation_id)}
    if body.resume_credential:
        result["native_resume_registered"] = scoped_credential
    return result


@router.delete("/native-call-devices/{installation_id}")
def unregister_device(installation_id: UUID, authorization: Optional[str] = Header(default=None)):
    # Opt-out must remain possible even if pilot delivery has been switched off.
    identity, session = _auth(authorization, require_pilot=False)
    ensure_schema()
    with get_db() as conn:
        conn.cursor().execute("""DELETE FROM verifyd_native_call_devices
            WHERE installation_id=%s AND identity_id=%s AND session_id=%s""",
                              (str(installation_id), str(identity["id"]), session["session_id"]))
    return {"ok": True}


def active_devices(identity_id: str) -> list[dict]:
    ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT d.* FROM verifyd_native_call_devices d
            JOIN verifyd_voice_sessions s ON s.session_id=d.session_id
              AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
            WHERE d.identity_id=%s AND d.disabled_at IS NULL
            ORDER BY d.updated_at DESC LIMIT 8""", (identity_id,))
        rows = [dict(row) for row in cur.fetchall()]
    cipher = _token_cipher()
    devices = []
    for row in rows:
        if row["bundle_id"] not in allowed_bundle_ids():
            continue
        try:
            row["token"] = cipher.decrypt(row["token_ciphertext"].encode()).decode()
            devices.append(row)
        except (InvalidToken, UnicodeError):
            log.warning("Native device token decryption unavailable")
    return devices


def _token_cipher() -> Fernet:
    try:
        return Fernet(os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"].encode())
    except (KeyError, ValueError):
        raise HTTPException(503, detail={"error": "native_device_encryption_not_configured"}) from None


def configured() -> bool:
    return bool(re.fullmatch(r"[A-Z0-9]{10}", os.getenv("VERIFYD_APNS_TEAM_ID", ""))
                and re.fullmatch(r"[A-Z0-9]{10}", os.getenv("VERIFYD_APNS_KEY_ID", ""))
                and os.getenv("VERIFYD_APNS_PRIVATE_KEY_FILE")
                and os.getenv("VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"))


def reachable(identity: dict) -> bool:
    if not pilot_allowed(identity) or not configured():
        return False
    try:
        return bool(active_devices(str(identity["id"])))
    except Exception:
        log.warning("Native call device lookup unavailable")
        return False


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _load_apns_key(raw: bytes):
    """Accept Apple PEM, escaped PEM or a single base64 wrapping of the PEM."""
    data = raw.removeprefix(b"\xef\xbb\xbf").strip()
    if not data.startswith(b"-----BEGIN "):
        data = base64.b64decode(b"".join(data.split()), validate=True).strip()
    data = data.replace(b"\\r\\n", b"\n").replace(b"\\n", b"\n")
    if not data.startswith(b"-----BEGIN "):
        raise ValueError("Expected APNs PEM")
    key = serialization.load_pem_private_key(data, password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("APNs requires a P-256 signing key")
    return key


def apns_rejection_reason(response):
    """Never record the raw response, request URL, device token or credentials."""
    try:
        value = response.json().get("reason")
    except (TypeError, AttributeError, ValueError):
        return "Unknown"
    allowed = (
        "BadDeviceToken", "DeviceTokenNotForTopic", "TopicDisallowed",
        "BadTopic", "BadPriority", "BadExpirationDate", "BadCollapseId",
        "BadPushType", "MissingDeviceToken", "MissingTopic", "Forbidden",
        "BadCertificate", "BadCertificateEnvironment", "ExpiredProviderToken",
        "InvalidProviderToken", "MissingProviderToken", "BadEnvironmentKeyInToken",
        "UnrelatedKeyIdInToken", "TooManyProviderTokenUpdates", "Unregistered",
        "PayloadEmpty", "PayloadTooLarge", "TooManyRequests", "Shutdown",
        "ServiceUnavailable", "InternalServerError", "BadPath", "InvalidPushType",
    )
    return value if isinstance(value, str) and value in allowed else "Unknown"


def _provider_token() -> str:
    # Reuse JWTs for 45 minutes; APNs rejects overly frequent token updates.
    # A changed key file/key ID/team immediately invalidates the cache.
    global _jwt_cache
    path = Path(os.environ["VERIFYD_APNS_PRIVATE_KEY_FILE"])
    version = (str(path), path.stat().st_mtime_ns, os.environ["VERIFYD_APNS_KEY_ID"],
               os.environ["VERIFYD_APNS_TEAM_ID"])
    with _jwt_lock:
        now = time.time()
        if _jwt_cache and _jwt_cache[0] == version and 0 <= now - _jwt_cache[1] < 2700:
            return _jwt_cache[2]
        key = _load_apns_key(path.read_bytes())
        header = _b64(json.dumps({"alg": "ES256", "kid": version[2]}, separators=(",", ":")).encode())
        claims = _b64(json.dumps({"iss": version[3], "iat": int(now)}, separators=(",", ":")).encode())
        signing_input = f"{header}.{claims}"
        r, s = decode_dss_signature(key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256())))
        token = signing_input + "." + _b64(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        _jwt_cache = (version, now, token)
        return token


def _disable_invalid_token(device: dict) -> None:
    with get_db() as conn:
        conn.cursor().execute("""UPDATE verifyd_native_call_devices SET disabled_at=%s
            WHERE installation_id=%s AND environment=%s AND bundle_id=%s
              AND token_hash=%s AND updated_at=%s""",
                              (time.time(), device["installation_id"], device["environment"],
                               device["bundle_id"], device["token_hash"], device["updated_at"]))


async def dispatch_invite(identity: dict, call: dict, is_current) -> bool:
    """Only real ringing calls; no retries and no refresh of the original expiry."""
    if call.get("app_scope", "circle") != "circle":
        return False
    if not pilot_allowed(identity) or not configured():
        return False
    try:
        invite = build_invite(call["call_id"], call["call_type"], call["created_at"])
        devices = await asyncio.to_thread(active_devices, str(identity["id"]))
        if not devices or not await is_current():
            return False
        jwt = await asyncio.to_thread(_provider_token)
        async with httpx.AsyncClient(http2=True, timeout=2.0, follow_redirects=False) as client:
            async def send(device):
                if device["bundle_id"] not in allowed_bundle_ids():
                    return False
                # Reconcile revoked/rotated devices immediately before dispatch.
                current = await asyncio.to_thread(active_devices, str(identity["id"]))
                if device not in current or not await is_current() or time.time() >= invite.expires_at:
                    return False
                host = ("api.sandbox.push.apple.com" if device["environment"] == "sandbox"
                        else "api.push.apple.com")
                try:
                    response = await client.post(f"https://{host}/3/device/{device['token']}",
                        headers={"authorization": f"bearer {jwt}",
                                 "apns-topic": device["bundle_id"] + ".voip", "apns-push-type": "voip",
                                 "apns-priority": "10", "apns-expiration": str(invite.expires_at)},
                        json=apns_voip_payload(invite))
                    if response.status_code == 200:
                        return True
                    try:
                        reason = response.json().get("reason")
                    except (ValueError, AttributeError):
                        reason = None
                    if response.status_code == 410 or (response.status_code == 400 and reason == "BadDeviceToken"):
                        await asyncio.to_thread(_disable_invalid_token, device)
                    log.warning("APNs native call rejected status=%d reason=%s environment=%s", response.status_code, apns_rejection_reason(response), device["environment"])
                except httpx.HTTPError:
                    # HTTP exceptions include request URLs containing tokens; do not log them.
                    log.warning("APNs native call request unavailable")
                return False
            results = await asyncio.wait_for(asyncio.gather(*(send(d) for d in devices)), timeout=4.0)
            return any(results)
    except Exception:
        log.warning("Native call dispatch unavailable")
        return False


@router.get("/native-calls/{call_id}")
async def call_status(call_id: str, authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    identity, _ = await asyncio.to_thread(_auth, authorization)
    from trust_voice_signaling import native_call_snapshot
    snapshot = await native_call_snapshot(call_id, str(identity["id"]))
    from trust_voice_call_resume import native_enabled
    from trust_voice_signaling import _shared_state_enabled, _get_call_state
    if native_enabled("ios") and _shared_state_enabled() and snapshot["is_callee"] and snapshot["state"]=="ringing":
        record=await _get_call_state(call_id)
        snapshot["native_resume_available"]=bool(record.get("resume_caller_offer") and record.get("state")=="ringing")
    return snapshot


@router.post("/native-calls/{call_id}/{action}")
async def call_action(call_id: str, action: Literal["answer", "decline", "end"],
                      authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    identity, _ = await asyncio.to_thread(_auth, authorization)
    from trust_voice_signaling import apply_call_action
    return await apply_call_action(call_id, str(identity["id"]), "call_" + action, app_scope="circle")


def _resume_device(identity_id,session_id,credential_hash):
    """Exact session-bound, registered Circle installation; no client selector."""
    ensure_schema()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT d.installation_id FROM verifyd_native_call_devices d
            JOIN verifyd_voice_sessions s ON s.session_id=d.session_id AND s.identity_id=d.identity_id
              AND s.revoked_at IS NULL WHERE d.identity_id=%s AND d.session_id=%s
              AND d.resume_credential_hash=%s AND d.disabled_at IS NULL AND d.bundle_id=%s
              LIMIT 2""",(identity_id,session_id,credential_hash,"com.verifyd.circle"))
        rows=cur.fetchall()
    return len(rows)==1

def device_resume_context(authorization,credential,connection_id):
    _require_enabled()
    from trust_voice_call_resume import native_enabled
    if not native_enabled("ios") or "com.verifyd.circle" not in allowed_bundle_ids():
        raise HTTPException(404,detail={"error":"not_found"})
    identity,session=_auth(authorization)
    if session.get("purpose")!="trust_voice_session" or not isinstance(credential,str) or not re.fullmatch(r"[0-9a-f]{64}",credential):
        raise HTTPException(401,detail={"error":"invalid_native_device"})
    digest=hashlib.sha256(credential.encode("ascii")).hexdigest()
    if not _resume_device(str(identity["id"]),str(session["session_id"]),digest):
        raise HTTPException(401,detail={"error":"invalid_native_device"})
    return dict(identity_id=str(identity["id"]),session_id=str(session["session_id"]),device_binding=digest,connection_id=connection_id)

def resume_binding_current(leg):
    from trust_voice_signaling import _identity_by_id
    try:
        _require_enabled()
        identity=_identity_by_id(leg["identity_id"])
        return bool(identity and pilot_allowed(identity) and "com.verifyd.circle" in allowed_bundle_ids()
                    and _resume_device(leg["identity_id"],leg["session_id"],leg["ios_device_binding"]))
    except HTTPException:
        return False

@router.websocket("/native-calls/{call_id}/resume-media")
async def ios_resume_media(websocket: WebSocket,call_id: str):
    from trust_voice_android_calls import scoped_native_resume_media
    await scoped_native_resume_media(websocket,call_id,"ios")

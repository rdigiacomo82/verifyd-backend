"""Default-off authenticated Android enrollment challenge.

The web session remains in the browser. Only an expiring challenge goes over
an independently origin-verified native channel. A P-256 proof demonstrates
key possession, NOT Play Integrity, app attestation or verified DAL by itself.
The release client must explicitly obtain user consent and verify the channel.
"""
import base64
import hashlib
import os
import secrets
import re
from typing import Literal, Optional
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field
from database import get_db

router = APIRouter(prefix="/native-bridge/android")
SCHEMA = "verifyd.native-bridge.android.v2"
TTL = 90
ORIGIN = "https://vfvid.com"
PACKAGE = "com.verifyd.circle"

class EnrollmentRequest(BaseModel):
    installation_id: UUID
    package_name: Literal["com.verifyd.circle"]
    public_key_spki_b64: str = Field(min_length=100, max_length=200, pattern=r"^[A-Za-z0-9_-]+$")
    opted_in: Literal[True]

class Redemption(EnrollmentRequest):
    intent_id: str = Field(pattern=r"^nbi_[A-Za-z0-9_-]{32}$")
    challenge: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    signature_b64: str = Field(min_length=80,max_length=110,pattern=r"^[A-Za-z0-9_-]+$")
    fcm_token: str = Field(min_length=80,max_length=4096,pattern=r"^[A-Za-z0-9_:\-]+$")

def _digest(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()

def _decode(value):
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)

def _key(value):
    try:
        der = _decode(value)
        key = serialization.load_der_public_key(der)
        if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
            raise ValueError()
        canonical = key.public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)
        if canonical != der:
            raise ValueError()
        return key, hashlib.sha256(der).hexdigest()
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, detail={"error":"invalid_bridge_key"}) from None

def _proof(body, key, key_digest):
    canonical = "\n".join([SCHEMA,body.intent_id,body.challenge,str(body.installation_id),
                            body.package_name,key_digest,_digest(body.fcm_token)])
    try:
        key.verify(_decode(body.signature_b64),canonical.encode("ascii"),ec.ECDSA(hashes.SHA256()))
    except (ValueError, InvalidSignature):
        raise HTTPException(401, detail={"error":"invalid_bridge_proof"}) from None

def _require():
    import trust_voice_android_calls as android
    android._require_enabled()
    if os.getenv("VERIFYD_ANDROID_CALLS_VERIFIED_BRIDGE_ENABLED","0").strip().lower() not in {"1","true","yes","on"}:
        raise HTTPException(404, detail={"error":"not_found"})
    if PACKAGE not in android.allowed_packages():
        raise HTTPException(404, detail={"error":"not_found"})
    if not android.configured():
        raise HTTPException(503, detail={"error":"native_push_not_configured"})
    return android

def _schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_android_bridge_intents (
        session_id TEXT PRIMARY KEY, identity_id TEXT NOT NULL,
        intent_id TEXT NOT NULL UNIQUE, challenge_hash TEXT NOT NULL,
        installation_id TEXT NOT NULL, key_digest TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL)""")

@router.post("/intents")
def issue(body: EnrollmentRequest, response: Response,
          authorization: Optional[str]=Header(default=None),
          origin: Optional[str]=Header(default=None)):
    android=_require()
    if origin != ORIGIN:
        raise HTTPException(403,detail={"error":"bridge_origin_required"})
    identity,session=android._auth(authorization)
    if session.get("purpose") != "trust_voice_session" or not session.get("session_id"):
        raise HTTPException(401,detail={"error":"persistent_session_required"})
    _,digest=_key(body.public_key_spki_b64)
    android.ensure_schema()
    intent_id="nbi_"+secrets.token_urlsafe(24)
    challenge=secrets.token_urlsafe(32)
    with get_db() as conn:
        cur=conn.cursor()
        _schema(cur)
        cur.execute("""SELECT 1 FROM verifyd_voice_sessions
            WHERE session_id=%s AND identity_id=%s AND revoked_at IS NULL FOR UPDATE""",
            (str(session["session_id"]),str(identity["id"])))
        if not cur.fetchone():
            raise HTTPException(401,detail={"error":"invalid_session"})
        cur.execute("DELETE FROM verifyd_android_bridge_intents WHERE expires_at <= EXTRACT(EPOCH FROM clock_timestamp())")
        cur.execute("""INSERT INTO verifyd_android_bridge_intents
            (session_id,identity_id,intent_id,challenge_hash,installation_id,key_digest,expires_at)
            VALUES (%s,%s,%s,%s,%s,%s,EXTRACT(EPOCH FROM clock_timestamp())+%s)
            ON CONFLICT(session_id) DO UPDATE SET identity_id=EXCLUDED.identity_id,
            intent_id=EXCLUDED.intent_id,challenge_hash=EXCLUDED.challenge_hash,
            installation_id=EXCLUDED.installation_id,key_digest=EXCLUDED.key_digest,
            expires_at=EXCLUDED.expires_at""",
            (str(session["session_id"]),str(identity["id"]),intent_id,_digest(challenge),
             str(body.installation_id),digest,TTL))
    response.headers["Cache-Control"]="no-store"
    return {"schema":SCHEMA,"intent_id":intent_id,"challenge":challenge,"expires_in_seconds":TTL}

@router.post("/intents/redeem")
def redeem(body: Redemption,response: Response):
    android=_require()
    key,digest=_key(body.public_key_spki_b64)
    _proof(body,key,digest)
    android.ensure_schema()
    control="ac_"+secrets.token_urlsafe(32)
    with get_db() as conn:
        cur=conn.cursor()
        _schema(cur)
        # Consistent session -> intent lock order with issuance.
        cur.execute("""SELECT s.session_id,s.identity_id FROM verifyd_voice_sessions s
            JOIN verifyd_android_bridge_intents p ON p.session_id=s.session_id AND p.identity_id=s.identity_id
            WHERE p.intent_id=%s AND s.revoked_at IS NULL FOR UPDATE OF s""",(body.intent_id,))
        session=cur.fetchone()
        if not session:
            raise HTTPException(401,detail={"error":"invalid_bridge_intent"})
        cur.execute("""DELETE FROM verifyd_android_bridge_intents WHERE session_id=%s AND identity_id=%s
            AND intent_id=%s AND challenge_hash=%s AND installation_id=%s AND key_digest=%s
            AND expires_at > EXTRACT(EPOCH FROM clock_timestamp()) RETURNING session_id""",
            (str(session["session_id"]),str(session["identity_id"]),body.intent_id,
             _digest(body.challenge),str(body.installation_id),digest))
        if not cur.fetchone():
            raise HTTPException(401,detail={"error":"invalid_bridge_intent"})
        cur.execute("SELECT handle_lower FROM verifyd_identities WHERE id=%s AND status='active'",
                    (str(session["identity_id"]),))
        identity=cur.fetchone()
        if not identity or not android.pilot_allowed(identity):
            raise HTTPException(403,detail={"error":"android_call_pilot_required"})
        registration=android.AndroidDeviceRegistration(
            installation_id=body.installation_id,package_name=body.package_name,
            fcm_token=body.fcm_token,opted_in=True)
        android._write_device(cur,registration,str(session["identity_id"]),
                              str(session["session_id"]),android._digest(control))
        cur.execute("""UPDATE verifyd_android_call_devices SET bridge_key_digest=%s
            WHERE installation_id=%s AND package_name=%s AND identity_id=%s AND session_id=%s""",
            (digest,str(body.installation_id),PACKAGE,str(session["identity_id"]),str(session["session_id"])))
    response.headers["Cache-Control"]="no-store"
    return {"schema":SCHEMA,"device_token":control}


@router.post("/status")
def status(body: EnrollmentRequest,response: Response,
           authorization: Optional[str]=Header(default=None),
           origin: Optional[str]=Header(default=None)):
    """Authoritative account/session + installation-key-scoped readiness.
    Does not reveal other installations or any push/control credentials.
    """
    android=_require()
    if origin != ORIGIN:
        raise HTTPException(403,detail={"error":"bridge_origin_required"})
    identity,session=android._auth(authorization)
    if session.get("purpose")!="trust_voice_session" or not session.get("session_id"):
        raise HTTPException(401,detail={"error":"persistent_session_required"})
    _,digest=_key(body.public_key_spki_b64)
    android.ensure_schema()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT d.fcm_token_invalidated_at FROM verifyd_android_call_devices d
            JOIN verifyd_voice_sessions s ON s.session_id=d.session_id AND s.identity_id=d.identity_id
            AND s.revoked_at IS NULL
            WHERE d.installation_id=%s AND d.package_name=%s AND d.identity_id=%s
            AND d.session_id=%s AND d.bridge_key_digest=%s AND d.disabled_at IS NULL
            AND d.control_token_hash IS NOT NULL""",
            (str(body.installation_id),PACKAGE,str(identity["id"]),str(session["session_id"]),digest))
        row=cur.fetchone()
    response.headers["Cache-Control"]="no-store"
    return {"schema":SCHEMA,"registered":bool(row),"token_not_invalidated":bool(row and row["fcm_token_invalidated_at"] is None),
            "physical_ringing_verified":False}


@router.post("/cancel")
def cancel(body: EnrollmentRequest,response: Response,
           authorization: Optional[str]=Header(default=None),
           origin: Optional[str]=Header(default=None)):
    """Cancel pending challenge only; native device unlink stays credential-bound."""
    android=_require()
    if origin != ORIGIN:
        raise HTTPException(403,detail={"error":"bridge_origin_required"})
    identity,session=android._auth(authorization)
    if session.get("purpose")!="trust_voice_session" or not session.get("session_id"):
        raise HTTPException(401,detail={"error":"persistent_session_required"})
    _,digest=_key(body.public_key_spki_b64)
    android.ensure_schema()
    with get_db() as conn:
        cur=conn.cursor()
        _schema(cur)
        cur.execute("""DELETE FROM verifyd_android_bridge_intents
            WHERE session_id=%s AND identity_id=%s AND installation_id=%s AND key_digest=%s""",
            (str(session["session_id"]),str(identity["id"]),str(body.installation_id),digest))
    response.headers["Cache-Control"]="no-store"
    return {"schema":SCHEMA,"ok":True}

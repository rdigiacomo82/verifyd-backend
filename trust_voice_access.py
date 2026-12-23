"""Opt-in passkeys for Circle and Therapy. The server never receives a gaze sample.

Gaze and touch are equally valid ways to select the passkey button. Only verified
WebAuthn assertions can create Trust Voice sessions through this router.
"""

import hashlib
import json
import os
import re
import secrets
import threading
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from database import get_db, is_valid_email
from emailer import send_otp_email
from legacy_security import encode_otp, generate_otp, matches_otp
import trust_voice_signaling as voice


RP = "vfvid.com"
ORIGINS = frozenset({"https://vfvid.com", "https://www.vfvid.com"})
RESERVED = frozenset({"appreview@vfvid.com", "principal@vfvid.com", "slpdemo@vfvid.com"})
_schema_ready = False
_schema_lock = threading.Lock()


def _fail(code, status=400):
    raise HTTPException(status_code=status, detail={"error": code},
                        headers={"Cache-Control": "no-store"})


def _schema():
    # Isolated, lazy, and serialized across workers. No change to existing tables.
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_access_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_access_keys (
                credential_id TEXT PRIMARY KEY, identity_id TEXT NOT NULL,
                user_handle TEXT NOT NULL, public_key BYTEA NOT NULL, sign_count BIGINT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(), last_used_at TIMESTAMPTZ,
                revoked_at TIMESTAMPTZ)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS verifyd_access_owner
                ON verifyd_access_keys(identity_id) WHERE revoked_at IS NULL""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_access_codes (
                identity_id TEXT PRIMARY KEY, binding TEXT NOT NULL, app TEXT NOT NULL,
                origin TEXT NOT NULL, digest TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                sent_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_access_challenges (
                challenge_id TEXT PRIMARY KEY, challenge BYTEA NOT NULL, action TEXT NOT NULL,
                binding TEXT NOT NULL, app TEXT NOT NULL, origin TEXT NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL, bucket TEXT NOT NULL)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS verifyd_access_deadline
                ON verifyd_access_challenges(expires_at)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS verifyd_access_bucket
                ON verifyd_access_challenges(bucket)""")
        _schema_ready = True


def _guard(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    voice._require_enabled()
    if os.getenv("VERIFYD_PASSKEYS_ENABLED", "1").strip().lower() not in {"1", "true", "on", "yes"}:
        _fail("passkeys_disabled", 404)
    if request.headers.get("origin") not in ORIGINS:
        _fail("unsupported_origin", 403)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        _fail("json_required", 415)
    size = request.headers.get("content-length", "0")
    if not re.fullmatch("[0-9]{1,10}", size) or int(size) > 65536:
        _fail("request_too_large", 413)
    # Legacy routes and startup must not depend on the optional verifier.
    try:
        import webauthn  # noqa: F401
    except ImportError:
        _fail("passkeys_unavailable", 503)
    voice._secret()
    _schema()


router = APIRouter(prefix="/trust-voice/access", tags=["VeriFYD Access"],
                   dependencies=[Depends(_guard)])


class Scope(BaseModel):
    app: Literal["circle", "therapy"]


class Code(Scope):
    code: str = Field(max_length=6)


class Proof(Scope):
    challenge_id: str = Field(min_length=32, max_length=100)
    response: dict


class Remove(Scope):
    id: str = Field(min_length=1, max_length=1400)


def _hash(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _user(identity):
    return _hash("vf-access-user", identity["id"], identity["email_lower"])


def _eligible(identity):
    if not identity or identity.get("status") != "active" or not identity.get("email_verified"):
        return False
    email = str(identity.get("email_lower") or "").strip().lower()
    return bool(is_valid_email(email) and email not in RESERVED and not email.endswith(".invalid"))


def _actor(request):
    raw = voice._token_from_authorization(request.headers.get("authorization"))
    claims = voice._verify_token(raw)
    if claims.get("purpose") != "trust_voice_session" or not claims.get("session_id"):
        _fail("persistent_session_required", 401)
    identity = voice._identity_by_id(claims["identity_id"])
    if not _eligible(identity):
        _fail("personal_account_required", 403)
    return identity, claims["session_id"]


def _binding(identity, sid):
    return _hash("vf-access-register", _user(identity), sid)


def _keys(identity):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT credential_id AS id,created_at,last_used_at FROM verifyd_access_keys
            WHERE identity_id=%s AND user_handle=%s AND revoked_at IS NULL ORDER BY created_at DESC""",
                    (identity["id"], _user(identity)))
        return [dict(row) for row in cur.fetchall()]


@router.post("/status")
def status(body: Scope, request: Request):
    owner, _ = _actor(request)
    keys = _keys(owner)
    return {"enabled": True, "registered": bool(keys), "credentials": keys}


@router.post("/register/code")
def send_registration_code(body: Scope, request: Request):
    owner, sid = _actor(request)
    code = generate_otp()
    digest = encode_otp(code)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""INSERT INTO verifyd_access_codes(identity_id,binding,app,origin,digest)
            VALUES(%s,%s,%s,%s,%s)
            ON CONFLICT(identity_id) DO UPDATE SET binding=excluded.binding,app=excluded.app,
              origin=excluded.origin,digest=excluded.digest,attempts=0,sent_at=now()
            WHERE verifyd_access_codes.sent_at <= now()-interval '60 seconds'
            RETURNING identity_id""", (owner["id"], _binding(owner, sid), body.app,
                                       request.headers["origin"], digest))
        if not cur.fetchone():
            _fail("wait_before_resending", 429)
    if not send_otp_email(owner["email_lower"], code):
        _fail("email_send_failed", 503)
    return {"ok": True, "expires_minutes": 10}


def _confirm_code(owner, binding, request, body):
    if not re.fullmatch("[0-9]{6}", body.code):
        _fail("invalid_code")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_access_codes SET attempts=attempts+1
            WHERE identity_id=%s AND binding=%s AND app=%s AND origin=%s AND digest IS NOT NULL
              AND attempts<5 AND sent_at>now()-interval '10 minutes' RETURNING digest""",
                    (owner["id"], binding, body.app, request.headers["origin"]))
        row = cur.fetchone()
        valid = row and matches_otp(row["digest"], body.code)
        if valid:
            # Preserve the send throttle after a successful code.
            cur.execute("UPDATE verifyd_access_codes SET digest=NULL WHERE identity_id=%s",
                        (owner["id"],))
    if not valid:  # Reject only after the attempt count has committed.
        _fail("invalid_code")


def _issue(request, body, action, options, binding=""):
    from webauthn.helpers import options_to_json_dict
    challenge_id = secrets.token_urlsafe(32)
    bucket = _hash("vf-access", request.client.host if request.client else "unknown", action)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (bucket,))
        cur.execute("DELETE FROM verifyd_access_challenges WHERE expires_at<=now()")
        cur.execute("SELECT count(*) AS n FROM verifyd_access_challenges WHERE bucket=%s", (bucket,))
        if cur.fetchone()["n"] >= 120:
            _fail("too_many_challenges", 429)
        cur.execute("""INSERT INTO verifyd_access_challenges
            (challenge_id,challenge,action,binding,app,origin,expires_at,bucket)
            VALUES(%s,%s,%s,%s,%s,%s,now()+interval '3 minutes',%s)""",
                    (challenge_id, options.challenge, action, binding, body.app,
                     request.headers["origin"], bucket))
    return {"challenge_id": challenge_id, "options": options_to_json_dict(options)}


def _take(request, body, action, binding=""):
    # Separate transaction guarantees single use even on an invalid assertion.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""DELETE FROM verifyd_access_challenges
            WHERE challenge_id=%s AND action=%s AND binding=%s AND app=%s AND origin=%s
            AND expires_at>now() RETURNING challenge""",
                    (body.challenge_id, action, binding, body.app, request.headers["origin"]))
        row = cur.fetchone()
    if not row:
        _fail("expired_challenge", 409)
    return {"expected_origin": request.headers["origin"], "expected_rp_id": RP,
            "expected_challenge": bytes(row["challenge"]), "require_user_verification": True}


@router.post("/register/options")
def registration_options(body: Code, request: Request):
    import webauthn
    from webauthn.helpers.structs import (
        AuthenticatorSelectionCriteria, PublicKeyCredentialDescriptor,
        ResidentKeyRequirement, UserVerificationRequirement,
    )
    owner, sid = _actor(request)
    binding = _binding(owner, sid)
    _confirm_code(owner, binding, request, body)
    name = "@" + owner["handle"].lstrip("@")
    opts = webauthn.generate_registration_options(
        rp_id=RP, rp_name="VeriFYD", user_id=bytes.fromhex(_user(owner)), user_name=name,
        user_display_name=name, timeout=90000,
        exclude_credentials=[PublicKeyCredentialDescriptor(id=webauthn.base64url_to_bytes(k["id"]))
                             for k in _keys(owner)],
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.REQUIRED, require_resident_key=True,
            user_verification=UserVerificationRequirement.REQUIRED))
    return _issue(request, body, "register", opts, binding)


def _check_context(credential):
    from webauthn.helpers import parse_client_data_json
    if parse_client_data_json(credential.response.client_data_json).cross_origin:
        _fail("passkey_failed", 401)


@router.post("/register/verify")
def registration_verify(body: Proof, request: Request):
    import webauthn
    from webauthn.helpers import parse_registration_credential_json, bytes_to_base64url
    owner, sid = _actor(request)
    expected = _take(request, body, "register", _binding(owner, sid))
    try:
        credential = parse_registration_credential_json(body.response)
        _check_context(credential)
        verified = webauthn.verify_registration_response(credential=credential, **expected)
        if not verified.user_verified or verified.credential_id != credential.raw_id:
            _fail("passkey_failed", 401)
    except Exception:
        _fail("passkey_failed", 401)
    with get_db() as conn:
        cur = conn.cursor()
        # Recheck both owner and session under lock after verifying the device.
        cur.execute("""SELECT i.* FROM verifyd_identities i JOIN verifyd_voice_sessions s
            ON i.id=s.identity_id WHERE i.id=%s AND s.session_id=%s AND s.revoked_at IS NULL
            FOR SHARE OF i,s""", (owner["id"], sid))
        fresh = cur.fetchone()
        if not _eligible(fresh) or _user(fresh) != _user(owner):
            _fail("invalid_session", 401)
        cur.execute("""INSERT INTO verifyd_access_keys
            (credential_id,identity_id,user_handle,public_key,sign_count)
            VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING credential_id""",
                    (bytes_to_base64url(verified.credential_id), owner["id"], _user(owner),
                     verified.credential_public_key, verified.sign_count))
        if not cur.fetchone():
            _fail("credential_in_use", 409)
    return {"ok": True, "registered": True}


@router.post("/login/options")
def login_options(body: Scope, request: Request):
    import webauthn
    from webauthn.helpers.structs import UserVerificationRequirement
    opts = webauthn.generate_authentication_options(
        rp_id=RP, timeout=90000, user_verification=UserVerificationRequirement.REQUIRED)
    return _issue(request, body, "login", opts)


def _issue_voice_session(cur, owner):
    # Mirror trust_voice_signaling.verify_session, with the session INSERT in
    # this transaction so a key revocation cannot race the issue of a token.
    sid = "tvsess_" + secrets.token_hex(24)
    now = voice._now_iso()
    cur.execute("""INSERT INTO verifyd_voice_sessions
        (session_id,identity_id,created_at,last_seen_at,revoked_at,revoked_reason)
        VALUES(%s,%s,%s,%s,NULL,NULL)""", (sid, owner["id"], now, now))
    token = voice._sign({"purpose": "trust_voice_session", "session_id": sid,
                         "identity_id": owner["id"], "handle_lower": owner["handle_lower"],
                         "iat": int(time.time()), "nonce": secrets.token_hex(8)})
    return {"ok": True, "token": token, "persistent": True,
            "expires_in_seconds": None, "identity": voice._public_identity(owner)}


@router.post("/login/verify")
def login_verify(body: Proof, request: Request):
    import webauthn
    from webauthn.helpers import parse_authentication_credential_json
    expected = _take(request, body, "login")
    try:
        credential = parse_authentication_credential_json(body.response)
        _check_context(credential)
    except Exception:
        _fail("passkey_failed", 401)
    if not credential.response.user_handle or not re.fullmatch("[A-Za-z0-9_-]{1,1400}", credential.id):
        _fail("passkey_failed", 401)
    voice.ensure_persistent_session_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT * FROM verifyd_access_keys WHERE credential_id=%s
            AND revoked_at IS NULL FOR UPDATE""", (credential.id,))
        key = cur.fetchone()
        if not key or credential.response.user_handle.hex() != key["user_handle"]:
            _fail("passkey_failed", 401)
        try:
            result = webauthn.verify_authentication_response(
                credential=credential, credential_public_key=bytes(key["public_key"]),
                credential_current_sign_count=key["sign_count"], **expected)
            if not result.user_verified:
                _fail("passkey_failed", 401)
        except Exception:
            _fail("passkey_failed", 401)
        cur.execute("SELECT * FROM verifyd_identities WHERE id=%s FOR SHARE", (key["identity_id"],))
        owner = cur.fetchone()
        if not _eligible(owner) or _user(owner) != key["user_handle"]:
            _fail("passkey_failed", 401)
        cur.execute("""UPDATE verifyd_access_keys SET sign_count=%s,last_used_at=now()
            WHERE credential_id=%s""", (result.new_sign_count, credential.id))
        return _issue_voice_session(cur, owner)


@router.post("/revoke")
def revoke(body: Remove, request: Request):
    owner, _ = _actor(request)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_access_keys SET revoked_at=now()
            WHERE identity_id=%s AND credential_id=%s AND revoked_at IS NULL RETURNING credential_id""",
                    (owner["id"], body.id))
        if not cur.fetchone():
            _fail("credential_not_found", 404)
    return {"ok": True, "revoked": True}

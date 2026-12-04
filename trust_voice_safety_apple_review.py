"""Disabled-by-default, read-only Safety Apple reviewer authentication."""
import os
import hashlib
import hmac
import time
import secrets
from contextvars import ContextVar
from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel, Field
from database import get_db

router = APIRouter(prefix="/trust-voice/school-safety")
EMAIL = "principal@vfvid.com"
PURPOSE = "safety_apple_review_v1"
request_scope = ContextVar("safety_apple_review_scope", default=None)
TTL = 3600
PREFIX = "/trust-voice/school-safety"
# Explicit, read-only endpoints. No global identity lookup, owner, push,
# messaging, external email, school mutations, or websocket access.
GLOBAL_READS = {"/enrollment", "/policy", "/communications/templates"}
SCHOOL_READS = {"/my-admin-rights", "/signoffs", "/roster",
                "/managed-roster/settings", "/managed-roster/students",
                "/administrators", "/response-team", "/contact-routing",
                "/incidents", "/guardian-contact-requests", "/communications/posts"}

class Login(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)

def enabled():
    return os.getenv("VERIFYD_SAFETY_APP_REVIEW_ENABLED", "").strip() == "1"

def config():
    return (os.getenv("VERIFYD_SAFETY_APP_REVIEW_ID", "").strip(),
            os.getenv("VERIFYD_SAFETY_APP_REVIEW_SCHOOL", "").strip(),
            os.getenv("VERIFYD_SAFETY_APP_REVIEW_PASSWORD_HASH", "").strip())

def allowed(method, path, school):
    if method == "POST" and path == PREFIX + "/reviewer-logout":
        return bool(school)
    if method != "GET" or not school:
        return False
    return (path in {PREFIX + p for p in GLOBAL_READS} or
            path in {PREFIX + "/schools/" + school + p for p in SCHOOL_READS})

class ReviewScopeMiddleware:
    def __init__(self, app):
        self.app = app
    async def __call__(self, scope, receive, send):
        value = None
        if scope.get("type") == "http":
            value = (scope.get("method"), scope.get("path"))
        marker = request_scope.set(value)
        try:
            await self.app(scope, receive, send)
        finally:
            request_scope.reset(marker)

def password_valid(password, spec):
    try:
        algorithm, count, salt, digest = spec.split("$")
        count = int(count)
        salt, digest = bytes.fromhex(salt), bytes.fromhex(digest)
        if algorithm != "pbkdf2_sha256" or count != 600000 or len(salt) != 32 or len(digest) != 32:
            return False
        return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", password.encode(), salt, count), digest)
    except (TypeError, ValueError):
        return False

def eligible(identity_id, school):
    from trust_voice_school_safety_training import _operators, _enabled
    from trust_voice_signaling import _identity_by_id
    if not _enabled() or not identity_id or not school or identity_id in _operators():
        return None
    identity = _identity_by_id(identity_id)
    if not identity or identity.get("email_lower") != EMAIL or not identity.get("email_verified"):
        return None
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT school_id,role FROM verifyd_safety_training_members WHERE identity_id=%s", (identity_id,))
        rows = cur.fetchall()
        if len(rows) != 1 or rows[0]["school_id"] != school or rows[0]["role"] != "principal":
            return None
        cur.execute("""SELECT 1 FROM verifyd_safety_school_applications
          WHERE applicant_id=%s AND school_id=%s AND status='approved'""", (identity_id, school))
        if not cur.fetchone():
            return None
    return identity

def reserve_attempt():
    # Shared database throttle, not process-local. No passwords stored.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_review_throttle
          (id INTEGER PRIMARY KEY, window_at TIMESTAMPTZ NOT NULL, attempts INTEGER NOT NULL)""")
        cur.execute("""INSERT INTO verifyd_safety_review_throttle VALUES (1,NOW(),1)
          ON CONFLICT(id) DO UPDATE SET
          attempts=CASE WHEN verifyd_safety_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
          THEN 1 ELSE verifyd_safety_review_throttle.attempts+1 END,
          window_at=CASE WHEN verifyd_safety_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
          THEN NOW() ELSE verifyd_safety_review_throttle.window_at END
          WHERE verifyd_safety_review_throttle.attempts < 20 OR
          verifyd_safety_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
          RETURNING attempts""")
        accepted = cur.fetchone()
    if not accepted:
        raise HTTPException(429, detail="review_login_throttled")

def persistent_enabled():
    # Explicit opt-in only after operator verifies the school has synthetic data.
    return os.getenv("VERIFYD_SAFETY_APP_REVIEW_PERSISTENT_ENABLED", "").strip() == "1"

def _session_table(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_review_sessions (
        session_id TEXT PRIMARY KEY,
        identity_id TEXT NOT NULL,
        school_id TEXT NOT NULL,
        config_digest TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        revoked_at TIMESTAMPTZ
    )""")

def _config_digest(spec):
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()

def create_review_session(identity_id, school, spec):
    session_id = secrets.token_hex(32)
    with get_db() as conn:
        cur = conn.cursor()
        _session_table(cur)
        cur.execute("""INSERT INTO verifyd_safety_review_sessions
            (session_id, identity_id, school_id, config_digest)
            VALUES (%s,%s,%s,%s)""",
            (session_id, str(identity_id), str(school), _config_digest(spec)))
    return session_id

def review_session_active(session_id, identity_id, school, spec):
    if not persistent_enabled() or not isinstance(session_id, str) or len(session_id) != 64:
        return False
    with get_db() as conn:
        cur = conn.cursor()
        _session_table(cur)
        cur.execute("""SELECT 1 FROM verifyd_safety_review_sessions
            WHERE session_id=%s AND identity_id=%s AND school_id=%s
            AND config_digest=%s AND revoked_at IS NULL""",
            (session_id, str(identity_id), str(school), _config_digest(spec)))
        return bool(cur.fetchone())

def verify_scope(payload):
    identity_id, school, spec = config()
    scope = request_scope.get()
    if not enabled() or not spec or not scope or not allowed(*scope, school):
        raise HTTPException(403, detail="review_scope_denied")
    if (payload.get("identity_id") != identity_id or payload.get("school_id") != school
            or not eligible(identity_id, school)):
        raise HTTPException(401, detail="review_session_expired")
    if payload.get("session_id"):
        if not review_session_active(payload["session_id"], identity_id, school, spec):
            raise HTTPException(401, detail="review_session_revoked")
    elif int(payload.get("exp", 0)) <= int(time.time()):
        raise HTTPException(401, detail="review_session_expired")
    return payload

def authenticated_principal(payload: Login):
    if not enabled():
        raise HTTPException(404, detail="not_found")
    identity_id, school, spec = config()
    if not identity_id or not school or not spec:
        raise HTTPException(503, detail="review_login_not_configured")
    if payload.email.strip().lower() != EMAIL:
        raise HTTPException(401, detail="invalid_credentials")
    reserve_attempt()
    if not password_valid(payload.password, spec):
        raise HTTPException(401, detail="invalid_credentials")
    identity = eligible(identity_id, school)
    if not identity:
        raise HTTPException(403, detail="review_account_unavailable")
    return identity_id, school


@router.post("/classroom-reviewer-login")
def classroom_login(payload: Login):
    """Open a device-local synthetic classroom. Never issue a Trust Voice token."""
    authenticated_principal(payload)
    return {"scope": "classroom_sample", "expires_in_seconds": TTL,
            "session_id": secrets.token_hex(16)}


@router.post("/reviewer-login")
def login(payload: Login):
    identity_id, school = authenticated_principal(payload)
    from trust_voice_signaling import _sign
    now = int(time.time())
    payload_data = {"purpose": PURPOSE, "identity_id": identity_id,
                    "school_id": school, "iat": now, "nonce": secrets.token_hex(16)}
    persistent = persistent_enabled()
    if persistent:
        _, _, spec = config()
        payload_data["session_id"] = create_review_session(identity_id, school, spec)
    else:
        payload_data["exp"] = now + TTL
    token = _sign(payload_data)
    return {"ok": True, "token": token, "persistent": persistent,
            "expires_in_seconds": None if persistent else TTL, "read_only": True}


@router.post("/reviewer-logout")
def reviewer_logout(authorization: str = Header(default="")):
    from trust_voice_signaling import _verify_token
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="session_required")
    payload = _verify_token(authorization[7:])
    if payload.get("purpose") != PURPOSE:
        raise HTTPException(403, detail="review_scope_denied")
    if payload.get("session_id"):
        with get_db() as conn:
            cur = conn.cursor()
            _session_table(cur)
            cur.execute("""UPDATE verifyd_safety_review_sessions SET revoked_at=NOW()
                WHERE session_id=%s AND identity_id=%s AND school_id=%s
                AND revoked_at IS NULL""",
                (payload["session_id"], str(payload["identity_id"]), str(payload["school_id"])))
    return {"ok": True}


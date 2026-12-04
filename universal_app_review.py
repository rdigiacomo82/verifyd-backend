"""Password-only, synthetic-only reviewer sessions; never production identity tokens."""
import hashlib
import hmac
import os
import secrets
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_reviewer_login import _password_spec, _review_enabled

router = APIRouter(prefix="/app-review", tags=["Universal App Review"])
EMAIL = "appreview@vfvid.com"
APPS = frozenset({"circle", "therapy", "classroom", "safety", "video", "detector", "docs", "handle"})


class Login(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)
    app: str


def enabled():
    return _review_enabled() and os.getenv("VERIFYD_UNIVERSAL_APP_REVIEW_ENABLED", "").strip() == "1"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def config_digest():
    return digest(os.getenv("VERIFYD_APP_REVIEW_PASSWORD_HASH", "").strip())


def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_universal_review_sessions (
        token_digest TEXT PRIMARY KEY, app TEXT NOT NULL,
        config_digest TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        revoked_at TIMESTAMPTZ)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_universal_review_throttle (
        id INTEGER PRIMARY KEY, window_at TIMESTAMPTZ NOT NULL, attempts INTEGER NOT NULL)""")


def reserve_attempt():
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""INSERT INTO verifyd_universal_review_throttle VALUES (1,NOW(),1)
        ON CONFLICT(id) DO UPDATE SET
        attempts=CASE WHEN verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        THEN 1 ELSE verifyd_universal_review_throttle.attempts+1 END,
        window_at=CASE WHEN verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        THEN NOW() ELSE verifyd_universal_review_throttle.window_at END
        WHERE verifyd_universal_review_throttle.attempts < 20 OR
        verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        RETURNING attempts""")
        if not cur.fetchone():
            raise HTTPException(429, detail="review_login_throttled")


def require_app(app):
    if app not in APPS:
        raise HTTPException(404, detail="unknown_review_application")


def require_enabled():
    if not enabled():
        raise HTTPException(404, detail="not_found")


def token_digest(authorization):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="review_session_required")
    token = authorization[7:]
    if not token.startswith("vfrev1_") or len(token) != 71:
        raise HTTPException(401, detail="invalid_review_session")
    return digest(token)


@router.post("/login")
def login(payload: Login):
    require_enabled()
    require_app(payload.app)
    spec = _password_spec()
    if spec is None:
        raise HTTPException(503, detail="review_login_not_configured")
    reserve_attempt()
    iterations, salt, stored = spec
    derived = hashlib.pbkdf2_hmac("sha256", payload.password.encode("utf-8"), salt, iterations, dklen=32)
    if not hmac.compare_digest(derived, stored) or payload.email.strip().lower() != EMAIL:
        raise HTTPException(401, detail="invalid_credentials")
    token = "vfrev1_" + secrets.token_hex(32)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""INSERT INTO verifyd_universal_review_sessions
        (token_digest,app,config_digest) VALUES (%s,%s,%s)""",
        (digest(token), payload.app, config_digest()))
    return {"ok": True, "token": token, "app": payload.app, "scope": payload.app + "_sample",
            "persistent": True, "expires_in_seconds": None}


@router.get("/{app}/session")
def session(app: str, authorization: str = Header(default="")):
    require_enabled()
    require_app(app)
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""SELECT 1 FROM verifyd_universal_review_sessions
        WHERE token_digest=%s AND app=%s AND config_digest=%s AND revoked_at IS NULL""",
        (hashed, app, config_digest()))
        if not cur.fetchone():
            raise HTTPException(401, detail="review_session_revoked")
    return {"ok": True, "app": app, "scope": app + "_sample", "persistent": True}


@router.post("/{app}/logout")
def logout(app: str, authorization: str = Header(default="")):
    require_app(app)
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""UPDATE verifyd_universal_review_sessions SET revoked_at=NOW()
        WHERE token_digest=%s AND app=%s AND revoked_at IS NULL""", (hashed, app))
    return {"ok": True}

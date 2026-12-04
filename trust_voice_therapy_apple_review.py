"""Apple Therapy review: synthetic local exercises only, no production identity token."""
import hashlib
import os
import secrets
from fastapi import APIRouter, Header, HTTPException
from database import get_db
from trust_voice_safety_apple_review import Login, authenticated_principal, config, eligible, enabled

router = APIRouter(prefix="/trust-voice/therapy-review", tags=["Therapy App Review"])


def therapy_review_enabled():
    return os.getenv("VERIFYD_THERAPY_APP_REVIEW_ENABLED", "").strip() == "1"


def _require_enabled():
    if not therapy_review_enabled() or not enabled():
        raise HTTPException(404, detail="not_found")


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_review_sessions (
        token_digest TEXT PRIMARY KEY,
        identity_id TEXT NOT NULL,
        school_id TEXT NOT NULL,
        config_digest TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        revoked_at TIMESTAMPTZ
    )""")


def _credential(authorization):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="review_session_required")
    token = authorization[7:]
    if len(token) != 71 or not token.startswith("tvtrv1_"):
        raise HTTPException(401, detail="review_session_invalid")
    return _digest(token)


@router.post("/login")
def login(payload: Login):
    _require_enabled()
    identity, school = authenticated_principal(payload)
    _, _, spec = config()
    token = "tvtrv1_" + secrets.token_hex(32)
    with get_db() as conn:
        cur = conn.cursor()
        _schema(cur)
        cur.execute("""INSERT INTO verifyd_therapy_review_sessions
            (token_digest, identity_id, school_id, config_digest)
            VALUES (%s,%s,%s,%s)""",
            (_digest(token), str(identity), str(school), _digest(spec)))
    return {"ok": True, "scope": "therapy_sample", "token": token,
            "persistent": True, "expires_in_seconds": None}


@router.get("/session")
def session(authorization: str = Header(default="")):
    _require_enabled()
    digest = _credential(authorization)
    identity, school, spec = config()
    if not spec or not eligible(identity, school):
        raise HTTPException(403, detail="review_account_unavailable")
    with get_db() as conn:
        cur = conn.cursor()
        _schema(cur)
        cur.execute("""SELECT 1 FROM verifyd_therapy_review_sessions
            WHERE token_digest=%s AND identity_id=%s AND school_id=%s
            AND config_digest=%s AND revoked_at IS NULL""",
            (digest, str(identity), str(school), _digest(spec)))
        if not cur.fetchone():
            raise HTTPException(401, detail="review_session_revoked")
    return {"ok": True, "scope": "therapy_sample", "persistent": True}


@router.post("/logout")
def logout(authorization: str = Header(default="")):
    # Revocation remains available if the login feature has been disabled.
    digest = _credential(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        _schema(cur)
        cur.execute("""UPDATE verifyd_therapy_review_sessions SET revoked_at=NOW()
            WHERE token_digest=%s AND revoked_at IS NULL""", (digest,))
    return {"ok": True}

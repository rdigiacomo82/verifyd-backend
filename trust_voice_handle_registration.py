"""Handle-only reservations. A reservation owns a name, never a Voice login."""
import hashlib
import os
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from database import get_db, is_valid_email
from emailer import send_otp_email
from trust_voice_handle_certificates import issue
from legacy_security import encode_otp, generate_otp, matches_otp
from trust_voice_identity import (
    _ensure_identity_schema, _now_iso, _require_enabled,
    _school_managed_handle_reserved, _validate_handle, _handle_history_reserved,
)

router = APIRouter(prefix="/registration", tags=["VeriFYD Handle"])
TERMS_VERSION = "handle-13-v1"
TERMS = """VeriFYD Handle registration terms and privacy notice

You must be at least 13 and able to register independently where you live. If local rules require parental permission, do not register independently. This applies only to the standalone Handle registry. Other VeriFYD services have their own eligibility requirements.

Choose a nickname without your real name, school or contact information. We use your email to deliver a verification code. We retain a derived identifier to match your email to your reservation. Other users can check whether a name is available. Registration does not provide a messaging account or enroll you in any other service.

Use Manage reservation in the app to retrieve or delete your reservation with a fresh email code. Deletion removes your reservation and permanently retires the name to prevent impersonation. Local saved ideas can be removed individually. Data by Design LLC operates VeriFYD Handle.
"""


class Intent(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    age_band: Literal["13–17", "18+"]
    terms: Literal["handle-13-v1"]
    action: Literal["claim", "retrieve", "delete"]
    handle: str = Field(default="", max_length=25)


class VerifiedIntent(Intent):
    code: str = Field(pattern=r"^[0-9]{6}$")


@router.get("/terms", response_class=PlainTextResponse)
def terms():
    return TERMS


def _intent(data):
    _require_enabled()
    if os.getenv("VERIFYD_HANDLE_REGISTRATION_13_PLUS_ENABLED", "").lower() not in {"1", "true"}:
        raise HTTPException(404, "Registration unavailable.")
    email = data.email.strip().lower()
    if not is_valid_email(email):
        raise HTTPException(422, "Enter a valid email.")
    handle, lower = _validate_handle(data.handle) if data.action == "claim" else ("", "")
    owner = "handle-only:" + hashlib.sha256(email.encode()).hexdigest()
    return email, owner, handle, lower


def _ensure_challenges():
    _ensure_identity_schema()
    with get_db() as conn:
        conn.cursor().execute("""CREATE TABLE IF NOT EXISTS verifyd_handle_challenges (
            owner_key TEXT PRIMARY KEY, action TEXT NOT NULL, handle_lower TEXT NOT NULL,
            digest TEXT NOT NULL, sent_at TIMESTAMPTZ NOT NULL, attempts INT NOT NULL)""")


@router.post("/code")
def request_code(data: Intent):
    email, owner, _, lower = _intent(data)
    _ensure_challenges()
    code = generate_otp()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM verifyd_handle_challenges WHERE sent_at < NOW() - interval '10 minutes'")
        cur.execute("""INSERT INTO verifyd_handle_challenges VALUES (%s,%s,%s,%s,NOW(),0)
            ON CONFLICT (owner_key) DO UPDATE SET action=EXCLUDED.action,
            handle_lower=EXCLUDED.handle_lower, digest=EXCLUDED.digest, sent_at=NOW(), attempts=0
            WHERE verifyd_handle_challenges.sent_at < NOW() - interval '1 minute'
            RETURNING owner_key""", (owner, data.action, lower, encode_otp(code)))
        if not cur.fetchone():
            raise HTTPException(429, "Wait a minute before requesting another code.")
    if not send_otp_email(email, code):
        raise HTTPException(503, "Email delivery failed. Try again in a minute.")
    return {"sent": True}


@router.post("/verify")
def verify(data: VerifiedIntent, response: Response):
    email, owner, handle, lower = _intent(data)
    response.headers["Cache-Control"] = "no-store"
    _ensure_challenges()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1
            WHERE owner_key=%s AND action=%s AND handle_lower=%s AND attempts<5
            AND sent_at > NOW()-interval '10 minutes' RETURNING digest""", (owner, data.action, lower))
        row = cur.fetchone()
        if row and matches_otp(row["digest"], data.code):
            cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s", (owner,))
            return _apply(cur, data.action, email, owner, handle, lower)
    # Outside transaction so failed attempts persist.
    raise HTTPException(400, "Invalid or expired code. Request a new code if necessary.")


def _apply(cur, action, email, owner, handle, lower):
    cur.execute("""SELECT id,handle,handle_lower FROM verifyd_identities
        WHERE email_lower=%s AND status='handle_only' FOR UPDATE""", (owner,))
    existing = cur.fetchone()
    if action == "delete":
        cur.execute("DELETE FROM verifyd_identities WHERE email_lower=%s AND status='handle_only'", (owner,))
        return {"message": "You have no standalone reservation now."}
    if existing:
        return {"message": "Your registered handle is @" + existing["handle"] + ".", "certificate": issue(cur, existing["id"])}
    if action == "retrieve":
        return {"message": "No standalone reservation was found for this email."}
    # Share the existing case-insensitive unique index with every legacy writer.
    # The non-routable ownership key and inactive status isolate this row from login.
    cur.execute("SELECT 1 FROM verifyd_identities WHERE email_lower=%s", (email,))
    if cur.fetchone():
        return {"message": "This email already has a VeriFYD identity. Use its existing handle."}
    if _handle_history_reserved(cur, lower) or _school_managed_handle_reserved(cur, lower):
        return {"message": "That handle is reserved. Choose another."}
    now = _now_iso()
    cur.execute("""INSERT INTO verifyd_identities
        (id,email_lower,handle,handle_lower,display_name,status,can_receive_calls,email_verified,created_at,updated_at)
        VALUES (%s,%s,%s,%s,%s,'handle_only',FALSE,FALSE,%s,%s)
        ON CONFLICT DO NOTHING RETURNING id,handle""",
        ("handle_" + uuid.uuid4().hex, owner, handle, lower, handle, now, now))
    row = cur.fetchone()
    if not row:
        return {"message": "Reservation conflicted with another claim. Retrieve yours or try another name."}
    return {"message": "Registered @" + row["handle"] + ".", "certificate": issue(cur, row["id"])}

"""A name reservation grants no sign-in until explicit, verified activation."""
import hashlib
import os
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, StrictBool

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
    if data.action == "claim":
        from protected_handles import guard
        guard(lower)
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
    return _send_challenge(email, owner, data.action, lower)


def _send_challenge(email, owner, action, lower):
    _ensure_challenges()
    code = generate_otp()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM verifyd_handle_challenges WHERE sent_at < NOW() - interval '10 minutes'")
        cur.execute("""INSERT INTO verifyd_handle_challenges VALUES (%s,%s,%s,%s,NOW(),0)
            ON CONFLICT (owner_key) DO UPDATE SET action=EXCLUDED.action,
            handle_lower=EXCLUDED.handle_lower, digest=EXCLUDED.digest, sent_at=NOW(), attempts=0
            WHERE verifyd_handle_challenges.sent_at < NOW() - interval '1 minute'
            RETURNING owner_key""", (owner, action, lower, encode_otp(code)))
        if not cur.fetchone():
            if action == "activate":
                raise HTTPException(429, detail={"error": "code_recently_sent"})
            raise HTTPException(429, "Wait a minute before requesting another code.")
    if not send_otp_email(email, code):
        if action == "activate":
            raise HTTPException(503, detail={"error": "email_send_failed"})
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
        # Only reached after a valid, purpose-bound mailbox challenge.
        # Do not issue a session or change the registration or deletion paths.
        cur.execute("""SELECT i.id,i.handle,i.handle_lower
            FROM verifyd_identities i JOIN vf_org_requests r ON r.identity_id=i.id
            WHERE i.email_lower=%s AND i.status='active' AND i.email_verified
              AND i.organization_verified AND r.state='active'
              AND r.name=i.handle_lower AND r.email=i.email_lower
            FOR UPDATE OF i""",(email,))
        org = cur.fetchone()
        if org and not _school_managed_handle_reserved(cur, org["handle_lower"]):
            cur.execute("SELECT to_regclass('public.verifyd_safety_training_members') AS students")
            if cur.fetchone()["students"]:
                cur.execute("SELECT 1 FROM verifyd_safety_training_members WHERE identity_id=%s AND role='student' LIMIT 1", (org["id"],))
                if cur.fetchone():
                    raise HTTPException(403, detail={"error":"school_managed_account"})
            canonical = "@" + org["handle"]
            return {"message": "Your registered handle is " + canonical + ".",
                    "identity": {"identity_id": org["id"], "handle": canonical,
                                 "verification": {"email_verified": True, "organization_verified": True}},
                    "certificate": issue(cur, org["id"])}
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


# Separate from Intent: a registration/retrieval/deletion code must never
# authorize activation, and active accounts still sign in through Trust Voice.
class ActivationRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    handle: str = Field(min_length=3, max_length=25)
    adult_attestation: StrictBool
    confirm_activation: StrictBool


class ActivationProof(ActivationRequest):
    code: str = Field(pattern=r"^[0-9]{6}$")


def _activation_intent(data: ActivationRequest):
    # The parent router includes this module at import time.
    from trust_voice_handle_app import _RESERVED_REVIEW_EMAILS

    _require_enabled()
    if os.getenv("VERIFYD_RESERVED_HANDLE_ACTIVATION_ENABLED", "1").strip().lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(404, detail={"error": "activation_unavailable"})
    if not data.adult_attestation or not data.confirm_activation:
        raise HTTPException(422, detail={"error": "activation_confirmation_required"})
    email = data.email.strip().lower()
    if not is_valid_email(email):
        raise HTTPException(400, detail={"error": "invalid_email"})
    if email in _RESERVED_REVIEW_EMAILS:
        raise HTTPException(403, detail={"error": "personal_verified_account_required"})
    _, lower = _validate_handle(data.handle)
    from protected_handles import guard
    guard(lower)
    return email, "handle-only:" + hashlib.sha256(email.encode()).hexdigest(), lower


@router.post("/activate/code")
def request_activation_code(data: ActivationRequest, response: Response):
    response.headers["Cache-Control"] = "no-store"
    email, owner, lower = _activation_intent(data)
    # Never disclose whether an email owns this reservation before proof.
    return _send_challenge(email, owner, "activate", lower)


def _activate_reservation(cur, email, owner, lower):
    from trust_voice_handle_app import _check_personal_namespace

    # The unique email index also guards against a concurrent normal signup.
    cur.execute("SELECT 1 FROM verifyd_identities WHERE email_lower=%s", (email,))
    if cur.fetchone():
        raise HTTPException(409, detail={"error": "email_already_has_identity"})
    cur.execute("""SELECT id,handle FROM verifyd_identities
        WHERE email_lower=%s AND handle_lower=%s AND status='handle_only'
          AND NOT email_verified AND NOT identity_verified
          AND NOT organization_verified AND NOT can_receive_calls FOR UPDATE""",
        (owner, lower))
    record = cur.fetchone()
    if not record or not record["id"].startswith("handle_") or record["handle"].lower() != lower:
        raise HTTPException(409, detail={"error": "reservation_not_found"})
    identity_id = record["id"]
    _check_personal_namespace(cur, identity_id, lower)
    if _handle_history_reserved(cur, lower):
        raise HTTPException(409, detail={"error": "reserved_handle_unavailable"})

    # Keep the original ID, certificate, username casing and creation date.
    # The certificate service is optional, but an existing record must agree.
    cur.execute("SELECT to_regclass('public.verifyd_handle_certificates') AS present")
    if cur.fetchone()["present"]:
        cur.execute("""SELECT 1 FROM verifyd_handle_certificates
            WHERE (identity_id=%s AND handle_lower<>%s)
               OR (identity_id<>%s AND handle_lower=%s) LIMIT 1""",
            (identity_id, lower, identity_id, lower))
        if cur.fetchone():
            raise HTTPException(409, detail={"error": "certificate_handle_changed"})

    cur.execute("""UPDATE verifyd_identities
        SET email_lower=%s, email_verified=TRUE, verification_level='email_verified',
            status='active', updated_at=%s
        WHERE id=%s AND email_lower=%s AND handle_lower=%s AND status='handle_only'
        RETURNING handle""", (email, _now_iso(), identity_id, owner, lower))
    active = cur.fetchone()
    if not active:
        raise HTTPException(409, detail={"error": "reservation_not_found"})
    return {"activated": True, "handle": "@" + active["handle"], "sign_in_required": True}


@router.post("/activate/verify")
def verify_activation(data: ActivationProof, response: Response):
    response.headers["Cache-Control"] = "no-store"
    email, owner, lower = _activation_intent(data)
    _ensure_challenges()
    error = HTTPException(400, detail={"error": "invalid_verification_code"})
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1
            WHERE owner_key=%s AND action='activate' AND handle_lower=%s
              AND attempts<5 AND sent_at > NOW()-interval '10 minutes'
            RETURNING digest""", (owner, lower))
        row = cur.fetchone()
        if row and matches_otp(row["digest"], data.code):
            cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s", (owner,))
            # A rejected activation consumes this code without modifying the
            # reservation. Roll back the whole transaction on unexpected errors.
            cur.execute("SAVEPOINT handle_activation")
            try:
                return _activate_reservation(cur, email, owner, lower)
            except HTTPException as rejected:
                error = rejected
            except Exception as exc:
                if getattr(exc, "pgcode", None) != "23505":
                    raise
                error = HTTPException(409, detail={"error": "email_already_has_identity"})
            cur.execute("ROLLBACK TO SAVEPOINT handle_activation")
    # Raising after commit keeps the attempt limit and single-use semantics.
    raise error

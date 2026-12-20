"""Standalone personal Handle registration, using existing VeriFYD identities.

No new identity store, subscription bypass, school role grants or public
directory. Owner email is returned only for a valid ordinary owner session
or a newly completed email-code claim. Registration is opt-in.
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field, StrictBool

from database import get_db
from trust_voice_handle_registry_phase2 import (
    enabled as registry_enabled, ensure_schema, _normalize_existing, _seed_identity,
)

from trust_voice_handle_registration import router as registration_router

router = APIRouter(prefix="/trust-voice/handle-app", tags=["VeriFYD Handle"])
router.include_router(registration_router)
from trust_voice_handle_certificates import router as certificate_router, issue, enabled as certificates_enabled
router.include_router(certificate_router)
VERSION = "1.0.0"
_TRUE = {"1", "true", "yes", "on"}
_RESERVED_REVIEW_EMAILS = {"principal@vfvid.com", "appreview@vfvid.com", "slpdemo@vfvid.com"}


def enabled():
    return os.getenv("VERIFYD_HANDLE_APP_ENABLED", "0").strip().lower() in _TRUE and registry_enabled()


def _require_enabled():
    if not enabled():
        raise HTTPException(404, detail={"error": "handle_app_unavailable"})


class Registration(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    code: str = Field(min_length=6, max_length=12)
    handle: str = Field(min_length=3, max_length=25)
    display_name: str = Field(min_length=1, max_length=80)
    adult_attestation: StrictBool = False
    confirm_registration: StrictBool = False


def _personal_identity(identity):
    identity_id, handle = _normalize_existing(identity)
    email = str(identity.get("email_lower") or "").strip().lower()
    if not identity.get("email_verified") or not email or email in _RESERVED_REVIEW_EMAILS:
        raise HTTPException(403, detail={"error": "personal_verified_account_required"})
    return identity_id, handle, email


def _check_personal_namespace(cur, identity_id, handle):
    from trust_voice_identity import _school_managed_handle_reserved
    cur.execute("SELECT to_regclass('public.verifyd_safety_training_members') AS members")
    row = cur.fetchone()
    if row and row["members"]:
        cur.execute("""SELECT 1 FROM verifyd_safety_training_members
            WHERE identity_id=%s AND role='student' LIMIT 1""", (identity_id,))
        if cur.fetchone():
            raise HTTPException(403, detail={"error": "school_managed_account"})
    if _school_managed_handle_reserved(cur, handle):
        raise HTTPException(403, detail={"error": "school_managed_account"})


def _personal_certificate(identity):
    """Certificate-only recovery; no registry seeding or account permissions."""
    identity_id, handle, _ = _personal_identity(identity)
    with get_db() as conn:
        cur = conn.cursor()
        _check_personal_namespace(cur, identity_id, handle)
        certificate = issue(cur, identity_id)
        if not certificate:
            raise HTTPException(503, detail={"error": "certificate_unavailable"})
    return {"certificate": certificate, "handle": "@" + str(identity.get("handle") or handle)}


def _personal_owner(identity):
    """School-managed identities stay under their existing school workflow."""
    identity_id, handle, email = _personal_identity(identity)
    ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        _check_personal_namespace(cur, identity_id, handle)
        _seed_identity(cur, identity_id, handle, "authenticated_owner")
        certificate = issue(cur, identity_id)
    return {
        "certificate": certificate,
        "handle": "@" + str(identity.get("handle") or handle),
        "qualified_handle": "@" + handle + "@vfvid.com",
        "namespace": "vfvid.com",
        "email": email,
        "email_verified": True,
        "allocation": "existing_account",
        "registration_expires_at": None,
        "public_directory_added": False,
        "cross_service_permissions_granted": False,
        "retention": "while_account_active",
    }


@router.get("/health")
def health():
    return {"enabled": enabled(), "version": VERSION,
            "namespace": "vfvid.com", "identity_authority": "verifyd_identities",
            "external_federation_enabled": False}


@router.post("/register")
def register(payload: Registration, response: Response):
    _require_enabled()
    response.headers["Cache-Control"] = "no-store"
    if not payload.adult_attestation or not payload.confirm_registration:
        raise HTTPException(422, detail={"error": "registration_confirmation_required"})
    from trust_voice_identity import ClaimIdentityRequest, claim_identity
    from trust_voice_signaling import _identity_by_id
    email = payload.email.strip().lower()
    if email in _RESERVED_REVIEW_EMAILS:
        raise HTTPException(403, detail={"error": "personal_verified_account_required"})
    ensure_schema()
    # Use the same validated case-insensitive uniqueness, email-code consumption,
    # and protected school namespaces as Circle. No new account namespace.
    result = claim_identity(ClaimIdentityRequest(
        email=email, code=payload.code, handle=payload.handle,
        display_name=payload.display_name, display_emoji=""
    ))
    if not result.get("created"):
        # Do not use registration to issue a session to an existing account.
        return {"created": False, "sign_in_required": True}
    identity = _identity_by_id(result["identity"]["identity_id"])
    # If a transient registry failure occurs, the original verified account is
    # already created. Owner sign-in can safely retry registration of that row.
    return {"created": True, "record": _personal_owner(identity)}


@router.post("/owner")
def owner(response: Response, authorization: Optional[str] = Header(default=None)):
    full_owner_enabled = enabled()
    if not full_owner_enabled and not certificates_enabled():
        raise HTTPException(404, detail={"error": "handle_app_unavailable"})
    response.headers["Cache-Control"] = "no-store"
    from trust_voice_signaling import _token_from_authorization, _verify_token, _identity_by_id
    claims = _verify_token(_token_from_authorization(authorization))
    if claims.get("purpose") != "trust_voice_session":
        raise HTTPException(403, detail={"error": "personal_verified_account_required"})
    identity = _identity_by_id(str(claims.get("identity_id") or ""))
    if not identity:
        raise HTTPException(401, detail={"error": "invalid_session"})
    return {"record": _personal_owner(identity) if full_owner_enabled else _personal_certificate(identity)}

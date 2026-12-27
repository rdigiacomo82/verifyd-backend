"""Therapy 1.9 Android: explicit account trial and Play-verified non-consumable.
Disabled until storefront, legacy purchase migration and device QA are verified.
No subscription product, payment initiation, or client-supplied access time.
"""
import hashlib
import hmac
import logging
import base64
import binascii
import re
import threading
from datetime import datetime, timezone
import requests
import os
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_therapy_google_iap import (
    PACKAGE, PUBLISHER_ROOT, _identity, _obfuscated_id, _account_hmac_key,
    _service_file, _play_call, _token_hash, _flag,
)
from pathlib import Path

router = APIRouter(prefix="/trust-voice/therapy/lifetime", tags=["Therapy permanent access"])
PRODUCT = "verifyd_therapy_lifetime"
DAYS = 90


class Claim(BaseModel):
    purchase_token: str = Field(min_length=20, max_length=4096)


def _credentials_configured():
    """Explicit opt-in for the existing Circle publisher credential.

    The shared helper already namespaces the account HMAC with "therapy:".
    No credential contents are copied and all product/entitlement data stays
    scoped to Therapy. Without opt-in, a Circle fallback is forbidden.
    """
    path = os.getenv("VERIFYD_THERAPY_GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()
    key = os.getenv("VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET", "")
    circle_path = os.getenv("VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()
    circle_key = os.getenv("VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET", "")
    if _flag("VERIFYD_THERAPY_LIFETIME_SHARE_CIRCLE_PUBLISHER"):
        if not circle_path or (path and Path(path).resolve() != Path(circle_path).resolve()):
            return False
        if not Path(circle_path).is_file():
            return False
        return len(key or circle_key) >= 32 and len(_account_hmac_key()) >= 32
    return bool(
        path and _service_file() == path and Path(path).is_file()
        and (not circle_path or Path(path).resolve() != Path(circle_path).resolve())
        and len(key) >= 32 and key != circle_key and len(_account_hmac_key()) >= 32
    )


def _configured():
    return _flag("VERIFYD_THERAPY_LIFETIME_ENABLED") and _credentials_configured()


def _catalog_valid(product):
    """Only the authorized permanent-buy option at the approved US price."""
    if product.get("packageName") != PACKAGE or product.get("productId") != PRODUCT:
        return False
    for option in product.get("purchaseOptions", []):
        if (option.get("purchaseOptionId") != "lifetime-access"
                or option.get("state") != "ACTIVE"
                or "buyOption" not in option or "rentOption" in option
                or option["buyOption"].get("multiQuantityEnabled", False)):
            continue
        for region in option.get("regionalPricingAndAvailabilityConfigs", []):
            price = region.get("price") or {}
            if (region.get("regionCode") == "US" and region.get("availability") == "AVAILABLE"
                    and price.get("currencyCode") == "USD"
                    and str(price.get("units", "0")) == "4"
                    and price.get("nanos", 0) == 990000000):
                return True
    return False


def startup_catalog_preflight():
    """Read only; no purchases, acknowledgements, user IDs or database writes."""
    if not _flag("VERIFYD_THERAPY_LIFETIME_CATALOG_PREFLIGHT"):
        return
    log = logging.getLogger(__name__)
    _owner_diagnostic(log)
    try:
        if not _credentials_configured():
            log.warning("THERAPY_LIFETIME_CATALOG_PREFLIGHT RESULT=FAIL REASON=CONFIGURATION")
            return
        resource = _play_call("GET", f"{PUBLISHER_ROOT}/{PACKAGE}/oneTimeProducts/{PRODUCT}")
        if not _catalog_valid(resource):
            log.warning("THERAPY_LIFETIME_CATALOG_PREFLIGHT RESULT=FAIL REASON=CATALOG_MISMATCH")
            return
        log.warning("THERAPY_LIFETIME_CATALOG_PREFLIGHT RESULT=PASS PACKAGE=com.verifyd.therapy PRODUCT=verifyd_therapy_lifetime OPTION=lifetime-access US_PRICE=4.99")
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        # Only known fixed error codes, never exception content, tokens or URLs.
        reason = {"google_play_api_permission_error": "PERMISSIONS",
                  "google_play_auth_unavailable": "AUTH",
                  "google_play_purchase_not_valid": "CATALOG_NOT_FOUND"}.get(detail.get("error"), "API")
        log.warning("THERAPY_LIFETIME_CATALOG_PREFLIGHT RESULT=FAIL REASON=%s", reason)
    except Exception:
        log.warning("THERAPY_LIFETIME_CATALOG_PREFLIGHT RESULT=FAIL REASON=UNEXPECTED")


def _test_ids():
    return {x.strip() for x in os.getenv("VERIFYD_THERAPY_LIFETIME_TEST_IDS", "").split(",") if x.strip()}


def _test_owner_digest():
    """One private fallback when no immutable tester IDs have been configured."""
    digest = os.getenv("VERIFYD_THERAPY_LIFETIME_TEST_OWNER_SHA256", "").strip().lower()
    return digest if re.fullmatch(r"[0-9a-f]{64}", digest) else ""


def _owner_diagnostic(log):
    """Compare the optional handle without making it an access requirement."""
    owner = _test_owner_digest()
    handle = os.getenv("VERIFYD_THERAPY_LIFETIME_TEST_HANDLE_SHA256", "").strip().lower()
    if (_flag("VERIFYD_THERAPY_LIFETIME_PUBLIC") or not owner
            or not re.fullmatch(r"[0-9a-f]{64}", handle)):
        return
    try:
        # PostgreSQL built-ins only. Return a single boolean, never account fields.
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""SELECT EXISTS (
                SELECT 1 FROM verifyd_identities
                WHERE status = 'active' AND email_verified IS TRUE
                  AND encode(sha256(convert_to(email_lower, 'UTF8')), 'hex') = %s
                  AND encode(sha256(convert_to(handle_lower, 'UTF8')), 'hex') = %s
            ) AS matched""", (owner, handle))
            matched = cur.fetchone()["matched"]
        log.warning("THERAPY_LIFETIME_OWNER_PREFLIGHT MATCH=%s", "true" if matched else "false")
    except Exception:
        # A diagnostic cannot grant access, block sign-in or leak database details.
        log.warning("THERAPY_LIFETIME_OWNER_PREFLIGHT RESULT=UNAVAILABLE")


def _verified_email(actor):
    # Only the current row returned by the existing bearer-session verifier.
    # Never accept an email, hash, account ID or verification flag from a client.
    email = actor.get("email_lower")
    if (actor.get("status") != "active" or actor.get("email_verified") is not True
            or not isinstance(email, str)):
        return ""
    normalized = email.strip().lower()
    return normalized if re.fullmatch(r"[^@\s]+@[^@\s]+", normalized) else ""


def _verified_owner(actor):
    expected, email = _test_owner_digest(), _verified_email(actor)
    return bool(expected and email and hmac.compare_digest(
        hashlib.sha256(email.encode("utf-8")).hexdigest(), expected))


def _mode():
    if not _configured():
        return "closed"
    if _flag("VERIFYD_THERAPY_LIFETIME_PUBLIC"):
        if not _flag("VERIFYD_THERAPY_LIFETIME_LEGACY_MIGRATION_READY"):
            return "closed"
        return "public_configured"
    if _flag("VERIFYD_THERAPY_LIFETIME_TRIAL_SIGNUPS"):
        return "trial_signups"
    return "test_only" if _test_ids() or _test_owner_digest() else "closed"


@router.get("/readiness")
def readiness(response: Response):
    """Deployment smoke check; no secret values, store calls, or DB writes."""
    response.headers["Cache-Control"] = "no-store"
    return {"state": _mode()}


def _authorized_actor(authorization, *, trial_request=False):
    actor = _identity(authorization)
    identity = str(actor.get("id") or "")
    if not identity:
        raise HTTPException(401, "Sign in to Therapy")
    mode = _mode()
    if mode == "closed":
        raise HTTPException(503, "Therapy lifetime billing is not ready")
    ids = _test_ids()
    if identity in ids:
        return identity, "tester"
    if mode == "public_configured":
        return identity, "public"
    if not ids and _verified_owner(actor):
        # Operator-only UTC start, never a client date. The existing verified
        # owner may exercise the signed Play UI for 15 minutes before launch.
        window = os.getenv("VERIFYD_THERAPY_LIFETIME_OWNER_CHECKOUT_START", "")
        if (mode == "trial_signups" and re.fullmatch(r"[0-9]{10}", window)
                and 0 <= datetime.now(timezone.utc).timestamp() - int(window) < 900):
            return identity, "owner_checkout"
        return identity, "tester"
    if trial_request and mode == "trial_signups" and _verified_email(actor):
        return identity, "trial_only"
    raise HTTPException(403, "Therapy lifetime billing is not enabled for this account")


def _schema():
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS therapy_lifetime_trials (
            identity_id TEXT PRIMARY KEY, started_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
        cur.execute("""CREATE TABLE IF NOT EXISTS therapy_lifetime_play_owners (
            purchase_hash TEXT PRIMARY KEY, identity_id TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
        # Intentionally no public write route. Populate only after verifying prior
        # paid-download evidence, using an audited migration/support process.
        cur.execute("""CREATE TABLE IF NOT EXISTS therapy_lifetime_legacy (
            identity_id TEXT PRIMARY KEY, evidence_ref TEXT NOT NULL UNIQUE,
            granted_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")


def _status(cur, identity):
    cur.execute("SELECT 1 FROM therapy_lifetime_legacy WHERE identity_id=%s", (identity,))
    if cur.fetchone():
        return {"state": "permanent", "legacy": True}
    cur.execute("""SELECT started_at + INTERVAL '2160 hours' AS expires,
                   started_at + INTERVAL '2160 hours' > NOW() AS active
                   FROM therapy_lifetime_trials WHERE identity_id=%s""", (identity,))
    row = cur.fetchone()
    if row is None:
        return {"state": "not_started"}
    return {"state": "trial" if row["active"] else "expired", "expires_at": row["expires"].isoformat()}


def _trial_response(result, access):
    if access == "owner_checkout" and result["state"] in {"trial", "not_started", "expired"}:
        return {"state": "expired", "notice": (
            "Google Play test only. Use Test card, always approves. Cancel if a real "
            "payment method appears. Your trial dates have not changed.")}
    if access != "trial_only":
        return result
    response = {**result, "trial_only": True, "can_start_trial": result["state"] == "not_started"}
    if result["state"] == "expired":
        # Older clients interpret expired as an invitation to launch Play checkout.
        response.update(state="unavailable",
                        notice="Your 90-day trial has ended. Purchases are not available yet.")
    return response


@router.get("/status")
def status(authorization: Optional[str] = Header(None)):
    identity, access = _authorized_actor(authorization, trial_request=True)
    _schema()
    with get_db() as conn:
        result = _status(conn.cursor(), identity)
    return {**_trial_response(result, access), "account": _obfuscated_id(identity), "product": PRODUCT, "trial_days": DAYS}


@router.post("/start")
def start(authorization: Optional[str] = Header(None)):
    identity, access = _authorized_actor(authorization, trial_request=True)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        current = _status(cur, identity)
        if access == "owner_checkout":
            return _trial_response(current, access)
        if current["state"] == "not_started":
            cur.execute("INSERT INTO therapy_lifetime_trials(identity_id) VALUES (%s) ON CONFLICT DO NOTHING", (identity,))
        return _trial_response(_status(cur, identity), access)


def _product_url(token):
    return (f"{PUBLISHER_ROOT}/{quote(PACKAGE, safe='')}/purchases/products/"
            f"{quote(PRODUCT, safe='')}/tokens/{quote(token, safe='')}")


def _validated_purchase(resource, expected, test_allowed):
    if resource.get("purchaseState") != 0 or resource.get("consumptionState") != 0:
        return False
    if resource.get("productId") not in (None, PRODUCT) or resource.get("quantity", 1) != 1:
        return False
    if not hmac.compare_digest(str(resource.get("obfuscatedExternalAccountId") or ""), expected):
        return False
    if resource.get("purchaseType") == 0 and not test_allowed:
        return False
    if resource.get("acknowledgementState") not in (0, 1):
        return False
    return True


@router.post("/verify")
def verify(claim: Claim, authorization: Optional[str] = Header(None)):
    identity, access = _authorized_actor(authorization)
    preview = access == "owner_checkout"
    test_allowed = access == "tester" or preview
    url = _product_url(claim.purchase_token)
    purchase = _play_call("GET", url)
    if preview and (type(purchase.get("purchaseType")) is not int or purchase["purchaseType"] != 0):
        raise HTTPException(403, "This checkout test needs a Google Play test purchase")
    if not _validated_purchase(purchase, _obfuscated_id(identity), test_allowed):
        raise HTTPException(403, "No verified permanent purchase for this account")
    _schema()
    # Durable ownership, atomic on duplicate claim. Never store raw purchase tokens.
    digest = _token_hash(claim.purchase_token)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""INSERT INTO therapy_lifetime_play_owners(purchase_hash,identity_id)
                        VALUES (%s,%s) ON CONFLICT DO NOTHING""", (digest, identity))
        cur.execute("SELECT identity_id FROM therapy_lifetime_play_owners WHERE purchase_hash=%s", (digest,))
        if cur.fetchone()["identity_id"] != identity:
            raise HTTPException(403, "Purchase belongs to another account")
    needs_ack = purchase["acknowledgementState"] == 0
    if needs_ack:
        _play_call("POST", url + ":acknowledge", {})
        purchase = _play_call("GET", url)
        if preview and (type(purchase.get("purchaseType")) is not int or purchase["purchaseType"] != 0):
            raise HTTPException(503, "Google Play did not confirm a test purchase")
        if not _validated_purchase(purchase, _obfuscated_id(identity), test_allowed) or purchase["acknowledgementState"] != 1:
            raise HTTPException(503, "Purchase acknowledgement not confirmed")
    if preview:
        logging.getLogger(__name__).warning("THERAPY_PLAY_TEST RESULT=%s",
                                        "ACKNOWLEDGED" if needs_ack else "REVERIFIED")
    # A fresh Play query is required on refresh/restore; a revoked/refunded
    # transaction cannot grant permanent access merely from its historical hash.
    return {"state": "permanent"}

# Apple-only, isolated from Play credentials, access decisions and production flags.
_APPLE_VERIFY_SLOTS = threading.BoundedSemaphore(4)
_APPLE_RECEIPT_ENDPOINT = "https://buy.itunes.apple.com/verifyReceipt"


def _apple_ready():
    if not _flag("VERIFYD_THERAPY_LIFETIME_APPLE_ENABLED"):
        raise HTTPException(503, "Apple access verification is not ready")


@router.get("/apple-clock")
def apple_clock(response: Response):
    _apple_ready()
    response.headers["Cache-Control"] = "no-store"
    return {"unix_seconds": int(datetime.now(timezone.utc).timestamp())}


class LegacyReceipt(BaseModel):
    receipt: str = Field(min_length=8, max_length=262144)


def _legacy_receipt_result(payload):
    code = payload.get("status")
    # Sandbox receipts never grant a prior paid-download entitlement.
    if code == 21007:
        return {"legacy": False}
    if code != 0 or payload.get("environment") != "Production":
        raise HTTPException(403, "Receipt verification was not confirmed")
    receipt = payload.get("receipt") or {}
    if receipt.get("bundle_id") != "com.verifyd.therapy":
        raise HTTPException(403, "Receipt does not match Therapy")
    version = str(receipt.get("original_application_version") or "")
    if not re.fullmatch(r"[1-9][0-9]{0,8}", version):
        raise HTTPException(403, "Original purchase version unavailable")
    return {"legacy": int(version) < 14}


@router.post("/apple-legacy-receipt")
def apple_legacy_receipt(claim: LegacyReceipt, response: Response):
    """For iOS 15 only (StoreKit AppTransaction unavailable).
    Forward the app receipt to Apple's documented legacy receipt verifier.
    Never log, persist, return or forward it elsewhere. No new purchase occurs.
    """
    _apple_ready()
    response.headers["Cache-Control"] = "no-store"
    try:
        decoded = base64.b64decode(claim.receipt, validate=True)
        if not decoded or len(decoded) > 196608:
            raise ValueError()
    except (binascii.Error, ValueError):
        raise HTTPException(400, "Receipt format invalid")
    if not _APPLE_VERIFY_SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Please try again shortly")
    try:
        try:
            answer = requests.post(_APPLE_RECEIPT_ENDPOINT,
                                   json={"receipt-data": claim.receipt, "exclude-old-transactions": True},
                                   timeout=(4, 10), allow_redirects=False)
            if answer.status_code != 200:
                raise HTTPException(503, "Apple receipt verification unavailable")
            payload = answer.json()
            if not isinstance(payload, dict):
                raise ValueError()
        except (requests.RequestException, ValueError):
            raise HTTPException(503, "Apple receipt verification unavailable")
        return _legacy_receipt_result(payload)
    finally:
        _APPLE_VERIFY_SLOTS.release()

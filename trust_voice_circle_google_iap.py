"""VeriFYD Circle Google Play subscriptions.

Fail-closed: this router grants access only after the Play Developer API validates
an active subscription and a short-lived Circle account ticket binds it to the user.
Keep service-account JSON and the account HMAC key in Render secret files/env only.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import requests
from fastapi import APIRouter, Header, HTTPException
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token, service_account
from pydantic import BaseModel, Field

from database import get_db
from trust_voice_messages import _identity_from_bearer

router = APIRouter(prefix="/trust-voice/google-iap", tags=["Circle Google Play IAP"])
log = logging.getLogger("verifyd.circle.google_iap")

PACKAGE = "com.verifyd.circle"
PRODUCT = "verifyd_circle_monthly"
BASE_PLAN = "monthly"
PUBLISHER_SCOPE = "https://www.googleapis.com/auth/androidpublisher"
PUBLISHER_ROOT = "https://androidpublisher.googleapis.com/androidpublisher/v3/applications"


class CheckoutTicket(BaseModel):
    session_ticket: str = Field(min_length=32, max_length=256)
    obfuscated_account_id: str = Field(min_length=64, max_length=64)


class VerifyRequest(CheckoutTicket):
    purchase_token: str = Field(min_length=20, max_length=4096)
    product_id: str = Field(min_length=1, max_length=100)


class PubSubPush(BaseModel):
    message: dict
    subscription: Optional[str] = None


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _service_file() -> str:
    return os.getenv("VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()


def _account_hmac_key() -> bytes:
    return os.getenv("VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET", "").encode("utf-8")


def _notifications_configured() -> bool:
    return bool(
        _flag("VERIFYD_CIRCLE_GOOGLE_IAP_NOTIFICATIONS_ENABLED")
        and os.getenv("VERIFYD_CIRCLE_GOOGLE_RTDN_AUDIENCE", "").strip()
        and os.getenv("VERIFYD_CIRCLE_GOOGLE_RTDN_SERVICE_ACCOUNT_EMAIL", "").strip()
    )


def _configured() -> bool:
    path = _service_file()
    return bool(
        _flag("VERIFYD_CIRCLE_GOOGLE_IAP_ENABLED")
        and _notifications_configured()
        and path and Path(path).is_file()
        and len(_account_hmac_key()) >= 32
    )


def _checkout_allowed(identity_id: str) -> bool:
    # Fail closed until explicit public rollout. Use immutable Circle identity IDs.
    if _flag("VERIFYD_CIRCLE_GOOGLE_IAP_PUBLIC_CHECKOUT"):
        return True
    allowed = {v.strip() for v in os.getenv(
        "VERIFYD_CIRCLE_GOOGLE_IAP_TEST_IDENTITY_IDS", "").split(",") if v.strip()}
    return bool(identity_id and identity_id in allowed)


def _ready() -> None:
    if not _configured():
        raise HTTPException(503, detail={"error": "google_iap_not_configured"})


def _identity(authorization: Optional[str]) -> dict:
    actor = _identity_from_bearer(authorization)
    if not actor or actor.get("status", "active") != "active":
        raise HTTPException(401, detail={"error": "signed_in_circle_account_required"})
    return actor


def _obfuscated_id(identity_id: str) -> str:
    return hmac.new(_account_hmac_key(), identity_id.encode("utf-8"), hashlib.sha256).hexdigest()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _ticket_hash(ticket: str) -> str:
    return hashlib.sha256(ticket.encode("utf-8")).hexdigest()


def _schema() -> None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_google_iap_tickets (
                ticket_hash TEXT PRIMARY KEY,
                circle_identity_id TEXT NOT NULL,
                obfuscated_account_id TEXT NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL,
                used_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_google_iap_owners (
                purchase_token_hash TEXT PRIMARY KEY,
                circle_identity_id TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_google_iap_entitlements (
                purchase_token_hash TEXT PRIMARY KEY,
                circle_identity_id TEXT NOT NULL,
                package_name TEXT NOT NULL CHECK (package_name='com.verifyd.circle'),
                product_id TEXT NOT NULL CHECK (product_id='verifyd_circle_monthly'),
                base_plan_id TEXT NOT NULL CHECK (base_plan_id='monthly'),
                subscription_state TEXT NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL,
                entitlement_active BOOLEAN NOT NULL DEFAULT FALSE,
                verified_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_circle_google_iap_entitlement_user
            ON circle_google_iap_entitlements(circle_identity_id, entitlement_active, expires_at DESC)""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_google_iap_notifications (
                message_id TEXT PRIMARY KEY,
                notification_type TEXT NOT NULL,
                purchase_token_hash TEXT,
                received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")


def _publisher_token() -> str:
    try:
        credentials = service_account.Credentials.from_service_account_file(
            _service_file(), scopes=[PUBLISHER_SCOPE])
        credentials.refresh(GoogleAuthRequest())
        if not credentials.token:
            raise RuntimeError("publisher token missing")
        return credentials.token
    except Exception:
        log.exception("Google Play service-account authentication failed")
        raise HTTPException(503, detail={"error": "google_play_auth_unavailable"})


def _play_call(method: str, url: str, payload: Optional[dict] = None) -> dict:
    headers = {"Authorization": "Bearer " + _publisher_token(), "Accept": "application/json"}
    try:
        response = requests.request(method, url, json=payload, headers=headers, timeout=(5, 20))
    except requests.RequestException:
        log.warning("Google Play Developer API request failed")
        raise HTTPException(503, detail={"error": "google_play_api_unavailable"})
    if response.status_code in (400, 404):
        raise HTTPException(400, detail={"error": "google_play_purchase_not_valid"})
    if response.status_code in (401, 403):
        log.error("Google Play Developer API rejected the configured service account (%s)", response.status_code)
        raise HTTPException(503, detail={"error": "google_play_api_permission_error"})
    if response.status_code < 200 or response.status_code >= 300:
        log.warning("Google Play Developer API returned status %s", response.status_code)
        raise HTTPException(503, detail={"error": "google_play_api_unavailable"})
    try:
        return response.json() if response.content else {}
    except ValueError:
        raise HTTPException(502, detail={"error": "google_play_response_invalid"})


def _subscription(token: str) -> dict:
    url = (f"{PUBLISHER_ROOT}/{quote(PACKAGE, safe='')}/purchases/subscriptionsv2/tokens/"
           f"{quote(token, safe='')}")
    return _play_call("GET", url)


def _parse_expiry(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.astimezone(timezone.utc)
    except Exception:
        raise HTTPException(400, detail={"error": "google_play_expiration_missing"})


def _state(resource: dict) -> tuple[str, datetime, bool, str]:
    state = str(resource.get("subscriptionState") or "")
    identifiers = resource.get("externalAccountIdentifiers") or {}
    account_id = str(identifiers.get("obfuscatedExternalAccountId") or "")
    items = resource.get("lineItems") or []
    matching = [item for item in items if item.get("productId") == PRODUCT]
    if not matching:
        raise HTTPException(400, detail={"error": "google_play_product_mismatch"})
    offer_details = matching[0].get("offerDetails") or {}
    if offer_details.get("basePlanId") != BASE_PLAN:
        raise HTTPException(400, detail={"error": "google_play_base_plan_mismatch"})
    expiry = _parse_expiry(str(matching[0].get("expiryTime") or ""))
    allowed_states = {"SUBSCRIPTION_STATE_ACTIVE", "SUBSCRIPTION_STATE_IN_GRACE_PERIOD",
                      "SUBSCRIPTION_STATE_CANCELED"}
    active = state in allowed_states and expiry > datetime.now(timezone.utc)
    return state, expiry, active, account_id


def _acknowledge(token: str) -> None:
    url = (f"{PUBLISHER_ROOT}/{quote(PACKAGE, safe='')}/purchases/subscriptions/"
           f"{quote(PRODUCT, safe='')}/tokens/{quote(token, safe='')}:acknowledge")
    _play_call("POST", url, {})


@router.get("/config")
def config(authorization: Optional[str] = Header(None)):
    actor = _identity(authorization)
    return {"package_name": PACKAGE, "product_id": PRODUCT, "base_plan_id": BASE_PLAN,
            "verification_ready": _configured() and _checkout_allowed(str(actor.get("id") or "")),
            "purchase_method": "google_play_only"}


@router.post("/session")
def create_session(authorization: Optional[str] = Header(None)):
    """Issue a three-minute, one-use ticket for the verified Android app link."""
    _ready()
    actor = _identity(authorization)
    identity_id = str(actor.get("id") or "")
    if not identity_id:
        raise HTTPException(401, detail={"error": "identity_not_found"})
    if not _checkout_allowed(identity_id):
        raise HTTPException(403, detail={"error": "google_play_checkout_not_enabled_for_account"})
    ticket = secrets.token_urlsafe(32)
    obfuscated = _obfuscated_id(identity_id)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO circle_google_iap_tickets(ticket_hash,circle_identity_id,
                obfuscated_account_id,expires_at)
            VALUES (%s,%s,%s,NOW()+INTERVAL '3 minutes')
            """, (_ticket_hash(ticket), identity_id, obfuscated))
    return {"session_ticket": ticket, "obfuscated_account_id": obfuscated,
            "expires_in_seconds": 180, "package_name": PACKAGE,
            "product_id": PRODUCT, "base_plan_id": BASE_PLAN}


@router.post("/checkout-ready")
def checkout_ready(payload: CheckoutTicket):
    """Authorize the native Play sheet without consuming the verification ticket."""
    _ready()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT circle_identity_id, obfuscated_account_id FROM circle_google_iap_tickets
            WHERE ticket_hash=%s AND used_at IS NULL AND expires_at>NOW()""",
                    (_ticket_hash(payload.session_ticket),))
        ticket = cur.fetchone()
    if not ticket:
        raise HTTPException(401, detail={"error": "billing_session_expired"})
    if (not _checkout_allowed(str(ticket["circle_identity_id"]))
            or not hmac.compare_digest(str(ticket["obfuscated_account_id"]), payload.obfuscated_account_id)):
        raise HTTPException(403, detail={"error": "billing_account_not_authorized"})
    return {"checkout_ready": True}


@router.post("/verify")
def verify(payload: VerifyRequest):
    """Verify a Play purchase token, bind it to its Circle user and acknowledge it."""
    _ready()
    if payload.product_id != PRODUCT:
        raise HTTPException(400, detail={"error": "google_play_product_mismatch"})
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT circle_identity_id,obfuscated_account_id FROM circle_google_iap_tickets
            WHERE ticket_hash=%s AND used_at IS NULL AND expires_at>NOW()
            FOR UPDATE
            """, (_ticket_hash(payload.session_ticket),))
        ticket = cur.fetchone()
        if not ticket:
            raise HTTPException(401, detail={"error": "billing_session_expired"})
        identity_id = str(ticket["circle_identity_id"])
        if not _checkout_allowed(identity_id):
            raise HTTPException(403, detail={"error": "google_play_checkout_not_enabled_for_account"})
        expected_obfuscated = str(ticket["obfuscated_account_id"])
        if not hmac.compare_digest(expected_obfuscated, payload.obfuscated_account_id):
            raise HTTPException(403, detail={"error": "billing_account_mismatch"})
        resource = _subscription(payload.purchase_token)
        state, expiry, active, google_account = _state(resource)
        if not hmac.compare_digest(expected_obfuscated, google_account):
            raise HTTPException(403, detail={"error": "google_play_account_mismatch"})
        if not active:
            raise HTTPException(403, detail={"error": "google_play_subscription_inactive"})
        token_hash = _token_hash(payload.purchase_token)
        cur.execute("""
            INSERT INTO circle_google_iap_owners(purchase_token_hash,circle_identity_id)
            VALUES (%s,%s) ON CONFLICT DO NOTHING
            """, (token_hash, identity_id))
        cur.execute("""SELECT circle_identity_id FROM circle_google_iap_owners
            WHERE purchase_token_hash=%s FOR UPDATE""", (token_hash,))
        owner = cur.fetchone()
        if not owner or str(owner["circle_identity_id"]) != identity_id:
            raise HTTPException(409, detail={"error": "google_purchase_claimed_by_other_account"})
        acknowledgement = str(resource.get("acknowledgementState") or "")
        if acknowledgement != "ACKNOWLEDGEMENT_STATE_ACKNOWLEDGED":
            _acknowledge(payload.purchase_token)
        cur.execute("""
            INSERT INTO circle_google_iap_entitlements
              (purchase_token_hash,circle_identity_id,package_name,product_id,base_plan_id,
               subscription_state,expires_at,entitlement_active)
            VALUES (%s,%s,%s,%s,%s,%s,%s,TRUE)
            ON CONFLICT (purchase_token_hash) DO UPDATE SET
              subscription_state=EXCLUDED.subscription_state,
              expires_at=EXCLUDED.expires_at,entitlement_active=EXCLUDED.entitlement_active,
              verified_at=NOW()
            WHERE circle_google_iap_entitlements.circle_identity_id=EXCLUDED.circle_identity_id
            """, (token_hash, identity_id, PACKAGE, PRODUCT, BASE_PLAN, state, expiry))
        if cur.rowcount != 1:
            raise HTTPException(409, detail={"error": "google_purchase_owner_conflict"})
        cur.execute("UPDATE circle_google_iap_tickets SET used_at=NOW() WHERE ticket_hash=%s",
                    (_ticket_hash(payload.session_ticket),))
    return {"entitlement_active": True, "product_id": PRODUCT,
            "expires_at": expiry.isoformat()}


@router.get("/status")
def status(authorization: Optional[str] = Header(None)):
    _ready()
    actor = _identity(authorization)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT expires_at FROM circle_google_iap_entitlements
            WHERE circle_identity_id=%s AND package_name=%s AND product_id=%s
              AND entitlement_active=TRUE AND expires_at>NOW()
            ORDER BY expires_at DESC LIMIT 1
            """, (str(actor["id"]), PACKAGE, PRODUCT))
        row = cur.fetchone()
    return {"entitlement_active": bool(row), "product_id": PRODUCT,
            "expires_at": row["expires_at"].isoformat() if row else None}


def _verify_pubsub_oidc(authorization: Optional[str]) -> None:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, detail={"error": "pubsub_auth_required"})
    audience = os.environ["VERIFYD_CIRCLE_GOOGLE_RTDN_AUDIENCE"].strip()
    expected_email = os.environ["VERIFYD_CIRCLE_GOOGLE_RTDN_SERVICE_ACCOUNT_EMAIL"].strip()
    try:
        claims = id_token.verify_oauth2_token(
            authorization.split(None, 1)[1], GoogleAuthRequest(), audience=audience)
    except Exception:
        raise HTTPException(401, detail={"error": "pubsub_auth_invalid"})
    if claims.get("email") != expected_email or claims.get("email_verified") is not True:
        raise HTTPException(401, detail={"error": "pubsub_sender_invalid"})


@router.post("/notifications")
def rtdn(payload: PubSubPush, authorization: Optional[str] = Header(None)):
    """Authenticated Pub/Sub push handler; re-reads current status from Google."""
    if not _notifications_configured():
        raise HTTPException(503, detail={"error": "google_iap_notifications_not_configured"})
    _verify_pubsub_oidc(authorization)
    message = payload.message or {}
    message_id = str(message.get("messageId") or "")
    encoded = str(message.get("data") or "")
    if not message_id or not encoded:
        raise HTTPException(400, detail={"error": "pubsub_message_invalid"})
    try:
        event = json.loads(base64.b64decode(encoded, validate=True).decode("utf-8"))
    except Exception:
        raise HTTPException(400, detail={"error": "pubsub_payload_invalid"})
    # Shared, authenticated Google Pub/Sub ingress. Never apply a Therapy notification
    # to Circle. The Therapy handler also verifies the configured sender and audience.
    if event.get("packageName") == "com.verifyd.therapy" and _flag("VERIFYD_THERAPY_SHARED_RTDN"):
        from trust_voice_therapy_google_iap import rtdn as therapy_notification, PubSubPush as TherapyPush
        return therapy_notification(TherapyPush(message=message), authorization)
    if event.get("packageName") != PACKAGE:
        return {"accepted": True, "ignored": True}
    if event.get("testNotification"):
        log.info("Google Play authenticated RTDN test notification accepted")
        return {"accepted": True, "test_notification": True}
    subscription_event = event.get("subscriptionNotification") or {}
    voided = event.get("voidedPurchaseNotification") or {}
    if subscription_event:
        if subscription_event.get("subscriptionId") not in (None, PRODUCT):
            return {"accepted": True, "ignored": True}
        notification_type = str(subscription_event.get("notificationType") or "unknown")
        purchase_token = str(subscription_event.get("purchaseToken") or "")
    elif voided.get("productType") == 1:
        notification_type = "voided_subscription"
        purchase_token = str(voided.get("purchaseToken") or "")
    else:
        return {"accepted": True, "ignored": True}
    if not purchase_token:
        raise HTTPException(400, detail={"error": "purchase_token_missing"})
    if not _configured():
        raise HTTPException(503, detail={"error": "google_iap_not_configured"})
    resource = _subscription(purchase_token)
    state, expiry, active, _ = _state(resource)
    token_hash = _token_hash(purchase_token)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO circle_google_iap_notifications(message_id,notification_type,purchase_token_hash)
            VALUES (%s,%s,%s) ON CONFLICT (message_id) DO NOTHING RETURNING message_id
            """, (message_id, notification_type, token_hash))
        if not cur.fetchone():
            return {"accepted": True, "duplicate": True}
        cur.execute("""SELECT circle_identity_id FROM circle_google_iap_owners
            WHERE purchase_token_hash=%s FOR UPDATE""", (token_hash,))
        owner = cur.fetchone()
        if owner:
            cur.execute("""
                INSERT INTO circle_google_iap_entitlements
                  (purchase_token_hash,circle_identity_id,package_name,product_id,base_plan_id,
                   subscription_state,expires_at,entitlement_active)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (purchase_token_hash) DO UPDATE SET
                  subscription_state=EXCLUDED.subscription_state,
                  expires_at=EXCLUDED.expires_at,
                  entitlement_active=EXCLUDED.entitlement_active,verified_at=NOW()
                WHERE circle_google_iap_entitlements.circle_identity_id=EXCLUDED.circle_identity_id
                """, (token_hash, str(owner["circle_identity_id"]), PACKAGE, PRODUCT,
                      BASE_PLAN, state, expiry, active))
            if cur.rowcount != 1:
                raise HTTPException(409, detail={"error": "google_purchase_owner_conflict"})
    return {"accepted": True, "entitlement_active": active}

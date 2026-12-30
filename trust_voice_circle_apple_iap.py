"""VeriFYD Circle Apple IAP — signed transaction entitlement service.

Disabled by default. Trust only Apple's official server library (>=3.1.2),
Apple roots provisioned by Render as secret files, and an authenticated
Trust Voice persistent session. Neither client-supplied paid flags nor
unverified JWT claims ever create entitlements.

Production rollout must include App Store Server Notifications V2 and periodic
App Store Server API reconciliation; both are essential to refunds/renewals.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from database import get_db
from trust_voice_messages import _identity_from_bearer
import trust_voice_reviewer_login as review_login
from circle_apple_schedule import lifespan as circle_billing_lifespan

router = APIRouter(prefix="/trust-voice/apple-iap", tags=["Circle Apple IAP"], lifespan=circle_billing_lifespan)
log = logging.getLogger("verifyd.circle.apple_iap")

BUNDLE = "com.verifyd.circle"
PRODUCT = "com.verifyd.circle.monthly"
APPLE_APP_ID = 6826285833
_verifiers = {}

class TransactionClaim(BaseModel):
    transaction_jws: str = Field(min_length=40, max_length=65536)

class NotificationRequest(BaseModel):
    signedPayload: str = Field(min_length=40, max_length=262144)

def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")

def _enabled() -> bool:
    return _flag("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")

def _review_sandbox() -> bool:
    return _flag("VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED")

def _sandbox_only() -> bool:
    return _review_sandbox() and not _enabled()

def _verification_environments() -> tuple[str, ...]:
    """Environments allowed to process actual purchases, never delivery probes."""
    if not _enabled():
        return ("Sandbox",) if _review_sandbox() else ()
    if _review_sandbox() or _sandbox_ids():
        return ("Production", "Sandbox")
    return ("Production",)

def _sandbox_ids() -> set[str]:
    return {s.strip() for s in os.getenv(
        "VERIFYD_CIRCLE_APPLE_IAP_SANDBOX_ACCOUNT_IDS", "").split(",") if s.strip()}

def _environment(obj) -> Optional[str]:
    value = getattr(obj, "environment", None)
    return getattr(value, "value", value)

def _notifications_on() -> bool:
    return _flag("VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED")

def _roots() -> list[str]:
    return [x.strip() for x in os.getenv("VERIFYD_CIRCLE_APPLE_ROOT_CERT_PATHS", "").split(",") if x.strip()]

def _configured() -> bool:
    """Do not advertise checkout before signed notifications and verifier exist."""
    if not ((_enabled() or _review_sandbox()) and _notifications_on() and _roots()):
        return False
    if not all(Path(p).is_file() for p in _roots()):
        return False
    try:
        import appstoreserverlibrary  # noqa: F401
        for environment in _verification_environments():
            _load_verifier(environment)
    except Exception:
        return False
    return True

def _configured_for(actor: dict) -> bool:
    return _configured() and (_enabled() or _sandbox_allowed(str(actor["id"]), actor))

def _require_ready(actor: Optional[dict] = None) -> None:
    if not (_configured() if actor is None else _configured_for(actor)):
        raise HTTPException(503, detail={"error": "apple_iap_not_configured"})

def _user(authorization: Optional[str]) -> dict:
    identity = _identity_from_bearer(authorization)
    if not identity or identity.get("status", "active") != "active":
        raise HTTPException(401, detail={"error": "signed_in_circle_account_required"})
    return identity

def _sandbox_allowed(identity_id: str, actor: Optional[dict] = None) -> bool:
    # App Review and test purchases may use a valid signed Sandbox transaction.
    # A sandbox receipt must not unlock ordinary production accounts.
    if identity_id in _sandbox_ids():
        return True
    # _identity_from_bearer verifies the session, then reloads the active
    # verifyd_identities row. Never use client fields, token claims or a handle alone.
    return bool(
        _review_sandbox()
        and actor
        and identity_id
        and str(actor.get("id") or "") == identity_id
        and actor.get("status") == "active"
        and actor.get("email_verified") in (True, 1)
        and actor.get("email_lower") == review_login._REVIEW_EMAIL
        and actor.get("handle_lower") == review_login._REVIEW_HANDLE
        and review_login._review_enabled()
        and review_login._password_spec() is not None
    )

def _verifier(environment: str):
    if environment not in _verification_environments():
        raise ValueError("invalid_apple_environment")
    _require_ready()
    return _load_verifier(environment)

def _load_verifier(environment: str):
    if environment not in _verification_environments():
        raise ValueError("invalid_apple_environment")
    return _build_verifier(environment)

def _build_verifier(environment: str):
    # Delivery probes may use a verifier before checkout opens. Never enable
    # SDK local-test or Xcode modes, which accept unsigned test fixtures.
    if environment not in ("Sandbox", "Production") or not _notifications_on() or not _roots():
        raise ValueError("invalid_apple_environment")
    # No network download or unverified roots; use Apple's official DER certs.
    from appstoreserverlibrary.models.Environment import Environment
    from appstoreserverlibrary.signed_data_verifier import SignedDataVerifier
    # Detect a replaced root even when the mounted filename hasn't changed.
    files = [(path, Path(path).stat()) for path in _roots()]
    key = (environment, tuple((p, st.st_ino, st.st_mtime_ns, st.st_size) for p, st in files),
           _sandbox_only())
    if key not in _verifiers:
        # Accept the packaged Apple G3 certificate as PEM, retaining configured DER roots.
        from ssl import PEM_cert_to_DER_cert
        from hashlib import sha256
        from cryptography import x509
        certificates = []
        for p, _ in files:
            cert = Path(p).read_bytes()
            is_pem = cert.startswith(b"-----BEGIN CERTIFICATE-----")
            if is_pem:
                cert = PEM_cert_to_DER_cert(cert.decode("ascii"))
            if is_pem or _sandbox_only():
                if sha256(cert).hexdigest() != "63343abfb89a6a03ebb57e9b3f5fa7be7c4f5c756f3017b3a8c488c3653e9179":
                    raise ValueError("invalid_apple_root")
            # The SDK constructor itself does not parse DER trust anchors.
            parsed = x509.load_der_x509_certificate(cert)
            now = datetime.now(timezone.utc)
            if not (parsed.subject == parsed.issuer
                    and parsed.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
                    and parsed.not_valid_before_utc <= now < parsed.not_valid_after_utc):
                raise ValueError("invalid_apple_root")
            certificates.append(cert)
        _verifiers[key] = SignedDataVerifier(
            certificates, True,
            Environment.PRODUCTION if environment == "Production" else Environment.SANDBOX,
            BUNDLE, APPLE_APP_ID if environment == "Production" else None,
        )
    return _verifiers[key]

def _verify_signed_transaction(jws: str):
    """Verify cryptographic JWS, chain, bundle, app, environment and dates."""
    for environment in _verification_environments():
        try:
            transaction = _verifier(environment).verify_and_decode_signed_transaction(jws)
        except Exception:
            continue
        if _environment(transaction) != environment:
            raise HTTPException(400, detail={"error": "apple_environment_mismatch"})
        if transaction.bundleId != BUNDLE or transaction.productId != PRODUCT:
            raise HTTPException(400, detail={"error": "wrong_apple_product"})
        if not transaction.originalTransactionId or not transaction.transactionId:
            raise HTTPException(400, detail={"error": "invalid_apple_transaction"})
        if type(transaction.expiresDate) is not int:
            raise HTTPException(400, detail={"error": "apple_expiration_missing"})
        try:
            expires = datetime.fromtimestamp(transaction.expiresDate / 1000, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise HTTPException(400, detail={"error": "invalid_apple_expiration"})
        ownership = str(getattr(transaction.inAppOwnershipType, "value",
                                transaction.inAppOwnershipType) or "")
        if ownership not in ("PURCHASED", "FAMILY_SHARED"):
            raise HTTPException(400, detail={"error": "apple_ownership_unrecognized"})
        return {
            "environment": environment,
            "original": str(transaction.originalTransactionId),
            "transaction_id": str(transaction.transactionId),
            "expires": expires,
            "revoked": transaction.revocationDate is not None,
            "ownership": ownership,
            "signed_date": getattr(transaction, "signedDate", None),
        }
    raise HTTPException(400, detail={"error": "apple_signature_verification_failed"})

def _schema():
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_apple_subscription_owners (
                environment TEXT NOT NULL CHECK (environment IN ('Production','Sandbox')),
                original_transaction_id TEXT NOT NULL,
                circle_identity_id TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(environment,original_transaction_id)
            )""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_apple_subscription_transactions (
                environment TEXT NOT NULL CHECK (environment IN ('Production','Sandbox')),
                transaction_id TEXT NOT NULL,
                original_transaction_id TEXT NOT NULL,
                circle_identity_id TEXT NOT NULL,
                product_id TEXT NOT NULL CHECK (product_id = 'com.verifyd.circle.monthly'),
                bundle_id TEXT NOT NULL CHECK (bundle_id = 'com.verifyd.circle'),
                ownership_type TEXT NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL,
                revoked BOOLEAN NOT NULL DEFAULT FALSE,
                recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(environment,transaction_id)
            )""")
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_circle_iap_by_identity
            ON circle_apple_subscription_transactions
            (circle_identity_id,environment,original_transaction_id,expires_at DESC)""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_apple_notifications (
                environment TEXT NOT NULL,
                notification_uuid TEXT NOT NULL,
                notification_type TEXT NOT NULL,
                received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(environment,notification_uuid)
            )""")
        # Refunds can arrive BEFORE the customer's first /verify request.
        # Keep the signed, verified revocation even when no Circle owner exists.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_apple_subscription_revocations (
                environment TEXT NOT NULL CHECK (environment IN ('Production','Sandbox')),
                transaction_id TEXT NOT NULL,
                original_transaction_id TEXT NOT NULL,
                notification_uuid TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(environment,transaction_id)
            )""")
        # Keep business-event ordering even after a refund is reversed.
        # Receipt arrival time and transaction expiration are not event order.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS circle_apple_subscription_lifecycle (
                environment TEXT NOT NULL CHECK (environment IN ('Production','Sandbox')),
                transaction_id TEXT NOT NULL,
                original_transaction_id TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK (event_type IN ('REFUND','REVOKE','REFUND_REVERSED')),
                signed_date BIGINT NOT NULL,
                PRIMARY KEY(environment,transaction_id)
            )""")

def _apply_lifecycle(cur, tx: dict, event: str, signed_date: int, event_id: str) -> bool:
    """Apply verified events under the original transaction lock before _record.

    Return False to skip stale/conflicting changes. Only an explicit newer
    refund reversal can clear a known refund, never a Family Sharing revoke.
    """
    if event not in ("REFUND", "REVOKE", "REFUND_REVERSED"):
        if not tx["revoked"]:
            cur.execute("""
                SELECT 1 FROM circle_apple_subscription_revocations
                WHERE environment=%s AND transaction_id=%s
                """, (tx["environment"], tx["transaction_id"]))
            return cur.fetchone() is None
        event = "REVOKE" if tx["ownership"] == "FAMILY_SHARED" else "REFUND"
    if type(signed_date) is not int or signed_date <= 0:
        raise HTTPException(400, detail={"error": "invalid_apple_event_date"})
    reverse = event == "REFUND_REVERSED"
    if reverse and (tx["revoked"] or tx["ownership"] != "PURCHASED"):
        return False
    key = (tx["environment"], tx["transaction_id"], tx["original"])
    cur.execute("""
        SELECT event_type, signed_date, original_transaction_id
        FROM circle_apple_subscription_lifecycle
        WHERE environment=%s AND transaction_id=%s FOR UPDATE
        """, key[:2])
    previous = cur.fetchone()
    if previous:
        if (previous["original_transaction_id"] != tx["original"]
                or previous["event_type"] == "REVOKE"
                or previous["signed_date"] > signed_date
                or (reverse and previous["signed_date"] == signed_date)):
            return False
    elif reverse:
        # Old tombstones have no signed timestamp or type. Reconcile those
        # separately rather than unlocking a revoke of unknown origin.
        cur.execute("""
            SELECT 1 FROM circle_apple_subscription_revocations
            WHERE environment=%s AND transaction_id=%s
            UNION ALL SELECT 1 FROM circle_apple_subscription_transactions
            WHERE environment=%s AND transaction_id=%s AND revoked=TRUE
            LIMIT 1
            """, key[:2] * 2)
        if cur.fetchone():
            return False
    cur.execute("""
        INSERT INTO circle_apple_subscription_lifecycle
        (environment,transaction_id,original_transaction_id,event_type,signed_date)
        VALUES (%s,%s,%s,%s,%s)
        ON CONFLICT (environment,transaction_id) DO UPDATE SET
            event_type=EXCLUDED.event_type,signed_date=EXCLUDED.signed_date
        """, (*key, event, signed_date))
    if reverse:
        if previous:
            cur.execute("""
                DELETE FROM circle_apple_subscription_revocations
                WHERE environment=%s AND transaction_id=%s AND original_transaction_id=%s
                """, key)
            cur.execute("""
                UPDATE circle_apple_subscription_transactions SET revoked=FALSE
                WHERE environment=%s AND transaction_id=%s AND original_transaction_id=%s
                  AND ownership_type='PURCHASED'
                """, key)
    else:
        cur.execute("""
            INSERT INTO circle_apple_subscription_revocations
            (environment,transaction_id,original_transaction_id,notification_uuid)
            VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING
            """, (*key, event_id))
    return True

def _record(cur, owner: str, tx: dict, revoked_override: bool = False):
    cur.execute("""
        INSERT INTO circle_apple_subscription_transactions
        (environment,transaction_id,original_transaction_id,circle_identity_id,
         product_id,bundle_id,ownership_type,expires_at,revoked)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (environment, transaction_id) DO UPDATE SET
            revoked = circle_apple_subscription_transactions.revoked OR EXCLUDED.revoked,
            recorded_at = NOW()
        WHERE circle_apple_subscription_transactions.circle_identity_id = EXCLUDED.circle_identity_id
          AND circle_apple_subscription_transactions.original_transaction_id = EXCLUDED.original_transaction_id
        """, (tx["environment"], tx["transaction_id"], tx["original"],
              owner, PRODUCT, BUNDLE, tx["ownership"], tx["expires"],
              tx["revoked"] or revoked_override))
    if cur.rowcount != 1:
        raise HTTPException(409, detail={"error": "apple_transaction_owner_conflict"})

def _status_for(cur, actor: dict, environment: Optional[str] = None):
    user_id = str(actor["id"])
    # A claim must be satisfied by its own environment, even if a test
    # account has an active subscription in the other one.
    production = _enabled() and environment in (None, "Production")
    sandbox = environment in (None, "Sandbox") and _sandbox_allowed(user_id, actor)
    # Latest verified renewal per original transaction; no falling back to an
    # older, unrevoked transaction if a newer renewal was refunded.
    cur.execute("""
        WITH latest AS (
            SELECT DISTINCT ON (environment,original_transaction_id)
                environment,original_transaction_id,expires_at,revoked
            FROM circle_apple_subscription_transactions
            WHERE circle_identity_id=%s
            ORDER BY environment,original_transaction_id,expires_at DESC,recorded_at DESC
        )
        SELECT environment,expires_at FROM latest
        WHERE expires_at>NOW() AND revoked=FALSE
          AND ((environment='Production' AND %s=TRUE)
               OR (environment='Sandbox' AND %s=TRUE))
        ORDER BY (environment='Production') DESC,expires_at DESC LIMIT 1
        """, (user_id, production, sandbox))
    row = cur.fetchone()
    if row and ((row["environment"] == "Production" and production) or
                (row["environment"] == "Sandbox" and sandbox)):
        return row
    return None

@router.get("/config")
def config(authorization: Optional[str] = Header(None)):
    # Authentication is required, even for readiness, to avoid confusing
    # public /voice browsing with an active iOS native subscription.
    actor = _user(authorization)
    return {"product_id": PRODUCT, "bundle_id": BUNDLE,
            "verification_ready": _configured_for(actor),
            "purchase_method": "apple_storekit_only"}

@router.get("/status")
def status(authorization: Optional[str] = Header(None)):
    actor = _user(authorization)
    _require_ready(actor)
    _schema()
    with get_db() as conn:
        row = _status_for(conn.cursor(), actor)
    return {"product_id": PRODUCT, "entitlement_active": bool(row),
            "environment": row["environment"] if row else None,
            "expires_at": row["expires_at"].isoformat() if row else None}

@router.post("/verify")
def verify(payload: TransactionClaim, authorization: Optional[str] = Header(None)):
    actor = _user(authorization)
    _require_ready(actor)
    tx = _verify_signed_transaction(payload.transaction_jws)
    if tx["environment"] not in _verification_environments():
        raise HTTPException(400, detail={"error": "apple_environment_mismatch"})
    if tx["environment"] == "Sandbox" and not _sandbox_allowed(str(actor["id"]), actor):
        raise HTTPException(403, detail={"error": "sandbox_account_not_authorized"})
    if tx["expires"] <= datetime.now(timezone.utc) or tx["revoked"]:
        raise HTTPException(403, detail={"error": "apple_subscription_inactive"})
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",
                    ("apple-iap:"+tx["environment"]+":"+tx["original"],))
        cur.execute("""
            SELECT 1 FROM circle_apple_subscription_revocations
            WHERE environment=%s AND transaction_id=%s
            LIMIT 1
            """, (tx["environment"], tx["transaction_id"]))
        if cur.fetchone():
            raise HTTPException(403, detail={"error": "apple_transaction_refunded_or_revoked"})
        cur.execute("""
            INSERT INTO circle_apple_subscription_owners
            (environment,original_transaction_id,circle_identity_id)
            VALUES (%s,%s,%s) ON CONFLICT DO NOTHING
            """, (tx["environment"], tx["original"], str(actor["id"])))
        fresh_owner = cur.rowcount == 1
        cur.execute("""
            SELECT circle_identity_id FROM circle_apple_subscription_owners
            WHERE environment=%s AND original_transaction_id=%s FOR UPDATE
            """, (tx["environment"], tx["original"]))
        record = cur.fetchone()
        if not record or str(record["circle_identity_id"]) != str(actor["id"]):
            raise HTTPException(409, detail={"error": "apple_purchase_claimed_by_other_account"})
        _record(cur, str(actor["id"]), tx)
        row = _status_for(cur, actor, tx["environment"])
    log.info("circle_apple_verify environment=%s owner=%s active=%s", tx["environment"],
             "new" if fresh_owner else "existing", bool(row))
    return {"entitlement_active": bool(row), "product_id": PRODUCT,
            "environment": tx["environment"],
            "expires_at": row["expires_at"].isoformat() if row else None}

def _decode_notification(jws: str):
    """Allow signed delivery probes before checkout, never a prelaunch charge."""
    environments = _verification_environments()
    if environments:
        _require_ready()
    elif not _notifications_on() or not _roots():
        raise HTTPException(503, detail={"error": "apple_iap_not_configured"})
    names = list(environments or ("Production", "Sandbox"))
    for name in names:
        if name in environments:
            verifier = _verifier(name)
        else:
            try:
                verifier = _build_verifier(name)
            except Exception:
                raise HTTPException(503, detail={"error": "apple_iap_not_configured"})
        try:
            matched = verifier.verify_and_decode_notification(jws)
        except Exception as exc:
            # A signed production TEST can arrive while review-only mode is
            # active. Never promote an invalid signature to a production retry.
            if (environments == ("Sandbox",) and name == "Sandbox"
                    and getattr(getattr(exc, "status", None), "name", None) == "INVALID_ENVIRONMENT"):
                names.append("Production")
            continue
        if not getattr(matched, "notificationUUID", None):
            break
        event = getattr(matched, "notificationType", None)
        event = str(getattr(event, "value", event) or "").split(".")[-1].upper()
        data = getattr(matched, "data", None)
        if data is not None and (_environment(data) != name or getattr(data, "bundleId", None) != BUNDLE
                or (name == "Production" and getattr(data, "appAppleId", None) != APPLE_APP_ID)):
            raise HTTPException(400, detail={"error": "apple_environment_mismatch"})
        if name not in environments and event != "TEST":
            raise HTTPException(503, detail={"error": "apple_iap_not_configured"})
        if not event or (event == "TEST" and data is None):
            break
        return matched, name, event
    raise HTTPException(400, detail={"error": "invalid_apple_notification"})

@router.post("/notifications")
def signed_notification(payload: NotificationRequest):
    """Only Apple's cryptographically verified Notification V2 is accepted."""
    matched, environment, event = _decode_notification(payload.signedPayload)
    if event == "TEST":
        log.info("circle_apple_test accepted environment=%s", environment)
        return {"accepted": True, "test": True, "environment": environment}
    data = getattr(matched, "data", None)
    signed_tx = getattr(data, "signedTransactionInfo", None) if data else None
    signed_renewal = getattr(data, "signedRenewalInfo", None) if data else None
    renewal = None
    if signed_renewal:
        try:
            renewal = _verifier(environment).verify_and_decode_renewal_info(signed_renewal)
        except Exception:
            raise HTTPException(400, detail={"error": "invalid_apple_renewal"})
        if _environment(renewal) != environment or getattr(renewal, "productId", None) != PRODUCT:
            raise HTTPException(400, detail={"error": "invalid_apple_renewal"})
    tx = None
    if signed_tx:
        tx = _verify_signed_transaction(signed_tx)
        if tx["environment"] != environment:
            raise HTTPException(400, detail={"error": "apple_environment_mismatch"})
        if renewal and getattr(renewal, "originalTransactionId", None) != tx["original"]:
            raise HTTPException(400, detail={"error": "invalid_apple_renewal"})
    if event in ("REFUND", "REVOKE", "REFUND_REVERSED") and not tx:
        raise HTTPException(400, detail={"error": "invalid_apple_transaction"})
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO circle_apple_notifications(environment,notification_uuid,notification_type)
            VALUES (%s,%s,%s) ON CONFLICT DO NOTHING RETURNING notification_uuid
            """, (environment, str(matched.notificationUUID), event))
        if not cur.fetchone():
            return {"accepted": True, "duplicate": True}
        if tx:
            # Serialize against a concurrent initial claim: no verified old JWS
            # can slip in after a refund but before an account is known.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",
                        ("apple-iap:"+environment+":"+tx["original"],))
            if not _apply_lifecycle(cur, tx, event, getattr(matched, "signedDate", None),
                                    str(matched.notificationUUID)):
                return {"accepted": True, "duplicate": False, "ignored": True}
            cur.execute("""SELECT circle_identity_id
                FROM circle_apple_subscription_owners
                WHERE environment=%s AND original_transaction_id=%s FOR UPDATE
                """, (environment, tx["original"]))
            owner = cur.fetchone()
            if owner:
                _record(cur, str(owner["circle_identity_id"]), tx,
                        revoked_override=(event in ("REFUND","REVOKE")))
    return {"accepted": True, "duplicate": False}

"""One scheduled pass over existing Circle owners. No routes or scheduler on import.

Set VERIFYD_CIRCLE_APPLE_RECONCILE_MODE to check (read only) or apply, and
VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT to Sandbox or Production. Use
separate jobs, with the matching IAP flags, Apple roots and server API key.
Before either mode, provision the updated router schema including its lifecycle
table. The worker requires no DDL privileges and never creates an owner.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re


_PREFIX = "VERIFYD_CIRCLE_APPLE_"
_OWNERS = """
    SELECT o.original_transaction_id, o.circle_identity_id
    FROM circle_apple_subscription_owners o
    JOIN verifyd_identities i ON i.id::text=o.circle_identity_id
    WHERE i.status='active' AND o.environment=%s
"""


def _client(iap, environment):
    from appstoreserverlibrary.api_client import AppStoreServerAPIClient
    from appstoreserverlibrary.models.Environment import Environment

    key = Path(os.environ[_PREFIX + "SERVER_KEY_PATH"])
    kid = os.environ[_PREFIX + "SERVER_KEY_ID"].strip()
    issuer = os.environ[_PREFIX + "SERVER_ISSUER_ID"].strip()
    if not (key.is_absolute() and key.is_file() and kid and issuer):
        raise ValueError("missing_server_api_configuration")
    return AppStoreServerAPIClient(key.read_bytes(), kid, issuer, iap.BUNDLE,
                                   Environment(environment))


def _owners(iap, environment):
    # Do not hold a database connection during network or OCSP requests.
    after = ""
    while True:
        with iap.get_db() as conn:
            cur = conn.cursor()
            cur.execute(_OWNERS + """
                AND o.original_transaction_id>%s
                ORDER BY o.original_transaction_id LIMIT 100
            """, (environment, after))
            rows = cur.fetchall()
        if not rows:
            return
        for row in rows:
            after = row["original_transaction_id"]
            owner = row["circle_identity_id"]
            # A background job has no authenticated reviewer session.
            if environment == "Sandbox" and not iap._sandbox_allowed(owner):
                continue
            yield after, owner
        if len(rows) < 100:
            return


def _verified(iap, verifier, result, environment, original):
    if (iap._environment(result) != environment or result.bundleId != iap.BUNDLE
            or (result.appAppleId != iap.APPLE_APP_ID
                and not (environment == "Sandbox" and result.appAppleId is None))):
        raise ValueError("wrong_app")
    # Apple returns all subscriptions for the customer, including other groups.
    matches = [item for group in result.data for item in group.lastTransactions
               if item.originalTransactionId == original]
    if len(matches) != 1:
        raise ValueError("missing_or_ambiguous_subscription")
    item = matches[0]
    if not (item.signedTransactionInfo and item.signedRenewalInfo):
        raise ValueError("incomplete_status")
    tx = verifier.verify_and_decode_signed_transaction(item.signedTransactionInfo)
    renewal = verifier.verify_and_decode_renewal_info(item.signedRenewalInfo)
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    for part in (tx, renewal):
        if (iap._environment(part) != environment or part.productId != iap.PRODUCT
                or part.originalTransactionId != original or type(part.signedDate) is not int
                or not 0 < part.signedDate <= now + 300_000):
            raise ValueError("invalid_signed_subscription")
    ownership = getattr(tx.inAppOwnershipType, "value", tx.inAppOwnershipType)
    if (tx.bundleId != iap.BUNDLE or not re.fullmatch(r"[0-9]{1,64}", tx.transactionId or "")
            or ownership not in ("PURCHASED", "FAMILY_SHARED")
            or type(tx.expiresDate) is not int or tx.expiresDate <= 0):
        raise ValueError("invalid_transaction")
    # Status alone never grants access, extends a grace period or revokes.
    # Preserve the router's signed expiry policy for expired/billing-retry rows.
    if not isinstance(item.status, int) or isinstance(item.status, bool):
        raise ValueError("invalid_status")
    revoked = tx.revocationDate is not None
    if revoked:
        if (item.status != 5 or type(tx.revocationDate) is not int
                or not 0 < tx.revocationDate <= tx.signedDate):
            raise ValueError("invalid_revocation")
    elif item.status not in (1, 2, 3) or (item.status == 1) != (tx.expiresDate > now):
        raise ValueError("unsupported_or_inconsistent_status")
    return {"environment": environment, "original": original, "transaction_id": tx.transactionId,
            "ownership": ownership, "signed_date": tx.signedDate, "revoked": revoked,
            "revocation_date": tx.revocationDate,
            "expires": datetime.fromtimestamp(tx.expiresDate / 1000, tz=timezone.utc)}


def _apply(iap, owner, tx):
    env, original = tx["environment"], tx["original"]
    with iap.get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",
                    ("apple-iap:" + env + ":" + original,))
        cur.execute(_OWNERS + """
            AND o.original_transaction_id=%s FOR UPDATE OF o FOR SHARE OF i
        """, (env, original))
        current = cur.fetchone()
        if not current or current["circle_identity_id"] != owner:
            raise ValueError("owner_changed")
        if tx["revoked"]:
            # The signed revocation and the transaction must commit together.
            # A regenerated JWS must not advance a historical refund past
            # a newer REFUND_REVERSED notice. Use Apple's signed event time.
            event = "REVOKE" if tx["ownership"] == "FAMILY_SHARED" else "REFUND"
            if not iap._apply_lifecycle(cur, tx, event, tx["revocation_date"],
                                        "reconcile:" + str(tx["revocation_date"])):
                return False
        else:
            cur.execute("""
                SELECT 1 FROM circle_apple_subscription_revocations
                WHERE environment=%s AND transaction_id=%s
            """, (env, tx["transaction_id"]))
            if cur.fetchone():
                # Only a verified REFUND_REVERSED event can remove a tombstone.
                raise ValueError("revocation_pending_review")
            # Ignore a duplicate active/expired transaction. Rewriting recorded_at
            # on each pass could reorder equal-expiry transactions.
            cur.execute("""
                SELECT circle_identity_id, original_transaction_id, ownership_type,
                       expires_at, revoked
                FROM circle_apple_subscription_transactions
                WHERE environment=%s AND transaction_id=%s FOR UPDATE
            """, (env, tx["transaction_id"]))
            existing = cur.fetchone()
            if existing:
                if (existing["circle_identity_id"] != owner
                        or existing["original_transaction_id"] != original
                        or existing["ownership_type"] != tx["ownership"]
                        or existing["expires_at"] != tx["expires"] or existing["revoked"]):
                    raise ValueError("existing_transaction_conflict")
                return False
        iap._record(cur, owner, tx)
        return True


def main():
    mode = os.getenv(_PREFIX + "RECONCILE_MODE", "off")
    if mode == "off":
        print("circle_apple_reconcile disabled")
        return 0
    env = os.getenv(_PREFIX + "RECONCILE_ENVIRONMENT")
    if mode not in ("check", "apply") or env not in ("Production", "Sandbox"):
        print("circle_apple_reconcile invalid_configuration")
        return 2
    checked = written = failed = 0
    try:
        import trust_voice_circle_apple_iap as iap

        if env not in iap._verification_environments() or (env == "Sandbox" and not iap._sandbox_ids()):
            raise ValueError("environment_disabled")
        verifier = iap._verifier(env)
        client = _client(iap, env)
        for original, owner in _owners(iap, env):
            checked += 1
            try:
                if not owner or not re.fullmatch(r"[0-9]{1,64}", original):
                    raise ValueError("invalid_owner_record")
                result = client.get_all_subscription_statuses(original)
                tx = _verified(iap, verifier, result, env, original)
                if mode == "apply" and _apply(iap, owner, tx):
                    written += 1
            except Exception as exc:
                # Never print exception text, URLs, signed data or identifiers.
                failed += 1
                if getattr(exc, "http_status_code", None) in (401, 403, 429):
                    break
    except Exception:
        print("circle_apple_reconcile setup_or_database_error")
        return 2
    print(f"circle_apple_reconcile {env} {mode} checked={checked} written={written} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    # HTTP debug logging would expose Apple transaction IDs in URL paths.
    logging.disable(logging.CRITICAL)
    raise SystemExit(main())

"""Offline endpoint tests. Only the Apple SDK, bearer lookup and database are simulated."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import sys
from types import ModuleType, SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
# Import real root validation before the SDK-only module patch.
from cryptography import x509

# The existing contract suite likewise isolates this router from DB/ML imports.
db = ModuleType("database")
db.get_db = MagicMock()
messages = ModuleType("trust_voice_messages")
messages._identity_from_bearer = MagicMock()
with patch.dict(sys.modules, {"database": db, "trust_voice_messages": messages}):
    import trust_voice_circle_apple_iap as iap

CERT = Path(__file__).resolve().parents[1] / "certificates" / "AppleRootCA-G3.pem"
APP_REVIEW = dict(id="review-id", status="active", email_verified=True,
                  email_lower=iap.review_login._REVIEW_EMAIL,
                  handle_lower=iap.review_login._REVIEW_HANDLE)
ORDINARY = dict(id="other-id", status="active", email_verified=True,
                email_lower="other@example.invalid", handle_lower="ordinary")
CLAIM = iap.TransactionClaim(transaction_jws="s" * 48)
EVENT = iap.NotificationRequest(signedPayload="e" * 48)
AUTH = "Bearer test-session"


class TestCircleReviewSandbox(unittest.TestCase):
    def replacing(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        iap._verifiers.clear()
        self.addCleanup(iap._verifiers.clear)
        # Mock process settings and the SDK. Do not connect to Apple or Render.
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.flags = {"VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED",
                      "VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED"}
        self.replacing(iap, "_flag", side_effect=self.flags.__contains__)
        self.replacing(iap, "_roots", return_value=[str(CERT)])
        self.login = self.replacing(iap.review_login, "_review_enabled", return_value=True)
        self.password = self.replacing(iap.review_login, "_password_spec", return_value=object())
        self.actor = self.replacing(iap, "_identity_from_bearer", return_value=APP_REVIEW)
        self.schema = self.replacing(iap, "_schema")
        self.db = self.replacing(iap, "get_db")
        self.cur = self.db.return_value.__enter__.return_value.cursor.return_value
        self.cur.rowcount = 1
        self.expires = datetime.now(timezone.utc) + timedelta(minutes=30)
        self.tx = Obj(bundleId=iap.BUNDLE, productId=iap.PRODUCT, environment="Sandbox",
                      originalTransactionId="original", transactionId="transaction",
                      expiresDate=int(self.expires.timestamp() * 1000),
                      revocationDate=None, inAppOwnershipType="PURCHASED")
        self.sdk = MagicMock()
        self.sdk.verify_and_decode_signed_transaction.return_value = self.tx
        self.event = Obj(notificationUUID="event", notificationType="REFUND", signedDate=1700000000000,
                         data=Obj(signedTransactionInfo="signed-tx", signedRenewalInfo=None,
                                  environment="Sandbox", bundleId=iap.BUNDLE, appAppleId=None))
        self.sdk.verify_and_decode_notification.return_value = self.event
        self.factory = MagicMock(return_value=self.sdk)
        modules = patch.dict(sys.modules, {
            "appstoreserverlibrary": ModuleType("appstoreserverlibrary"),
            "appstoreserverlibrary.models.Environment": Obj(
                Environment=Obj(PRODUCTION="Production", SANDBOX="Sandbox")),
            "appstoreserverlibrary.signed_data_verifier": Obj(SignedDataVerifier=self.factory),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def rejected(self, code, fn, *args):
        with self.assertRaises(HTTPException) as raised:
            fn(*args)
        self.assertEqual(raised.exception.status_code, code)
        return raised.exception.detail["error"]

    def test_disabled_by_default(self):
        self.flags.clear()
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.rejected(503, iap.verify, CLAIM, AUTH)
        self.rejected(503, iap.status, AUTH)
        self.rejected(503, iap.signed_notification, EVENT)
        self.factory.assert_not_called()
        self.db.assert_not_called()

    def test_existing_login_and_exact_verified_db_row_required(self):
        for key, value in (("status", "disabled"), ("email_lower", "other@example.invalid"),
                           ("handle_lower", "other"), ("email_verified", False),
                           ("email_verified", "false"), ("id", "")):
            with self.subTest(field=key):
                self.actor.return_value = {**APP_REVIEW, key: value}
                if key == "status":
                    self.rejected(401, iap.config, AUTH)
                else:
                    self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.actor.return_value = APP_REVIEW
        self.login.return_value = False
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.login.return_value = True
        self.password.return_value = None
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.actor.return_value = None
        self.rejected(401, iap.config, None)
        self.rejected(401, iap.status, None)
        self.rejected(401, iap.verify, CLAIM, None)

    def test_ordinary_account_cannot_start_or_use_sandbox(self):
        self.actor.return_value = ORDINARY
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.rejected(503, iap.status, AUTH)
        self.rejected(503, iap.verify, CLAIM, AUTH)
        self.sdk.verify_and_decode_signed_transaction.assert_not_called()
        self.db.assert_not_called()

    def test_existing_explicit_sandbox_allowlist_remains_available(self):
        self.actor.return_value = ORDINARY
        with patch.dict(os.environ, {"VERIFYD_CIRCLE_APPLE_IAP_SANDBOX_ACCOUNT_IDS": "other-id"}):
            self.assertTrue(iap.config(AUTH)["verification_ready"])
        self.assertFalse(iap.config(AUTH)["verification_ready"])

    def test_notification_switch_library_verifier_and_pinned_root_required(self):
        self.flags.remove("VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED")
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED")
        with patch.dict(sys.modules, {"appstoreserverlibrary": None}):
            self.assertFalse(iap.config(AUTH)["verification_ready"])
        with patch.object(iap, "_roots", return_value=[]):
            self.assertFalse(iap.config(AUTH)["verification_ready"])
        with patch.object(iap, "_roots", return_value=[str(CERT) + ".missing"]):
            self.assertFalse(iap.config(AUTH)["verification_ready"])
        with patch.object(Path, "read_bytes", return_value=b"invalid DER"):
            self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.factory.assert_not_called()
        self.factory.side_effect = ValueError("verifier could not initialize")
        self.assertFalse(iap.config(AUTH)["verification_ready"])

    def test_review_config_and_verified_claim_with_status(self):
        result = iap.config(AUTH)
        self.assertTrue(result["verification_ready"])
        self.assertEqual(result["product_id"], iap.PRODUCT)
        self.assertEqual(result["purchase_method"], "apple_storekit_only")
        self.assertEqual(self.factory.call_args.args[1:], (True, "Sandbox", iap.BUNDLE, None))
        self.cur.fetchone.side_effect = [None, {"circle_identity_id": "review-id"},
                                         {"environment": "Sandbox", "expires_at": self.expires}]
        result = iap.verify(CLAIM, AUTH)
        self.sdk.verify_and_decode_signed_transaction.assert_called_once_with(CLAIM.transaction_jws)
        self.assertTrue(result["entitlement_active"])
        self.assertEqual(result["environment"], "Sandbox")
        self.assertEqual(self.cur.execute.call_args.args[1], ("review-id", False, True))
        self.assertIn("circle_apple_subscription_transactions", str(self.cur.execute.call_args_list))

    def test_status_excludes_production_and_cannot_fall_back_after_revocation(self):
        self.cur.fetchone.return_value = None
        self.assertFalse(iap.status(AUTH)["entitlement_active"])
        sql, parameters = self.cur.execute.call_args.args
        self.assertEqual(parameters, ("review-id", False, True))
        self.assertIn("environment='Production' AND %s=TRUE", sql)
        self.assertIn("environment='Sandbox' AND %s=TRUE", sql)
        self.assertIn("expires_at>NOW() AND revoked=FALSE", sql)
        self.assertIn("DISTINCT ON (environment,original_transaction_id)", sql)

    def test_production_or_bad_signature_rejected_without_retrying_production(self):
        self.sdk.verify_and_decode_signed_transaction.side_effect = ValueError("environment mismatch")
        self.sdk.verify_and_decode_notification.side_effect = ValueError("environment mismatch")
        self.rejected(400, iap.verify, CLAIM, AUTH)
        self.rejected(400, iap.signed_notification, EVENT)
        self.factory.assert_called_once()
        self.assertEqual(self.factory.call_args.args[2], "Sandbox")
        self.sdk.verify_and_decode_signed_transaction.assert_called_once()
        self.sdk.verify_and_decode_notification.assert_called_once()
        with self.assertRaises(ValueError):
            iap._verifier("Production")
        self.db.assert_not_called()

    def test_claim_product_expiration_revocation_and_ownership_checks(self):
        for key, value, status in (("productId", "wrong", 400), ("bundleId", "bad", 400),
                                   ("expiresDate", 1, 403), ("revocationDate", 1, 403),
                                   ("inAppOwnershipType", "none", 400)):
            with self.subTest(field=key), patch.object(self.tx, key, value):
                self.rejected(status, iap.verify, CLAIM, AUTH)
        self.db.assert_not_called()
        self.cur.fetchone.side_effect = [{"transaction_id": "revoked"}, None,
                                         {"circle_identity_id": "different-owner"}]
        self.assertIn("revoked", self.rejected(403, iap.verify, CLAIM, AUTH))
        self.assertIn("other_account", self.rejected(409, iap.verify, CLAIM, AUTH))

    def test_review_notification_refund_and_replay(self):
        self.cur.fetchone.side_effect = [{"notification_uuid": "event"}, None, None, None]
        self.assertFalse(iap.signed_notification(EVENT)["duplicate"])
        self.assertTrue(iap.signed_notification(EVENT)["duplicate"])
        calls = self.cur.execute.call_args_list
        rows = [c.args[1] for c in calls if "INSERT INTO circle_apple_subscription_revocations" in c.args[0]]
        self.assertEqual(rows, [("Sandbox", "transaction", "original", "event")])

    def test_notification_rejects_wrong_renewal_or_nested_transaction(self):
        self.event.data.signedRenewalInfo = "invalid"
        self.sdk.verify_and_decode_renewal_info.side_effect = ValueError("wrong environment")
        self.rejected(400, iap.signed_notification, EVENT)
        self.event.data.signedRenewalInfo = None
        self.sdk.verify_and_decode_signed_transaction.side_effect = ValueError("wrong environment")
        self.rejected(400, iap.signed_notification, EVENT)
        self.db.assert_not_called()

    def test_existing_production_mode_does_not_opt_into_review(self):
        self.flags.discard("VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED")
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")
        self.assertTrue(iap.config(AUTH)["verification_ready"])
        self.cur.fetchone.return_value = None
        iap.status(AUTH)
        self.assertEqual(self.cur.execute.call_args.args[1], ("review-id", True, False))
        self.assertFalse(iap._sandbox_allowed("review-id", APP_REVIEW))
        self.flags.add("VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED")
        self.assertTrue(iap._sandbox_allowed("review-id", APP_REVIEW))
        self.assertFalse(iap._sandbox_allowed("other-id", ORDINARY))
        self.assertEqual(iap._verification_environments(), ("Production", "Sandbox"))

    def test_production_initialization_required_before_checkout(self):
        self.flags.remove("VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED")
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")
        self.actor.return_value = ORDINARY
        self.factory.side_effect = ValueError("offline")
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.assertEqual(self.factory.call_args.args[1:],
                         (True, "Production", iap.BUNDLE, iap.APPLE_APP_ID))
        self.rejected(503, iap.verify, CLAIM, AUTH)
        self.db.assert_not_called()
        self.factory.side_effect = None
        with patch.object(Path, "read_bytes", return_value=b"invalid DER"):
            self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.assertTrue(iap.config(AUTH)["verification_ready"])
        self.assertEqual(iap._verification_environments(), ("Production",))
        for invalid in ("Sandbox", "Xcode", "LocalTesting", "", "production"):
            with self.assertRaises(ValueError):
                iap._load_verifier(invalid)

    def test_apple_environment_is_mandatory_and_matches_verifier(self):
        for env in (None, "LocalTesting", "Xcode", "Production"):
            with self.subTest(env=env), patch.object(self.tx, "environment", env):
                self.rejected(400, iap.verify, CLAIM, AUTH)
        self.event.data.environment = "Production"
        self.rejected(400, iap.signed_notification, EVENT)
        self.db.assert_not_called()

    def test_production_claim_cannot_be_satisfied_by_sandbox(self):
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")
        self.tx.environment = Obj(value="Production")
        self.cur.fetchone.side_effect = [None, {"circle_identity_id": "review-id"},
                                         {"environment": "Sandbox", "expires_at": self.expires}]
        result = iap.verify(CLAIM, AUTH)
        self.assertFalse(result["entitlement_active"])
        self.assertEqual(self.cur.execute.call_args.args[1], ("review-id", True, False))

    def test_non_allowlisted_sandbox_purchase_in_mixed_mode_denied(self):
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")
        self.actor.return_value = ORDINARY
        self.sdk.verify_and_decode_signed_transaction.side_effect = [ValueError(), self.tx]
        self.rejected(403, iap.verify, CLAIM, AUTH)
        self.db.assert_not_called()
        self.cur.fetchone.return_value = {"environment": "Sandbox", "expires_at": self.expires}
        self.assertFalse(iap.status(AUTH)["entitlement_active"])

    def test_allowlisted_sandbox_restore_retains_its_own_environment(self):
        self.flags.add("VERIFYD_CIRCLE_APPLE_IAP_ENABLED")
        self.sdk.verify_and_decode_signed_transaction.side_effect = [ValueError(), self.tx] * 2
        self.cur.fetchone.side_effect = [None, {"circle_identity_id": "review-id"},
                                         {"environment": "Sandbox", "expires_at": self.expires}] * 2
        for _ in range(2):
            result = iap.verify(CLAIM, AUTH)
            self.assertTrue(result["entitlement_active"])
            self.assertEqual(result["environment"], "Sandbox")
            self.assertEqual(self.cur.execute.call_args.args[1], ("review-id", False, True))

    def test_verified_delivery_probe_never_modifies_entitlements(self):
        self.event.notificationType = Obj(value="TEST")
        self.event.data.signedTransactionInfo = None
        self.assertTrue(iap.signed_notification(EVENT)["test"])
        self.flags.remove("VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED")
        self.assertEqual(iap._verification_environments(), ())
        self.assertFalse(iap.config(AUTH)["verification_ready"])
        self.event.data.environment = "Production"
        self.event.data.appAppleId = iap.APPLE_APP_ID
        self.assertEqual(iap.signed_notification(EVENT),
                         {"accepted": True, "test": True, "environment": "Production"})
        self.event.notificationType = "SUBSCRIBED"
        self.rejected(503, iap.signed_notification, EVENT)
        self.rejected(503, iap.verify, CLAIM, AUTH)
        self.sdk.verify_and_decode_notification.side_effect = ValueError("untrusted")
        self.rejected(400, iap.signed_notification, EVENT)
        self.flags.clear()
        self.rejected(503, iap.signed_notification, EVENT)
        self.db.assert_not_called()
        self.schema.assert_not_called()

    def test_production_delivery_probe_during_review_never_opens_checkout(self):
        self.event.data.environment = "Production"
        self.event.data.appAppleId = iap.APPLE_APP_ID
        self.event.notificationType = "TEST"
        mismatch = ValueError("signed environment mismatch")
        mismatch.status = Obj(name="INVALID_ENVIRONMENT")
        self.sdk.verify_and_decode_notification.side_effect = [mismatch, self.event] * 2
        self.assertTrue(iap.signed_notification(EVENT)["test"])
        self.event.notificationType = "DID_RENEW"
        self.rejected(503, iap.signed_notification, EVENT)
        self.assertEqual(iap._verification_environments(), ("Sandbox",))
        self.db.assert_not_called()

    def test_renewal_binding_and_refund_require_valid_transaction(self):
        self.event.data.signedRenewalInfo = "signed"
        self.sdk.verify_and_decode_renewal_info.return_value = Obj(
            environment="Sandbox", productId=iap.PRODUCT, originalTransactionId="different")
        self.rejected(400, iap.signed_notification, EVENT)
        self.event.data.signedRenewalInfo = None
        self.event.data.signedTransactionInfo = None
        self.rejected(400, iap.signed_notification, EVENT)
        self.db.assert_not_called()


class _LocalLedger(sqlite3.Cursor):
    """Run the single-writer ledger SQL locally. PostgreSQL locking needs staging."""
    def execute(self, sql, args=()):
        return super().execute(sql.replace("%s", "?").replace(" FOR UPDATE", "")
                               .replace("NOW()", "CURRENT_TIMESTAMP"), args)


class TestVerifiedLifecycle(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.row_factory = sqlite3.Row
        self.cur = self.conn.cursor(factory=_LocalLedger)
        with patch.object(iap, "get_db") as db:
            db.return_value.__enter__.return_value.cursor.return_value = self.cur
            iap._schema()
        self.tx = dict(environment="Sandbox", transaction_id="txn", original="orig",
                       expires="2029-12-01", revoked=False, ownership="PURCHASED")

    def apply(self, event, date, owned=True):
        applied = iap._apply_lifecycle(self.cur, self.tx, event, date, "event-" + str(date))
        if applied and owned:
            iap._record(self.cur, "owner", self.tx, revoked_override=event in ("REFUND", "REVOKE"))
        return applied

    def revoked(self):
        return self.cur.execute("SELECT revoked FROM circle_apple_subscription_transactions").fetchone()[0]

    def blocked(self):
        return bool(self.cur.execute("SELECT 1 FROM circle_apple_subscription_revocations").fetchone())

    def test_only_strictly_newer_reversal_clears_known_refund(self):
        self.assertTrue(self.apply("REFUND", 100))
        self.assertTrue(self.blocked())
        self.assertTrue(self.revoked())
        self.assertFalse(self.apply("REFUND_REVERSED", 99))
        self.assertFalse(self.apply("REFUND_REVERSED", 100))
        self.assertFalse(self.apply("DID_RENEW", 101))
        self.assertTrue(self.revoked())
        self.assertTrue(self.apply("REFUND_REVERSED", 102))
        self.assertFalse(self.blocked())
        self.assertFalse(self.revoked())
        self.assertFalse(self.apply("REFUND", 101))
        self.assertFalse(self.revoked())
        self.assertTrue(self.apply("REFUND", 103))
        self.assertTrue(self.revoked())

    def test_reversal_before_original_claim_blocks_late_refund(self):
        self.assertTrue(self.apply("REFUND_REVERSED", 200, owned=False))
        self.assertFalse(self.apply("REFUND", 100, owned=False))
        self.assertFalse(self.blocked())
        self.assertIsNone(self.cur.execute("SELECT 1 FROM circle_apple_subscription_transactions").fetchone())
        self.assertTrue(self.apply("REFUND", 300, owned=False))
        self.assertTrue(self.blocked())
        self.assertTrue(self.apply("REFUND_REVERSED", 400, owned=False))
        self.assertFalse(self.blocked())

    def test_revoke_or_still_revoked_transaction_cannot_be_reversed(self):
        self.assertTrue(self.apply("REVOKE", 10))
        self.assertFalse(self.apply("REFUND_REVERSED", 20))
        self.assertTrue(self.blocked())
        self.assertTrue(self.revoked())
        self.tx["transaction_id"] = "other"
        self.tx["revoked"] = True
        self.assertFalse(self.apply("REFUND_REVERSED", 30))
        self.tx.update(ownership="FAMILY_SHARED", revoked=False)
        self.assertFalse(self.apply("REFUND_REVERSED", 40))

    def test_legacy_tombstone_and_malformed_event_are_fail_closed(self):
        self.cur.execute("INSERT INTO circle_apple_subscription_revocations "
                         "(environment,transaction_id,original_transaction_id,notification_uuid) "
                         "VALUES ('Sandbox','txn','orig','old')")
        self.assertFalse(self.apply("REFUND_REVERSED", 1))
        self.assertTrue(self.blocked())
        for date in (None, -1, True, "100"):
            with self.assertRaises(HTTPException):
                self.apply("REFUND_REVERSED", date)
        self.assertTrue(self.blocked())


if __name__ == "__main__":
    unittest.main()

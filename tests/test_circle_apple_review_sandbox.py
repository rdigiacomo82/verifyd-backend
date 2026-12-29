"""Offline endpoint tests. Only the Apple SDK, bearer lookup and database are simulated."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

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
        self.tx = Obj(bundleId=iap.BUNDLE, productId=iap.PRODUCT,
                      originalTransactionId="original", transactionId="transaction",
                      expiresDate=int(self.expires.timestamp() * 1000),
                      revocationDate=None, inAppOwnershipType="PURCHASED")
        self.sdk = MagicMock()
        self.sdk.verify_and_decode_signed_transaction.return_value = self.tx
        self.event = Obj(notificationUUID="event", notificationType="REFUND",
                         data=Obj(signedTransactionInfo="signed-tx", signedRenewalInfo=None))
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
        self.cur.fetchone.side_effect = [{"notification_uuid": "event"}, None, None]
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


if __name__ == "__main__":
    unittest.main()

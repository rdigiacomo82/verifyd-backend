import base64
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from fastapi import HTTPException

# No production database, credentials, or external network in these tests.
with patch.dict(sys.modules, {
    "database": types.SimpleNamespace(get_db=lambda: None),
    "trust_voice_messages": types.SimpleNamespace(_identity_from_bearer=lambda _: None),
}):
    spec = importlib.util.spec_from_file_location("circle_google_iap_under_test", "trust_voice_circle_google_iap.py")
    billing = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = billing
    spec.loader.exec_module(billing)


class GoogleBillingContract(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def notifications(self):
        os.environ.update({
            "VERIFYD_CIRCLE_GOOGLE_IAP_NOTIFICATIONS_ENABLED": "true",
            "VERIFYD_CIRCLE_GOOGLE_RTDN_AUDIENCE": "https://example.test/notifications",
            "VERIFYD_CIRCLE_GOOGLE_RTDN_SERVICE_ACCOUNT_EMAIL": "push@example.test",
        })

    def payload(self):
        data = base64.b64encode(json.dumps({
            "packageName": billing.PACKAGE, "testNotification": {"version": "1.0"}
        }).encode()).decode()
        return billing.PubSubPush(message={"messageId": "test-1", "data": data})

    def test_default_closed(self):
        self.assertFalse(billing._configured())
        self.assertFalse(billing._checkout_allowed("tester"))
        self.assertFalse(billing._notifications_configured())

    def test_allowlist_exact_identity(self):
        os.environ["VERIFYD_CIRCLE_GOOGLE_IAP_TEST_IDENTITY_IDS"] = "tester, other"
        self.assertTrue(billing._checkout_allowed("tester"))
        self.assertFalse(billing._checkout_allowed("test"))
        self.assertFalse(billing._checkout_allowed(""))
        os.environ["VERIFYD_CIRCLE_GOOGLE_IAP_PUBLIC_CHECKOUT"] = "true"
        self.assertTrue(billing._checkout_allowed("customer"))

    def test_config_and_ticket_reject_non_tester(self):
        with patch.object(billing, "_configured", return_value=True), patch.object(
            billing, "_identity", return_value={"id": "customer"}
        ), patch.object(billing, "_schema") as schema:
            self.assertFalse(billing.config("Bearer test")["verification_ready"])
            with self.assertRaises(HTTPException) as exc:
                billing.create_session("Bearer test")
            self.assertEqual(exc.exception.status_code, 403)
            schema.assert_not_called()

    def test_native_preflight_requires_fresh_matching_allowlisted_ticket(self):
        account = "a" * 64
        payload = billing.CheckoutTicket(session_ticket="x" * 43, obfuscated_account_id=account)
        os.environ["VERIFYD_CIRCLE_GOOGLE_IAP_TEST_IDENTITY_IDS"] = "tester"
        with patch.object(billing, "_ready"), patch.object(billing, "get_db") as db:
            cursor = db.return_value.__enter__.return_value.cursor.return_value
            for row, status in [(None, 401), ({"circle_identity_id": "other", "obfuscated_account_id": account}, 403),
                                ({"circle_identity_id": "tester", "obfuscated_account_id": "b" * 64}, 403)]:
                cursor.fetchone.return_value = row
                with self.assertRaises(HTTPException) as exc:
                    billing.checkout_ready(payload)
                self.assertEqual(exc.exception.status_code, status)
            cursor.fetchone.return_value = {"circle_identity_id": "tester", "obfuscated_account_id": account}
            self.assertTrue(billing.checkout_ready(payload)["checkout_ready"])

    def test_voided_subscription_rechecks_play(self):
        self.notifications()
        data = base64.b64encode(json.dumps({"packageName": billing.PACKAGE,
            "voidedPurchaseNotification": {"productType": 1, "purchaseToken": "example"}}).encode()).decode()
        with patch.object(billing, "_verify_pubsub_oidc"), patch.object(billing, "_configured", return_value=True), patch.object(
            billing, "_subscription", side_effect=HTTPException(503)) as lookup:
            with self.assertRaises(HTTPException):
                billing.rtdn(billing.PubSubPush(message={"messageId": "void", "data": data}), "Bearer fake")
            lookup.assert_called_once_with("example")

    def test_rtdn_requires_auth(self):
        self.notifications()
        with self.assertRaises(HTTPException) as exc:
            billing.rtdn(self.payload(), None)
        self.assertEqual(exc.exception.status_code, 401)

    def test_rtdn_rejects_wrong_sender(self):
        self.notifications()
        with patch.object(billing.id_token, "verify_oauth2_token", return_value={
            "email": "wrong@example.test", "email_verified": True
        }):
            with self.assertRaises(HTTPException) as exc:
                billing.rtdn(self.payload(), "Bearer fake")
            self.assertEqual(exc.exception.status_code, 401)

    def test_test_message_independent_of_checkout(self):
        self.notifications()
        self.assertFalse(billing._configured())
        with patch.object(billing.id_token, "verify_oauth2_token", return_value={
            "email": "push@example.test", "email_verified": True
        }), patch.object(billing, "_subscription") as lookup, patch.object(billing, "_schema") as schema:
            result = billing.rtdn(self.payload(), "Bearer fake")
            self.assertTrue(result["test_notification"])
            lookup.assert_not_called()
            schema.assert_not_called()

    def test_real_event_requires_full_configuration(self):
        self.notifications()
        data = base64.b64encode(json.dumps({
            "packageName": billing.PACKAGE,
            "subscriptionNotification": {"subscriptionId": billing.PRODUCT, "purchaseToken": "test-token"}
        }).encode()).decode()
        payload = billing.PubSubPush(message={"messageId": "real-1", "data": data})
        with patch.object(billing, "_verify_pubsub_oidc"), patch.object(billing, "_subscription") as lookup:
            with self.assertRaises(HTTPException) as exc:
                billing.rtdn(payload, "Bearer fake")
            self.assertEqual(exc.exception.status_code, 503)
            lookup.assert_not_called()

    def test_full_configuration_requires_file_and_secret(self):
        self.notifications()
        os.environ["VERIFYD_CIRCLE_GOOGLE_IAP_ENABLED"] = "true"
        with tempfile.NamedTemporaryFile() as f:
            os.environ["VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE"] = f.name
            self.assertFalse(billing._configured())
            os.environ["VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET"] = "x" * 32
            self.assertTrue(billing._configured())


if __name__ == "__main__":
    unittest.main()

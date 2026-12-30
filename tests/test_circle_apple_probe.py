"""Offline test of Apple's real SDK response parsing with a stubbed transport."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

from appstoreserverlibrary.api_client import AppStoreServerAPIClient
from appstoreserverlibrary.models.Data import Data
from appstoreserverlibrary.models.Environment import Environment
from appstoreserverlibrary.models.NotificationTypeV2 import NotificationTypeV2
from appstoreserverlibrary.models.ResponseBodyV2DecodedPayload import ResponseBodyV2DecodedPayload
from appstoreserverlibrary.signed_data_verifier import SignedDataVerifier

import circle_apple_probe as probe

with patch.dict(sys.modules, {"database": Obj(get_db=MagicMock()),
                             "trust_voice_messages": Obj(_identity_from_bearer=MagicMock())}):
    import trust_voice_circle_apple_iap as iap


def response(data, code=200):
    return Obj(status_code=code, headers={"content-type": "application/json"}, json=lambda: data)


class TestCircleAppleProbe(unittest.TestCase):
    def setUp(self):
        self.env = "VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT"
        root = Path(iap.__file__).resolve().parent / "certificates" / "AppleRootCA-G3.pem"
        config = {self.env: "Sandbox", "VERIFYD_CIRCLE_APPLE_ROOT_CERT_PATHS": str(root),
                  "VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED": "1",
                  "VERIFYD_CIRCLE_APPLE_SERVER_KEY_PATH": str(Path(__file__).resolve()),
                  "VERIFYD_CIRCLE_APPLE_SERVER_KEY_ID": "fake",
                  "VERIFYD_CIRCLE_APPLE_SERVER_ISSUER_ID": "fake"}
        self.data = Data(bundleId=iap.BUNDLE, environment=Environment.SANDBOX)
        self.event = ResponseBodyV2DecodedPayload(
            notificationType=NotificationTypeV2.TEST, notificationUUID="private-event",
            data=self.data, version="2.0", signedDate=time.time_ns() // 1_000_000)
        self.tx = response({"testNotificationToken": "private-token"})
        self.ok = response({"signedPayload": "private-signed", "sendAttempts": [
            {"sendAttemptResult": "SUCCESS"}]})
        self.http = MagicMock(side_effect=[self.tx, self.ok])
        self.verify = MagicMock(return_value=self.event)
        self.db = MagicMock()
        self.sleep = MagicMock()
        for p in (
            patch.dict(os.environ, config, clear=True),
            patch.dict(sys.modules, {"trust_voice_circle_apple_iap": iap}),
            patch.object(iap, "get_db", self.db),
            patch.object(iap, "_verifiers", {}),
            patch("requests.sessions.Session.request", side_effect=AssertionError("offline")),
            patch("appstoreserverlibrary.api_client.serialization.load_pem_private_key"),
            patch.object(AppStoreServerAPIClient, "_generate_token", return_value="private-auth"),
            patch.object(AppStoreServerAPIClient, "_execute_request", self.http),
            patch.object(SignedDataVerifier, "verify_and_decode_notification", self.verify),
            patch.object(probe.time, "sleep", self.sleep),
        ):
            p.start()
            self.addCleanup(p.stop)

    def run_probe(self, code, outcome, args=("--send-test",)):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(probe.main(list(args)), code)
        env = "" if outcome == "invalid_configuration" else os.environ[self.env] + " "
        self.assertEqual(out.getvalue(), f"circle_apple_probe {env}{outcome}\n")
        self.assertEqual(err.getvalue(), "")
        self.db.assert_not_called()

    def test_sandbox_without_checkout(self):
        self.run_probe(0, "verified_delivery")
        endpoint = "https://api.storekit-sandbox.apple.com/inApps/v1/notifications/test"
        self.assertEqual([x.args[:2] for x in self.http.call_args_list],
                         [("POST", endpoint), ("GET", endpoint + "/private-token")])
        self.verify.assert_called_once_with("private-signed")

    def test_production_without_checkout(self):
        os.environ[self.env] = "Production"
        self.data.environment = Environment.PRODUCTION
        self.data.appAppleId = iap.APPLE_APP_ID
        self.run_probe(0, "verified_delivery")
        self.assertTrue(self.http.call_args_list[0].args[1].startswith("https://api.storekit.apple.com/"))

    def test_explicit_opt_in_and_environment_required(self):
        self.run_probe(2, "invalid_configuration", ())
        self.run_probe(2, "invalid_configuration", ("--send-test", "private-extra"))
        os.environ[self.env] = "Xcode"
        self.run_probe(2, "invalid_configuration")
        self.http.assert_not_called()

    def test_missing_key_or_unready_verifier_prevents_send(self):
        with patch.dict(os.environ, VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED="0"):
            self.run_probe(2, "configuration_error")
        del os.environ["VERIFYD_CIRCLE_APPLE_SERVER_KEY_PATH"]
        self.run_probe(2, "configuration_error")
        self.http.assert_not_called()

    def test_mismatched_or_stale_payload(self):
        for field, value in (("bundleId", "unrelated.app"), ("appAppleId", 1),
                             ("environment", Environment.PRODUCTION),
                             ("notificationType", NotificationTypeV2.REFUND),
                             ("notificationUUID", None), ("version", "1.0"),
                             ("signedDate", 1), ("data", None)):
            target = self.data if hasattr(self.data, field) else self.event
            with self.subTest(field=field), patch.object(target, field, value):
                self.http.side_effect = [self.tx, self.ok]
                self.run_probe(1, "verification_failed")

    def test_missing_production_id(self):
        os.environ[self.env] = "Production"
        self.data.environment = Environment.PRODUCTION
        self.run_probe(1, "verification_failed")

    def test_invalid_signature(self):
        self.verify.side_effect = ValueError("private-signed")
        self.run_probe(1, "verification_failed")

    def test_delivery_failure_or_missing_payload(self):
        self.http.side_effect = [self.tx, response({"signedPayload": "private-signed",
                                                    "sendAttempts": [{"sendAttemptResult": "TLS_ISSUE"}]})]
        self.run_probe(1, "delivery_failed")
        self.http.side_effect = [self.tx, response({"sendAttempts": [{"sendAttemptResult": "SUCCESS"}]})]
        self.run_probe(1, "verification_failed")

    def test_pending_status_does_not_resend_test(self):
        pending = response({"errorCode": 4040008, "errorMessage": "private-token"}, 404)
        self.http.side_effect = [self.tx, pending, response({"sendAttempts": []}), self.ok]
        self.run_probe(0, "verified_delivery")
        self.assertEqual([x.args[0] for x in self.http.call_args_list], ["POST", "GET", "GET", "GET"])

    def test_pending_is_bounded(self):
        self.http.side_effect = [self.tx] + [response({})] * 5
        self.run_probe(1, "status_pending")
        self.assertEqual(self.http.call_count, 6)
        self.assertEqual(sum(x.args[0] for x in self.sleep.call_args_list), 60)
        self.verify.assert_not_called()

    def test_no_retry_on_rate_limit_or_invalid_token(self):
        self.http.side_effect = [self.tx, response({}, 429)]
        self.run_probe(1, "api_error")
        self.assertEqual(self.http.call_count, 2)
        self.http.side_effect = [response({"testNotificationToken": "../private-token"})]
        self.run_probe(1, "invalid_response")
        self.assertEqual(self.http.call_count, 3)

    def test_hard_deadline(self):
        self.sleep.side_effect = probe._expire
        self.run_probe(1, "deadline_exceeded")
        self.assertEqual(self.http.call_count, 1)

    def test_no_leaks_or_retry_on_uncertain_post(self):
        def abort(*args):
            logging.critical("private-url")
            print("private-signed")
            print("private-auth", file=sys.stderr)
            raise RuntimeError("private-token")
        self.http.side_effect = abort
        self.run_probe(1, "api_error")
        self.assertEqual(self.http.call_count, 1)


if __name__ == "__main__":
    unittest.main()

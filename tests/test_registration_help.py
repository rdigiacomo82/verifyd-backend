"""No network, live credentials, accounts or real mail required."""
import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import trust_voice_registration_help as help_mail
import trust_voice_signaling as voice


class RegistrationHelp(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_TRUST_VOICE_ENABLED": "1",
            "VERIFYD_TRUST_VOICE_SIGNALING_ENABLED": "1",
            "VERIFYD_TRUST_VOICE_SESSION_SECRET": "a" * 48,
            "VERIFYD_REGISTRATION_HELP_ENABLED": "1",
        }))
        self.identity = self.enterContext(patch.object(voice, "_identity_by_email", return_value=None))
        self.recent = self.enterContext(patch.object(voice, "_recent_otp_request", return_value=False))
        self.code = self.enterContext(patch.object(voice, "create_otp", return_value="123456"))
        self.otp = self.enterContext(patch.object(voice, "send_otp_email", return_value=True))
        self.mail = self.enterContext(patch.object(help_mail.emailer, "_send", return_value=True))
        self.db = self.enterContext(patch.object(help_mail, "get_db"))
        self.cursor = self.db.return_value.__enter__.return_value.cursor.return_value
        self.cursor.fetchone.side_effect = [None, {"contacts": None, "bindings": None}]
        self.redis = self.enterContext(patch.object(help_mail, "_limiter")).return_value
        self.redis.eval.return_value = 1
        app = FastAPI()
        app.include_router(voice.router)
        self.client = self.enterContext(TestClient(app))

    def signin(self, email="new@sample.org"):
        return self.client.post("/trust-voice/session/request-code", json={"email": email})

    def missing(self, email="new@sample.org"):
        response = self.signin(email)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"]["error"], "identity_not_found")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn("token", response.text)
        self.code.assert_not_called()
        self.otp.assert_not_called()
        return response.json()

    def test_legacy_login_gets_guidance_only(self):
        result = self.missing("  New@Sample.ORG ")
        self.mail.assert_called_once()
        data = self.mail.call_args.args[0]
        self.assertEqual(data["to"], ["new@sample.org"])
        for part in ("html", "text"):
            self.assertIn("https://vfvid.com/handle?register=1", data[part])
            self.assertIn("return to your app", data[part])
            self.assertNotIn("new@sample.org", data[part])
            self.assertNotIn("123456", data[part])
        self.assertNotIn("new@sample.org", repr(self.redis.eval.call_args))
        self.redis.eval.return_value = 0
        self.assertEqual(result, self.missing())
        self.mail.assert_called_once()

    def test_active_account_gets_only_original_code(self):
        self.identity.return_value = {"status": "active"}
        response = self.signin()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["purpose"], "trust_voice_session")
        self.otp.assert_called_once_with("new@sample.org", "123456")
        self.recent.return_value = True
        self.assertEqual(self.signin().status_code, 429)
        self.mail.assert_not_called()
        self.redis.eval.assert_not_called()

    def test_disabled_or_unconfigured(self):
        for flag in ("VERIFYD_REGISTRATION_HELP_ENABLED", "VERIFYD_TRUST_VOICE_ENABLED"):
            with patch.dict(os.environ, {flag: "0"}):
                self.missing()
        self.redis.eval.assert_not_called()
        self.mail.assert_not_called()

    def test_reviewers_and_invalid_emails(self):
        for addr in help_mail.REVIEW_MAILBOXES | {"appreview+alias@vfvid.com", "x@gmail.co",
                                                 "x..y@mail.org", "x@sample.invalid"}:
            self.missing(addr)
        self.assertEqual(self.signin("invalid").status_code, 400)
        self.mail.assert_not_called()
        self.redis.eval.assert_not_called()

    def test_no_mail_on_existing_identity_reservation_or_inflight_code(self):
        self.cursor.fetchone.side_effect = [{"exists": 1}]
        self.missing()
        self.mail.assert_not_called()

    def test_students_never_get_an_adult_registration_email(self):
        for table in ("contacts", "bindings"):
            self.cursor.fetchone.side_effect = [None, {"contacts": table == "contacts",
                                                       "bindings": table == "bindings"}, {"exists": 1}]
            self.missing()
        self.mail.assert_not_called()

    def test_fail_closed_on_dependencies_and_protect_logs(self):
        with self.assertLogs(help_mail.log, level="WARNING") as logs:
            with patch.object(self.redis, "eval", side_effect=RuntimeError("new@sample.org")):
                result = self.missing()
            with patch.object(help_mail, "get_db", side_effect=RuntimeError("new@sample.org")):
                self.assertEqual(result, self.missing())
            self.mail.assert_not_called()
            self.mail.return_value = False
            self.assertEqual(result, self.missing())
        self.assertNotIn("new@sample.org", str(logs.output))
        self.mail.assert_called_once()

    def test_no_fallback_on_invalid_verification(self):
        with patch.object(voice, "verify_otp", return_value=(False, "invalid")):
            response = self.client.post("/trust-voice/session/verify",
                                        json={"email": "new@sample.org", "code": "123456"})
            self.assertGreaterEqual(response.status_code, 400)
        self.mail.assert_not_called()
        self.redis.eval.assert_not_called()

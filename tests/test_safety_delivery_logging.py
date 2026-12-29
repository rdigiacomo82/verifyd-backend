"""Synthetic delivery checks with no database, push tokens, or provider traffic."""
import io
import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from uuid import UUID

import httpx
import trust_voice_safety_native_push as native
import trust_voice_school_broadcasts as broadcasts
from safety_delivery_logging import delivery_logger

INSTALLATION = "00112233-4455-4677-8899-aabbccddeeff"


class SafetyDeliveryLoggingTests(unittest.TestCase):
    def test_worker_writes_one_info_record_before_root_initialization(self):
        logger = logging.getLogger("synthetic.safety.worker")
        with patch.object(logger, "handlers", []), patch.object(logger, "level", logging.NOTSET), \
             patch.object(logger, "propagate", True), patch("sys.stderr", new_callable=io.StringIO) as stream:
            delivery_logger(logger.name)
            delivery_logger(logger.name).info("Outcome")
            self.assertEqual(stream.getvalue().count("Outcome"), 1)
            self.assertFalse(logger.propagate)

    def test_httpx_apple_request_urls_are_not_logged(self):
        with self.assertLogs("httpx", level="INFO") as logs, \
             httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as client:
            for host in ("api.push.apple.com", "api.sandbox.push.apple.com"):
                client.post(f"https://{host}/3/device/synthetic-token")
            client.get("https://example.test/health")
        self.assertNotIn("synthetic-token", repr(logs.output))
        self.assertIn("example.test/health", repr(logs.output))

    def dispatch(self, transports, results, *, current=True, installation=INSTALLATION):
        calls = MagicMock()
        calls._token_cipher.return_value.decrypt.return_value = b"synthetic-token"
        calls._provider_token.return_value = "synthetic-authorization"
        android = MagicMock()
        android._access_token.return_value = "synthetic-authorization"
        with patch.dict(sys.modules, {"trust_voice_native_calls": calls, "trust_voice_android_calls": android}), \
             patch.dict(os.environ, {"VERIFYD_SAFETY_FCM_PROJECT_ID": "synthetic-project"}), \
             patch.object(native, "enabled", return_value=True), patch.object(native, "get_db") as db, \
             patch.object(native, "_current_device", return_value=current), patch.object(httpx, "Client") as client, \
             self.assertLogs(native.log, level="INFO") as logged:
            cur = db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.return_value = {"devices": True}
            cur.fetchall.return_value = [{"transport": t, "ciphertext": "synthetic-secret", "installation": installation}
                                         for t in transports]
            post = client.return_value.__enter__.return_value.post
            post.side_effect = results
            outcome = native.deliver("synthetic-person", "all_clear", "synthetic-incident", 120)
        messages = "\n".join(logged.output)
        self.assertNotIn("synthetic-", messages)
        self.assertNotIn(INSTALLATION, messages.lower())
        self.assertNotIn("340A9ABA", repr(post.call_args_list))
        self.assertEqual(post.call_count, len(transports) if current else 0)
        return outcome, messages

    @patch.object(native.time, "time", return_value=1800000000)
    def test_two_iphones_on_one_account_are_targeted_independently(self, _clock):
        second = "ffeeddcc-bbaa-4988-8766-554433221100"
        phones = [{"transport": "apns-production", "installation": i, "ciphertext": str(n)}
                  for n, i in enumerate([INSTALLATION, second])]
        codes = [native._apple_match_code("apns-production", i) for i in (INSTALLATION, second)]
        self.assertNotEqual(codes[0], codes[1])
        for category in ("urgent", "all_clear"):
            for failed in (True, False):
                with self.subTest(category=category, failed=failed):
                    calls = MagicMock()
                    calls._token_cipher.return_value.decrypt.side_effect = [b"synthetic-a", b"synthetic-b"]
                    calls._provider_token.return_value = "synthetic-authorization"
                    modules = {"trust_voice_native_calls": calls, "trust_voice_android_calls": MagicMock()}
                    with patch.dict(sys.modules, modules), patch.object(native, "enabled", return_value=True), \
                         patch.object(native, "get_db") as db, patch.object(httpx, "Client") as client, \
                         patch.object(native, "_current_device", return_value=True) as binding, \
                         self.assertLogs(native.log, level="INFO") as result:
                        cur = db.return_value.__enter__.return_value.cursor.return_value
                        cur.fetchone.return_value = {"devices": True}
                        cur.fetchall.return_value = phones
                        post = client.return_value.__enter__.return_value.post
                        post.side_effect = [httpx.ReadTimeout("synthetic") if failed else httpx.Response(200), httpx.Response(200)]
                        self.assertEqual(native.deliver("one-account", category, "synthetic-alert", 120),
                                         (2, 1 if failed else 2))
                    self.assertEqual(binding.call_count, 2)
                    self.assertEqual([c.args[0].split("/")[-1] for c in post.call_args_list], ["synthetic-a", "synthetic-b"])
                    self.assertTrue(all(c.kwargs["json"]["aps"]["interruption-level"] == "time-sensitive"
                                        and c.kwargs["headers"]["apns-priority"] == "10" for c in post.call_args_list))
                    self.assertTrue(all("match=" + c in repr(result.output) for c in codes))
                    self.assertFalse(any(v in repr(result.output) for v in ("synthetic", second, INSTALLATION, "one-account")))

    def test_diagnostic_matches_apple_only_and_rotates_at_utc_midnight(self):
        for transport in ("apns-production", "apns-sandbox"):
            with patch.object(native.time, "time", return_value=1800000000):
                for value in (INSTALLATION.upper(), UUID(INSTALLATION)):
                    self.assertEqual(native._apple_match_code(transport, value), "340A9ABA")
                for value in (None, "", "synthetic-malformed"):
                    self.assertEqual(native._apple_match_code(transport, value), "")
                self.assertEqual(native._apple_match_code("fcm", INSTALLATION), "")
            with patch.object(native.time, "time", return_value=20834 * 86400):
                self.assertEqual(native._apple_match_code(transport, INSTALLATION), "ED55CC8F")

    @patch.object(native.time, "time", return_value=1800000000)
    def test_registration_after_commit_for_both_apple_paths(self, _clock):
        auth = MagicMock()
        auth._auth.return_value = ({"id": "synthetic-person"}, {"session_id": "synthetic-session"})
        student = ({"student_id": "synthetic-student", "school_id": "synthetic-school"}, "synthetic-hash")
        modules = {"trust_voice_native_calls": auth, "trust_voice_school_call_delivery": MagicMock()}
        with patch.dict(sys.modules, modules), patch.object(native, "enabled", return_value=True), \
             patch.object(native, "_student_context", return_value=student), patch.object(native, "get_db") as db, \
             patch.object(native, "_token_details", return_value=("synthetic-digest", "synthetic-secret")):
            cursor = db.return_value.__enter__.return_value.cursor.return_value
            cursor.rowcount = 0
            cursor.fetchone.return_value = {"n": 0}
            for register, transport in ((native.register, "apns-production"), (native.register_student, "apns-sandbox")):
                body = native.Registration(installation=INSTALLATION, transport=transport, token="a"*64)
                with self.assertLogs(native.log, level="INFO") as recorded:
                    self.assertEqual(register(body, "synthetic-session"), {"registered": True})
                self.assertEqual([record.getMessage() for record in recorded.records],
                                 [f"Safety native registered transport={transport} match=340A9ABA"])
                with patch.object(db.return_value, "__exit__", side_effect=RuntimeError), \
                     self.assertNoLogs(native.log), self.assertRaises(RuntimeError):
                    register(body, "synthetic-session")
                with self.assertNoLogs(native.log):
                    register(native.Registration(installation=INSTALLATION, transport="fcm", token="a"*64),
                             "synthetic-session")

    @patch.object(native.time, "time", return_value=1800000000)
    def test_provider_match_stays_out_of_payload_and_android_logs(self, _clock):
        for result in (httpx.Response(200), httpx.Response(403), httpx.ReadTimeout("synthetic-timeout")):
            _, logs = self.dispatch(["apns-sandbox"], [result])
            self.assertIn("match=340A9ABA", logs)
        _, logs = self.dispatch(["apns-production"], [], current=False)
        self.assertIn("reason=binding_not_current match=340A9ABA", logs)
        outcome, logs = self.dispatch(["apns-production"], [httpx.Response(200)], installation="synthetic-malformed")
        self.assertEqual(outcome, (1, 1))
        self.assertNotIn("match=", logs)
        _, logs = self.dispatch(["fcm"], [httpx.Response(200)])
        self.assertNotIn("match=", logs)

    def test_zero_devices_and_apple_failures_are_distinguishable(self):
        outcome, logs = self.dispatch([], [])
        self.assertEqual(outcome, (0, 0))
        self.assertIn("reason=no_matching_devices", logs)
        outcome, logs = self.dispatch(["apns-production"], [httpx.ReadTimeout("synthetic-timeout")])
        self.assertEqual(outcome, (1, 0))
        self.assertIn("stage=apns_request", logs)
        self.assertIn("apns_attempted=1 apns_accepted=0", logs)

    def test_android_acceptance_does_not_mask_apple_failure(self):
        outcome, logs = self.dispatch(["apns-production", "fcm"], [httpx.Response(200), httpx.Response(403)])
        self.assertEqual(outcome, (2, 1))
        self.assertIn("APNs category=all_clear status=403 result=rejected", logs)
        self.assertIn("wait_ms=", logs)
        self.assertIn("apns_attempted=1 apns_accepted=0 fcm_attempted=1 fcm_accepted=1", logs)

    def test_broadcast_exception_preserves_retry_without_private_data(self):
        with patch.object(broadcasts, "get_db", side_effect=RuntimeError("synthetic-secret")), \
             self.assertLogs(broadcasts.log) as messages:
            self.assertEqual(broadcasts._deliver({"recipient_id": "synthetic-person"}), 0)
        self.assertIn("stage=eligibility error=RuntimeError", repr(messages.output))
        self.assertNotIn("synthetic-", repr(messages.output))

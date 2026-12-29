"""Synthetic Safety delivery checks. No network, database or provider credentials."""
import sys
import unittest
from unittest.mock import MagicMock, patch

import httpx
import trust_voice_safety_native_push as native


class SafetyAppleDeliveryTests(unittest.TestCase):
    def dispatch(self, category, status=200, current=True):
        calls = MagicMock()
        calls._provider_token.return_value = "synthetic-authorization"
        calls._token_cipher.return_value.decrypt.return_value = b"synthetic-token"
        modules = {"trust_voice_native_calls": calls, "trust_voice_android_calls": MagicMock()}
        with patch.dict(sys.modules, modules), patch.object(native, "enabled", return_value=True), \
             patch.object(native, "get_db") as db, patch.object(httpx, "Client") as client, \
             patch.object(native, "_current_device", return_value=current), \
             self.assertLogs(native.log, level="INFO") as logged:
            cursor = db.return_value.__enter__.return_value.cursor.return_value
            cursor.fetchone.return_value = {"devices": True}
            cursor.fetchall.return_value = [{"transport": "apns-production", "ciphertext": "synthetic-secret"}]
            post = client.return_value.__enter__.return_value.post
            post.return_value = httpx.Response(status, text="synthetic-response")
            outcome = native.deliver("synthetic-person", category, "synthetic-incident", 120)
        logs = "\n".join(logged.output)
        self.assertNotIn("synthetic-", logs)
        return outcome, post, logs

    def test_urgent_and_clear_use_alert_priority_with_redacted_provider_outcome(self):
        for category, status in (("urgent", 200), ("all_clear", 400)):
            with self.subTest(category=category):
                outcome, post, logs = self.dispatch(category, status)
                self.assertEqual(outcome, (1, int(status == 200)))
                post.assert_called_once()
                request = post.call_args.kwargs
                headers = request["headers"]
                metadata = request["json"]["verifyd_safety"]
                self.assertEqual(metadata["type"], category)
                self.assertEqual(headers["apns-priority"], "10")
                self.assertEqual(headers["apns-push-type"], "alert")
                self.assertEqual(headers["apns-topic"], "com.verifyd.safety")
                self.assertEqual(headers["apns-expiration"], metadata["expires_at"])
                self.assertEqual(headers["apns-collapse-id"], metadata["key"])
                self.assertNotIn(metadata["key"], logs)
                result = "accepted" if status == 200 else "rejected"
                self.assertIn(f"APNs category={category} status={status} result={result}", logs)

    def test_ordinary_notifications_and_drills_keep_default_routing(self):
        for category in ("routine", "drill", "message", "school_media"):
            with self.subTest(category=category):
                outcome, post, _ = self.dispatch(category)
                self.assertEqual(outcome, (1, 1))
                self.assertNotIn("apns-priority", post.call_args.kwargs["headers"])
                self.assertEqual(set(post.call_args.kwargs["json"]), {"aps"})

    def test_no_send_for_stale_device(self):
        outcome, post, _ = self.dispatch("all_clear", current=False)
        self.assertEqual(outcome, (0, 0))
        post.assert_not_called()

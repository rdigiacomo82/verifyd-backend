import unittest
from safety_notification_policy import notice_class, native_payloads


class SafetyNotificationTests(unittest.TestCase):
    def test_dispatch_allowlist(self):
        cases = [
            ("school_safety_principal_alert", {}, "urgent"),
            ("school_safety_principal_alert", {"safety_notice": "all_clear"}, "all_clear"),
            ("school_safety_live_alert", {}, "urgent"),
            ("school_safety_live_alert", {"safety_notice": "reply"}, "routine"),
            ("school_safety_live_escalation", {}, "urgent"),
            ("school_safety_test_alert", {}, "routine"),
            ("school_safety_live_family_reply", {}, "routine"),
            ("call_incoming", {}, None), ("message_created", {}, None),
        ]
        for kind, data, expected in cases:
            with self.subTest(kind=kind, data=data):
                self.assertEqual(expected, notice_class(kind, data))

    def test_provider_payloads(self):
        for category in ("urgent", "routine", "all_clear"):
            apple, android = native_payloads(category, "private-incident-id", 120, 900)
            self.assertEqual(android["restricted_package_name"], "com.verifyd.safety")
            self.assertEqual(android["data"]["expires_at"], "900")
            self.assertNotIn("private-incident-id", repr((apple, android)))
            self.assertEqual(android["priority"], "HIGH" if category == "urgent" else "NORMAL")
            self.assertEqual(apple["aps"]["interruption-level"], "time-sensitive" if category == "urgent" else "active")
            self.assertEqual(apple["aps"]["sound"], "default")

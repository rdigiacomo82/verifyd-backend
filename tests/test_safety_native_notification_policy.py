import unittest
from safety_notification_policy import notice_class, native_payloads


class SafetyNotificationTests(unittest.TestCase):
    def test_dispatch_allowlist(self):
        cases = [
            ("school_safety_principal_alert", {}, "urgent"),
            ("school_safety_principal_alert", {"safety_notice": "all_clear"}, "all_clear"),
            ("school_safety_live_alert", {}, "urgent"),
            ("school_safety_live_alert", {"safety_notice": "reply"}, "message"),
            ("school_safety_live_escalation", {}, "urgent"),
            ("school_safety_test_alert", {}, "routine"),
            ("school_safety_live_family_reply", {}, "message"),
            ("school_safety_family_reply_test", {}, "message"),
            ("school_safety_test_alert", {"safety_notice": "reply"}, "message"),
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
            self.assertEqual(android["priority"], "HIGH" if category in {"urgent", "all_clear"} else "NORMAL")
            self.assertEqual(apple["aps"]["interruption-level"], "time-sensitive" if category == "urgent" else "active")
            self.assertEqual(apple["aps"]["sound"], {"urgent": "verifyd_emergency_v2.wav", "all_clear": "verifyd_all_clear.wav", "routine": "default"}[category])

    def test_message_is_ordinary_and_backward_compatible(self):
        apple, android = native_payloads("message", "private-reply-id", 120, 900)
        self.assertEqual(apple["aps"]["interruption-level"], "active")
        self.assertEqual(android["priority"], "NORMAL")
        self.assertEqual(android["data"]["type"], "routine")
        self.assertEqual(android["data"]["notice"], "message")
        self.assertNotIn("private-reply-id", repr((apple, android)))

    def test_ordinary_and_critical_notification_boundaries(self):
        for category in ("routine", "message", "school_media"):
            apple, android = native_payloads(category, "tag", 120, 900)
            self.assertEqual(apple["aps"]["sound"], "default")
            self.assertEqual(apple["aps"]["interruption-level"], "active")
            self.assertEqual(android["priority"], "NORMAL")
        apple, android = native_payloads("urgent", "tag", 120, 900, critical=True)
        self.assertEqual(apple["aps"]["sound"], {"critical": 1, "name": "default", "volume": 1.0})
        self.assertEqual(apple["aps"]["interruption-level"], "critical")

    def test_district_drill_never_uses_emergency_sound_or_critical_level(self):
        for detail in ("broadcast","all_clear","backup"):
            category=notice_class("school_safety_principal_alert",{"district_drill":True,"safety_notice":detail})
            self.assertEqual(category,"drill")
            apple,android=native_payloads(category,"test",120,900,critical=True)
            self.assertIn("DRILL",apple["aps"]["alert"]["title"])
            self.assertEqual(apple["aps"]["interruption-level"],"active")
            self.assertEqual(apple["aps"]["sound"],"default")
            self.assertEqual(android["priority"],"NORMAL")
            self.assertEqual(android["data"]["type"],"routine")
            self.assertEqual(android["data"]["notice"],"drill")

    def test_all_clear_has_distinct_native_notification_identity(self):
        _, urgent = native_payloads("urgent", "same-broadcast", 120, 900)
        _, clear = native_payloads("all_clear", "same-broadcast", 120, 900)
        _, retry = native_payloads("all_clear", "same-broadcast", 120, 901)
        self.assertNotEqual(urgent["data"]["key"], clear["data"]["key"])
        self.assertEqual(clear["data"]["key"], retry["data"]["key"])

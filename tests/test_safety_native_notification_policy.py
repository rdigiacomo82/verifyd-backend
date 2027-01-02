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
            self.assertEqual(apple["aps"]["interruption-level"], "time-sensitive" if category in {"urgent", "all_clear"} else "active")
            self.assertEqual(apple["aps"]["sound"], {"urgent": "verifyd_emergency_v2.wav", "all_clear": "verifyd_all_clear.wav", "routine": "default"}[category])

    def test_only_urgent_and_clear_route_to_expanded_apple_notifications(self):
        expected = {"urgent": ("VERIFYD_SAFETY_URGENT", "Urgent Safety alert"),
                    "all_clear": ("VERIFYD_SAFETY_ALL_CLEAR", "All Clear update")}
        for category, (identifier, title) in expected.items():
            with self.subTest(category=category):
                apple, android = native_payloads(category, "private-incident-id", 120, 900)
                aps = apple["aps"]
                self.assertEqual(aps["category"], identifier)
                self.assertEqual(aps["alert"]["title"], title)
                self.assertIn("VeriFYD Safety", aps["alert"]["body"])
                self.assertEqual(aps["interruption-level"], "time-sensitive")
                self.assertEqual(apple["verifyd_safety"]["type"], category)
                self.assertNotIn("private-incident-id", repr(apple))
                self.assertNotIn(identifier, repr(android))
        for category in ("message", "school_media", "routine", "drill"):
            with self.subTest(category=category):
                apple, _ = native_payloads(category, "test", 120, 900)
                self.assertNotIn("category", apple["aps"])
                self.assertNotIn("verifyd_safety", apple)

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

    def test_all_clear_targets_only_its_original_broadcast(self):
        parent = "verifyd-broadcast-ssbc_" + "a" * 32
        _, urgent = native_payloads("urgent", parent, 120, 900)
        _, other = native_payloads("urgent", "verifyd-broadcast-ssbc_" + "b" * 32, 120, 900)
        apple, clear = native_payloads("all_clear", parent, 120, 910)
        _, retry = native_payloads("all_clear", parent, 30, 915)
        link = clear["data"]["clears_key"]
        self.assertEqual(link, urgent["data"]["key"])
        self.assertNotEqual(link, other["data"]["key"])
        self.assertNotEqual(link, clear["data"]["key"])
        self.assertEqual(link, retry["data"]["clears_key"])
        self.assertEqual(set(clear["data"]), {"key", "type", "expires_at", "clears_key"})
        self.assertNotIn(parent, repr((apple, clear)))
        self.assertEqual(apple["verifyd_safety"], clear["data"])
        self.assertNotIn(link, repr(apple["aps"]))
        self.assertEqual(apple["aps"]["content-available"], 1)
        self.assertEqual(apple["aps"]["sound"], "verifyd_all_clear.wav")
        self.assertEqual(apple["aps"]["category"], "VERIFYD_SAFETY_ALL_CLEAR")
        self.assertEqual(apple["aps"]["alert"]["title"], "🟢 Authorized All Clear")
        self.assertNotIn("content-available", repr(clear))

    def test_apple_routing_allowlist_and_time_sensitive_all_clear(self):
        for category in ("urgent", "all_clear", "message", "routine", "drill", "school_media"):
            with self.subTest(category=category):
                apple, android = native_payloads(category, "private-incident-id", 60, 910)
                if category in {"urgent", "all_clear"}:
                    self.assertEqual(set(apple), {"aps", "verifyd_safety"})
                    self.assertEqual(apple["verifyd_safety"], {
                        "type": category, "key": android["data"]["key"], "expires_at": "910"})
                else:
                    self.assertEqual(set(apple), {"aps"})
                self.assertNotIn("private-incident-id", repr(apple))
        clear, _ = native_payloads("all_clear", "tag", 60, 910, critical=True)
        self.assertEqual(clear["aps"]["interruption-level"], "time-sensitive")
        self.assertEqual(clear["aps"]["sound"], "verifyd_all_clear.wav")

    def test_unrelated_notifications_cannot_clear_an_emergency(self):
        parent = "verifyd-broadcast-ssbc_" + "a" * 32
        for category in ("urgent", "routine", "message", "drill", "school_media", "scheduled_test"):
            with self.subTest(category=category):
                apple, android = native_payloads(category, parent, 120, 900)
                self.assertNotIn("clears_key", android["data"])
                self.assertEqual(apple["aps"].get("content-available"), 1 if category == "urgent" else None)
                self.assertNotIn("content-available", android["data"])
        for tag in ("", "verifyd-principal-123", parent[:-1], parent + "x", parent + "\n"):
            with self.subTest(tag=tag):
                apple, android = native_payloads("all_clear", tag, 120, 900)
                self.assertNotIn("clears_key", android["data"])
                self.assertNotIn("clears_key", apple["verifyd_safety"])
                self.assertNotIn("content-available", apple["aps"])

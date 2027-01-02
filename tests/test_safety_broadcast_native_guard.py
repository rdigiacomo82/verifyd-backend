"""Exercise the school broadcast → native registry → provider boundary offline."""
import os
import sqlite3
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from cryptography.fernet import Fernet
from fastapi import HTTPException

import trust_voice_safety_native_push as native
import trust_voice_school_broadcasts as broadcasts
import trust_voice_school_student_device as supervised


class RegistryCursor(sqlite3.Cursor):
    """Translate placeholders only. Production SQL still decides device eligibility."""

    def execute(self, sql, args=()):
        return super().execute(sql.replace("%s", "?"), args)


class Registry(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=RegistryCursor)


class NativeBroadcastDelivery(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED": "true",
            "VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED": "true",
            "VERIFYD_SAFETY_NATIVE_PUSH_ENABLED": "true",
            "VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED": "true",
            "VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS": "fixture",
            "VERIFYD_SAFETY_FCM_PROJECT_ID": "fixture",
            "VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        }, clear=True))
        # The queue and school membership fixtures represent a currently assigned recipient.
        queue = self.enterContext(patch.object(broadcasts, "get_db"))
        self.queue = queue.return_value.__enter__.return_value.cursor.return_value
        self.queue.fetchone.return_value = {"district_origin_id": None}
        self.ready = self.enterContext(patch.object(broadcasts, "_auto_ready", return_value=True))
        self.authorized = self.enterContext(patch.object(broadcasts, "acknowledged", return_value=True))
        self.roles = {"sender": "admin", "student": "student"}
        self.enterContext(patch.object(broadcasts, "role",
            side_effect=lambda cur, school, actor: (self.roles[actor], actor == "sender")))

        # Keep native registration, session joins, token ownership and revalidation real.
        db = self.db = sqlite3.connect(":memory:", factory=Registry)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.create_function("now", 0, lambda: 1000)
        db.create_function("pg_advisory_xact_lock", 1, lambda key: None)
        db.create_function("hashtext", 1, lambda key: key)
        db.create_function("to_regclass", 1, lambda table: table)
        native.schema(db.cursor())
        self.parent = "ssbc_" + "a"*32
        db.executescript("""
            CREATE TABLE verifyd_safety_broadcasts(alert_id, closed_at, district_origin_id, category);
            CREATE TABLE verifyd_safety_broadcast_recipients(alert_id, recipient_id, revoked_at, acknowledged_at);
        """)
        db.execute("INSERT INTO verifyd_safety_broadcasts VALUES (?,NULL,NULL,'shelter')", (self.parent,))
        # This fixture tests dispatch up to the provider boundary. The activity
        # worker has its own database and token fixtures in test_safety_live_activity.
        self.activity = self.enterContext(patch.object(native.live_activity, "after_alert"))
        db.execute("CREATE TABLE verifyd_voice_sessions (identity_id, session_id, revoked_at)")
        db.execute("""CREATE TABLE verifyd_safety_student_device_sessions
                      (school_id, student_id, session_hash, revoked_at, expires_at)""")
        db.execute("INSERT INTO verifyd_safety_student_device_sessions VALUES (?,?,?,NULL,2000)",
                   ("fixture", "student", supervised._digest("fixture-session")))
        self.enterContext(patch.object(native, "get_db", return_value=db))
        self.session = self.enterContext(patch.object(supervised, "_session",
            return_value={"school_id": "fixture", "student_id": "student"}))
        self.enterContext(patch("trust_voice_android_calls._access_token", return_value="fixture"))
        self.enterContext(patch("trust_voice_native_calls._provider_token", return_value="fixture"))
        http = self.enterContext(patch("httpx.Client"))
        self.send = http.return_value.__enter__.return_value.post
        self.send.return_value.is_success = True
        self.send.return_value.status_code = 200

    def enroll(self, kind):
        self.roles[kind] = kind
        self.db.execute("INSERT INTO verifyd_safety_broadcast_recipients VALUES (?,?,NULL,NULL)", (self.parent, kind))
        if kind != "student":
            self.db.execute("INSERT INTO verifyd_voice_sessions VALUES (?,?,NULL)", (kind, "voice"))
        for transport in ("fcm", "apns-production"):
            body = native.Registration(installation=uuid4(), transport=transport, token=uuid4().hex * 2)
            if kind == "student":
                self.assertTrue(native.register_student(body, "fixture-session")["registered"])
            else:
                digest, ciphertext = native._token_details(body)
                self.db.execute("INSERT INTO verifyd_safety_native_devices VALUES (?,?,?,?,?,?)",
                                (str(body.installation), transport, kind, "voice", digest, ciphertext))

    def deliver(self, kind, clear=False):
        parent = self.parent
        self.send.reset_mock()
        return broadcasts._deliver(dict(
            school_id="fixture", sender_id="sender", recipient_id=kind, role_kind=kind,
            audience="everyone", category="all_clear" if clear else "shelter",
            alert_id="ssbc_" + "b" * 32 if clear else parent,
            parent_alert_id=parent if clear else None, class_label=None,
        ))

    def test_both_providers_for_each_authorized_role_and_matching_clear(self):
        for kind in ("admin", "response", "staff", "guardian", "student"):
            self.enroll(kind)
            keys = {}
            for clear, category in ((False, "urgent"), (True, "all_clear")):
                with self.subTest(role=kind, category=category):
                    self.assertEqual(self.deliver(kind, clear), 1)
                    self.assertEqual(self.send.call_count, 2)
                    fcm, apple = self.send.call_args_list
                    self.assertEqual(fcm.args[0], "https://fcm.googleapis.com/v1/projects/fixture/messages:send")
                    android = fcm.kwargs["json"]["message"]["android"]
                    self.assertEqual(android["restricted_package_name"], "com.verifyd.safety")
                    self.assertEqual(android["priority"], "HIGH")
                    data = android["data"]
                    self.assertEqual(data["type"], category)
                    keys[category] = data["key"]
                    self.assertTrue(apple.args[0].startswith("https://api.push.apple.com/3/device/"))
                    headers = apple.kwargs["headers"]
                    self.assertEqual(headers["apns-topic"], "com.verifyd.safety")
                    self.assertEqual(headers["apns-push-type"], "alert")
                    self.assertEqual(headers["apns-collapse-id"], keys[category])
                    self.assertEqual(apple.kwargs["json"]["verifyd_safety"]["key"], data["key"])
                    self.assertEqual(apple.kwargs["json"]["aps"].get("content-available"), 1 if clear else None)
                    self.assertEqual(apple.kwargs["json"]["aps"]["sound"],
                                     "verifyd_all_clear.wav" if clear else "verifyd_emergency_v2.wav")
                    if clear:
                        self.assertNotEqual(keys["urgent"], keys["all_clear"])
                        self.assertEqual(data["clears_key"], keys["urgent"])

    def test_separate_apple_alerts_still_reach_the_same_activity(self):
        self.enroll("staff")
        banners = []
        for clear in (False, True):
            self.assertEqual(self.deliver("staff", clear), 1)
            apple = self.send.call_args_list[-1].kwargs
            banners.append(apple["headers"]["apns-collapse-id"])
        self.assertNotEqual(*banners)
        start, end = self.activity.call_args_list
        self.assertEqual(start.args[:4], end.args[:4])
        tag = "verifyd-broadcast-" + self.parent
        self.assertEqual(start.args[4:], ("urgent", tag))
        self.assertEqual(end.args[4:], ("all_clear", tag))
        self.assertEqual(apple["json"]["verifyd_safety"]["clears_key"], banners[0])
        self.assertEqual(apple["json"]["aps"]["content-available"], 1)

    def test_queued_apple_urgent_revalidates_the_original_incident_and_recipient(self):
        for role in ("staff", "student"):
            self.enroll(role)
            def send(ttl):
                self.send.reset_mock()
                return native.deliver(role, "urgent", "verifyd-broadcast-"+self.parent, ttl, apns_only=True,
                                      student_school_id="fixture" if role == "student" else None)
            for ttl in (30, 120):
                with self.subTest(role=role, ttl=ttl):
                    self.assertEqual(send(ttl), (1, 1))
                    self.send.assert_called_once()
                    for table, field in (("broadcasts", "closed_at"), ("broadcasts", "district_origin_id"),
                                         ("broadcast_recipients", "revoked_at")):
                        self.db.execute(f"UPDATE verifyd_safety_{table} SET {field}=1")
                        self.assertEqual(send(ttl), (0, 0))
                        self.send.assert_not_called()
                        self.db.execute(f"UPDATE verifyd_safety_{table} SET {field}=NULL")
            self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET acknowledged_at=1 WHERE recipient_id=?", (role,))
            self.assertEqual(send(30), (0, 0))
            self.send.assert_not_called()
            self.assertEqual(send(120), (1, 1))  # Keep authorized backup delivery possible.

    def assert_suppressed(self, kind):
        for clear in (False, True):
            with self.subTest(role=kind, clear=clear):
                self.assertEqual(self.deliver(kind, clear), 0)
                self.send.assert_not_called()

    def test_suspended_school_and_withdrawn_broadcast_authorization(self):
        self.enroll("staff")
        self.ready.return_value = False
        self.assert_suppressed("staff")
        self.ready.return_value = True
        self.authorized.return_value = False
        self.assert_suppressed("staff")

    def test_changed_role_and_revoked_recipient(self):
        self.enroll("guardian")
        self.roles["guardian"] = "staff"
        self.assert_suppressed("guardian")
        self.roles["guardian"] = "guardian"
        self.queue.fetchone.return_value = None
        self.assert_suppressed("guardian")

    def test_revoked_sessions_cannot_receive_push(self):
        self.enroll("admin")
        self.enroll("student")
        self.db.execute("UPDATE verifyd_voice_sessions SET revoked_at=999")
        self.db.execute("UPDATE verifyd_safety_student_device_sessions SET revoked_at=999")
        self.assert_suppressed("admin")
        self.assert_suppressed("student")

    def test_supervised_school_mismatch_and_consent_revalidation(self):
        self.enroll("student")
        with patch.dict(os.environ, {"VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS": "different-school"}):
            self.assert_suppressed("student")
            with self.assertRaises(HTTPException) as denied:
                self.enroll("student")
            self.assertEqual(denied.exception.status_code, 503)
        self.session.side_effect = HTTPException(403, "withdrawn")
        self.assert_suppressed("student")

    def test_rejections_are_not_counted_as_acceptances(self):
        self.enroll("staff")
        self.send.return_value.is_success = False
        self.send.return_value.status_code = 503
        for clear in (False, True):
            self.assertEqual(self.deliver("staff", clear), 0)
            self.assertEqual(self.send.call_count, 2)

"""Synthetic, offline tests for the private TestFlight diagnostic."""
import asyncio
import contextlib
import hashlib
import json
import sqlite3
import sys
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import httpx
from fastapi import BackgroundTasks, HTTPException
from pydantic import ValidationError
import trust_voice_safety_native_push as native


PHONE = "00112233-4455-4677-8899-aabbccddeeff"
OTHER = "ffeeddcc-bbaa-4988-8766-554433221100"
TOKEN = "ab" * 32
OTHER_TOKEN = "cd" * 32
DIGEST = hashlib.sha256(TOKEN.encode()).hexdigest()
OTHER_DIGEST = hashlib.sha256(OTHER_TOKEN.encode()).hexdigest()
REQUEST = dict(installation=PHONE, token_digest=DIGEST)
BEARER = "Bearer synthetic-local-session"


class Cursor:
    """Use real SQL joins and conflicts with minimal PostgreSQL syntax adapters."""
    def __init__(self, db):
        self.cursor = db.cursor()

    def execute(self, sql, args=()):
        if sql.startswith("SELECT pg_advisory_xact_lock"):
            return
        sql = sql.replace("%s", "?").replace("CURRENT_TIMESTAMP - INTERVAL '30 seconds'",
                                            "datetime('now','-30 seconds')")
        self.cursor.execute(sql, args)

    def fetchone(self):
        return self.cursor.fetchone()


class AppleDeviceTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        # The Build 14 fixture is a phone with no optional ActivityKit enrollment.
        self.db.create_function("to_regclass", 1, lambda _: None)
        self.db.executescript("""
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle_lower TEXT, status TEXT);
            INSERT INTO verifyd_identities VALUES ('user-a','testing','active');
            CREATE TABLE verifyd_voice_sessions(identity_id TEXT, session_id TEXT PRIMARY KEY, revoked_at TEXT);
            INSERT INTO verifyd_voice_sessions VALUES ('user-a','session-a',NULL),('user-a','session-b',NULL);
            CREATE TABLE verifyd_safety_native_devices(installation TEXT, transport TEXT, identity_id TEXT,
              session_id TEXT, digest TEXT, ciphertext TEXT, PRIMARY KEY(installation,transport), UNIQUE(transport,digest));
        """)
        self.db.executemany("INSERT INTO verifyd_safety_native_devices VALUES(?,?,?,?,?,?)", [
            (PHONE, "apns-production", "user-a", "session-a", DIGEST, "ciphertext-a"),
            (OTHER, "apns-production", "user-a", "session-b", OTHER_DIGEST, "ciphertext-b"),
            (PHONE, "apns-sandbox", "user-a", "session-a", DIGEST, "sandbox"),
            (PHONE, "fcm", "user-a", "session-a", DIGEST, "android")])
        self.db.commit()
        self.identity = {"id": "user-a", "handle_lower": "@Testing"}
        self.session = {"session_id": "session-a", "purpose": "trust_voice_session"}
        self.calls = MagicMock()
        self.calls._auth.return_value = (self.identity, self.session)
        self.calls._provider_token.return_value = "synthetic-provider"
        self.calls._token_cipher.return_value.decrypt.return_value = TOKEN.encode()

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        use = stack.enter_context
        use(patch.dict(sys.modules, {"trust_voice_native_calls": self.calls}))
        use(patch.object(native, "_TEST_HANDLE", "testing"))
        use(patch.object(native, "_TEST_REFERENCE", "04D49347"))  # PHONE on 2026-12-30 UTC
        self.enabled = use(patch.object(native, "enabled", return_value=True))
        use(patch.object(native, "get_db", self.connection))
        self.broad = use(patch.object(native, "deliver", side_effect=AssertionError("no broadcast")))
        self.client = use(patch.object(httpx, "Client"))
        self.post = self.client.return_value.__enter__.return_value.post
        self.post.return_value = httpx.Response(200)
        self.tasks = BackgroundTasks()

    @contextlib.contextmanager
    def connection(self):
        with self.db:
            yield MagicMock(cursor=lambda: Cursor(self.db))

    def queue(self, kind="urgent", **params):
        return native.queue_apple_test(native.AppleTest(**{**REQUEST, **params}, kind=kind), self.tasks, BEARER)

    def run_task(self):
        self.assertEqual(len(self.tasks.tasks), 1)
        with patch.object(asyncio, "sleep", new_callable=AsyncMock) as wait, \
                patch.object(native, "run_in_threadpool", new_callable=AsyncMock,
                             side_effect=lambda fn, *args: fn(*args)):
            asyncio.run(self.tasks())
            wait.assert_awaited_once_with(15)
        self.tasks = BackgroundTasks()
        self.broad.assert_not_called()

    def test_preflight_read_only_no_cooldown_no_push(self):
        device = native.AppleTestDevice(**REQUEST)
        for _ in range(2):
            check = native.apple_test_eligibility(device, BEARER)
            self.assertEqual(json.loads(check.body), {"eligible": True})
            self.assertEqual(check.headers["cache-control"], "no-store")
        self.assertFalse(self.db.execute("SELECT 1 FROM sqlite_master WHERE name LIKE '%test_limit'").fetchone())
        self.assertEqual(self.queue().status_code, 202)
        self.calls._auth.assert_called_with(BEARER, require_pilot=False)
        self.client.assert_not_called()
        self.calls._token_cipher.assert_not_called()

    def assert_delivery(self, kind, sound, category):
        with self.assertLogs(native.log, level="INFO") as logs:
            response = self.queue(kind)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.headers["cache-control"], "no-store")
            body = json.loads(response.body)
            test_id = str(UUID(body["test_id"]))
            self.assertEqual(body, {"queued": True, "delay_seconds": 15, "test_id": test_id})
            self.post.assert_not_called()
            self.run_task()
        self.client.assert_called_once_with(http2=True, timeout=3, follow_redirects=False)
        self.calls._token_cipher.return_value.decrypt.assert_called_once_with(b"ciphertext-a")
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args, ("https://api.push.apple.com/3/device/" + TOKEN,))
        headers = self.post.call_args.kwargs["headers"]
        self.assertEqual(headers, {"authorization": "bearer synthetic-provider", "apns-push-type": "alert",
                         "apns-topic": "com.verifyd.safety", "apns-priority": "10", "apns-id": test_id,
                         "apns-expiration": "0", "apns-collapse-id": "safety-test-" + test_id})
        push = self.post.call_args.kwargs["json"]
        self.assertEqual(set(push), {"verifyd_safety", "aps"})
        expires = push["verifyd_safety"]["expires_at"]
        self.assertIsInstance(expires, str)
        self.assertAlmostEqual(int(expires) - time.time(), 90, delta=3)
        self.assertEqual(push["verifyd_safety"], {"type": "remote_test", "kind": kind,
                         "test_id": test_id, "expires_at": expires})
        aps = push["aps"]
        self.assertEqual(aps["content-available"], 1)
        self.assertEqual(aps["sound"], sound)
        self.assertEqual(aps["category"], category)
        self.assertEqual(aps["interruption-level"], "time-sensitive")
        self.assertTrue(aps["alert"]["title"].startswith("TEST ONLY"))
        self.assertIn("No school alert was sent", aps["alert"]["body"])
        self.assertIn("status=200 result=accepted", str(logs.output))
        for secret in (PHONE, OTHER, TOKEN, OTHER_TOKEN, DIGEST, "synthetic-", "ciphertext", "session-a", "user-a"):
            self.assertNotIn(secret, repr([push, logs.output, body]))

    def test_only_current_iphone_urgent(self):
        self.assert_delivery("urgent", "verifyd_emergency_v2.wav", "VERIFYD_SAFETY_URGENT")

    def test_only_current_iphone_all_clear(self):
        self.assert_delivery("all_clear", "verifyd_all_clear.wav", "VERIFYD_SAFETY_ALL_CLEAR")

    def test_private_pair_uses_separate_banners_and_private_activity_tags(self):
        with patch.object(native.live_activity, "after_alert") as activity:
            self.queue()
            self.run_task()
            self.db.execute("UPDATE verifyd_safety_apple_test_limit SET queued_at=datetime('now','-31 seconds')")
            self.db.commit()
            self.queue("all_clear")
            self.run_task()
        first, second = [call.kwargs["headers"] for call in self.post.call_args_list]
        self.assertNotEqual(first["apns-collapse-id"], second["apns-collapse-id"])
        self.assertNotEqual(first["apns-id"], second["apns-id"])
        self.assertEqual(activity.call_count, 2)
        for request, event in zip(self.post.call_args_list, activity.call_args_list):
            meta = request.kwargs["json"]["verifyd_safety"]
            self.assertEqual(request.kwargs["headers"]["apns-id"], meta["test_id"])
            self.assertEqual(event.args[-2:], (meta["kind"], "safety-test-" + meta["test_id"]))
            self.assertTrue(event.kwargs["private"])
            self.assertEqual(event.kwargs["test_sound"], request.kwargs["json"]["aps"]["sound"])

    def test_reject_arbitrary_targets_payloads_digests_and_kinds(self):
        for invalid in ({"kind": "message"}, {"installation": "858C66AD"}, {"token_digest": "A"*64},
                        {"token_digest": "a"*63}, {"token": TOKEN}, {"recipients": [OTHER]},
                        {"school": "abc"}, {"identity_id": "user-a"}, {"delay_seconds": 2},
                        {"test_sound": "other.wav"}, {"sound": "other.wav"},
                        {"body": "custom"}, {"transport": "apns-sandbox"}):
            with self.subTest(invalid=tuple(invalid)), self.assertRaises(ValidationError):
                native.AppleTest(**{**REQUEST, "kind": "urgent", **invalid})
        with self.assertRaises(ValidationError):
            native.AppleTestDevice(**REQUEST, kind="urgent")
        self.client.assert_not_called()

    def test_no_wrong_account_reviewer_revoked_session_or_other_device(self):
        scenarios = [
            (self.identity, {"handle_lower": "not-the-pilot"}, {}, 403),
            (self.session, {"purpose": "safety_apple_review_v1"}, {}, 403),
            (self.identity, {"id": "different-user"}, {}, 409),
            (self.session, {"session_id": "session-b"}, {}, 409),
            (self.session, {"session_id": "session-b"}, {"installation": OTHER, "token_digest": OTHER_DIGEST}, 403),
            (self.session, {}, {"token_digest": OTHER_DIGEST}, 409)]
        for auth, overrides, request, status in scenarios:
            with self.subTest(overrides=overrides), patch.dict(auth, overrides):
                with self.assertRaises(HTTPException) as error:
                    self.queue(**request)
                self.assertEqual(error.exception.status_code, status)
                with self.assertRaises(HTTPException) as error:
                    native.apple_test_eligibility(native.AppleTestDevice(**{**REQUEST, **request}), BEARER)
                self.assertEqual(error.exception.status_code, status)
        self.calls._auth.side_effect = HTTPException(401)
        with self.assertRaises(HTTPException) as error:
            self.queue()
        self.assertEqual(error.exception.status_code, 401)
        self.enabled.return_value = False
        with self.assertRaises(HTTPException) as error:
            self.queue()
        self.assertEqual(error.exception.status_code, 503)
        self.client.assert_not_called()
        self.assertFalse(self.tasks.tasks)

    def test_switch_while_locked_cancels_without_fallback_to_any_other_device(self):
        pristine = sqlite3.connect(":memory:")
        self.addCleanup(pristine.close)
        self.db.backup(pristine)
        for sql in ("DELETE FROM verifyd_safety_native_devices WHERE transport='apns-production'",
                    "UPDATE verifyd_safety_native_devices SET digest='changed' WHERE installation='" + PHONE + "'",
                    "UPDATE verifyd_safety_native_devices SET session_id='session-b'",
                    "UPDATE verifyd_safety_native_devices SET identity_id='user-b'",
                    "UPDATE verifyd_voice_sessions SET revoked_at='now'",
                    "UPDATE verifyd_identities SET status='disabled'",
                    "UPDATE verifyd_identities SET handle_lower='changed'"):
            with self.subTest(sql=sql):
                self.queue()
                self.db.execute(sql)
                self.run_task()
                self.post.assert_not_called()
                with self.assertRaises(HTTPException) as error:
                    self.queue()
                self.assertEqual(error.exception.status_code, 409)
                pristine.backup(self.db)

    def test_replay_limited_across_both_sounds_and_pin_survives_cooldown(self):
        self.queue()
        with self.assertRaises(HTTPException) as error:
            self.queue("all_clear")
        self.assertEqual(error.exception.status_code, 429)
        self.assertEqual(error.exception.headers, {"Retry-After": "30"})
        self.assertEqual(len(self.tasks.tasks), 1)
        self.db.execute("UPDATE verifyd_safety_apple_test_limit SET queued_at=datetime('now','-31 seconds')")
        self.db.commit()
        with patch.object(native, "_apple_reference", return_value="04D49347"), \
                patch.dict(self.session, session_id="session-b"), self.assertRaises(HTTPException) as error:
            self.queue(installation=OTHER, token_digest=OTHER_DIGEST)
        self.assertEqual(error.exception.status_code, 429)
        self.assertEqual(self.queue("all_clear").status_code, 202)

    def test_bad_ciphertext_cannot_redirect_a_push(self):
        self.queue()
        self.calls._token_cipher.return_value.decrypt.return_value = OTHER_TOKEN.encode()
        self.run_task()
        self.post.assert_not_called()

    def test_stale_task_or_feature_disabled_no_network(self):
        self.queue()
        self.enabled.return_value = False
        self.run_task()
        self.enabled.return_value = True
        native._send_apple_test(native.AppleTest(**REQUEST, kind="urgent"),
                                ("user-a", "session-a"), "expired", time.monotonic() - 31)
        self.client.assert_not_called()

    def test_apple_rejection_or_timeout_no_retry_no_sensitive_logs_or_device_mutation(self):
        for outcome in [httpx.ReadTimeout("synthetic " + TOKEN), httpx.Response(410, text="synthetic " + TOKEN)]:
            self.post.reset_mock()
            self.post.side_effect = [outcome]
            self.queue()
            with self.assertLogs(native.log, level="INFO") as logs, \
                    patch.object(native.live_activity, "after_alert") as activity:
                self.run_task()
            activity.assert_not_called()
            self.assertNotIn(TOKEN, repr(logs.output))
            self.assertNotIn("synthetic", repr(logs.output))
            self.assertRegex(repr(logs.output), r"result=rejected|error=ReadTimeout")
            self.post.assert_called_once()
            self.assertEqual(self.db.execute("SELECT count(*) FROM verifyd_safety_native_devices").fetchone()[0], 4)
            self.db.execute("UPDATE verifyd_safety_apple_test_limit SET queued_at=datetime('now','-31 seconds')")

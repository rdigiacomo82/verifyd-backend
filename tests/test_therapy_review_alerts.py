"""Offline tests for the real Therapy outbox and Resend transport."""
import importlib
import os
import sqlite3
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

FLAG = "VERIFYD_THERAPY_VALIDATOR_ENABLED"
INBOX = "owner@example.invalid"
URL = "https://vfvid.com/admin?section=therapy"


class Store:
    """Translate PostgreSQL time syntax to a controllable SQLite clock."""
    def __init__(self):
        self.now = 100000
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.create_function("now", 0, lambda: self.now)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_therapy_professional_applications (
                identity_id TEXT PRIMARY KEY, status TEXT, submitted_at INTEGER);
            CREATE TABLE verifyd_therapy_professional_notices (
                notice_id TEXT PRIMARY KEY, identity_id TEXT, kind TEXT, created_at INTEGER);
        """)

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *args):
        return self.db.__exit__(*args)

    def cursor(self):
        return self

    def execute(self, sql, params=()):
        sql = sql.replace("DEFAULT NOW()", "DEFAULT (NOW())")
        sql = sql.replace("INTERVAL '23 hours'", "82800").replace("INTERVAL '1 minute'", "60")
        sql = sql.replace(" FOR UPDATE OF q SKIP LOCKED", "")
        self.result = self.db.execute(sql.replace("%s", "?"), params)

    def fetchone(self):
        return self.result.fetchone()


class TherapyReviewAlerts(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.db = self.store.db
        self.addCleanup(self.db.close)
        self.enterContext(patch.dict(os.environ, {
            FLAG: "1", "RESEND_API_KEY": "offline-fixture",
            "VERIFYD_DASHBOARD_REVIEW_EMAIL": INBOX,
        }, clear=True))
        self.enterContext(patch.dict(sys.modules, {
            "database": SimpleNamespace(get_db=lambda: self.store),
        }))
        for name in ("trust_voice_admin", "nova_alerts", "therapy_review_alerts"):
            sys.modules.pop(name, None)
        self.post = self.enterContext(patch.object(httpx, "post"))
        self.post.return_value = httpx.Response(200, json={"id": "offline-receipt"})
        self.outbox = importlib.import_module("therapy_review_alerts")
        with self.store as cur:
            self.outbox.schema(cur)

    def submit(self, notice="notice-1", state="pending", kind="submitted"):
        with self.store as cur:
            cur.execute("""INSERT INTO verifyd_therapy_professional_applications
                VALUES ('applicant',%s,NOW()) ON CONFLICT(identity_id) DO UPDATE
                SET status=excluded.status,submitted_at=excluded.submitted_at""", (state,))
            cur.execute("""INSERT INTO verifyd_therapy_professional_notices
                VALUES (%s,'applicant',%s,NOW())""", (notice, kind))
            self.outbox.enqueue(cur, "applicant", notice)

    def row(self, notice="notice-1"):
        return self.db.execute("SELECT * FROM verifyd_therapy_review_alerts WHERE notice_id=?",
                               (notice,)).fetchone()

    def test_transactional_enqueue_and_rollback(self):
        self.submit("rejected", state="rejected")
        self.submit("approved", kind="approved")
        self.assertIsNone(self.row("rejected"))
        self.assertIsNone(self.row("approved"))
        with self.assertRaises(RuntimeError), self.store as cur:
            cur.execute("""INSERT INTO verifyd_therapy_professional_notices
                VALUES ('notice-1','applicant','submitted',NOW())""")
            self.outbox.enqueue(cur, "different", "notice-1")
            self.assertIsNone(self.row())
            self.outbox.enqueue(cur, "applicant", "notice-1")
            self.assertIsNotNone(self.row())
            raise RuntimeError("roll back application")
        self.assertIsNone(self.row())
        self.assertEqual(self.outbox.deliver(), 0)
        self.post.assert_not_called()

    def test_generic_message_only_once_and_post_commit(self):
        self.submit()
        with self.store as cur:
            self.outbox.enqueue(cur, "applicant", "notice-1")
        self.post.assert_not_called()
        self.assertEqual(self.outbox.deliver(), 1)
        self.assertEqual(self.outbox.deliver(), 0)
        self.post.assert_called_once()
        args = self.post.call_args.kwargs
        message = args["json"]
        self.assertEqual(message["to"], [INBOX])
        self.assertEqual(set(message), {"from", "to", "subject", "text"})
        self.assertEqual([w for w in message["text"].split() if "://" in w], [URL])
        self.assertNotIn("applicant", str(message))
        self.assertNotIn("notice-1", str(message))
        self.assertEqual(args["headers"]["Idempotency-Key"], "therapy-review/notice-1")
        self.assertEqual(self.row()["provider_id"], "offline-receipt")
        self.assertIsNotNone(self.row()["accepted_at"])
        self.assertIsNone(self.row()["next_attempt"])

    def test_unavailable_and_disabled_do_not_consume_attempts(self):
        self.submit()
        for setting in ({FLAG: "0"}, {"RESEND_API_KEY": ""}):
            with patch.dict(os.environ, setting):
                self.assertEqual(self.outbox.deliver(), 0)
        self.assertEqual(self.row()["attempts"], 0)
        self.post.assert_not_called()

    def test_resolved_or_superseded_submission_is_skipped(self):
        self.submit()
        self.db.execute("UPDATE verifyd_therapy_professional_applications SET status='rejected'")
        self.assertEqual(self.outbox.deliver(), 0)
        self.store.now += 5
        self.submit("resubmission")
        self.assertEqual(self.outbox.deliver(), 1)
        self.post.assert_called_once()
        self.assertEqual(self.row()["attempts"], 0)
        self.assertEqual(self.row("resubmission")["attempts"], 1)

    def test_retry_after_transport_failure_is_bounded_and_redacted(self):
        self.submit()
        self.post.side_effect = [httpx.ReadTimeout("private provider detail"),
                                 httpx.Response(200, json={"id": "retried"})]
        with self.assertLogs("therapy_review_alerts", level="WARNING") as logs:
            self.assertEqual(self.outbox.deliver(), 0)
        self.assertNotIn("private provider detail", str(logs.output))
        self.assertIsNone(self.row()["accepted_at"])
        self.assertEqual(self.outbox.deliver(), 0)
        self.assertEqual(self.post.call_count, 1)
        self.store.now += 61
        self.assertEqual(self.outbox.deliver(), 1)
        self.assertEqual(self.post.call_args_list[0], self.post.call_args_list[1])
        self.assertEqual(self.row()["attempts"], 2)

    def test_second_worker_does_not_claim_inflight_request(self):
        self.submit()
        overlapping = Mock()

        def provider(*args, **kwargs):
            overlapping(self.db.in_transaction, self.outbox.deliver())
            return httpx.Response(202, json={"id": "single"})

        self.post.side_effect = provider
        self.assertEqual(self.outbox.deliver(), 1)
        overlapping.assert_called_once_with(False, 0)
        self.post.assert_called_once()

    def test_expired_retry_is_not_resent(self):
        self.submit()
        self.post.return_value = httpx.Response(200, json={})
        with self.assertLogs("therapy_review_alerts", level="WARNING"):
            self.assertEqual(self.outbox.deliver(), 0)
        self.store.now += 24 * 3600
        self.assertEqual(self.outbox.deliver(), 0)
        self.post.assert_called_once()
        self.assertIsNone(self.row()["accepted_at"])


if __name__ == "__main__":
    unittest.main()

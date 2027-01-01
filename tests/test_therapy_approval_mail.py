"""Prospective Therapy confirmations, isolated database and no outbound network."""
import importlib
import os
import sqlite3
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


FLAG = "VERIFYD_THERAPY_VALIDATOR_ENABLED"
ADDRESS = "recipient@example.invalid"


class Store:
    """Use an in-memory clock with PostgreSQL transaction time semantics."""
    def __init__(self):
        self.now = 100000
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.create_function("now", 0, lambda: self.now)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_identities (
                id TEXT PRIMARY KEY, email_lower TEXT, status TEXT, email_verified BOOLEAN);
            CREATE TABLE verifyd_therapy_professional_applications (
                identity_id TEXT PRIMARY KEY, status TEXT, reviewed_at INTEGER);
            CREATE TABLE verifyd_therapy_professional_notices (
                notice_id TEXT PRIMARY KEY, identity_id TEXT, kind TEXT, created_at INTEGER);
            CREATE TABLE verifyd_therapy_screenings (identity_id TEXT, result TEXT, clearance_id TEXT);
            CREATE TABLE verifyd_therapy_clearances (id TEXT, valid_through DATE);
        """)
        with self.db as conn:
            conn.execute("INSERT INTO verifyd_identities VALUES ('candidate',?,'active',TRUE)", (ADDRESS,))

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


class ApprovalMail(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.db = self.store.db
        self.addCleanup(self.db.close)
        self.send = Mock(return_value="fixture-receipt")
        self.enterContext(patch.dict(os.environ, {FLAG: "1", "RESEND_API_KEY": "fixture"}, clear=True))
        self.enterContext(patch.dict(sys.modules, {
            "database": SimpleNamespace(get_db=lambda: self.store),
            "nova_alerts": SimpleNamespace(_send=self.send),
        }))
        sys.modules.pop("therapy_approval_mail", None)
        self.mail = importlib.import_module("therapy_approval_mail")
        with self.store as cur:
            self.mail.schema(cur)

    def seed(self, cur, kind="approved", state="approved"):
        cur.execute("""INSERT INTO verifyd_therapy_professional_applications
            VALUES ('candidate',%s,NOW())""", (state,))
        cur.execute("""INSERT INTO verifyd_therapy_professional_notices
            VALUES ('event-1','candidate',%s,NOW())""", (kind,))

    def queue(self):
        with self.store as cur:
            self.seed(cur)
            self.assertTrue(self.mail.enqueue(cur, "candidate", "event-1"))
            self.assertFalse(self.mail.enqueue(cur, "candidate", "event-1"))

    def row(self):
        return self.db.execute("SELECT * FROM verifyd_therapy_approval_mail").fetchone()

    def test_gated_schema_and_no_backfill(self):
        with patch.dict(os.environ, {FLAG: "0"}):
            blocked = Mock()
            self.mail.schema(blocked)
            self.assertFalse(self.mail.enqueue(blocked, "candidate", "event-1"))
            blocked.execute.assert_not_called()
            self.assertEqual(self.mail.deliver(), 0)
            with self.store as cur:
                self.seed(cur)
        self.store.now += 60
        with self.store as cur:
            self.mail.schema(cur)
            self.assertFalse(self.mail.enqueue(cur, "candidate", "event-1"))
        self.assertIsNone(self.row())
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_not_called()

    def test_rollback_cancels_mail(self):
        with self.assertRaises(RuntimeError), self.store as cur:
            self.seed(cur)
            self.assertTrue(self.mail.enqueue(cur, "candidate", "event-1"))
            raise RuntimeError("cancel transaction")
        self.assertIsNone(self.row())
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_not_called()

    def test_rejected_pending_and_wrong_identity_never_queue(self):
        with self.store as cur:
            self.seed(cur, "rejected", "rejected")
            self.assertFalse(self.mail.enqueue(cur, "candidate", "event-1"))
            cur.execute("UPDATE verifyd_therapy_professional_notices SET kind='approved'")
            cur.execute("UPDATE verifyd_therapy_professional_applications SET status='pending'")
            self.assertFalse(self.mail.enqueue(cur, "candidate", "event-1"))
            cur.execute("UPDATE verifyd_therapy_professional_applications SET status='approved'")
            self.assertFalse(self.mail.enqueue(cur, "other", "event-1"))
            cur.execute("UPDATE verifyd_identities SET email_verified=FALSE")
            self.assertFalse(self.mail.enqueue(cur, "candidate", "event-1"))
        self.assertIsNone(self.row())
        self.send.assert_not_called()

    def test_verified_current_address_and_single_receipt(self):
        self.queue()
        self.send.assert_not_called()
        with self.db as db:
            db.execute("UPDATE verifyd_identities SET email_lower='current@example.invalid'")
        self.assertEqual(self.mail.deliver(), 1)
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_called_once()
        recipient, subject, body, key = self.send.call_args.args
        self.assertEqual(recipient, "current@example.invalid")
        self.assertIn("approved", subject.lower())
        self.assertIn("https://vfvid.com/therapy", body)
        self.assertIn("adult testing only", body)
        self.assertEqual(key, "therapy-approval/event-1")
        for item in (ADDRESS, recipient, "event-1", "candidate", "TEST", "admin?"):
            self.assertNotIn(item, subject + body)
        row = self.row()
        self.assertEqual(row["provider_id"], "fixture-receipt")
        self.assertIsNotNone(row["accepted_at"])
        self.assertIsNone(row["next_attempt"])
        self.assertEqual(row["attempts"], 1)
        self.assertNotIn(recipient, str(dict(row)))

    def test_unverified_inactive_revoked_or_superseded_skip_delivery(self):
        self.queue()
        for change in (
            "UPDATE verifyd_identities SET email_verified=FALSE",
            "UPDATE verifyd_identities SET status='suspended'",
            "UPDATE verifyd_therapy_professional_applications SET status='revoked'",
            "UPDATE verifyd_therapy_professional_applications SET reviewed_at=reviewed_at+1",
        ):
            with self.subTest(change=change):
                self.db.execute(change)
                self.assertIsNone(self.mail._claim())
                self.send.assert_not_called()
                self.db.execute("UPDATE verifyd_identities SET email_verified=TRUE,status='active'")
                self.db.execute("UPDATE verifyd_therapy_professional_applications SET status='approved', reviewed_at=now()")
                self.db.commit()
        self.assertEqual(self.row()["attempts"], 0)

    def test_expired_automatic_approval_skipped(self):
        self.queue()
        with self.db as db:
            db.execute("INSERT INTO verifyd_therapy_screenings VALUES ('candidate','approved','clearance')")
            db.execute("INSERT INTO verifyd_therapy_clearances VALUES ('clearance',CURRENT_DATE)")
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_not_called()
        with self.db as db:
            db.execute("UPDATE verifyd_therapy_clearances SET valid_through=date('now','+2 days')")
        self.assertEqual(self.mail.deliver(), 1)
        self.send.assert_called_once()

    def test_retry_reserves_before_network_and_preserves_key(self):
        self.queue()
        overlapping = Mock()

        def transport(*args):
            overlapping(self.db.in_transaction, self.mail.deliver())
            raise TimeoutError("private provider detail")

        self.send.side_effect = transport
        with self.assertLogs("therapy_approval_mail", level="WARNING") as logs:
            self.assertEqual(self.mail.deliver(), 0)
        self.assertNotIn("private provider detail", str(logs.output))
        overlapping.assert_called_once_with(False, 0)
        self.send.side_effect = None
        self.assertEqual(self.mail.deliver(), 0)
        self.assertIsNone(self.row()["accepted_at"])
        self.store.now += 61
        self.assertEqual(self.mail.deliver(), 1)
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.send.call_args_list[0], self.send.call_args_list[1])
        self.assertEqual(self.row()["attempts"], 2)

    def test_missing_receipt_and_retry_deadline(self):
        self.queue()
        self.send.return_value = None
        with self.assertLogs("therapy_approval_mail", level="WARNING"):
            self.assertEqual(self.mail.deliver(), 0)
        self.store.now += 24 * 3600
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_called_once()
        self.assertIsNone(self.row()["accepted_at"])

    def test_test_confirmation_is_labelled_and_never_queues(self):
        self.assertEqual(self.mail.send_confirmation(ADDRESS, "fixture-event", test=True), "fixture-receipt")
        recipient, subject, body, key = self.send.call_args.args
        self.assertEqual((recipient, key), (ADDRESS, "fixture-event"))
        self.assertIn("TEST", subject)
        self.assertIn("TEST", body)
        self.assertIn("No access was granted", body)
        self.assertIsNone(self.row())
        self.assertIsNone(self.db.execute("SELECT * FROM verifyd_therapy_professional_notices").fetchone())
        self.assertEqual(self.mail.deliver(), 0)
        self.send.assert_called_once()


if __name__ == "__main__":
    unittest.main()

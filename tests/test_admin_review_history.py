"""Exercise the read-only history query against fixture audit records."""
import importlib
import sqlite3
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch


class History(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("to_regclass", 1, lambda name: name)
        self.db.executescript("""
            CREATE TABLE verifyd_identities(id TEXT, handle TEXT);
            INSERT INTO verifyd_identities VALUES ('one','Candidate');
            CREATE TABLE verifyd_therapy_professional_decisions(
                applicant_id TEXT, recorded_at INTEGER, next_status TEXT, reason TEXT);
            INSERT INTO verifyd_therapy_professional_decisions VALUES
                ('one',1,'rejected','private'), ('one',3,'approved',''), ('one',5,'revoked','');
            CREATE TABLE vf_org_log(name TEXT, request_id TEXT, action TEXT, event_at INTEGER);
            INSERT INTO vf_org_log VALUES
                ('group','case','approve',1), ('group','case','activate',2),
                ('group','case','revoke',3), ('owner',NULL,'reviewer-password',4);
            CREATE TABLE verifyd_dashboard_trials(
                product TEXT, status TEXT, decided_at INTEGER, applicant_email TEXT);
            INSERT INTO verifyd_dashboard_trials VALUES
                ('therapy','approved',2,'qa@example.invalid'), ('handle','pending',NULL,'qa2@example.invalid');
        """)
        self.trials = SimpleNamespace(enabled=lambda: True,
            TEST_HANDLES={"therapy": "ExampleTherapist", "handle": "samplegroup"})
        self.enterContext(patch.dict(sys.modules, {"admin_review_trials": self.trials}))
        sys.modules.pop("admin_review_history", None)
        self.api = importlib.import_module("admin_review_history")
        self.db.execute("PRAGMA query_only = 1")

    def execute(self, statement, params=()):
        self.result = self.db.execute(statement.replace("%s", "?"), params)

    def fetchone(self):
        return self.result.fetchone()

    def fetchall(self):
        return [dict(row, decided_at=datetime.fromtimestamp(row["decided_at"], timezone.utc))
                for row in self.result.fetchall()]

    def test_scoped_events_and_only_four_public_fields(self):
        events = self.api.recent(self, "therapy")
        self.assertEqual([r["status"] for r in events], ["revoked","approved","approved","rejected"])
        self.assertEqual(events[2], {"handle":"ExampleTherapist", "is_test":True,
            "status":"approved", "decided_at":"1970-01-01T00:00:02+00:00"})
        for event in events:
            self.assertEqual(set(event), {"handle","is_test","status","decided_at"})
        events = self.api.recent(self, "handle")
        self.assertEqual([r["status"] for r in events], ["revoked","approved"])
        self.assertTrue(all(r["handle"] == "group" and not r["is_test"] for r in events))

    def test_real_events_available_without_simulations(self):
        self.trials.enabled = lambda: False
        events = self.api.recent(self, "therapy")
        self.assertEqual([r["status"] for r in events], ["revoked","approved","rejected"])
        self.assertTrue(all(r["handle"] == "Candidate" and not r["is_test"] for r in events))

    def test_withdrawal_is_distinct_from_denial(self):
        self.db.execute("PRAGMA query_only = 0")
        self.db.execute("INSERT INTO vf_org_log VALUES ('sample','other','withdraw',8)")
        self.db.execute("PRAGMA query_only = 1")
        event = self.api.recent(self, "handle")[0]
        self.assertEqual((event["handle"], event["status"]), ("sample", "withdrawn"))

    def test_latest_fifty_including_confirmed_trial(self):
        self.db.execute("PRAGMA query_only = 0")
        self.db.executemany("INSERT INTO vf_org_log VALUES ('group','case','reject',?)",
                            [(item,) for item in range(10,70)])
        self.db.execute("UPDATE verifyd_dashboard_trials SET status='approved',decided_at=70 WHERE product='handle'")
        self.db.execute("PRAGMA query_only = 1")
        events = self.api.recent(self, "handle")
        self.assertEqual(len(events), 50)
        self.assertEqual(events[0]["handle"], "samplegroup")
        self.assertTrue(events[0]["is_test"])
        self.assertEqual(events[-1]["decided_at"], "1970-01-01T00:00:21+00:00")

"""In-memory withdrawal guards, archive preservation and trial mail suppression."""
import importlib
import os
import sqlite3
import sys
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

import admin_review_withdrawals as archive


class WithdrawalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_TRIAL_THERAPY_EMAIL": "one@example.invalid",
            "VERIFYD_TRIAL_HANDLE_EMAIL": "two@example.invalid",
            "VERIFYD_DASHBOARD_REVIEW_EMAIL": "owner@example.invalid",
            "VERIFYD_THERAPY_VALIDATOR_ENABLED": "1"}, clear=True))
        self.send = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "database": SimpleNamespace(get_db=None),
            "nova_alerts": SimpleNamespace(_send=self.send),
            "trust_voice_admin": SimpleNamespace(dashboard_review_email=lambda: "owner@example.invalid"),
            "protected_handles": SimpleNamespace(SUPPORT="support@example.invalid")}))
        sys.modules.pop("admin_review_trials", None)
        self.trials = importlib.import_module("admin_review_trials")
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.now = "2027-01-01T10:11:12+00:00"
        self.db.create_function("now", 0, lambda: self.now)
        self.db.create_function("pg_advisory_xact_lock", 1, lambda n: n)
        self.db.executescript("""
            CREATE TABLE vf_org_requests(id TEXT PRIMARY KEY, name TEXT, state TEXT,
                evidence TEXT, identity_id TEXT, reviewed TEXT);
            INSERT INTO vf_org_requests VALUES ('original','example','pending','record',NULL,NULL);
            CREATE TABLE vf_org_log(request_id TEXT, action TEXT, name TEXT);
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle TEXT);
            INSERT INTO verifyd_identities VALUES ('author','Therapist');
            CREATE TABLE verifyd_therapy_professional_applications(
                identity_id TEXT, status TEXT, submitted_at TEXT, reviewed_by TEXT, reviewed_at TEXT);
            INSERT INTO verifyd_therapy_professional_applications
                VALUES ('author','pending',now(),NULL,NULL);
        """)
        self.handle = dict(target="original", confirm_handle="@example", confirmed_test=True)
        self.therapy = dict(identity_id="author", submitted_at=self.now,
                            confirm_handle="@Therapist", confirmed_test=True)

    def execute(self, sql, params=()):
        sql = sql.replace(" FOR UPDATE", "").replace(" FOR SHARE", "")
        sql = sql.replace("DEFAULT NOW()", "DEFAULT (now())").replace("%s", "?")
        if "FROM pg_constraint" in sql:
            sql = "SELECT 1 WHERE FALSE"  # This fixture always uses the current schema.
        self.rows = self.db.execute(sql, params)

    def fetchone(self):
        row = self.rows.fetchone()
        if row is None:
            return
        item = dict(row)
        if "submitted_at" in item:
            item["submitted_at"] = datetime.fromisoformat(item["submitted_at"])
        return item

    def test_strict_confirmation_and_no_decision_payload(self):
        for model, payload in [(archive.HandleWithdrawal, self.handle),
                               (archive.TherapyWithdrawal, self.therapy)]:
            for bad in [{"confirmed_test": "true"}, {"confirmed_test": 1},
                        {"confirm_handle": "example"}, {"action": "approve"}]:
                with self.assertRaises(ValidationError):
                    model(**(payload | bad))
            with self.assertRaises(HTTPException) as failure:
                model(**(payload | {"confirmed_test": False})).require_test()
            self.assertEqual(failure.exception.status_code, 422)

    def test_organization_case_kept_once_without_grant_or_mail(self):
        self.db.execute("INSERT INTO vf_org_requests VALUES ('prior','example','approved',NULL,NULL,NULL)")
        data = archive.HandleWithdrawal(**self.handle)
        archive.handle(self, data)
        for target in ("original", "prior"):
            with self.assertRaises(HTTPException) as conflict:
                archive.handle(self, archive.HandleWithdrawal(**(self.handle | {"target":target})))
            self.assertEqual(conflict.exception.status_code, 409)
        rows = self.db.execute("SELECT state,evidence,identity_id FROM vf_org_requests ORDER BY id")
        self.assertEqual(list(map(tuple, rows)), [("withdrawn","record",None), ("approved",None,None)])
        self.assertEqual(list(map(tuple, self.db.execute("SELECT * FROM vf_org_log"))),
                         [("original","withdraw","example")])
        self.send.assert_not_called()

    def test_changed_handle_and_reapplication_blocked(self):
        with self.assertRaises(HTTPException):
            archive.handle(self, archive.HandleWithdrawal(**(self.handle | {"confirm_handle":"@other"})))
        for change in [{"confirm_handle": "@therapist"}, {"submitted_at": "stale"}]:
            with self.assertRaises(HTTPException) as failure:
                archive.therapy(self, "owner", archive.TherapyWithdrawal(**(self.therapy | change)))
            self.assertEqual(failure.exception.status_code, 409)
        self.assertEqual(self.db.execute("SELECT state FROM vf_org_requests").fetchone()[0], "pending")
        self.assertEqual(self.db.execute(
            "SELECT status FROM verifyd_therapy_professional_applications").fetchone()[0], "pending")

    def test_synthetic_withdrawals_are_final_without_email(self):
        self.trials.schema(self)
        self.trials.seed(self, *self.trials.addresses())
        for product in ("therapy","handle"):
            handle = "@" + self.trials.TEST_HANDLES[product]
            self.trials.withdraw(self, product, "reviewer", handle, self.now)
            with self.assertRaises(HTTPException):
                self.trials.withdraw(self, product, "reviewer", handle, self.now)
        self.trials.seed(self, *self.trials.addresses())
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM verifyd_dashboard_trials WHERE status='withdrawn'").fetchone()[0], 2)
        self.assertIsNone(self.db.execute(
            "SELECT 1 FROM verifyd_dashboard_trial_mail WHERE event='decision' OR due_at IS NOT NULL").fetchone())
        self.send.assert_not_called()

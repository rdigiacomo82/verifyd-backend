"""Exercise organization case hints and decision-time checks without live mail or accounts."""
import hashlib
import importlib
import os
import sqlite3
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = "/trust-voice/organization"
SESSION = {"X-Review-Session": "local-review-session"}
EMAIL = "owner@example.invalid"


class Store:
    """Local equivalents for the PostgreSQL functions used by these two routes."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("now", 0, lambda: 10000)
        self.db.create_function("vf_is_protected", 1, lambda name: False)
        self.db.create_function("convert_to", 2, lambda text, encoding: text.encode(encoding))
        self.db.create_function("sha256", 1, lambda data: hashlib.sha256(data).digest())
        self.db.create_function("encode", 2, lambda data, fmt: data.hex() if fmt == "hex" else None)
        self.db.executescript("""
            CREATE TABLE verifyd_handle_challenges(
                owner_key TEXT, action TEXT, digest TEXT, sent_at INTEGER);
            CREATE TABLE verifyd_identities(
                handle_lower TEXT UNIQUE, email_lower TEXT UNIQUE, organization_verified BOOLEAN DEFAULT FALSE);
            CREATE TABLE vf_org_requests(
                id TEXT PRIMARY KEY, name TEXT, email TEXT, state TEXT, evidence TEXT DEFAULT '{}',
                created INTEGER DEFAULT 0, notified BOOLEAN DEFAULT FALSE, reviewed INTEGER);
            CREATE TABLE vf_org_updates(source TEXT, entries INTEGER, updated TEXT);
            CREATE TABLE vf_org_names(name TEXT PRIMARY KEY);
            CREATE TABLE vf_org_log(request_id TEXT, action TEXT, name TEXT, event_at INTEGER DEFAULT (now()));
        """)
        with self.db as conn:
            conn.execute("""INSERT INTO verifyd_handle_challenges
                VALUES ('org-review:owner','org-session',?,now())""",
                         (hashlib.sha256(SESSION["X-Review-Session"].encode()).hexdigest(),))

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *args):
        return self.db.__exit__(*args)

    def cursor(self):
        return self

    def execute(self, sql, params=()):
        sql = sql.replace(" FOR UPDATE", "").replace("interval '10 minutes'", "600")
        self.result = self.db.execute(sql.replace("%s", "?").replace("::text", ""), params)

    def fetchall(self):
        rows = [dict(row) for row in self.result.fetchall()]
        for row in rows:
            if "decided_at" in row:
                row["decided_at"] = datetime.fromtimestamp(row["decided_at"], timezone.utc)
        return rows

    def fetchone(self):
        return self.result.fetchone()


class HandleConflict(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.db = self.store.db
        self.addCleanup(self.db.close)
        self.send = Mock(return_value=True)
        self.enterContext(patch.dict(os.environ, {"VF_ORG_ISOLATED_TEST": "yes"}, clear=True))
        self.enterContext(patch.dict(sys.modules, {
            "database": SimpleNamespace(get_db=lambda: self.store, is_valid_email=None),
            "emailer": SimpleNamespace(_send=self.send, BACKEND_URL="https://backend.example.invalid"),
            "trust_voice_identity": SimpleNamespace(
                _feature_enabled=lambda: False, _ensure_identity_schema=lambda: None,
                _normalize_handle=lambda name: name, _validate_handle=lambda name: (name, name.lower()),
                _school_managed_handle_reserved=lambda cur, name: False,
                _handle_history_reserved=lambda cur, name: False),
        }))
        for name in ("trust_voice_admin", "org_sources", "protected_handles"):
            sys.modules.pop(name, None)
        api = importlib.import_module("protected_handles")
        app = FastAPI()
        app.include_router(api.router, prefix="/trust-voice")
        self.http = self.enterContext(TestClient(app))
        self.seed("sample", "example", EMAIL)

    def seed(self, reference, name, email, state="pending"):
        with self.db as db:
            db.execute("INSERT INTO vf_org_requests (id,name,email,state) VALUES (?,?,?,?)",
                       (reference, name, email, state))

    def identity(self, handle, email):
        with self.db as db:
            db.execute("INSERT INTO verifyd_identities (handle_lower,email_lower) VALUES (?,?)",
                       (handle, email))

    def cases(self):
        response = self.http.get(ROOT + "/cases", headers=SESSION)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["cache-control"])
        return {r["id"]: r["approval_block"] for r in response.json()["cases"]}

    def decide(self, action="approve", expected=200):
        response = self.http.post(ROOT + "/decision", headers=SESSION,
                                  json={"action": action, "target": "sample"})
        self.assertEqual(response.status_code, expected)
        return response.json()

    def assertBlocked(self, detail="Existing identity requires separate review."):
        self.assertEqual(self.decide(expected=409)["detail"], detail)
        self.assertEqual(self.db.execute("SELECT state FROM vf_org_requests WHERE id='sample'").fetchone()[0],
                         "pending")
        self.assertIsNone(self.db.execute("SELECT * FROM vf_org_log").fetchone())
        self.send.assert_not_called()

    def test_email_conflict_no_notice_or_change(self):
        self.identity("alreadytaken", EMAIL)
        self.assertEqual(self.cases(), {"sample": "email"})
        self.assertBlocked()

    def test_handle_only_email_reservation_also_blocks(self):
        self.identity("reservedname", "handle-only:" + hashlib.sha256(EMAIL.encode()).hexdigest())
        self.assertEqual(self.cases(), {"sample": "email"})
        self.assertBlocked()

    def test_handle_conflict_rechecked_after_opening_case(self):
        self.assertIsNone(self.cases()["sample"])
        self.identity("example", "other@example.invalid")
        self.assertBlocked()
        self.assertEqual(self.cases()["sample"], "handle")

    def test_another_approved_or_active_case_blocks_only_pending_rows(self):
        self.seed("other", "example", "other@example.invalid", "approved")
        self.seed("third", "different", "third@example.invalid")
        self.seed("active", "different", "active@example.invalid", "active")
        self.assertEqual(self.cases(), {"sample": "reserved", "other": None,
                                       "third": "reserved", "active": None})
        self.assertBlocked("An approval exists.")

    def test_success_sends_one_activation_message_and_records_approval(self):
        self.assertIsNone(self.cases()["sample"])
        self.assertEqual(self.decide()["message"], "Decision saved. Email accepted.")
        self.assertEqual(self.db.execute("SELECT state FROM vf_org_requests").fetchone()[0], "approved")
        self.assertEqual(self.db.execute("SELECT action FROM vf_org_log").fetchone()[0], "approve")
        history = self.http.get(ROOT + "/cases", headers=SESSION).json()["history"]
        self.assertEqual(history, [{"handle": "example", "status": "approved", "is_test": False,
                                    "decided_at": "1970-01-01T02:46:40+00:00"}])
        self.decide(expected=409)
        self.send.assert_called_once()
        mail = self.send.call_args.args[0]
        self.assertEqual(mail["to"], [EMAIL])
        self.assertIn("?handle=example&activate=1", mail["html"])

    def test_conflict_still_permits_request_for_information(self):
        self.identity("example", EMAIL)
        self.assertEqual(self.cases()["sample"], "email")
        self.decide("information")
        self.assertIsNone(self.cases()["sample"])
        self.send.assert_called_once()
        self.assertIn("Additional evidence", self.send.call_args.args[0]["html"])


if __name__ == "__main__":
    unittest.main()

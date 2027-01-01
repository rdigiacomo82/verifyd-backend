"""Exercise the real reward routes with an in-memory DB and a stubbed mailer."""
import importlib
import json
import os
import re
import sqlite3
import sys
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = "/trust-voice/admin/rewards"
KEY = {"X-VeriFYD-Admin-Key": "local-admin"}
OTP = "001234"
ADDRESS = dict(recipient="Sample Resident", line1="Fake Lane", city="Sample City",
               country="Example", postal_code="00000", adult_role="guardian", consent=True)


class Store:
    """Use SQLite equivalents for PostgreSQL intervals and row lock syntax."""
    def __init__(self):
        self.now = 10000
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("now", 0, lambda: self.now)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle TEXT);
            INSERT INTO verifyd_identities VALUES ('u','Fixture');
            CREATE TABLE verifyd_circle_rank_card_requests(
              request_id TEXT PRIMARY KEY, identity_id TEXT, level INTEGER, status TEXT,
              created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT);
            CREATE TABLE verifyd_nova_mail(request_id TEXT PRIMARY KEY, sealed TEXT);
            CREATE TABLE verifyd_nova_alerts(
              request_id TEXT PRIMARY KEY REFERENCES verifyd_nova_mail(request_id) ON DELETE CASCADE);
            CREATE TABLE verifyd_nova_coins(
              serial_key TEXT PRIMARY KEY, serial TEXT, request_id TEXT UNIQUE, owner_id TEXT);
            CREATE TABLE verifyd_nova_coin_history(
              serial_key TEXT,action TEXT,to_id TEXT,review_ref TEXT UNIQUE);
        """)

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *args):
        return self.db.__exit__(*args)

    def cursor(self):
        return self

    def execute(self, statement, params=()):
        statement = re.sub(r"interval '(\d+) minutes?'", lambda m: str(60*int(m[1])), statement)
        self.result = self.db.execute(statement.replace("%s", "?").replace(" FOR UPDATE", ""), params)

    def fetchone(self):
        return self.result.fetchone()

    def fetchall(self):
        return self.result.fetchall()


class RewardAdmin(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.addCleanup(self.store.db.close)
        self.box = Fernet.generate_key()
        self.enterContext(patch.dict(os.environ, {
            "ADMIN_KEY": "local-admin", "NOVA_MAIL_KEY": self.box.decode(),
            "VERIFYD_CIRCLE_RANKING_ENABLED": "1",
        }, clear=True))
        self.enterContext(patch.dict(sys.modules))
        self.send = Mock(return_value=True)
        self.db = Mock(return_value=self.store)
        blocked = Mock(side_effect=AssertionError("Unexpected external operation"))
        sys.modules.update(
            database=SimpleNamespace(get_db=self.db, is_valid_email=blocked),
            emailer=SimpleNamespace(send_otp_email=self.send),
            trust_voice_handle_certificates=SimpleNamespace(issue=blocked),
            trust_voice_identity=SimpleNamespace(_ensure_identity_schema=lambda: None,
                _now_iso=blocked, _require_enabled=blocked, _school_managed_handle_reserved=blocked,
                _validate_handle=blocked, _handle_history_reserved=blocked),
        )
        for name in ("trust_voice_admin", "trust_voice_handle_registration", "nova_admin"):
            sys.modules.pop(name, None)
        registration = importlib.import_module("trust_voice_handle_registration")
        registration.generate_otp = Mock(return_value=OTP)
        self.api = importlib.import_module("nova_admin")
        app = FastAPI()
        app.include_router(self.api.router, prefix="/trust-voice")
        self.http = self.enterContext(TestClient(app))
        self.rid = self.seed(1)

    def seed(self, level, status="requested", details=True, **override):
        rid = str(uuid.uuid4())
        with self.store.db as conn:
            conn.execute("""INSERT INTO verifyd_circle_rank_card_requests
                        (request_id,identity_id,level,status) VALUES (?, 'u', ?, ?)""", (rid,level,status))
            if details:
                payload = dict(ADDRESS, request_id=rid)
                # The first Nova form did not include a card field.
                if level > 1:
                    payload["card"] = "NOVA_COIN" if level == 6 else self.api.nova_rewards.CARDS[level]
                payload.update(override)
                sealed = Fernet(self.box).encrypt(json.dumps(payload).encode()).decode()
                conn.execute("INSERT INTO verifyd_nova_mail VALUES (?,?)", (rid,sealed))
                conn.execute("INSERT INTO verifyd_nova_alerts VALUES (?)", (rid,))
        return rid

    def post(self, path, body=None, headers=KEY, status=200):
        response = self.http.post(ROOT+path, json=body or {}, headers=headers)
        self.assertEqual(response.status_code, status, path)
        self.assertIn("no-store", response.headers["cache-control"])
        return response.json()

    def login(self):
        self.assertTrue(self.post("/code")["sent"])
        self.send.assert_called_with("support@vfvid.com", OTP)
        token = self.post("/verify", {"code": OTP})["token"]
        return {**KEY, "X-Reward-Session": token}

    def test_key_and_feature_required_before_database_access(self):
        for path in ("/code", "/verify", "/details", "/resolve", "/lock"):
            self.post(path, headers={}, status=401)
        self.assertEqual(self.http.get(ROOT+"?key=local-admin").status_code, 401)
        self.post("/code", headers={"X-VeriFYD-Admin-Key": "bad"}, status=401)
        with patch.dict(os.environ, VERIFYD_CIRCLE_RANKING_ENABLED="0"):
            self.post("/code", status=404)
        self.db.assert_not_called()
        self.send.assert_not_called()

    def test_metadata_only_and_pending_only(self):
        second = self.seed(2, status="review", details=False)
        for closed in ("approved", "mailed", "cancelled"):
            self.seed(3, status=closed)
        response = self.http.get(ROOT, headers=KEY)
        self.assertIn("no-store", response.headers["cache-control"])
        requests = {r["request_id"]: r for r in response.json()["requests"]}
        self.assertEqual(set(requests), {self.rid, second})
        row = requests[self.rid]
        self.assertEqual(set(row), {"request_id","handle","level","created_at","reward","status","mailing_submitted"})
        self.assertTrue(row["mailing_submitted"])
        self.assertEqual(row["handle"], "Fixture")
        self.assertEqual(row["reward"], "Nova Trust Card")
        self.assertFalse(requests[second]["mailing_submitted"])
        self.assertNotIn(ADDRESS["line1"], response.text)

    def test_code_delivery_limit_and_rate(self):
        self.send.return_value = False
        self.post("/code", status=503)
        self.post("/code", status=429)
        self.send.assert_called_once()
        self.store.now += 61
        self.send.return_value = True
        self.post("/code")
        for _ in range(5):
            self.post("/verify", {"code":"100000"}, status=400)
        self.post("/verify", {"code":OTP}, status=400)
        self.store.now += 61
        self.post("/code")
        self.store.now += 601
        self.post("/verify", {"code":OTP}, status=400)

    def test_session_scope_lock_expiry_and_redaction(self):
        session = self.login()
        self.post("/verify", {"code":OTP}, status=400)
        ref = {"request_id":self.rid}
        self.post("/details", ref, status=403)
        self.post("/details", ref, {"X-Reward-Session":session["X-Reward-Session"]}, 401)
        self.post("/details", ref, {**KEY, "X-Review-Session": session["X-Reward-Session"]}, 403)
        view = self.post("/details", ref, session)
        self.assertEqual(view["shipping"]["line1"], ADDRESS["line1"])
        self.assertEqual(view["shipping"]["adult_role"], "guardian")
        self.assertNotIn("consent", view["shipping"])
        self.assertNotIn("private-value", str(self.post("/verify", {"code":"private-value"}, status=422)))
        self.post("/lock", headers=session)
        self.post("/details", ref, session, 403)
        second = self.login()
        self.store.now += 601
        self.post("/details", ref, second, 403)

    def decision(self, rid, headers, action="mailed", status=200, **kwargs):
        body = dict(request_id=rid, confirmed=True, mailing_submitted=True, action=action)
        body.update(kwargs)
        result = self.post("/resolve", body, headers, status)
        if status == 200:
            self.assertEqual(result, {"request_id":rid, "status":action})
        return result

    def test_bound_consent_and_correct_reward_required(self):
        session = self.login()
        for rid in [self.seed(1, consent=False), self.seed(1, request_id=str(uuid.uuid4())),
                    self.seed(2, card="NOVA"), self.seed(3, adult_role="child")]:
            err = self.post("/details", {"request_id":rid}, session, 503)
            self.assertNotIn(ADDRESS["recipient"], str(err))
            self.decision(rid, session, status=503)

    def test_confirmed_once_and_cascade(self):
        session = self.login()
        self.decision(self.rid, KEY, status=403)
        self.decision(self.rid, session, status=422, confirmed=False)
        self.decision(self.rid, session, status=422, confirmed=1)
        self.decision(self.rid, session, action="cancelled", status=409, mailing_submitted=False)
        self.decision(self.rid, session)
        self.decision(self.rid, session, action="cancelled", status=409)
        self.post("/details", {"request_id":self.rid}, session, 409)
        self.assertEqual(self.http.get(ROOT, headers=KEY).json()["requests"], [])
        for table in ("verifyd_nova_mail","verifyd_nova_alerts"):
            self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM "+table).fetchone()[0], 0)

    def test_cancellation_including_no_mail(self):
        session = self.login()
        ref = self.seed(3, details=False)
        self.post("/details", {"request_id":ref}, session, 409)
        self.decision(ref, session, status=409, mailing_submitted=False)
        self.decision(ref, session, action="cancelled", mailing_submitted=False)
        self.decision(self.rid, session, action="cancelled")
        self.assertEqual(self.http.get(ROOT, headers=KEY).json()["requests"], [])

    def test_coin_serial_and_rollback(self):
        session = self.login()
        coin = self.seed(6)
        self.decision(coin, session, status=422)
        self.decision(coin, session, status=422, serial="ABC", serial_confirm="DEF")
        self.store.db.execute("""CREATE TRIGGER refuse BEFORE DELETE ON verifyd_nova_mail
            BEGIN SELECT RAISE(ABORT,'force rollback'); END""")
        serial = {"serial":"TEST 100", "serial_confirm":"TEST 100"}
        self.decision(coin, session, status=503, **serial)
        self.store.db.execute("DROP TRIGGER refuse")
        self.decision(coin, session, **serial)
        self.decision(self.seed(6), session, status=422, **serial)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM verifyd_nova_coin_history").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()

"""Exercise Therapy owner review against in-memory data and a fake mailer."""
import importlib
import os
import re
import sqlite3
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = "/trust-voice/therapy-professionals/owner"
KEY = {"X-VeriFYD-Admin-Key": "local-admin"}
SESSION = "X-Therapy-Review-Session"
ENABLED = "VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED"
REVIEWERS = "VERIFYD_CIRCLE_THERAPY_ADMIN_IDS"
OWNER = "00000000-0000-4000-8000-000000000001"
APPLICANT = "00000000-0000-4000-8000-000000000002"
HANDLE = {"handle": "OwnerTest"}


class Store:
    """Adapt PostgreSQL time expressions, placeholders and locks for SQLite."""
    def __init__(self):
        self.now = 1800000000
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("now", 0, lambda: self.now)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_identities (
                id TEXT PRIMARY KEY, handle TEXT, handle_lower TEXT, display_name TEXT,
                email_lower TEXT, email_verified BOOLEAN DEFAULT TRUE, status TEXT DEFAULT 'active');
        """)
        with self.db as conn:
            conn.executemany("""INSERT INTO verifyd_identities
                (id,handle,handle_lower,display_name,email_lower) VALUES (?,?,?,?,?)""", [
                (OWNER, "OwnerTest", "ownertest", "Example Owner", "admin@example.invalid"),
                (APPLICANT, "Candidate", "candidate", "Example Candidate", "test@example.invalid"),
            ])

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *args):
        return self.db.__exit__(*args)

    def cursor(self):
        return self

    def execute(self, statement, params=()):
        sql = re.sub(r"interval '(\d+) minutes?'", lambda m: str(int(m[1]) * 60), statement)
        sql = re.sub(r" FOR (UPDATE|SHARE)\b", "", sql)
        sql = sql.replace("DEFAULT NOW()", "DEFAULT (NOW())").replace("%s", "?")
        values = [v.timestamp() if isinstance(v, datetime) else v for v in params]
        self.result = self.db.execute(sql, values)

    @staticmethod
    def row(row):
        if row is None:
            return None
        values = dict(row)
        for key, value in values.items():
            if key.endswith("_at") and value is not None:
                values[key] = datetime.fromtimestamp(value, tz=timezone.utc)
            elif key == "email_verified":
                values[key] = bool(value)
        return values

    def fetchone(self):
        return self.row(self.result.fetchone())

    def fetchall(self):
        return [self.row(row) for row in self.result.fetchall()]


class TherapyOwnerReview(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.addCleanup(self.store.db.close)
        self.enterContext(patch.dict(os.environ, {
            "ADMIN_KEY": "local-admin", ENABLED: "1", REVIEWERS: OWNER,
        }, clear=True))
        self.enterContext(patch.dict(sys.modules))
        self.send = Mock(return_value=True)
        blocked = Mock(side_effect=AssertionError("Unexpected external operation"))
        sys.modules.update(
            database=SimpleNamespace(get_db=lambda: self.store, is_valid_email=blocked),
            emailer=SimpleNamespace(send_otp_email=self.send),
            trust_voice_messages=SimpleNamespace(
                _identity_from_bearer=lambda actor: {"id": actor, "status": "active"}),
            trust_voice_handle_certificates=SimpleNamespace(issue=blocked),
            trust_voice_identity=SimpleNamespace(_ensure_identity_schema=lambda: None,
                _now_iso=blocked, _require_enabled=blocked, _school_managed_handle_reserved=blocked,
                _validate_handle=blocked, _handle_history_reserved=blocked),
        )
        for name in ("trust_voice_admin", "trust_voice_handle_registration",
                     "therapy_owner_review", "trust_voice_therapy_professionals"):
            sys.modules.pop(name, None)
        self.pro = importlib.import_module("trust_voice_therapy_professionals")
        app = FastAPI()
        app.include_router(self.pro.router)
        self.http = self.enterContext(TestClient(app))
        self.apply(APPLICANT)

    def apply(self, actor):
        payload = self.pro.Application(
            display_name="Example Candidate", professional_role="Occupational Therapist",
            license_jurisdiction="Example Territory", licensing_board="Example Board",
            license_number="TEST-001", adult_attestation=True,
            no_patient_data_acknowledgment=True, truthful_information_acknowledgment=True)
        self.assertEqual(self.pro.apply(payload, actor)["status"], "pending")

    def request(self, path, body=None, headers=KEY, status=200):
        if body is None:
            response = self.http.get(ROOT + path, headers=headers)
        else:
            response = self.http.post(ROOT + path, headers=headers, json=body)
        self.assertEqual(response.status_code, status, (path, response.text[:200]))
        self.assertIn("no-store", response.headers["cache-control"])
        return response.json()

    def send_code(self):
        self.assertTrue(self.request("/code", HANDLE)["sent"])
        email, code = self.send.call_args.args
        self.assertEqual(email, "admin@example.invalid")
        self.assertRegex(code, r"^[0-9]{6}$")
        return {**HANDLE, "code": code}

    def login(self):
        data = self.request("/verify", self.send_code())
        return {**KEY, SESSION: data["token"]}

    def decision(self, session, row, status=200, **changes):
        body = dict(identity_id=row["identity_id"], submitted_at=row["submitted_at"],
                    action="approve", credential_verified=True, adult_test_only_confirmed=True,
                    reason="", confirmed=True)
        return self.request("/decision", {**body, **changes}, session, status)

    def test_requires_owner_key_and_registration(self):
        for path in ("/reviewers", "/pending"):
            self.request(path, headers={}, status=401)
        for path in ("/code", "/verify", "/decision", "/lock"):
            self.request(path, {}, {}, 401)
        with patch.dict(os.environ, {ENABLED: "0"}):
            self.request("/reviewers", status=404)
        self.send.assert_not_called()

    def test_reviewer_selection_and_session_isolation(self):
        data = self.request("/reviewers")
        reviewer, = data["reviewers"]
        self.assertEqual(set(reviewer), {"handle", "email_hint"})
        self.assertEqual(reviewer["handle"], HANDLE["handle"])
        self.assertNotIn("admin@example.invalid", str(data))
        self.assertNotIn("TEST-001", str(data))
        self.request("/pending", status=403)
        auth = self.login()
        self.request("/pending", headers={SESSION: auth[SESSION]}, status=401)
        self.request("/pending", headers={**KEY, "X-Reward-Session": auth[SESSION]}, status=403)
        self.request("/lock", {}, auth)
        self.request("/pending", headers=auth, status=403)

    def test_code_targeting_replay_and_expiry(self):
        self.request("/code", {"handle": "Candidate"}, status=403)
        self.request("/code", {**HANDLE, "email": "other@example.invalid"}, status=422)
        self.send.assert_not_called()
        challenge = self.send_code()
        self.request("/code", HANDLE, status=429)
        self.send.assert_called_once()
        self.store.now += 601
        self.request("/verify", challenge, status=400)
        fresh = self.send_code()
        token = self.request("/verify", fresh)["token"]
        self.request("/verify", fresh, status=400)
        self.store.now += 601
        self.request("/pending", headers={**KEY, SESSION: token}, status=403)

    def test_reviewer_binding_and_account_status(self):
        auth = self.login()
        with self.store.db as db:
            db.execute("UPDATE verifyd_identities SET email_lower='new@example.invalid' WHERE id=?", (OWNER,))
        self.request("/pending", headers=auth, status=403)
        with self.store.db as db:
            db.execute("""UPDATE verifyd_identities SET email_lower='admin@example.invalid',
                status='deleted' WHERE id=?""", (OWNER,))
        self.request("/pending", headers=auth, status=403)
        self.assertEqual(self.request("/reviewers")["reviewers"], [])

    def test_applicant_eligibility_rechecked_at_approval(self):
        auth = self.login()
        row, = self.request("/pending", headers=auth)["applications"]
        for status, verified in [("active", False), ("deleted", True)]:
            with self.store.db as db:
                db.execute("UPDATE verifyd_identities SET status=?,email_verified=? WHERE id=?",
                           (status, verified, APPLICANT))
            self.decision(auth, row, 409)
        self.assertNoDecision()

    def test_role_and_verified_account_rechecked(self):
        auth = self.login()
        row, = self.request("/pending", headers=auth)["applications"]
        with patch.dict(os.environ, {REVIEWERS: ""}):
            self.request("/pending", headers=auth, status=403)
            self.decision(auth, row, 403)
        with self.store.db as db:
            db.execute("UPDATE verifyd_identities SET email_verified=FALSE WHERE id=?", (OWNER,))
        self.assertEqual(self.request("/reviewers")["reviewers"], [])
        self.decision(auth, row, 403)
        self.assertNoDecision()

    def test_cannot_decide_own_application(self):
        self.apply(OWNER)
        auth = self.login()
        data = self.request("/pending", headers=auth)
        self.assertEqual(data["total"], 2)
        rows = {item["identity_id"]: item for item in data["applications"]}
        self.assertFalse(rows[OWNER]["can_review"])
        self.assertTrue(rows[APPLICANT]["can_review"])
        self.decision(auth, rows[OWNER], 403)
        self.decision(auth, rows[OWNER], 403, action="reject", reason="Test only")
        self.assertNoDecision()

    def assertNoDecision(self):
        db = self.store.db
        self.assertIsNone(db.execute("SELECT * FROM verifyd_therapy_professional_decisions").fetchone())
        self.assertIsNone(db.execute("""SELECT * FROM verifyd_therapy_professional_notices
            WHERE kind <> 'submitted'""").fetchone())

    def test_approval_attestations_and_single_audited_decision(self):
        auth = self.login()
        row, = self.request("/pending", headers=auth)["applications"]
        self.assertEqual(row["account_status"], "active")
        self.assertEqual(row["license_number"], "TEST-001")
        for key in ("credential_verified", "adult_test_only_confirmed", "confirmed"):
            self.decision(auth, row, 422, **{key: False})
        self.decision(auth, row, 422, action="revoke")
        self.assertNoDecision()
        approved = self.decision(auth, row)
        self.assertEqual(approved["status"], "approved")
        self.assertEqual(approved["applicant_id"], APPLICANT)
        self.assertTrue(approved["notification_created"])
        self.decision(auth, row, 409)
        self.assertEqual(self.request("/pending", headers=auth)["total"], 0)
        events = self.store.db.execute("""SELECT applicant_id, reviewer_id, next_status,
            credential_check_attested FROM verifyd_therapy_professional_decisions""").fetchall()
        self.assertEqual([tuple(e) for e in events], [(APPLICANT, OWNER, "approved", True)])
        notices = self.store.db.execute("""SELECT identity_id FROM verifyd_therapy_professional_notices
            WHERE kind='approved'""").fetchall()
        self.assertEqual([n[0] for n in notices], [APPLICANT])

    def test_denial_feedback_and_stale_resubmission(self):
        auth = self.login()
        old, = self.request("/pending", headers=auth)["applications"]
        deny = dict(action="reject", credential_verified=False, adult_test_only_confirmed=False)
        self.decision(auth, old, 422, reason=" x ", **deny)
        reason = "Please check your license number."
        self.assertEqual(self.decision(auth, old, reason=reason, **deny)["status"], "rejected")
        self.assertEqual(self.pro.my_application(APPLICANT)["application"]["review_note"], reason)
        self.store.now += 60
        self.apply(APPLICANT)
        self.decision(auth, old, 409)
        self.decision(auth, old, 409, reason=reason, **deny)
        new, = self.request("/pending", headers=auth)["applications"]
        self.assertNotEqual(new["submitted_at"], old["submitted_at"])
        self.assertEqual(self.decision(auth, new)["status"], "approved")

    def test_notice_failure_rolls_back_application_and_audit(self):
        auth = self.login()
        row, = self.request("/pending", headers=auth)["applications"]
        self.store.db.execute("""CREATE TRIGGER fail_notice BEFORE INSERT ON
            verifyd_therapy_professional_notices BEGIN SELECT RAISE(ABORT, 'fixture'); END""")
        self.decision(auth, row, 503)
        self.assertNoDecision()
        self.assertEqual(self.request("/pending", headers=auth)["total"], 1)


if __name__ == "__main__":
    unittest.main()

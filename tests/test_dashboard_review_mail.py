"""Dashboard mail routing across three real routers with a local, in-memory outbox."""
import importlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

if __package__:
    from . import test_therapy_owner_review as fixtures
else:
    import test_therapy_owner_review as fixtures


INBOX = "test@example.invalid"  # Also the applicant's address, distinct from the reviewer.
OTHER = "00000000-0000-4000-8000-000000000003"
THERAPY = fixtures.ROOT
CIRCLE = "/trust-voice/admin/rewards"
HANDLE = "/trust-voice/organization"


class DashboardReviewMail(unittest.TestCase):
    def setUp(self):
        self.store = fixtures.Store()
        self.addCleanup(self.store.db.close)
        with self.store.db as db:
            db.execute("""INSERT INTO verifyd_identities
                (id,handle,handle_lower,display_name,email_lower)
                VALUES (?, 'Independent', 'independent', 'Second Reviewer', 'second@example.invalid')""",
                       (OTHER,))
        self.enterContext(patch.dict(os.environ, {
            "ADMIN_KEY": "local-admin",
            "VERIFYD_DASHBOARD_REVIEW_EMAIL": INBOX,
            "VERIFYD_DASHBOARD_THERAPY_REVIEWER": "OwnerTest",
            "VERIFYD_CIRCLE_RANKING_ENABLED": "1",
            "VF_ORG_ISOLATED_TEST": "yes",
            fixtures.ENABLED: "1",
            fixtures.REVIEWERS: fixtures.OWNER + "," + OTHER,
        }, clear=True))
        self.enterContext(patch.dict(sys.modules))
        self.send = Mock(return_value=True)
        blocked = Mock(side_effect=AssertionError("Unexpected external operation"))
        sys.modules.update(
            database=SimpleNamespace(get_db=lambda: self.store, is_valid_email=blocked),
            emailer=SimpleNamespace(send_otp_email=self.send, _send=blocked,
                                    BACKEND_URL="https://backend.example.invalid"),
            trust_voice_messages=SimpleNamespace(
                _identity_from_bearer=lambda actor: {"id": actor, "status": "active"}),
            trust_voice_handle_certificates=SimpleNamespace(issue=blocked),
            trust_voice_identity=SimpleNamespace(_ensure_identity_schema=lambda: None,
                _feature_enabled=lambda: False, _now_iso=blocked, _require_enabled=blocked,
                _school_managed_handle_reserved=blocked, _validate_handle=blocked,
                _handle_history_reserved=blocked),
        )
        for name in ("trust_voice_admin", "trust_voice_handle_registration", "therapy_owner_review",
                     "trust_voice_therapy_professionals", "protected_handles", "org_sources", "nova_admin"):
            sys.modules.pop(name, None)
        self.pro = importlib.import_module("trust_voice_therapy_professionals")
        self.handles = importlib.import_module("protected_handles")
        rewards = importlib.import_module("nova_admin")
        app = FastAPI()
        app.include_router(self.pro.router)
        app.include_router(self.handles.router, prefix="/trust-voice")
        app.include_router(rewards.router, prefix="/trust-voice")
        self.http = self.enterContext(TestClient(app))

    def send_code(self, path, recipient, body=None, headers=fixtures.KEY):
        self.send.reset_mock()
        response = self.http.post(path, headers=headers, json=body or {})
        self.assertEqual(response.status_code, 200, path)
        self.assertTrue(response.json()["sent"])
        self.send.assert_called_once()
        email, code = self.send.call_args.args
        self.assertEqual(email, recipient)
        self.assertRegex(code, r"^[0-9]{6}$")
        self.assertNotIn(code, response.text)
        return code

    def test_dashboard_challenges_share_destination_but_remain_independent(self):
        self.send_code(CIRCLE + "/code", INBOX)
        self.send_code(THERAPY + "/code", INBOX, fixtures.HANDLE)
        self.send_code(HANDLE + "/review-code", INBOX)
        rows = self.store.db.execute("SELECT owner_key,action FROM verifyd_handle_challenges").fetchall()
        self.assertEqual(len({row["owner_key"] for row in rows}), 3)
        self.assertEqual(len({row["action"] for row in rows}), 3)

    def test_missing_admin_key_cannot_trigger_mail(self):
        for path, body in ((CIRCLE + "/code", {}), (THERAPY + "/code", fixtures.HANDLE),
                           (HANDLE + "/review-code", {})):
            self.assertEqual(self.http.post(path, json=body).status_code, 401)
        self.send.assert_not_called()

    def test_other_reviewer_keeps_personal_destination(self):
        self.send_code(THERAPY + "/code", "second@example.invalid", {"handle": "Independent"})

    def test_password_only_handle_review_keeps_support_destination(self):
        password, salt = "isolated-fixture-only", "ab" * 24
        with self.store.db as db:
            db.execute("""CREATE TABLE vf_org_reviewer (
                id INTEGER PRIMARY KEY, salt TEXT, verifier TEXT, failures INTEGER, next_try INTEGER)""")
            db.execute("INSERT INTO vf_org_reviewer VALUES (1,?,?,0,NULL)",
                       (salt, self.handles.derive(password, salt)))
        self.send_code(HANDLE + "/review-code", "support@vfvid.com",
                       headers={"X-Review-Password": password})

    def test_reviewer_and_mailbox_identities_both_blocked_from_self_review(self):
        payload = self.pro.Application(
            display_name="Example Candidate", professional_role="Occupational Therapist",
            license_jurisdiction="Example Territory", licensing_board="Example Board",
            license_number="TEST-001", adult_attestation=True,
            no_patient_data_acknowledgment=True, truthful_information_acknowledgment=True)
        for identity in (fixtures.OWNER, fixtures.APPLICANT):
            self.assertEqual(self.pro.apply(payload, identity)["status"], "pending")
        code = self.send_code(THERAPY + "/code", INBOX, fixtures.HANDLE)
        response = self.http.post(THERAPY + "/verify", headers=fixtures.KEY,
                                  json={**fixtures.HANDLE, "code": code})
        self.assertEqual(response.status_code, 200)
        auth = {**fixtures.KEY, fixtures.SESSION: response.json()["token"]}
        pending = self.http.get(THERAPY + "/pending", headers=auth)
        self.assertEqual(pending.status_code, 200)
        rows = pending.json()["applications"]
        self.assertEqual({r["identity_id"] for r in rows}, {fixtures.OWNER, fixtures.APPLICANT})
        for row in rows:
            self.assertFalse(row["can_review"])
            for action in ("approve", "reject"):
                decision = dict(identity_id=row["identity_id"], submitted_at=row["submitted_at"],
                                action=action, credential_verified=True, adult_test_only_confirmed=True,
                                reason="Fixture reason", confirmed=True)
                result = self.http.post(THERAPY + "/decision", headers=auth, json=decision)
                self.assertEqual(result.status_code, 403)
        db = self.store.db
        self.assertIsNone(db.execute("SELECT * FROM verifyd_therapy_professional_decisions").fetchone())
        self.assertIsNone(db.execute("""SELECT * FROM verifyd_therapy_professional_notices
            WHERE kind <> 'submitted'""").fetchone())


if __name__ == "__main__":
    unittest.main()

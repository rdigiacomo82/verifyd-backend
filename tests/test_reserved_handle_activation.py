"""Reservation activation policy and transaction contract. No email or external DB."""
import importlib
import os
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import APIRouter, HTTPException, Response
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
REQUEST = dict(email="Owner@Example.test", handle="@MixedName",
               adult_attestation=True, confirm_activation=True)


@contextmanager
def handle_modules(database, send):
    # Exercise the real identity validator, reservation router, and app namespace
    # checks in isolation, without loading app initialization or any live clients.
    with patch.dict(sys.modules), patch.object(sys, "path", [str(ROOT)] + sys.path):
        for name in ("trust_voice_handle_app", "trust_voice_handle_registration",
                     "trust_voice_handle_certificates", "trust_voice_identity", "legacy_security"):
            sys.modules.pop(name, None)
        sys.modules["database"] = database
        sys.modules["emailer"] = SimpleNamespace(send_otp_email=send)
        sys.modules["trust_voice_admin"] = SimpleNamespace(router=APIRouter())
        sys.modules["trust_voice_handle_registry_phase2"] = SimpleNamespace(
            enabled=Mock(), ensure_schema=Mock(), _normalize_existing=Mock(), _seed_identity=Mock())
        app = importlib.import_module("trust_voice_handle_app")
        yield app, sys.modules["trust_voice_handle_registration"]


class ReservedHandleTests(unittest.TestCase):
    def setUp(self):
        flags = patch.dict(os.environ, {
            "VERIFYD_TRUST_VOICE_ENABLED": "1", "VERIFYD_RESERVED_HANDLE_ACTIVATION_ENABLED": "1",
            "VERIFYD_CIRCLE_EMAIL_PUBLIC_HANDLE_ENABLED": "0",
        })
        flags.start()
        self.addCleanup(flags.stop)
        self.db = Mock()
        self.db.is_valid_email.side_effect = lambda x: x.endswith("@example.test") or x.endswith("@vfvid.com")
        self.email = Mock()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.app, self.api = stack.enter_context(handle_modules(self.db, self.email))
        self.api._ensure_challenges = Mock()
        self.cur = Mock()
        self.db.get_db.side_effect = self.transaction
        self.record = {"id": "handle_" + "a" * 32, "handle": "MixedName"}
        self.committed = False

    @contextmanager
    def transaction(self):
        self.committed = False
        yield SimpleNamespace(cursor=lambda: self.cur)
        self.committed = True

    def proof(self, **fields):
        return self.api.ActivationProof(**{**REQUEST, "code": "491273", **fields})

    def verify(self, rows):
        self.cur.fetchone.side_effect = rows
        return self.api.verify_activation(self.proof(), Response())

    def test_explicit_activation_only(self):
        paths = self.app.router.routes
        # Check the actual registration router (FastAPI may defer nested routers).
        self.assertTrue(paths)
        self.assertIn("/registration/activate/verify", {r.path for r in self.api.router.routes})
        with self.assertRaises(ValidationError):
            self.proof(adult_attestation="true")
        with self.assertRaises(ValidationError):
            self.api.Intent(email=REQUEST["email"], handle="MixedName", age_band="18+",
                            action="activate", terms="handle-13-v1")
        for fields in ({"adult_attestation": False}, {"confirm_activation": False},
                       {"email": "appreview@vfvid.com"}, {"email": "bad"},
                       {"handle": "@admin"}, {"handle": "1bob"}):
            with self.subTest(fields=fields), self.assertRaises(HTTPException):
                self.api.verify_activation(self.proof(**fields), Response())
        with patch.dict(os.environ, VERIFYD_RESERVED_HANDLE_ACTIVATION_ENABLED="0"):
            with self.assertRaises(HTTPException):
                self.api.request_activation_code(self.proof(), Response())
        self.db.get_db.assert_not_called()
        self.email.assert_not_called()

    def test_purpose_bound_request(self):
        self.cur.fetchone.return_value = {"owner_key": "unused"}
        data = self.api.ActivationRequest(**REQUEST)
        response = Response()
        self.assertEqual(self.api.request_activation_code(data, response), {"sent": True})
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        owner, action, handle, digest = self.cur.execute.call_args.args[1]
        self.assertTrue(owner.startswith("handle-only:"))
        self.assertEqual((action, handle), ("activate", "mixedname"))
        self.assertEqual(self.email.call_args.args[0], "owner@example.test")
        self.assertNotEqual(digest, self.email.call_args.args[1])

    def test_invalid_code_commits_attempt_only(self):
        with self.assertRaises(HTTPException) as error:
            self.verify([{"digest": "wrong"}])
        self.assertEqual(error.exception.detail["error"], "invalid_verification_code")
        self.assertTrue(self.committed)
        self.cur.execute.assert_called_once()
        sql = self.cur.execute.call_args.args[0]
        self.assertIn("action='activate'", sql)
        self.assertIn("attempts<5", sql)
        self.assertIn("10 minutes", sql)

    def test_conflicts_consume_proof_without_changing_reservation(self):
        # After proof, query active email, owner, student membership,
        # school prefix, retired handle, universal registry and certificate.
        checks = [
            ([{"id": 1}], "email_already_has_identity"),
            ([None, None], "reservation_not_found"),
            ([None, self.record, {"members": True}, {"student": 1}], "school_managed_account"),
            ([None, self.record, None, {"managed_table": True}, {"taken": 1}], "school_managed_account"),
            ([None, self.record, None, None, {"retired": 1}], "reserved_handle_unavailable"),
            ([None, self.record, None, None, None, {"present": True}, {"held": 1}], "reserved_handle_unavailable"),
            ([None, self.record, None, None, None, {"present": None}, {"present": True}, {"bad": 1}], "certificate_handle_changed"),
        ]
        for rows, reason in checks:
            with self.subTest(reason=reason):
                self.cur.reset_mock()
                with patch.object(self.api, "matches_otp", return_value=True), self.assertRaises(HTTPException) as exc:
                    self.verify([{"digest": "test"}, *rows])
                self.assertEqual(exc.exception.detail["error"], reason)
                self.assertTrue(self.committed)
                self.assertFalse(any("UPDATE verifyd_identities" in q.args[0] for q in self.cur.execute.call_args_list))

    def test_keeps_id_name_and_session_boundary(self):
        with patch.object(self.api, "matches_otp", return_value=True):
            result = self.verify([{"digest": "test"}, None, self.record, None, None, None,
                                  {"present": None}, {"present": None}, {"handle": "MixedName"}])
        self.assertEqual(result, {"activated": True, "handle": "@MixedName", "sign_in_required": True})
        sql, args = self.cur.execute.call_args.args
        self.assertIn("UPDATE verifyd_identities", sql)
        self.assertIn("status='handle_only'", sql)
        self.assertNotIn("handle=", sql.split("WHERE")[0])
        self.assertEqual(args[2], self.record["id"])
        self.assertEqual(args[0], "owner@example.test")
        self.assertEqual(args[4], "mixedname")
        self.assertTrue(self.committed)


if __name__ == "__main__":
    unittest.main()

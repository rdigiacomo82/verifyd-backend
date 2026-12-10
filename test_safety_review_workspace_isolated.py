"""Reviewer workspace tests use synthetic identities and disposable PostgreSQL."""
import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from pydantic import ValidationError

db = types.ModuleType("database")
db.get_db = MagicMock()
with patch.dict(sys.modules, {"database": db}):
    import universal_app_review as review


def command(state, action, target=None):
    return review.WorkspaceAction(action=action, target=target, revision=state["revision"])


class WorkspacePolicy(unittest.TestCase):
    def test_alert_lifecycle_and_reset(self):
        s = review.workspace_default()
        original = s.copy()
        s = review.workspace_transition(s, command(s, "acknowledge_alert"))
        self.assertEqual(s["alert"], "acknowledged")
        s = review.workspace_transition(s, command(s, "close_alert"))
        self.assertEqual(s["alert"], "closed")
        self.assertEqual(original["alert"], "active")
        s = review.workspace_transition(s, command(s, "reset"))
        self.assertEqual(s["revision"], 3)
        self.assertEqual(s["alert"], "active")

    def test_district_requires_synthetic_approval_and_answer(self):
        s = review.workspace_default()
        with self.assertRaises(HTTPException):
            review.workspace_transition(s, command(s, "start_communication", "district"))
        for _ in range(4):
            s = review.workspace_transition(s, command(s, "district_next"))
        s = review.workspace_transition(s, command(s, "start_communication", "district"))
        self.assertFalse(s["answered"])
        s = review.workspace_transition(s, command(s, "answer_communication"))
        self.assertTrue(s["answered"])
        s = review.workspace_transition(s, command(s, "end_communication"))
        self.assertIsNone(s["communication"])

    def test_invalid_target_and_stale_revision(self):
        s = review.workspace_default()
        with self.assertRaises(ValidationError):
            review.WorkspaceAction(action="mark_present", target="real-identity", revision=0)
        with self.assertRaises(ValidationError):
            review.WorkspaceAction(action="add_student", revision=0, email="not-accepted")
        with self.assertRaises(HTTPException) as exc:
            review.workspace_transition(s, review.WorkspaceAction(action="add_student", revision=1))
        self.assertEqual(exc.exception.status_code, 409)
        with self.assertRaises(HTTPException):
            review.workspace_transition(s, command(s, "mark_present", "sample-1"))
        with self.assertRaises(HTTPException):
            review.workspace_transition(s, command(s, "raise_alert", "sample-1"))

    def test_trip_attendance_and_roster(self):
        s = review.workspace_default()
        s = review.workspace_transition(s, command(s, "start_communication", "trip"))
        with self.assertRaises(HTTPException):
            review.workspace_transition(s, command(s, "mark_present", "sample-4"))
        s = review.workspace_transition(s, command(s, "add_student"))
        s = review.workspace_transition(s, command(s, "mark_present", "sample-4"))
        self.assertEqual(s["attendance"], ["sample-4"])
        self.assertEqual(len(review.workspace_public(s)["students"]), 4)
        with self.assertRaises(HTTPException):
            review.workspace_transition(s, command(s, "mark_present", "sample-4"))

    def test_no_production_or_other_app_token(self):
        for token in ("", "Bearer real.production.token", "Bearer vfrev1_" + "z"*64):
            with self.assertRaises(HTTPException):
                review.token_digest(token)
        cur = MagicMock()
        cur.fetchone.return_value = None
        with self.assertRaises(HTTPException) as exc:
            review.workspace_session(cur, "digest")
        self.assertEqual(exc.exception.status_code, 401)
        self.assertEqual(cur.execute.call_args.args[1][1], "safety")
        self.assertIn("revoked_at IS NULL", cur.execute.call_args.args[0])

    def test_revoked_session_cannot_access_workspace_schema(self):
        fake = MagicMock()
        cur = fake.__enter__.return_value.cursor.return_value
        cur.fetchone.return_value = None
        with patch.object(review, "require_enabled"), patch.object(review, "get_db", return_value=fake), patch.object(review, "workspace_schema") as schema:
            with self.assertRaises(HTTPException):
                review.safety_workspace("Bearer vfrev1_"+"a"*64)
            schema.assert_not_called()


@unittest.skipUnless(os.getenv("SAFETY_REVIEW_TEST_DSN"), "disposable PostgreSQL not configured")
class WorkspacePostgres(unittest.TestCase):
    def test_persist_isolate_revoke(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor

        @contextmanager
        def connection():
            conn = psycopg2.connect(os.environ["SAFETY_REVIEW_TEST_DSN"], cursor_factory=RealDictCursor)
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

        a, b, other = ["vfrev1_" + c*64 for c in "abc"]
        with patch.object(review, "get_db", connection), patch.object(review, "require_enabled"), patch.object(review, "config_digest", return_value="test-config"):
            with connection() as conn:
                cur = conn.cursor()
                review.schema(cur)
                for token, app in ((a, "safety"), (b, "safety"), (other, "docs")):
                    cur.execute("INSERT INTO verifyd_universal_review_sessions(token_digest,app,config_digest) VALUES(%s,%s,%s)", (review.digest(token),app,"test-config"))
            auth = "Bearer " + a
            self.assertEqual(review.safety_workspace(auth)["state"]["revision"], 0)
            result = review.safety_workspace_action(review.WorkspaceAction(action="add_student",revision=0),auth)
            self.assertEqual(len(result["students"]),4)
            self.assertEqual(len(review.safety_workspace(auth)["students"]),4)
            self.assertEqual(len(review.safety_workspace("Bearer "+b)["students"]),3)
            with self.assertRaises(HTTPException) as exc:
                review.safety_workspace_action(review.WorkspaceAction(action="add_student",revision=0),auth)
            self.assertEqual(exc.exception.status_code,409)
            with self.assertRaises(HTTPException):
                review.safety_workspace("Bearer "+other)
            with patch.object(review,"config_digest",return_value="rotated"):
                with self.assertRaises(HTTPException):
                    review.safety_workspace(auth)
            review.logout("safety",auth)
            with self.assertRaises(HTTPException):
                review.safety_workspace(auth)


if __name__ == "__main__":
    unittest.main()

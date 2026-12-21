"""Only a rolled-back, read-only closure list may retry after SQLSTATE 40P01."""
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, call, patch

from fastapi import HTTPException
from psycopg2.errors import DeadlockDetected, UndefinedTable
import trust_voice_school_incident_chat as chat


class ClosureReads(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.cursor = MagicMock()
        self.cursor.fetchall.return_value = [{"report_id": "a"}, {"report_id": "b"}]

        @contextmanager
        def connection():
            self.events.append("open")
            try:
                yield MagicMock(cursor=lambda: self.cursor)
            except Exception:
                self.events.append("abort")
                raise
            self.events.append("commit")

        self.actor = MagicMock(return_value={"id": "viewer"})
        self.authorize = MagicMock()
        scope = patch.multiple(chat, _actor=self.actor, _schema=MagicMock(),
                               get_db=connection, _closure_authorize=self.authorize)
        scope.start()
        self.addCleanup(scope.stop)

    def test_conflict_discards_partial_results_and_rechecks_consent(self):
        self.authorize.side_effect = [None, DeadlockDetected(), HTTPException(403), None]
        self.assertEqual(chat.student_closures("session"), {"ok": True, "closures": [{"report_id": "b"}]})
        self.assertEqual(self.actor.call_args_list, [call("session"), call("session")])
        self.assertEqual(self.events, ["open", "abort", "open", "commit"])
        self.assertEqual(self.authorize.call_count, 4)

    def test_expired_identity_cannot_reuse_rows_after_rollback(self):
        self.authorize.side_effect = DeadlockDetected()
        self.actor.side_effect = [{"id": "viewer"}, HTTPException(401)]
        with self.assertRaises(HTTPException) as error:
            chat.student_closures("session")
        self.assertEqual(error.exception.status_code, 401)
        self.assertEqual(self.events, ["open", "abort"])

    def test_persistent_conflict_is_bounded_and_returns_busy(self):
        self.cursor.execute.side_effect = DeadlockDetected()
        with self.assertRaises(HTTPException) as error:
            chat.student_closures("session")
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(error.exception.headers["Retry-After"], "1")
        self.assertEqual(self.events, ["open", "abort", "open", "abort"])

    def test_does_not_retry_other_database_errors(self):
        self.cursor.execute.side_effect = UndefinedTable()
        with self.assertRaises(UndefinedTable):
            chat.student_closures("session")
        self.assertEqual(self.events, ["open", "abort"])

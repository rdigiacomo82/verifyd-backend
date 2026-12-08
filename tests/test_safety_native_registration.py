"""Synthetic readiness only: no real database, tokens or push providers."""
import unittest
from unittest.mock import MagicMock,patch
from trust_voice_safety_native_push import has_active_registration
import trust_voice_safety_native_push as native

class NativeRegistrationTests(unittest.TestCase):
    def test_disabled_does_not_read_registry(self):
        with patch.object(native,"enabled",return_value=False),patch.object(native,"get_db") as db:
            self.assertFalse(has_active_registration("synthetic"))
            db.assert_not_called()
    def test_missing_schema_does_not_create_it(self):
        with patch.object(native,"enabled",return_value=True),patch.object(native,"get_db") as db:
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.return_value={"devices":None}
            self.assertFalse(has_active_registration("synthetic"))
            self.assertEqual(cur.execute.call_count,1)
    def test_active_registration_bound_to_identity_and_session(self):
        with patch.object(native,"enabled",return_value=True),patch.object(native,"get_db") as db:
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.side_effect=[{"devices":"verifyd_safety_native_devices"},{"exists":1}]
            self.assertTrue(has_active_registration("synthetic"))
            sql,args=cur.execute.call_args.args
            self.assertIn("USING (session_id,identity_id)",sql)
            self.assertIn("s.revoked_at IS NULL",sql)
            self.assertEqual(args,("synthetic",))
    def test_revoked_or_absent_registration_not_ready(self):
        with patch.object(native,"enabled",return_value=True),patch.object(native,"get_db") as db:
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.side_effect=[{"devices":"verifyd_safety_native_devices"},None]
            self.assertFalse(has_active_registration("synthetic"))
    def test_database_failure_does_not_abort_existing_queue(self):
        with patch.object(native,"enabled",return_value=True),patch.object(native,"get_db",side_effect=RuntimeError("unavailable")):
            self.assertFalse(has_active_registration("synthetic"))

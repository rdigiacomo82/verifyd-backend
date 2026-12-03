"""Regression tests: persistent by policy, current authorization and no expired-token resurrection.
Synthetic mocks only; isolated PostgreSQL and browser/device checks are additional release gates.
"""
import os
import unittest
from unittest.mock import MagicMock,patch
from datetime import datetime,timezone
from fastapi import HTTPException
import trust_voice_school_student_device as d
import trust_voice_school_student_email as e

class TrustedSessionTests(unittest.TestCase):
    def test_flag_controls_persistence_not_legacy_client_preference(self):
        for value,request,expected in [("0",True,False),("0",False,False),("1",False,True),("1",True,True)]:
            with patch.dict(os.environ,{"VERIFYD_SAFETY_PERSISTENT_STUDENT_SESSIONS_ENABLED":value}):
                self.assertEqual(d._remember_student_device(request),expected)
        self.assertTrue(d.ActivateCode(student_handle="student",code="1234567890123456").remember_device)
        self.assertTrue(e.EmailVerify(email="student@example.edu",code="12345678").remember_device)
    def test_upgrade_requires_flag(self):
        with patch.object(d,"_persistent_student_sessions_enabled",return_value=False),patch.object(d,"_session") as session:
            with self.assertRaises(HTTPException) as err:d.trust_student_device("device")
            self.assertEqual(err.exception.status_code,503)
            session.assert_not_called()
    def test_upgrade_cannot_revive_invalid_session(self):
        with patch.object(d,"_persistent_student_sessions_enabled",return_value=True),patch.object(d,"_session",side_effect=HTTPException(401)),patch.object(d,"get_db") as db:
            with self.assertRaises(HTTPException):d.trust_student_device("device")
            db.assert_not_called()
    def test_upgrade_race_with_revocation(self):
        with patch.object(d,"_persistent_student_sessions_enabled",return_value=True),patch.object(d,"_session",return_value={"school_id":"school","student_id":"student"}),patch.object(d,"get_db") as db:
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.return_value=None
            with self.assertRaises(HTTPException) as err:d.trust_student_device("device")
            self.assertEqual(err.exception.status_code,401)
            sql,args=cur.execute.call_args.args
            self.assertIn("revoked_at IS NULL AND expires_at>NOW()",sql)
            self.assertEqual(args,(d._digest("device"),"school","student"))
    def test_successful_upgrade_is_scoped_and_audited(self):
        with patch.object(d,"_persistent_student_sessions_enabled",return_value=True),patch.object(d,"_session",return_value={"school_id":"school","student_id":"student"}),patch.object(d,"get_db") as db,patch.object(d,"_audit") as audit:
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.return_value={"expires_at":datetime.max.replace(tzinfo=timezone.utc)}
            result=d.trust_student_device("device")
            self.assertTrue(result["persistent"])
            self.assertTrue(result["restricted_safety_only"])
            self.assertIn("SET expires_at='infinity'::timestamptz",cur.execute.call_args.args[0])
            audit.assert_called_once()
    def test_persistent_session_still_requires_current_school_and_guardian(self):
        with patch.object(d,"_pilot"),patch.object(d,"_schema"),patch.object(d,"get_db") as db,patch.object(d,"_school_allowed"),patch.object(d,"_school_admin"),patch.object(d,"_supervised",return_value={"handle":"student"}),patch.object(d,"_guardian_ready",side_effect=HTTPException(409)):
            cur=db.return_value.__enter__.return_value.cursor.return_value
            cur.fetchone.return_value={"school_id":"school","student_id":"student","code_issued_by":"principal","expires_at":datetime.max.replace(tzinfo=timezone.utc),"auth_method":"principal_code","bound_email":None,"persistent":True}
            with self.assertRaises(HTTPException) as err:d._session("device")
            self.assertEqual(err.exception.status_code,409)

if __name__=="__main__":unittest.main()

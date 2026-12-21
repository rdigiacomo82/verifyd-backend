"""Isolate school scope, student device metadata, and intercom configuration policy."""
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from pydantic import BaseModel

def stub(name, **attrs):
    m=types.ModuleType(name)
    for k,v in attrs.items(): setattr(m,k,v)
    return m

database=stub("database",get_db=MagicMock())
training=stub("trust_voice_school_safety_training",_actor=MagicMock(),_audit=MagicMock(),
    _membership=MagicMock(),_schema=MagicMock(),_enabled=MagicMock(),
    ReportInput=BaseModel,_create_training_report_for_student=MagicMock(),_verified_training_contact=MagicMock())
registration=stub("trust_voice_school_safety_registration",_school_admin=MagicMock())
chat=stub("trust_voice_school_incident_chat",Reply=BaseModel)
conduct=stub("trust_voice_school_student_conduct",_status=MagicMock())
consents=stub("trust_voice_school_safety_consents",_consent_schema=MagicMock(),_guardian_count=MagicMock(),
    _school_accepted=MagicMock(),_student_accepted=MagicMock(),POLICY_VERSION="synthetic")
broadcasts=stub("trust_voice_school_broadcasts",schema=MagicMock(),ROLE_SQL="SELECT identity_id,kind FROM synthetic WHERE %s=%s AND school_id=%s",POLICY_VERSION="synthetic")
with patch.dict(sys.modules,{m.__name__:m for m in (database,training,registration,chat,conduct,consents,broadcasts)}):
    import trust_voice_school_student_device as device
    import trust_voice_school_comms_setup as setup

class ManagedEnrollment(unittest.TestCase):
    def test_device_roster_requires_school_admin(self):
        conn=MagicMock()
        cur=conn.cursor.return_value
        with patch.object(device,"_pilot"),patch.object(device,"_school_allowed"),patch.object(device,"_schema"),\
             patch.object(device,"_actor",return_value={"id":"not-authorized"}),\
             patch.object(device,"get_db",return_value=nullcontext(conn)),\
             patch.object(device,"_school_admin",side_effect=HTTPException(403)):
            with self.assertRaises(HTTPException):
                device.device_student_roster("other-school","Bearer synthetic")
            cur.execute.assert_not_called()

    def test_metadata_reports_existing_alias_and_session_not_credentials(self):
        conn=MagicMock()
        cur=conn.cursor.return_value
        cur.fetchall.return_value=[{"identity_id":"synthetic-child","handle":"synthetic","display_name":"Example",
            "managed_account_address":"school-supervised-example@child.verifyd.invalid","has_current_device_session":True}]
        with patch.object(device,"_pilot"),patch.object(device,"_school_allowed"),patch.object(device,"_schema"),\
             patch.object(device,"_actor",return_value={"id":"admin"}),\
             patch.object(device,"get_db",return_value=nullcontext(conn)),patch.object(device,"_school_admin"),\
             patch.object(device,"_guardian_count",return_value=1),patch.object(device,"_student_accepted",return_value=False),\
             patch.object(device,"_student_conduct_status",return_value={}):
            result=device.device_student_roster("school","Bearer synthetic")
        row=result["students"][0]
        self.assertTrue(row["has_current_device_session"])
        self.assertFalse(row["managed_account_mailbox"])
        self.assertTrue(row["managed_account_address"].endswith("@child.verifyd.invalid"))
        self.assertFalse(row["student_acknowledged"])
        self.assertNotIn("session_hash",row)
        sql,params=cur.execute.call_args.args
        self.assertIn("d.school_id=m.school_id",sql)
        self.assertIn("d.revoked_at IS NULL",sql)
        self.assertIn("m.school_id=%s",sql)
        self.assertIn("i.email_lower LIKE %s",sql)
        self.assertNotIn("@child.verifyd.invalid",sql)
        self.assertEqual(params,("%@child.verifyd.invalid","school"))

    def test_guardian_approval_still_required(self):
        with patch.object(device,"_school_accepted",return_value=True),patch.object(device,"_guardian_count",return_value=0):
            with self.assertRaises(HTTPException) as exc:
                device._guardian_ready(MagicMock(),"school","child")
            self.assertEqual(exc.exception.status_code,409)

class IntercomSetup(unittest.TestCase):
    def test_category_metadata_does_not_change_roster_roles(self):
        cur=MagicMock()
        cur.fetchall.return_value=[{"identity_id":"p","kind":"admin","handle":"principal","admin_kind":"principal"},
            {"identity_id":"b","kind":"admin","handle":"backup","admin_kind":"approved_admin"},
            {"identity_id":"s","kind":"student","handle":"synthetic","admin_kind":None}]
        result=setup.roster(cur,"school")
        self.assertEqual([p["role"] for p in result],["admin","admin","student"])
        self.assertEqual([p["admin_kind"] for p in result],["principal","approved_admin",None])
        self.assertEqual(cur.execute.call_args.args[1],("school","synthetic","synthetic","school"))

    def test_student_or_unknown_district_not_assignable(self):
        people=[{"identity_id":"p","role":"admin"},{"identity_id":"s","role":"student"}]
        for target in ("s","unknown-district"):
            with self.assertRaises(ValueError):
                setup.validate("intercom","school",{"assignments":[{"label":"Room","staff_id":target}]},people)
        result=setup.validate("intercom","school",{"assignments":[{"label":"Room","staff_id":"p"}]},people)
        self.assertEqual(result["assignments"][0]["staff_id"],"p")

class TripSetup(unittest.TestCase):
    def test_valid_pilot_plan_and_invalid_fields(self):
        people=[{"identity_id":"admin","role":"admin"},{"identity_id":"teacher","role":"staff"},{"identity_id":"child","role":"student"}]
        plan={"name":"Synthetic test trip","destination":"Test destination","departure":"2026-12-10T09:00:00-05:00","return_at":"2026-12-10T15:00:00-05:00","staff_ids":["admin"],"student_ids":["child"]}
        result=setup.validate("trip","school",plan,people,trip_pilot=True)
        self.assertEqual(result["staff_ids"],["admin"])
        self.assertEqual(result["student_ids"],["child"])
        for delta in ({"name":""},{"departure":None},{"return_at":"2026-12-11T01:00:00-05:00"},{"staff_ids":[]},{"student_ids":[]},{"staff_ids":["teacher"]},{"student_ids":["missing"]}):
            with self.assertRaises(ValueError):
                setup.validate("trip","school",{**plan,**delta},people,trip_pilot=True)
        # Existing non-pilot preparation may still save a draft.
        self.assertEqual(setup.validate("trip","school",{},people)["name"],"")

if __name__=="__main__":
    unittest.main()

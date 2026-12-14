"""School network authorization and routing regression, synthetic only."""
import os
import unittest
from unittest.mock import Mock, patch
from fastapi import HTTPException
from pydantic import ValidationError
import trust_voice_school_call_network as n

class SchoolNetworkTests(unittest.TestCase):
    def setUp(self):
        self.env=self.enterContext(patch.dict(os.environ,{
            "VERIFYD_SAFETY_SCHOOL_NETWORK_ENABLED":"1",
            "VERIFYD_SAFETY_SCHOOL_NETWORK_SCHOOL_IDS":"synthetic,*"}))
        self.cur=Mock()
        self.cur.fetchone.return_value={"school_name":"Test School"}
        self.role=self.enterContext(patch.object(n,"authorized_call_role",return_value=("admin",True)))

    def test_gate_and_exact_synthetic_school(self):
        self.assertTrue(n.enabled("synthetic"))
        self.assertFalse(n.enabled("*"))
        self.assertFalse(n.enabled("other"))
        self.assertTrue(n.authorize(self.cur,"synthetic","principal",write=True))
        self.cur.fetchone.return_value={"school_name":"Real School"}
        with self.assertRaises(HTTPException):
            n.authorize(self.cur,"synthetic","principal")
        self.cur.fetchone.return_value={"school_name":"Test School"}
        self.env["VERIFYD_SAFETY_SCHOOL_NETWORK_ENABLED"]="0"
        with self.assertRaises(HTTPException):
            n.authorize(self.cur,"synthetic","principal")

    def test_no_role_escalation(self):
        for kind in ("student","guardian","response","staff"):
            self.role.return_value=(kind,False)
            with self.assertRaises(HTTPException):
                n.authorize(self.cur,"synthetic","other")
        self.role.return_value=("admin",False)
        self.assertFalse(n.authorize(self.cur,"synthetic","delegate"))
        with self.assertRaises(HTTPException):
            n.authorize(self.cur,"synthetic","delegate",write=True)

    def test_route_uses_current_assignment_and_existing_call_checks(self):
        with patch.object(n,"authorize"),patch.object(n,"check_participants") as check:
            self.cur.fetchone.side_effect=[{"registry":"exists"},{"assignee_id":"delegate"}]
            self.assertEqual(n.resolve(self.cur,"synthetic","principal","network:office",None),"delegate")
            check.assert_called_once_with(self.cur,"synthetic","principal","delegate",None)
            self.cur.fetchone.side_effect=[{"registry":"exists"},{"assignee_id":"delegate"}]
            check.side_effect=HTTPException(403)
            with self.assertRaises(HTTPException):
                n.resolve(self.cur,"synthetic","principal","network:office",None)
            for key,room in [("network:room_101",None),("network:office","room"),("network:unknown",None)]:
                with self.assertRaises(HTTPException):
                    n.resolve(self.cur,"synthetic","principal",key,room)

    def test_unassigned_or_retired_destination_fails_closed(self):
        with patch.object(n,"authorize"),patch.object(n,"check_participants") as check:
            self.cur.fetchone.side_effect=[{"registry":"exists"},None]
            with self.assertRaises(HTTPException):
                n.resolve(self.cur,"synthetic","principal","network:office",None)
            check.assert_not_called()

    def test_contacts_only_extend_already_authorized_directory(self):
        with patch.object(n,"authorize"):
            self.cur.fetchone.return_value={"registry":"exists"}
            self.cur.fetchall.return_value=[
                {"destination_key":"office","alias":"@VFTST_Office","label":"Main Office","assignee_handle":"approved"},
                {"destination_key":"nurse","alias":"@VFTST_Nurse","label":"School Nurse","assignee_handle":"revoked"}]
            contacts=[{"handle":"approved","role":"admin","native_registered":True}]
            result=n.callable_destinations(self.cur,"synthetic","principal",contacts)
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]["route_id"],"network:office")
            self.assertTrue(result[0]["native_registered"])

    def test_reserved_station_label_and_input_validation(self):
        self.assertEqual(n.label_for("room_101"),("classroom","Classroom 101","Room101"))
        with self.assertRaises(HTTPException):
            n.label_for("room_../../other")
        with self.assertRaises(ValidationError):
            n.DestinationUpdate(expected_revision=-1)
        with self.assertRaises(ValidationError):
            n.DestinationUpdate(expected_revision=0,role="admin")

import os
import unittest
from unittest.mock import Mock,patch
from uuid import uuid4
from fastapi import HTTPException
from pydantic import ValidationError
import trust_voice_school_call_groups as g

class GroupPolicy(unittest.TestCase):
    def test_default_off_and_existing_network_gate(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_SCHOOL_NETWORK_GROUPS_ENABLED":"0"}),patch.object(g,"network_authorize") as gate:
            with self.assertRaises(HTTPException):g.authorize(Mock(),"s","a")
            gate.assert_not_called()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_SCHOOL_NETWORK_GROUPS_ENABLED":"1"}),patch.object(g,"network_authorize",return_value=True) as gate:
            self.assertTrue(g.authorize(Mock(),"s","a",write=True))
            gate.assert_called_once()
    def test_all_members_must_be_authorized_and_unblocked(self):
        cur=Mock()
        with patch.object(g,"candidates",return_value={"a":"a","b":"b","c":"c"}),patch.object(g,"check_participants") as check:
            g.checked_members(cur,"s",{"a","b","c"})
            self.assertEqual(check.call_count,3)
            with self.assertRaises(HTTPException):g.checked_members(cur,"s",{"a","student"})
            check.side_effect=HTTPException(403)
            with self.assertRaises(HTTPException):g.checked_members(cur,"s",{"a","b"})
    def test_conference_membership_revalidation(self):
        with patch.object(g,"group",return_value=({},{"a","b"},{})):
            self.assertTrue(g.conference_valid(Mock(),"s",uuid4(),"a",{"a","b"}))
            self.assertFalse(g.conference_valid(Mock(),"s",uuid4(),"a",{"a","b","outside"}))
        with patch.object(g,"group",side_effect=HTTPException(404)):
            self.assertFalse(g.conference_valid(Mock(),"s",uuid4(),"a",{"a","b"}))
    def test_strict_content_and_no_external_email_fields(self):
        with self.assertRaises(ValidationError):g.Create(request_id=uuid4(),kind="direct",member_handles=["a","b"])
        with self.assertRaises(ValidationError):g.Message(request_id=uuid4(),kind="mail",body="x")
        with self.assertRaises(ValidationError):g.Message(request_id=uuid4(),body="x",to="outside@example.invalid")
        self.assertEqual(g.Message(request_id=uuid4(),kind="mail",subject=" Notice ",body=" hi ").body,"hi")

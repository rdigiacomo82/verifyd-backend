import unittest
from unittest.mock import patch
from fastapi import HTTPException
from pydantic import ValidationError
import trust_voice_school_command_readiness as m

class ReadinessTests(unittest.TestCase):
    def test_default_off(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertFalse(m.available("school-a"))
    def test_school_allowlist(self):
        with patch.dict("os.environ",{"VERIFYD_SAFETY_COMMAND_READINESS_ENABLED":"true",
                                     "VERIFYD_SAFETY_COMMAND_READINESS_SCHOOL_IDS":"school-a"},clear=True):
            self.assertTrue(m.available("school-a"))
            self.assertFalse(m.available("school-b"))
    def test_read_roles(self):
        for role in ["student","guardian","staff"]:
            with patch.object(m,"role",return_value=(role,False)):
                with self.assertRaises(HTTPException):
                    m.authorize(None,"school-a","actor")
    def test_only_principal_writes(self):
        for role in ["admin","response"]:
            with patch.object(m,"role",return_value=(role,False)):
                m.authorize(None,"school-a","actor")
                with self.assertRaises(HTTPException):
                    m.authorize(None,"school-a","actor",write=True)
        with patch.object(m,"role",return_value=("admin",True)):
            m.authorize(None,"school-a","actor",write=True)
    def test_explicit_attestation(self):
        with self.assertRaises(ValidationError):
            m.Evidence(check_key="sound",outcome="passed",platform="ios",observed_by_school=False)
    def test_invalid_outcome(self):
        with self.assertRaises(ValidationError):
            m.Evidence(check_key="sound",outcome="guaranteed",platform="ios",observed_by_school=True)

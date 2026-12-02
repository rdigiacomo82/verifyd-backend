"""Role matrix and input contracts; no database or notifications."""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch,Mock
from fastapi import HTTPException
from pydantic import ValidationError
ROOT=Path(__file__).resolve().parents[1]
def stub(**kw):return types.SimpleNamespace(**kw)
with patch.dict(sys.modules,{
    'database':stub(get_db=Mock()),
    'trust_voice_school_safety_training':stub(_actor=Mock(),_audit=Mock()),
    'trust_voice_school_safety_consents':stub(_school_accepted=Mock(),POLICY_VERSION='synthetic'),
    'trust_voice_school_principal_alerts':stub(_schema=Mock(),_auto_ready=Mock(),_readiness=Mock()),
    'trust_voice_push':stub(notify_identity_push=Mock()),
}):
    spec=importlib.util.spec_from_file_location('school_broadcast_under_test',ROOT/'trust_voice_school_broadcasts.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
class Contract(unittest.TestCase):
    def test_teacher_scope(self):
        self.assertEqual(m.allowed_audiences('staff'),['students','staff'])
        for audience in ('everyone','guardians'):
            with self.assertRaises(HTTPException):m.check_audience('staff',audience)
    def test_admin_scope(self):
        for audience in m.AUDIENCES:m.check_audience('admin',audience)
    def test_students_and_guardians_cannot_send(self):
        for role in ('student','guardian','unknown'):
            for audience in m.AUDIENCES:
                with self.assertRaises(HTTPException):m.check_audience(role,audience)
    def test_default_staff_and_students(self):
        import uuid
        item=m.Send(client_id=uuid.uuid4(),category='fire',hold_confirmed=True)
        self.assertEqual(item.audience,'students')
        with self.assertRaises(ValidationError):m.Send(client_id=uuid.uuid4(),category='fire',hold_confirmed=False)
    def test_disabled_worker_never_opens_db(self):
        with patch.dict(os.environ,{},clear=True),patch.object(m,'get_db') as db:
            self.assertEqual(m.dispatch_pending()['jobs'],0);db.assert_not_called()
    def test_gate_requires_separate_authorization(self):
        with patch.dict(os.environ,{'VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED':'true'},clear=True),patch.object(m,'_auto_ready',return_value=True),patch.object(m,'acknowledged',return_value=False):
            self.assertFalse(m.gate(Mock(),'school-a'))

    def test_readiness_details_are_role_scoped(self):
        state={'automatic_enabled':True,'approved':True,'suspended':False,'acknowledged':False,'accepted_backups':0,'push_configured':True}
        with patch.object(m,'_readiness',return_value=state) as readiness:
            self.assertIsNone(m.readiness_details(Mock(),'school-a','guardian',False))
            self.assertIsNone(m.readiness_details(Mock(),'school-a','student',False))
            readiness.assert_not_called()
            self.assertEqual(m.readiness_details(Mock(),'school-a','admin',False)['blockers'],['staff_authorization_required','accepted_administrator_required','schoolwide_authorization_required'])

    def test_classroom_requires_admin_and_feature(self):
        import uuid
        payload=m.Send(client_id=uuid.uuid4(),category='fire',hold_confirmed=True,classroom=m.Classroom(grade_label='6',class_label='A'))
        with patch.dict(os.environ,{"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}):
            self.assertEqual(m.classroom_values(payload,'admin'),('6','A'))
            with self.assertRaises(HTTPException):m.classroom_values(payload,'staff')
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(HTTPException):m.classroom_values(payload,'admin')

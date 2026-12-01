"""Isolated pilot contract tests; no actual school records, credentials or database."""
import importlib.util
import os
import sys
import types
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from fastapi import HTTPException
from pydantic import ValidationError

ROOT=Path(__file__).resolve().parents[1]
with patch.dict(sys.modules, {
    'database': types.SimpleNamespace(get_db=lambda: None),
    'trust_voice_school_safety_training': types.SimpleNamespace(_actor=lambda _: {'id':'sample-staff'}, _audit=lambda *a: None, _schema=lambda: None),
    'trust_voice_school_safety_registration': types.SimpleNamespace(_school_admin=lambda *a: 'principal', _application_schema=lambda: None),
}):
    spec=importlib.util.spec_from_file_location('anywhere_test_module', ROOT/'trust_voice_school_safety_anywhere.py')
    m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m)

def event(kind, **kwargs):
    return m.Event(client_id=uuid.uuid4(),kind=kind,practice_confirmed=True,**kwargs)

def location(**kwargs):
    data=dict(latitude=40,longitude=-73,accuracy_m=30,captured_at=datetime.now(timezone.utc),explicit_opt_in=True)
    data.update(kwargs);return m.Location(**data)

class Tests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{},clear=True);self.env.start();self.addCleanup(self.env.stop)
    def reject(self, code, call):
        with self.assertRaises(HTTPException) as exc:call()
        self.assertEqual(exc.exception.status_code,code)
    def test_disabled_by_default(self):self.reject(403,lambda:m.enabled('school-a'))
    def test_exact_school_allowlist(self):
        os.environ.update(VERIFYD_SAFETY_ANYWHERE_PILOT_ENABLED='true',VERIFYD_SAFETY_ANYWHERE_PILOT_SCHOOL_IDS='school-a, school-b')
        m.enabled('school-a');self.reject(403,lambda:m.enabled('school-c'))
    def test_role_rechecked(self):
        with patch.object(m,'_school_admin',side_effect=HTTPException(403)) as gate:
            self.reject(403,lambda:m.authorize(Mock(),'school-a','revoked'));gate.assert_called_once()
    def test_manual_arrival_and_count(self):
        s={'kind':'assembly','expected_count':20}
        m.validate_event(event('assembly',count=18,arrived=True,headcount_confirmed=True),s)
        self.reject(422,lambda:m.validate_event(event('assembly',count=21,arrived=True,headcount_confirmed=True),s))
        self.reject(422,lambda:m.validate_event(event('assembly',count=18,arrived=True),s))
    def test_location_opt_in_and_bounds(self):
        with self.assertRaises(ValidationError):location(explicit_opt_in=False)
        with self.assertRaises(ValidationError):location(latitude=91)
        m.validate_event(event('location',location=location()),{'kind':'trip'})
    def test_location_freshness(self):
        self.reject(422,lambda:m.validate_event(event('location',location=location(captured_at=datetime.now(timezone.utc)-timedelta(minutes=6))),{'kind':'trip'}))
    def test_location_timezone(self):
        self.reject(422,lambda:m.validate_event(event('location',location=location(captured_at=datetime.now())),{'kind':'trip'}))
    def test_location_scope(self):
        self.reject(422,lambda:m.validate_event(event('location',location=location()),{'kind':'reunification'}))
    def test_assistance(self):
        m.validate_event(event('assistance',assistance='mobility'),{'kind':'trip'})
        self.reject(422,lambda:m.validate_event(event('assistance'),{'kind':'trip'}))
    def test_short_message(self):
        m.validate_event(event('message',message='Practice group needs assistance.'),{'kind':'trip'})
        self.reject(422,lambda:m.validate_event(event('message',message='  '),{'kind':'trip'}))
        with self.assertRaises(ValidationError):event('message',message='x'*241)
    def test_reunification_attestations(self):
        args=dict(student_handle='@sample1',guardian_handle='@sample2',identity_checked=True,custody_checked=True)
        m.validate_event(event('reunification',**args),{'kind':'reunification'})
        args['custody_checked']=False
        self.reject(422,lambda:m.validate_event(event('reunification',**args),{'kind':'reunification'}))
    def test_no_irrelevant_personal_fields(self):
        self.reject(422,lambda:m.validate_event(event('message',message='Practice',student_handle='@sample'),{'kind':'trip'}))
        with self.assertRaises(ValidationError):event('message',message='Practice',student_diagnosis='not accepted')
    def test_guardian_not_verified(self):
        cur=Mock();cur.fetchone.return_value=None
        self.reject(403,lambda:m.checked_guardian(cur,'school-a','@sample','@guardian'))
        sql,params=cur.execute.call_args.args
        self.assertIn('c.primary_id=g.id OR c.backup_id=g.id',sql)
        self.assertEqual(params,('school-a','sample','guardian'))
    def test_cross_school_session_denied(self):
        cur=Mock();cur.fetchone.return_value=None
        self.reject(404,lambda:m.get_session(cur,'school-a','foreign-session'))
        self.assertEqual(cur.execute.call_args.args[1],('school-a','foreign-session'))
    def test_practice_required(self):
        with self.assertRaises(ValidationError):m.Event(client_id=uuid.uuid4(),kind='message',message='sample')
        with self.assertRaises(ValidationError):m.Create(client_id=uuid.uuid4(),kind='trip',group_name='sample',site='sample',expected_count=10,practice_confirmed=False)
    def test_routes_registered(self):
        routes={(r.path,method) for r in m.router.routes for method in r.methods}
        for suffix,method in [('', 'GET'),('/sessions','POST'),('/sessions/{session_id}/events','POST'),('/sessions/{session_id}/close','POST'),('/events/{event_id}/acknowledge','POST'),('/sessions/{session_id}/my-location','DELETE')]:
            self.assertIn(('/trust-voice/school-safety/schools/{school_id}/anywhere'+suffix,method),routes)

if __name__=='__main__':unittest.main()

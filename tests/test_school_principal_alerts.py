"""Isolated contracts: no real database, device, school, push or emergency traffic."""
from __future__ import annotations
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
import uuid
from unittest.mock import Mock, patch, call
from contextlib import contextmanager
from fastapi import BackgroundTasks, HTTPException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
def stub(**values):
    return types.SimpleNamespace(**values)
with patch.dict(sys.modules,{
    'database':stub(get_db=lambda:None),
    'trust_voice_school_safety_training':stub(_actor=lambda _: {'id':'p'},_audit=lambda *a:None,
        _school_response_authorized=lambda *a:'principal',_school_response_recipients=lambda *a:['p','b']),
    'trust_voice_school_safety_registration':stub(_application_schema=lambda:None),
    'trust_voice_school_incident_chat':stub(_live_allowed_in_cursor=lambda *a:True),
    'trust_voice_push':stub(notify_identity_push=lambda *a,**k:{'sent':0}),
}):
    spec=importlib.util.spec_from_file_location('principal_alerts_under_test',ROOT/'trust_voice_school_principal_alerts.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
spec=importlib.util.spec_from_file_location('register_principal_alerts_under_test',ROOT/'register_principal_alerts.py')
reg=importlib.util.module_from_spec(spec);spec.loader.exec_module(reg)

class Contract(unittest.TestCase):
    def setUp(self):
        self.cur=Mock();self.cur.fetchone.return_value=None
        @contextmanager
        def db():yield stub(cursor=lambda:self.cur)
        self.stack=[]
        for name,value in {'get_db':db,'_schema':lambda:None,'_actor':lambda _: {'id':'p'},
                           '_audit':Mock(), '_school_response_authorized':Mock(return_value='principal'),
                           '_school_response_recipients':Mock(return_value=['p','b'])}.items():
            t=patch.object(m,name,value);t.start();self.addCleanup(t.stop)
        self.env=patch.dict(os.environ,{},clear=True);self.env.start();self.addCleanup(self.env.stop)
        self.payload=m.AlertInput(client_id=uuid.uuid4(),category='fire',instructions=' Go to assigned site. ',hold_confirmed=True)
        self.tasks=BackgroundTasks()
    def err(self,code,fn,*a):
        with self.assertRaises(HTTPException) as e:fn(*a)
        self.assertEqual(e.exception.status_code,code)
    def sql(self):return '\n'.join(str(x.args[0]) for x in self.cur.execute.call_args_list)
    def test_feature_off_default(self):
        with patch.object(m,'_live_allowed_in_cursor') as live:
            self.assertFalse(m._gate(self.cur,'school-a'));live.assert_not_called()
    def test_school_live_gate_required(self):
        os.environ['VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED']='true'
        with patch.object(m,'_live_allowed_in_cursor',return_value=False) as live:
            self.assertFalse(m._gate(self.cur,'school-b'));live.assert_called_once_with(self.cur,'school-b')
    def test_school_live_gate_passes(self):
        os.environ['VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED']='true'
        with patch.object(m,'_live_allowed_in_cursor',return_value=True):self.assertTrue(m._gate(self.cur,'school-a'))
    def test_hold_confirmation_required(self):
        for value in (False,None):
            with self.assertRaises(ValidationError):m.AlertInput(client_id=uuid.uuid4(),category='fire',hold_confirmed=value)
    def test_category_and_id_validated(self):
        with self.assertRaises(ValidationError):m.AlertInput(client_id='not-a-uuid',category='fire',hold_confirmed=True)
        with self.assertRaises(ValidationError):m.AlertInput(client_id=uuid.uuid4(),category='all_clear',hold_confirmed=True)
        with self.assertRaises(ValidationError):m.AlertInput(client_id=uuid.uuid4(),category='other',hold_confirmed=True,instructions='x'*401)
    def test_other_requires_instruction(self):
        p=m.AlertInput(client_id=uuid.uuid4(),category='other',hold_confirmed=True,instructions='  ')
        self.err(422,m._instructions,p)
        self.assertEqual(m._instructions(self.payload),'Go to assigned site.')
    def test_accepted_backup_can_initiate(self):
        m._school_response_authorized.return_value='responder'
        with patch.object(m,'_gate',return_value=True),patch.object(m,'_receipt',return_value={'ok':True}):
            self.assertTrue(m.create_alert('school-a',self.payload,self.tasks,'Bearer synthetic')['ok'])
        self.assertEqual(len(self.tasks.tasks),1)
    def test_unapproved_role_cannot_send(self):
        m._school_response_authorized.return_value='guardian'
        self.err(403,m.create_alert,'school-a',self.payload,self.tasks,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql())
    def test_auto_readiness_requires_every_prerequisite(self):
        os.environ['VERIFYD_SAFETY_STAFF_AUTO_ACTIVATION_ENABLED']='true'
        good={'approved':True,'suspended':False,'acknowledged':True,'accepted_backups':1,'push_configured':True}
        with patch.object(m,'_readiness',return_value=good):self.assertTrue(m._auto_ready(self.cur,'school-a'))
        for key,value in [('approved',False),('suspended',True),('acknowledged',False),('accepted_backups',0),('push_configured',False)]:
            with patch.object(m,'_readiness',return_value={**good,key:value}):self.assertFalse(m._auto_ready(self.cur,'school-a'))
    def test_auto_off_by_default(self):
        with patch.object(m,'_readiness') as readiness:
            self.assertFalse(m._auto_ready(self.cur,'school-a'));readiness.assert_not_called()
    def test_school_authorization_can_be_recorded_before_delivery_ready(self):
        p=m.OperationalAcknowledgment(policy_version='2026-12-01.staff-operational.v1',district_authorized=True,staff_delivery_verified=True,procedures_and_privacy_reviewed=True)
        good={'approved':True,'suspended':False,'acknowledged':False,'accepted_backups':0,'push_configured':False,'automatic_enabled':True}
        with patch.object(m,'_readiness',return_value=good):
            self.assertTrue(m.accept_operational('school-a',p,'Bearer synthetic')['recorded'])
        self.assertIn('INSERT INTO verifyd_safety_staff_operational_ack',self.sql())
        os.environ['VERIFYD_SAFETY_STAFF_AUTO_ACTIVATION_ENABLED']='true'
        with patch.object(m,'_readiness',return_value={**good,'acknowledged':True}):
            self.assertFalse(m._auto_ready(self.cur,'school-a'))
    def test_school_authorization_denied_if_suspended_or_unapproved(self):
        p=m.OperationalAcknowledgment(policy_version='2026-12-01.staff-operational.v1',district_authorized=True,staff_delivery_verified=True,procedures_and_privacy_reviewed=True)
        good={'approved':True,'suspended':False,'acknowledged':False,'accepted_backups':0,'push_configured':False,'automatic_enabled':True}
        for key,value in [('approved',False),('suspended',True),('automatic_enabled',False)]:
            with patch.object(m,'_readiness',return_value={**good,key:value}):
                self.err(409,m.accept_operational,'school-a',p,'Bearer synthetic')
        self.assertNotIn('INSERT INTO verifyd_safety_staff_operational_ack',self.sql())
    def test_backup_cannot_acknowledge_operational_policy(self):
        m._school_response_authorized.return_value='responder'
        p=m.OperationalAcknowledgment(policy_version='2026-12-01.staff-operational.v1',district_authorized=True,staff_delivery_verified=True,procedures_and_privacy_reviewed=True)
        self.err(403,m.accept_operational,'school-a',p,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql())
    def test_non_member_rejected_before_storage(self):
        m._school_response_authorized.side_effect=HTTPException(403)
        self.err(403,m.create_alert,'school-b',self.payload,self.tasks,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql())
    def test_disabled_cannot_insert_or_dispatch(self):
        self.err(503,m.create_alert,'school-a',self.payload,self.tasks,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql());self.assertEqual(len(self.tasks.tasks),0)
    def test_no_recipient_cannot_create(self):
        m._school_response_recipients.return_value=['p']
        with patch.object(m,'_gate',return_value=True):self.err(409,m.create_alert,'school-a',self.payload,self.tasks,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql());self.assertEqual(len(self.tasks.tasks),0)
    def test_send_records_and_queues_unique_recipients(self):
        m._school_response_recipients.return_value=['p','b','b','c']
        with patch.object(m,'_gate',return_value=True), patch.object(m,'_receipt',return_value={'ok':True,'server_recorded':True}) as receipt:
            result=m.create_alert('school-a',self.payload,self.tasks,'Bearer synthetic')
            self.assertTrue(result['server_recorded']);self.assertEqual(len(self.tasks.tasks),1)
            self.assertIs(self.tasks.tasks[0].func,m.dispatch_principal_pending_once)
            inserts=[x.args[1] for x in self.cur.execute.call_args_list if 'INSERT INTO verifyd_safety_principal_alert_recipients' in x.args[0]]
            self.assertEqual([x[1] for x in inserts],['b','c'])
            m._school_response_authorized.assert_any_call(self.cur,'school-a','b')
            m._school_response_authorized.assert_any_call(self.cur,'school-a','c')
            m._audit.assert_called_once();receipt.assert_called_once()
    def test_duplicate_returns_receipt_without_new_push(self):
        self.cur.fetchone.return_value={'alert_id':'a','category':'fire','instructions':'Go to assigned site.'}
        with patch.object(m,'_receipt',return_value={'ok':True,'duplicate':True}) as receipt:
            self.assertTrue(m.create_alert('school-a',self.payload,self.tasks,'Bearer synthetic')['duplicate'])
        receipt.assert_called_once_with(self.cur,'a',True)
        self.assertNotIn('INSERT',self.sql());self.assertEqual(len(self.tasks.tasks),0)
    def test_duplicate_changed_content_denied(self):
        self.cur.fetchone.return_value={'alert_id':'a','category':'medical','instructions':'Go to assigned site.'}
        self.err(409,m.create_alert,'school-a',self.payload,self.tasks,'Bearer synthetic')
        self.assertNotIn('INSERT',self.sql())
    def test_ack_requires_assigned_recipient(self):
        self.err(404,m.acknowledge_alert,'school-a','a','Bearer synthetic')
        self.assertNotIn('SET acknowledged_at',self.sql())
        self.assertIn(('school-a','a','p'),[x.args[1] for x in self.cur.execute.call_args_list])
    def test_ack_is_recorded_and_idempotent(self):
        self.cur.fetchone.return_value={'closed_at':None,'acknowledged_at':None}
        self.assertTrue(m.acknowledge_alert('school-a','a','Bearer synthetic')['acknowledged'])
        self.assertIn('SET acknowledged_at',self.sql());m._audit.assert_called_once()
        self.cur.reset_mock();self.cur.fetchone.return_value={'closed_at':None,'acknowledged_at':'already'}
        self.assertTrue(m.acknowledge_alert('school-a','a','Bearer synthetic')['acknowledged'])
        self.assertNotIn('SET acknowledged_at',self.sql())
    def test_close_is_not_all_clear(self):
        self.cur.fetchone.return_value={'closed_at':None}
        result=m.close_alert('school-a','a',m.CloseInput(confirmed=True),'Bearer synthetic')
        self.assertTrue(result['closed']);self.assertFalse(result['all_clear_broadcast'])
    def test_backup_cannot_close(self):
        m._school_response_authorized.return_value='responder'
        self.err(403,m.close_alert,'school-a','a',m.CloseInput(confirmed=True),'Bearer synthetic')
    def test_worker_off_never_sends(self):
        with patch.object(m,'notify_identity_push') as push:
            self.assertEqual(m.dispatch_principal_pending_once()['jobs'],0);push.assert_not_called()
    def test_worker_revocation_blocks_push(self):
        os.environ['VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED']='true'
        self.cur.fetchone.side_effect=[{'alert_id':'a','school_id':'school-a','sender_id':'p','recipient_id':'b'},{'ok':1}]
        m._school_response_authorized.side_effect=['principal',HTTPException(403)]
        with patch.object(m,'_gate',return_value=True),patch.object(m,'notify_identity_push') as push:
            result=m.dispatch_principal_pending_once(limit=1);push.assert_not_called()
        self.assertEqual(result['provider_accepted'],0);self.assertIn('SET revoked_at',self.sql())
    def test_worker_closed_live_gate_blocks_push(self):
        os.environ['VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED']='true'
        self.cur.fetchone.side_effect=[{'alert_id':'a','school_id':'school-a','sender_id':'p','recipient_id':'b'},{'ok':1}]
        with patch.object(m,'_gate',return_value=False),patch.object(m,'notify_identity_push') as push:
            result=m.dispatch_principal_pending_once(limit=1);push.assert_not_called()
        self.assertEqual(result['provider_accepted'],0)
    def test_enhanced_worker_repeats_provider_accepted_and_uses_short_ttl(self):
        os.environ.update({'VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED':'true',
                           'VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED':'true',
                           'VERIFYD_SAFETY_PERSISTENT_ALERT_SCHOOL_IDS':'school-a'})
        self.cur.fetchone.side_effect=[{'alert_id':'a','school_id':'school-a','sender_id':'p','recipient_id':'b','category':'fire','attempts':1,'enhanced':True},{'ok':1},{'ok':1}]
        with patch.object(m,'_gate',return_value=True),patch.object(m,'notify_identity_push',return_value={'sent':1}) as push:
            self.assertEqual(m.dispatch_principal_pending_once(limit=1)['provider_accepted'],1)
            self.assertEqual(push.call_args.kwargs['ttl'],30)
        self.assertIn('r.attempts<8',self.sql())
        self.assertIn("INTERVAL '6 minutes'",self.sql())
        self.assertNotIn('SET acknowledged_at',self.sql())

    def test_worker_provider_acceptance_is_not_ack(self):
        os.environ['VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED']='true'
        self.cur.fetchone.side_effect=[{'alert_id':'a','school_id':'school-a','sender_id':'p','recipient_id':'b'},{'ok':1}]
        with patch.object(m,'_gate',return_value=True),patch.object(m,'notify_identity_push',return_value={'sent':1}) as push:
            result=m.dispatch_principal_pending_once(limit=1)
        self.assertEqual(result['provider_accepted'],1);self.assertIn('SET provider_accepted_at',self.sql());self.assertNotIn('SET acknowledged_at',self.sql())
        self.assertEqual(push.call_args.kwargs['url'],'/Safety');self.assertEqual(push.call_args.kwargs['notification_type'],'school_safety_principal_alert')
        self.assertIn('SKIP LOCKED',self.sql());self.assertIn("INTERVAL '10 minutes'",self.sql())

class Registration(unittest.TestCase):
    def test_registration_idempotent(self):
        main=reg.IMPORT+'\n'+reg.INCLUDE+'\ndef work():\n    while True:\n        if True:\n            if True:\n                try:\n                    pass\n                except Exception as _incident_exc:\n'+reg.WORKER+'\n            _time.sleep(30)\n'
        changed=reg.patch_main(main)
        self.assertEqual(reg.patch_main(changed),changed)
        self.assertEqual(changed.count(reg.ADD_WORKER),1)
    def test_push_patch_idempotent(self):
        self.assertEqual(reg.patch_push(reg.OLD_PUSH),reg.NEW_PUSH)
        self.assertEqual(reg.patch_push(reg.NEW_PUSH),reg.NEW_PUSH)
    def test_bad_anchor_fails_closed(self):
        with self.assertRaises(ValueError):reg.patch_main('pass')
        with self.assertRaises(ValueError):reg.patch_push('pass')

if __name__=='__main__':unittest.main()

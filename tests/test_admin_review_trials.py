"""No application rows, identities or external sends in these dashboard exercise tests."""
import importlib
import os
import sqlite3
import sys
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException


class Local:
    def __init__(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row
        self.conn.create_function('now',0,lambda: '2027-01-01T12:00:00+00:00')
        self.conn.create_function('to_regclass',1,lambda x:x)
        self.conn.create_function('pg_advisory_xact_lock',1,lambda x:x)

    def execute(self, sql, params=()):
        sql=sql.replace(' FOR UPDATE','').replace('DEFAULT NOW()', 'DEFAULT (NOW())')
        self.result=self.conn.execute(sql.replace('%s','?'),params)

    def fetchone(self):
        row=self.result.fetchone()
        if row is None:
            return
        item=dict(row)
        if 'submitted_at' in item:
            item['submitted_at']=datetime.fromisoformat(item['submitted_at'])
        return item


class TestReviewTrials(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            'VERIFYD_TRIAL_THERAPY_EMAIL':'qa1@example.invalid',
            'VERIFYD_TRIAL_HANDLE_EMAIL':'qa2@example.invalid',
            'VERIFYD_DASHBOARD_REVIEW_EMAIL':'owner@example.invalid',
            'VERIFYD_THERAPY_VALIDATOR_ENABLED':'1'},clear=True))
        self.confirm=Mock(return_value='receipt')
        self.send=Mock(return_value='receipt')
        self.enterContext(patch.dict(sys.modules,{
            'database':SimpleNamespace(get_db=None),
            'trust_voice_admin':SimpleNamespace(dashboard_review_email=lambda:'owner@example.invalid'),
            'nova_alerts':SimpleNamespace(_send=self.send),
            'therapy_approval_mail':SimpleNamespace(send_confirmation=self.confirm),
            'protected_handles':SimpleNamespace(SUPPORT='support@example.invalid')}))
        sys.modules.pop('admin_review_trials',None)
        self.api=importlib.import_module('admin_review_trials')
        self.db=Local()
        self.addCleanup(self.db.conn.close)
        self.api.schema(self.db)

    def counts(self):
        return tuple(self.db.conn.execute('SELECT count(*) FROM '+table).fetchone()[0]
            for table in ('verifyd_dashboard_trials','verifyd_dashboard_trial_mail'))

    def seed(self):
        self.api.seed(self.db,*self.api.addresses())

    def test_exactly_one_per_queue_and_restarts_do_not_reopen(self):
        self.seed()
        self.seed()
        self.assertEqual(self.counts(),(2,2))
        card,=self.api.card(self.db,'therapy')
        self.assertTrue(card['is_test'])
        self.assertEqual(card['test_email'],'qa1@example.invalid')
        self.assertEqual(self.api.record(self.db,'therapy','reviewer','approve',card['submitted_at']),'approved')
        self.assertEqual(self.api.card(self.db,'therapy'),[])
        with self.assertRaises(HTTPException):
            self.api.record(self.db,'therapy','reviewer','approve',card['submitted_at'])
        self.seed()
        self.assertEqual(self.counts(),(2,3))
        self.assertEqual(self.api.card(self.db,'therapy'),[])
        handle,=self.api.card(self.db,'handle')
        self.assertEqual(handle['email'],'qa2@example.invalid')
        self.assertTrue(handle['is_test'])
        self.assertEqual(self.api.record(self.db,'handle','owner','approve'),'approved')
        self.assertEqual(self.api.card(self.db,'handle'),[])
        self.assertEqual(self.counts(),(2,4))
        self.assertFalse(self.send.called)

    def test_unconfigured_or_conflicting_destinations_disabled(self):
        for field,value in [('VERIFYD_TRIAL_HANDLE_EMAIL','qa1@example.invalid'),
                ('VERIFYD_TRIAL_THERAPY_EMAIL',''),('VERIFYD_THERAPY_VALIDATOR_ENABLED','0')]:
            with patch.dict(os.environ,{field:value}):
                self.seed()
                self.assertFalse(self.api.card(self.db,'handle'))
                self.assertEqual(self.counts(),(0,0))

    def test_stale_or_unsupported_decision_leaves_both_pending(self):
        self.seed()
        for product,action in [('therapy','approve'),('handle','reserve'),('handle','notify')]:
            with self.assertRaises(HTTPException):
                self.api.record(self.db,product,'owner',action,'stale')
        self.assertEqual(self.counts(),(2,2))

    def test_mail_uses_only_test_recipient_and_no_activation(self):
        row=dict(product='therapy',event='decision',delivery_id='one',
                 recipient='qa1@example.invalid',status='approved')
        self.api._send_one(row)
        self.confirm.assert_called_once_with('qa1@example.invalid','admin-test/one',test=True)
        self.api._send_one(dict(row,product='handle',recipient='qa2@example.invalid'))
        address,subject,body,key=self.send.call_args.args
        self.assertEqual(address,'qa2@example.invalid')
        self.assertIn('TEST',subject)
        self.assertNotIn('https:',body)

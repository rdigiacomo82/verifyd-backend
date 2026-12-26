"""Exercise the deployed authorization and trial paths using local synthetic identities."""
import ast
import hashlib
import hmac
import os
import sqlite3
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, MagicMock, patch


class Denied(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def isolated_module():
    # Follow the existing transaction tests. Never import app boot code or store adapters.
    path = Path(__file__).resolve().parents[1] / 'trust_voice_therapy_lifetime.py'
    if not path.is_file():
        path = Path(__file__).resolve().with_name('trust_voice_therapy_lifetime.py')
    selected = {'_configured', '_test_ids', '_test_owner_digest', '_verified_owner',
                '_mode', '_verified_email', '_authorized_actor', '_trial_response', '_validated_purchase',
                'readiness', 'status', 'start', 'verify', '_status', '_owner_diagnostic',
                'startup_catalog_preflight'}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in selected]
    for node in nodes:
        node.decorator_list = []
    scope = dict(logging=Mock(), PACKAGE='local', PUBLISHER_ROOT='offline', _catalog_valid=Mock(return_value=True),
                 hashlib=hashlib, hmac=hmac, re=re, os=os, HTTPException=Denied,
                 Header=lambda x: None, Response=object, Claim=object,
                 PRODUCT='verifyd_therapy_lifetime', DAYS=90,
                 _flag=lambda name: os.getenv(name) == '1',
                 _credentials_configured=Mock(return_value=True),
                 _identity=Mock(), _schema=Mock(), get_db=MagicMock(),
                 _product_url=Mock(), _play_call=Mock(), _obfuscated_id=Mock(return_value='a'*64),
                 _token_hash=Mock(return_value='synthetic-digest'))
    exec(compile('from __future__ import annotations\n' + ast.unparse(ast.Module(nodes, [])),
                 str(path), 'exec'), scope)
    return scope


PREFIX = 'VERIFYD_THERAPY_LIFETIME_'
DIGEST = PREFIX + 'TEST_OWNER_SHA256'
ADDRESS = 'test-owner@example.invalid'
OWNER = hashlib.sha256(ADDRESS.encode()).hexdigest()


class OwnerGate(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {PREFIX+'ENABLED': '1', DIGEST: OWNER}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.m = isolated_module()
        self.actor = dict(id='one', status='active', email_verified=True, email_lower=ADDRESS)
        self.m['_identity'].return_value = self.actor
        self.cursor = self.m['get_db'].return_value.__enter__.return_value.cursor.return_value

    def denied(self, code, func, *args):
        with self.assertRaises(Denied) as e:
            self.m[func](*args)
        self.assertEqual(e.exception.code, code)

    def test_hash_alone_cannot_enable(self):
        os.environ.pop(PREFIX+'ENABLED')
        self.denied(503, '_authorized_actor', 'Bearer test')
        os.environ[PREFIX+'ENABLED'] = '1'
        self.m['_credentials_configured'].return_value = False
        self.assertEqual(self.m['_mode'](), 'closed')

    def test_blank_or_malformed_config_fails_closed(self):
        for value in ('', ' ', ADDRESS, '*', OWNER[:-1], 'z'*64, OWNER+','+OWNER):
            os.environ[DIGEST] = value
            self.assertEqual(self.m['_mode'](), 'closed')
            self.denied(503, '_authorized_actor', 'Bearer test')

    def test_no_unauthenticated_or_missing_identity(self):
        self.actor['id'] = ''
        self.denied(401, '_authorized_actor', 'Bearer test')
        self.m['_identity'].side_effect = Denied(401, 'revoked')
        self.denied(401, '_authorized_actor', None)

    def test_owner_only_from_verified_active_row(self):
        for key, value in [('email_lower', 'other@example.invalid'), ('email_lower', None),
                           ('email_verified', False), ('email_verified', 1),
                           ('email_verified', 'true'), ('status', None), ('status', 'disabled')]:
            self.m['_identity'].return_value = dict(self.actor, **{key: value})
            self.denied(403, 'status', 'Bearer test')
            self.denied(403, 'start', 'Bearer test')
            self.denied(403, 'verify', SimpleNamespace(purchase_token='no-call'), 'Bearer test')
        self.m['_schema'].assert_not_called()
        self.m['get_db'].assert_not_called()
        self.m['_play_call'].assert_not_called()

    def test_owner_session_resolved_once(self):
        self.actor['email_lower'] = '   ' + ADDRESS.upper() + '  '
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('one', 'tester'))
        self.m['_identity'].assert_called_once_with('Bearer test')

    def test_existing_ids_take_priority(self):
        os.environ[PREFIX+'TEST_IDS'] = ' two,three '
        self.denied(403, '_authorized_actor', 'Bearer test')
        self.actor.update(id='two', email_lower='other@example.invalid')
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('two', 'tester'))

    def test_public_migration_guard_and_no_public_owner_override(self):
        os.environ[PREFIX+'PUBLIC'] = '1'
        self.denied(503, '_authorized_actor', 'Bearer test')
        os.environ[PREFIX+'LEGACY_MIGRATION_READY'] = '1'
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('one', 'public'))

    def test_readiness_is_private(self):
        response = SimpleNamespace(headers={})
        self.assertEqual(self.m['readiness'](response), {'state': 'test_only'})
        self.assertEqual(response.headers, {'Cache-Control':'no-store'})
        self.m['_identity'].assert_not_called()
        self.m['get_db'].assert_not_called()

    def test_status_does_not_start_trial(self):
        self.cursor.fetchone.side_effect = [None, None]
        self.assertEqual(self.m['status']('Bearer test')['state'], 'not_started')
        self.assertFalse(any('INSERT' in call.args[0] for call in self.cursor.execute.call_args_list))

    def test_start_once_and_no_renewal_after_expiry(self):
        expiry = SimpleNamespace(isoformat=lambda: 'test-end')
        for active in (True, False):
            trial = {'active':active, 'expires':expiry}
            self.cursor.reset_mock()
            self.cursor.fetchone.side_effect = [None, None, None, trial, None, trial, None, trial]
            result = self.m['start']('Bearer test')
            self.assertEqual(result['state'], 'trial' if active else 'expired')
            self.assertEqual(self.m['start']('Bearer test'), result)
            inserts = [c for c in self.cursor.execute.call_args_list if 'INSERT' in c.args[0]]
            self.assertEqual(len(inserts), 1)
            self.assertEqual(inserts[0].args[1], ('one',))

    def test_legacy_privileges_unchanged(self):
        self.cursor.fetchone.return_value = {'exists':True}
        self.assertEqual(self.m['start']('Bearer test'), {'state':'permanent', 'legacy':True})
        self.assertFalse(any('INSERT' in c.args[0] for c in self.cursor.execute.call_args_list))

    def test_play_test_purchase_still_needs_correct_owner_and_product(self):
        order = {'purchaseState':0, 'consumptionState':0, 'purchaseType':0,
                 'productId':self.m['PRODUCT'], 'acknowledgementState':1,
                 'obfuscatedExternalAccountId':'a'*64}
        claim = SimpleNamespace(purchase_token='offline-payment-fixture')
        for key, value in [('obfuscatedExternalAccountId', 'b'*64),
                           ('productId', 'wrong'), ('purchaseState', 2)]:
            self.m['_play_call'].return_value = dict(order, **{key:value})
            self.denied(403, 'verify', claim, 'Bearer test')
        self.m['get_db'].assert_not_called()
        self.m['_play_call'].return_value = order
        self.cursor.fetchone.return_value = {'identity_id':'one'}
        self.assertEqual(self.m['verify'](claim, 'Bearer test'), {'state':'permanent'})
        self.cursor.fetchone.return_value = {'identity_id':'two'}
        self.denied(403, 'verify', claim, 'Bearer test')



    def ordinary_trial(self):
        self.actor.update(id='verified', email_lower='ordinary@example.invalid')
        os.environ[PREFIX+'TRIAL_SIGNUPS'] = '1'

    def test_trial_signup_explicit_and_reversible(self):
        self.ordinary_trial()
        self.assertEqual(self.m['_mode'](), 'trial_signups')
        self.cursor.fetchone.side_effect = [None, None]
        status = self.m['status']('Bearer test')
        self.assertEqual(status['state'], 'not_started')
        self.assertIs(status['can_start_trial'], True)
        self.assertIs(status['trial_only'], True)
        self.assertEqual(status['trial_days'], 90)
        self.assertNotIn('price', status)
        self.assertFalse(any('INSERT' in c.args[0] for c in self.cursor.execute.call_args_list))
        os.environ.pop(PREFIX+'TRIAL_SIGNUPS')
        self.denied(403, 'status', 'Bearer test')
        self.denied(403, 'start', 'Bearer test')

    def test_trial_mode_without_tester_is_not_a_public_purchase_gate(self):
        self.ordinary_trial()
        os.environ.pop(DIGEST)
        self.assertEqual(self.m['_mode'](), 'trial_signups')
        self.denied(403, 'verify', SimpleNamespace(purchase_token='offline'), 'Bearer test')
        self.m['_play_call'].assert_not_called()
        self.m['get_db'].assert_not_called()
        self.m['_credentials_configured'].return_value = False
        self.denied(503, 'start', 'Bearer test')

    def test_trial_only_requires_verified_active_identity(self):
        self.ordinary_trial()
        for key, value in [('status', 'disabled'), ('email_lower', ''), ('email_lower', 'invalid'),
                           ('email_verified', False), ('email_verified', 1), ('email_verified', 'true')]:
            self.m['_identity'].return_value = dict(self.actor, **{key:value})
            self.denied(403, 'status', 'Bearer test')
            self.denied(403, 'start', 'Bearer test')
        self.m['get_db'].assert_not_called()
        self.m['_identity'].side_effect = Denied(401, 'session rejected')
        self.denied(401, 'start', None)

    def test_trial_only_never_invokes_publisher_or_creates_second_trial(self):
        self.ordinary_trial()
        active = {'active':True, 'expires':SimpleNamespace(isoformat=lambda:'end')}
        self.cursor.fetchone.side_effect = [None,None,None,active,None,active,None,active]
        fresh = self.m['start']('Bearer test')
        self.assertEqual(fresh, dict(trial_only=True, can_start_trial=False, state='trial', expires_at='end'))
        self.assertEqual(self.m['start']('Bearer test'), fresh)
        inserts = [c for c in self.cursor.execute.call_args_list if 'INSERT' in c.args[0]]
        self.assertEqual(len(inserts),1)
        self.assertEqual(inserts[0].args[1], ('verified',))
        self.denied(403, 'verify', SimpleNamespace(purchase_token='offline'), 'Bearer test')
        self.m['_play_call'].assert_not_called()

    def test_trial_only_expired_hides_purchase_and_preserves_history(self):
        self.ordinary_trial()
        expired = {'active':False, 'expires':SimpleNamespace(isoformat=lambda:'end')}
        self.cursor.fetchone.side_effect = [None,expired] * 3
        for result in (self.m['status']('Bearer test'), self.m['start']('Bearer test')):
            self.assertEqual(result['state'], 'unavailable')
            self.assertIn('ended', result['notice'])
            self.assertIs(result['can_start_trial'], False)
            self.assertIs(result['trial_only'], True)
        self.assertFalse(any('INSERT' in c.args[0] for c in self.cursor.execute.call_args_list))

    def test_trial_only_keeps_prior_verified_paid_access(self):
        self.ordinary_trial()
        self.cursor.fetchone.return_value = {'exists':True}
        for result in (self.m['status']('Bearer test'), self.m['start']('Bearer test')):
            self.assertEqual(result['state'], 'permanent')
            self.assertIs(result['legacy'], True)
            self.assertIs(result['can_start_trial'], False)
        self.assertFalse(any('INSERT' in c.args[0] for c in self.cursor.execute.call_args_list))

    def test_trial_mode_tester_keeps_existing_checkout_checks(self):
        os.environ[PREFIX+'TRIAL_SIGNUPS'] = '1'
        self.cursor.fetchone.side_effect = [None, None]
        self.assertNotIn('trial_only', self.m['status']('Bearer test'))
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('one', 'tester'))
        os.environ[PREFIX+'TEST_IDS'] = 'other'
        self.denied(403, 'verify', SimpleNamespace(purchase_token='offline'), 'Bearer test')
        self.m['_play_call'].assert_not_called()

    def test_trial_opt_in_cannot_skip_legacy_migration(self):
        self.ordinary_trial()
        os.environ[PREFIX+'PUBLIC'] = '1'
        self.denied(503, 'status', 'Bearer test')
        self.denied(503, 'verify', SimpleNamespace(purchase_token='offline'), 'Bearer test')
        os.environ[PREFIX+'LEGACY_MIGRATION_READY'] = '1'
        self.assertEqual(self.m['_mode'](), 'public_configured')
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('verified','public'))
        expired = {'active':False, 'expires':SimpleNamespace(isoformat=lambda:'end')}
        self.cursor.fetchone.side_effect = [None,expired]
        result = self.m['status']('Bearer test')
        self.assertEqual(result['state'], 'expired')
        self.assertNotIn('trial_only', result)


class OwnerDiagnostic(unittest.TestCase):
    def setUp(self):
        flag = PREFIX+'TEST_HANDLE_SHA256'
        self.handle = hashlib.sha256(b'example_handle').hexdigest()
        env = patch.dict(os.environ, {
            PREFIX+'CATALOG_PREFLIGHT':'1', DIGEST:OWNER, flag:self.handle
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.m = isolated_module()
        self.log = self.m['logging'].getLogger.return_value
        self.cur = self.m['get_db'].return_value.__enter__.return_value.cursor.return_value
        self.cur.fetchone.return_value = {'matched':True}

    def test_disabled_or_public_never_queries(self):
        for key, val in [(PREFIX+'CATALOG_PREFLIGHT','0'), (PREFIX+'PUBLIC','1'),
                         (DIGEST,''), (PREFIX+'TEST_HANDLE_SHA256','missing')]:
            with patch.dict(os.environ, {key:val}):
                self.m['startup_catalog_preflight']()
        self.m['get_db'].assert_not_called()

    def test_boolean_only_lookup(self):
        self.m['startup_catalog_preflight']()
        query, params = self.cur.execute.call_args.args
        self.assertEqual(params, (OWNER, self.handle))
        self.assertIn('SELECT EXISTS', query)
        self.assertNotIn('SELECT *', query)
        self.log.warning.assert_any_call('THERAPY_LIFETIME_OWNER_PREFLIGHT MATCH=%s', 'true')
        for private in (ADDRESS, OWNER, self.handle, 'example_handle'):
            self.assertNotIn(private, str(self.log.mock_calls))
        # Exercise the actual SQL predicate offline with local equivalents for
        # PostgreSQL byte functions. No account data or network connection.
        conn = sqlite3.connect(':memory:')
        self.addCleanup(conn.close)
        conn.create_function('convert_to', 2, lambda v, enc: v.encode(enc))
        conn.create_function('sha256', 1, lambda v: hashlib.sha256(v).digest())
        conn.create_function('encode', 2, lambda v, enc: v.hex())
        conn.execute('CREATE TABLE verifyd_identities(status, email_verified, email_lower, handle_lower)')
        for status, verified, email, handle, expected in [
            ('active',1,ADDRESS,'example_handle',1),
            ('disabled',1,ADDRESS,'example_handle',0),
            ('active',0,ADDRESS,'example_handle',0),
            ('active',1,'other@example.invalid','example_handle',0),
            ('active',1,ADDRESS,'changed',0),
        ]:
            conn.execute('DELETE FROM verifyd_identities')
            conn.execute('INSERT INTO verifyd_identities VALUES(?,?,?,?)',(status,verified,email,handle))
            self.assertEqual(conn.execute(query.replace('%s','?'),params).fetchone(), (expected,))

    def test_mismatch_never_denies_verified_email(self):
        self.cur.fetchone.return_value = {'matched':False}
        self.m['startup_catalog_preflight']()
        self.log.warning.assert_any_call('THERAPY_LIFETIME_OWNER_PREFLIGHT MATCH=%s', 'false')
        os.environ[PREFIX+'ENABLED'] = '1'
        self.m['_identity'].return_value = dict(id='one', status='active',
                                               email_lower=ADDRESS, email_verified=True)
        self.assertEqual(self.m['_authorized_actor']('Bearer test'), ('one','tester'))

    def test_error_is_redacted_and_catalog_still_runs(self):
        self.cur.execute.side_effect = RuntimeError('private-'+OWNER)
        self.m['startup_catalog_preflight']()
        self.m['_play_call'].assert_called_once()
        self.log.warning.assert_any_call('THERAPY_LIFETIME_OWNER_PREFLIGHT RESULT=UNAVAILABLE')
        self.assertNotIn(OWNER, str(self.log.mock_calls))


if __name__ == '__main__':
    unittest.main()

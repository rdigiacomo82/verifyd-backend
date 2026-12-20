"""Run Safety binding checks against ephemeral rows without network access."""
import sqlite3
import sys
import unittest
from unittest.mock import patch, Mock
import trust_voice_safety_native_push as push


class Bindings(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
        CREATE TABLE verifyd_safety_native_devices(installation, transport, ciphertext, digest, identity_id, session_id);
        CREATE TABLE verifyd_voice_sessions(session_id, identity_id, revoked_at);
        CREATE TABLE verifyd_safety_student_native_devices(installation, transport, ciphertext, digest, identity_id, school_id, session_hash);
        INSERT INTO verifyd_safety_native_devices VALUES('phone','fcm','refreshed','token1','user','session');
        INSERT INTO verifyd_voice_sessions VALUES('session','user',NULL);
        INSERT INTO verifyd_voice_sessions VALUES('new','user',NULL);
        INSERT INTO verifyd_safety_student_native_devices VALUES('phone','fcm','refreshed','token1','user','school','restricted');
        """)
        self.db = db

        class Cursor:
            def execute(self, sql, args):
                self.row = db.execute(sql.replace('%s', '?'), args).fetchone()

            def fetchone(self):
                return self.row

        stub = patch.object(push, 'get_db')
        stub.start().return_value.__enter__.return_value.cursor.side_effect = Cursor
        self.addCleanup(stub.stop)
        self.device = dict(installation='phone', transport='fcm', ciphertext='original', digest='token1', session_id='session')

    def test_refresh_and_revocation(self):
        self.assertTrue(push._current_device(self.device, 'user'))
        for key, value in [('session_id','new'), ('digest','token2'), ('installation','other'), ('transport','apns-production')]:
            self.assertFalse(push._current_device({**self.device, key:value}, 'user'))
        self.assertFalse(push._current_device(self.device, 'other'))
        self.db.execute("UPDATE verifyd_voice_sessions SET revoked_at=1")
        self.assertFalse(push._current_device(self.device, 'user'))

    def test_student_scope(self):
        device = dict(self.device, session_hash='restricted')
        restricted = Mock()
        restricted._session_by_digest.return_value = dict(school_id='school', student_id='user')
        with patch.dict(sys.modules, trust_voice_school_student_device=restricted), patch.object(push,'student_enabled',return_value=True):
            self.assertTrue(push._current_device(device,'user','school'))
            self.assertFalse(push._current_device(device,'user','other'))
            self.assertFalse(push._current_device(dict(device,session_hash='changed'),'user','school'))
            self.assertFalse(push._current_device(dict(device,digest='changed'),'user','school'))
            restricted._session_by_digest.side_effect = ValueError()
            self.assertFalse(push._current_device(device,'user','school'))

    def test_android_first_and_apple_failure_isolated(self):
        import os
        import httpx
        from contextlib import ExitStack
        native, android = Mock(), Mock()
        native._token_cipher.return_value.decrypt.return_value = b'fake-token'
        native._provider_token.side_effect = RuntimeError()
        android._access_token.return_value = 'fake-access'
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, VERIFYD_SAFETY_FCM_PROJECT_ID='test'))
            stack.enter_context(patch.dict(sys.modules, trust_voice_native_calls=native, trust_voice_android_calls=android))
            stack.enter_context(patch.object(push, 'enabled', return_value=True))
            stack.enter_context(patch.object(push, '_current_device', return_value=True))
            cursor = stack.enter_context(patch.object(push, 'get_db')).return_value.__enter__.return_value.cursor.return_value
            cursor.fetchone.return_value = {'devices':True}
            cursor.fetchall.return_value = [dict(self.device, transport='apns-production'), self.device]
            post = stack.enter_context(patch.object(httpx,'Client')).return_value.__enter__.return_value.post
            def send(*args, **kwargs):
                native._provider_token.assert_not_called()
                config = kwargs['json']['message']['android']
                self.assertEqual(config['priority'], 'HIGH')
                self.assertEqual(config['data']['type'], 'urgent')
                self.assertEqual(config['restricted_package_name'], 'com.verifyd.safety')
                return httpx.Response(200)
            post.side_effect = send
            with self.assertLogs(push.log, level='INFO') as records:
                self.assertEqual(push.deliver('user','urgent','test',120), (2,1))
            self.assertIn('result=accepted', str(records.output))
            self.assertNotIn('fake-token', str(records.output))
            post.assert_called_once()

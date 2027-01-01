"""Run just the dashboard's actual route handlers against a disposable SQL fixture.

Avoid importing the application, which would start services or require secrets.
Only replace the database driver and its parameter marker.
"""
import ast
import hmac
import logging
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import Depends, FastAPI, Header, Query
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
TEST_EMAIL = 'sample@example.invalid'
ACTIONS = ('reset', 'delete', 'upgrade')


def load_functions(file, names, namespace):
    src = ast.parse((ROOT / file).read_text(encoding='utf-8'))
    src.body = [fn for fn in src.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    if {fn.name for fn in src.body} != names:
        raise AssertionError(f'Missing function in {file}')
    exec(compile(src, file, 'exec'), namespace)


class Cursor(sqlite3.Cursor):
    def execute(self, sql, args=()):
        return super().execute(sql.replace('%s', '?'), args)


class Connection(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=Cursor)


class AdminExistingUsers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        @contextmanager
        def get_db():
            with cls.conn:
                yield cls.conn

        def get_or_create_user(_):
            raise AssertionError('Dashboard actions must never create users')

        app = FastAPI()
        cls.key = 'fixture-only'
        env = {**globals(), 'app': app, 'get_db': get_db, 'get_or_create_user': get_or_create_user,
               '_ADMIN_KEY': cls.key, 'log': logging.getLogger(__name__)}
        load_functions('database.py', {'reset_period_uses', 'upgrade_user_plan'}, env)
        load_functions('main.py', {'_legacy_admin_credential', '_is_admin',
                                   'admin_reset_user', 'admin_delete_user', 'admin_upgrade_user'}, env)
        cls.env = env
        stub = patch.dict(sys.modules, {'database': SimpleNamespace(get_db=get_db)})
        stub.start()
        cls.addClassCleanup(stub.stop)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        type(self).conn = sqlite3.connect(':memory:', factory=Connection, check_same_thread=False)
        self.addCleanup(self.conn.close)
        self.conn.executescript("""
            CREATE TABLE users (email_lower TEXT UNIQUE, plan TEXT, total_uses INT,
                                period_uses INT, period_start TEXT, last_seen TEXT, paypal_sub_id TEXT);
            INSERT INTO users VALUES ('sample@example.invalid', 'free', 40, 8, 'old', 'old', 'sub-1');
            CREATE TABLE email_otp (email_lower TEXT);
            INSERT INTO email_otp VALUES ('sample@example.invalid'), ('missing@example.invalid');
        """)

    def request(self, action, email=TEST_EMAIL, plan='creator', authorized=True):
        return self.client.get('/admin-' + action + '-user/',
                               params={'email': email, 'plan': plan},
                               headers={'X-VeriFYD-Admin-Key': self.key} if authorized else {})

    def user(self):
        return self.conn.execute('SELECT plan, total_uses, period_uses, paypal_sub_id FROM users').fetchone()

    def test_stale_actions_neither_create_nor_delete_other_records(self):
        for action in ACTIONS:
            with self.subTest(action=action):
                result = self.request(action, 'missing@example.invalid')
                self.assertEqual(result.status_code, 404, result.text)
                self.assertIn('Refresh', result.json()['error'])
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM users').fetchone()[0], 1)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM email_otp').fetchone()[0], 2)
        self.assertEqual(self.user(), ('free', 40, 8, 'sub-1'))

    def test_delete_then_retry_and_stale_upgrade(self):
        result = self.request('delete', ' SAMPLE@example.invalid ')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['rows_affected'], 1)
        self.assertEqual(self.conn.execute('SELECT * FROM email_otp').fetchall(), [('missing@example.invalid',)])
        for action in ACTIONS:
            self.assertEqual(self.request(action).status_code, 404)
        self.assertIsNone(self.user())

    def test_reset_affects_period_only(self):
        self.assertEqual(self.request('reset', TEST_EMAIL.upper()).json()['status'], 'reset')
        self.assertEqual(self.user(), ('free', 40, 0, 'sub-1'))

    def test_upgrade_preserves_existing_subscription(self):
        for plan in ['creator', 'pro', 'enterprise', 'free']:
            response = self.request('upgrade', TEST_EMAIL.upper(), plan)
            self.assertEqual(response.json()['status'], 'upgraded')
            self.assertEqual(self.user(), (plan, 40, 0, 'sub-1'))

    def test_shared_plan_helper_still_records_billing_reference(self):
        self.env['upgrade_user_plan'](TEST_EMAIL, 'pro', paypal_sub_id='sub-2')
        self.assertEqual(self.user(), ('pro', 40, 0, 'sub-2'))

    def test_reject_unauthorized_or_invalid_input(self):
        for action in ACTIONS:
            self.assertEqual(self.request(action, authorized=False).status_code, 401)
            self.assertEqual(self.request(action, '').status_code, 400)
        self.assertEqual(self.request('upgrade', plan='unknown').status_code, 400)
        self.assertEqual(self.user(), ('free', 40, 8, 'sub-1'))


if __name__ == '__main__':
    unittest.main()

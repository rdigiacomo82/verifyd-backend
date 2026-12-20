"""Exercise the production capacity predicate with disposable local rows."""
import ast
import sqlite3
import unittest
import logging
from pathlib import Path
from fastapi import HTTPException

source = (Path(__file__).resolve().parents[1] / "trust_voice_android_calls.py").read_text()
tree = ast.parse(source)
tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == '_check_android_capacity']
scope = dict(HTTPException=HTTPException, log=logging.getLogger(__name__))
exec(compile(tree, '<capacity>', 'exec'), scope)
check = scope['_check_android_capacity']


class Capacity(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("hashtext",1,lambda x:1)
        self.db.create_function("pg_advisory_xact_lock",1,lambda x:1)
        self.db.executescript("""
        CREATE TABLE verifyd_voice_sessions(session_id, identity_id, revoked_at);
        CREATE TABLE verifyd_android_call_devices(installation_id, identity_id, session_id, disabled_at, fcm_token_invalidated_at);
        INSERT INTO verifyd_voice_sessions VALUES('s','a',NULL);
        """)
        for i in range(8):
            self.db.execute("INSERT INTO verifyd_android_call_devices VALUES(?,'a','s',NULL,?)",
                            (str(i), 1 if i < 6 else None))

    def execute(self, sql, args):
        self.row = self.db.execute(sql.replace('%s','?'), args).fetchone()

    def fetchone(self):
        return self.row

    def test_six_invalid_two_routable(self):
        check(self, 'a', 'new')

    def test_eight_live_devices(self):
        self.db.execute("UPDATE verifyd_android_call_devices SET fcm_token_invalidated_at=NULL")
        with self.assertRaises(HTTPException) as exc:
            check(self, 'a', 'new')
        self.assertEqual(exc.exception.status_code, 409)
        check(self, 'a', '7')
        check(self, 'other', 'new')

    def test_no_reactivation_over_cap(self):
        self.db.execute("UPDATE verifyd_android_call_devices SET fcm_token_invalidated_at=NULL")
        self.db.execute("INSERT INTO verifyd_android_call_devices VALUES('old','a','s',NULL,1)")
        with self.assertRaises(HTTPException):
            check(self, 'a', 'old')
        self.db.execute("UPDATE verifyd_android_call_devices SET disabled_at=1 WHERE installation_id='4'")
        check(self, 'a', 'old')

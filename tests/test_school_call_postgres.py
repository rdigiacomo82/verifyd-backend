import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch
from uuid import uuid4
from fastapi import BackgroundTasks, HTTPException
from trust_voice_school_call_invites import CallRequest, invite, respond, status

@unittest.skipUnless(os.getenv("SCHOOL_CALL_TEST_DATABASE"),"requires disposable school-call Postgres database")
class InviteTransactions(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2.extras import register_uuid
        register_uuid()
        from psycopg2.extras import RealDictCursor
        @contextmanager
        def db():
            con=psycopg2.connect(os.environ["SCHOOL_CALL_TEST_DATABASE"],cursor_factory=RealDictCursor)
            try:
                with con: yield con
            finally:
                con.close()
        self.db=db
        self.enterContext(patch.dict("sys.modules",{"database":Mock(get_db=db)}))
        self.enterContext(patch("trust_voice_school_call_invites.check_participants"))
        self.school="test-"+uuid4().hex
        self.tasks=BackgroundTasks()
        self.body=CallRequest(request_id=uuid4(),media="audio",recipient_id="guardian")
    def test_retries_dispatch_once_and_only_recipient_can_accept(self):
        call=invite(self.school,self.body,self.tasks,"child")
        second=invite(self.school,self.body,self.tasks,"child")
        self.assertEqual(call["id"],second["id"])
        self.assertEqual(len(self.tasks.tasks),1)
        with self.assertRaises(HTTPException):
            respond(self.school,call["id"],"accept",self.tasks,"child")
        with self.assertRaises(HTTPException):
            status("different-school",call["id"],"guardian")
        self.assertEqual(respond(self.school,call["id"],"accept",self.tasks,"guardian")["state"],"accepted")
        self.assertEqual(status(self.school,call["id"],"child")["state"],"accepted")
    def test_expired_call_never_answers(self):
        call=invite(self.school,self.body,self.tasks,"child")
        with self.db() as con:
            con.cursor().execute("UPDATE verifyd_school_call_invites SET expires_at=now()-interval '2 seconds' WHERE id=%s",(str(call["id"]),))
        with self.assertRaises(HTTPException) as ctx:
            respond(self.school,call["id"],"accept",self.tasks,"guardian")
        self.assertEqual(ctx.exception.status_code,409)

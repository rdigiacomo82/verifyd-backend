"""Disposable PostgreSQL storage and exact conference roster tests.
Auth, notification and media provider are stubbed: no real school or delivery.
"""
import json
import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock,patch
from uuid import UUID,uuid4
from fastapi import HTTPException
import trust_voice_school_call_groups as g

@unittest.skipUnless(os.getenv("SCHOOL_CALL_TEST_DATABASE"),"requires disposable school-call PostgreSQL")
class NetworkGroupsStorage(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor,register_uuid
        register_uuid()
        dsn=os.environ["SCHOOL_CALL_TEST_DATABASE"]
        self.namespace="network_groups_"+uuid4().hex
        with psycopg2.connect(dsn) as con:
            con.cursor().execute("CREATE SCHEMA "+self.namespace)
        self.addCleanup(self.drop_schema,dsn)
        @contextmanager
        def db():
            con=psycopg2.connect(dsn,cursor_factory=RealDictCursor,options="-c search_path="+self.namespace)
            try:
                with con:yield con
            finally:con.close()
        self.db=db
        with db() as con:
            con.cursor().execute("""CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY);
              CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY);
              INSERT INTO verifyd_safety_training_schools VALUES('school'),('other');
              INSERT INTO verifyd_identities VALUES('p'),('a'),('b'),('student');
              CREATE TABLE verifyd_safety_test_live_media(school_id TEXT,session_id UUID PRIMARY KEY,creator_id TEXT,client_id UUID,
                  mode TEXT,written_instruction TEXT,expires_at TIMESTAMPTZ,closed_at TIMESTAMPTZ,network_group_id UUID);
              CREATE TABLE verifyd_safety_test_live_media_members(school_id TEXT,session_id UUID,identity_id TEXT);""")
        self.people={"p":"principal","a":"admin","b":"backup"}
        def auth(cur,school,identity,write=False):
            if school!="school" or identity not in self.people or write and identity!="p":
                raise HTTPException(403)
            return identity=="p"
        def check(cur,school,first,second,room):
            auth(cur,school,first);auth(cur,school,second)
            if first==second:raise HTTPException(403)
        self.audit=Mock()
        self.record_grant=Mock()
        self.enterContext(patch.dict("sys.modules",{
            "database":Mock(get_db=db),"trust_voice_school_safety_training":Mock(_audit=self.audit),
            "trust_voice_group_video":Mock(_configured=Mock(return_value=True)),
            "trust_voice_school_test_live_media":Mock(
                pilot_enabled=Mock(return_value=True),prepare=Mock(return_value="p"),
                session_ref=Mock(return_value="persistent"),record_grant=self.record_grant,
                public=lambda row,caller:{"session_id":str(row["session_id"]), "network_group_id":str(row["network_group_id"])})}))
        self.enterContext(patch.object(g,"authorize",side_effect=auth))
        self.enterContext(patch.object(g,"candidates",side_effect=lambda cur,school:dict(self.people)))
        self.enterContext(patch.object(g,"check_participants",side_effect=check))
        self.enterContext(patch.object(g,"naming",return_value="VFTST"))

    def drop_schema(self,dsn):
        import psycopg2
        with psycopg2.connect(dsn) as con:con.cursor().execute("DROP SCHEMA IF EXISTS "+self.namespace+" CASCADE")

    def decode(self,r):return json.loads(r.body)

    def create(self,kind="group",members=None,caller="p"):
        body=g.Create(request_id=uuid4(),kind=kind,label="Leadership" if kind=="group" else "",member_handles=members or ["admin"])
        first=self.decode(g.create_group("school",body,caller))["group"]
        second=self.decode(g.create_group("school",body,caller))["group"]
        self.assertEqual(first["group_id"],second["group_id"])
        return UUID(first["group_id"])

    def test_direct_group_storage_idempotency_and_privacy(self):
        gid=self.create("direct")
        self.assertEqual(gid,self.create("direct",["principal"],"a"))
        body=g.Message(request_id=uuid4(),body="Synthetic test text")
        first=self.decode(g.send("school",gid,body,"p"))
        second=self.decode(g.send("school",gid,body,"p"))
        self.assertEqual(first["message"]["message_id"],second["message"]["message_id"])
        self.assertFalse(first["notification_sent"])
        with self.assertRaises(HTTPException) as err:
            g.send("school",gid,body.model_copy(update={"body":"different"}),"p")
        self.assertEqual(err.exception.status_code,409)
        mail=g.Message(request_id=uuid4(),kind="mail",subject="Synthetic",body="Private school mail")
        self.assertFalse(self.decode(g.send("school",gid,mail,"a"))["external_email_sent"])
        self.assertEqual(len(self.decode(g.messages("school",gid,"text","a"))["messages"]),1)
        self.assertEqual(self.decode(g.messages("school",gid,"mail","p"))["messages"][0]["subject"],"Synthetic")
        for school,actor in [("other","p"),("school","b"),("school","student")]:
            with self.assertRaises(HTTPException):g.messages(school,gid,"text",actor)
        self.people.pop("a")
        with self.assertRaises(HTTPException):g.messages("school",gid,"text","p")
        self.assertTrue(self.decode(g.archive("school",gid,"p"))["archived"])

    def test_official_group_exact_conference_scope_archive_and_retry(self):
        gid=self.create()
        self.assertEqual(self.decode(g.list_groups("school","b"))["groups"],[])
        with self.assertRaises(HTTPException):self.create("group",["principal"],"a")
        with self.assertRaises(HTTPException):self.create("group",["student"])
        body=g.Conference(request_id=uuid4())
        first=self.decode(g.conference("school",gid,body,"synthetic"))
        second=self.decode(g.conference("school",gid,body,"synthetic"))
        self.assertTrue(first["created"]);self.assertFalse(second["created"])
        self.assertEqual(first["session"]["session_id"],second["session"]["session_id"])
        self.record_grant.assert_called_once()
        with self.db() as con:
            cur=con.cursor()
            cur.execute("SELECT identity_id FROM verifyd_safety_test_live_media_members WHERE session_id=%s",(first["session"]["session_id"],))
            members={r["identity_id"] for r in cur.fetchall()}
            self.assertEqual(members,{"p","a"})
            self.assertTrue(g.conference_valid(cur,"school",gid,"p",members))
            self.assertFalse(g.conference_valid(cur,"school",gid,"p",members|{"b"}))
        g.archive("school",gid,"p")
        with self.db() as con:
            self.assertFalse(g.conference_valid(con.cursor(),"school",gid,"p",members))
        with self.assertRaises(HTTPException):g.conference("school",gid,body,"synthetic")

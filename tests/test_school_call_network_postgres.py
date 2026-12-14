"""Disposable PostgreSQL integration of school-local destination storage and routing."""
import json
import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch
from uuid import uuid4
from fastapi import HTTPException, BackgroundTasks
from trust_voice_school_call_invites import CallRequest, invite
import trust_voice_school_call_network as n

@unittest.skipUnless(os.getenv("SCHOOL_CALL_TEST_DATABASE"),"requires disposable school-call PostgreSQL")
class NetworkStorage(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor, register_uuid
        register_uuid()
        dsn=os.environ["SCHOOL_CALL_TEST_DATABASE"]
        self.namespace="network_"+uuid4().hex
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
            cur=con.cursor()
            cur.execute("""CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY,school_name TEXT);
                CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,handle TEXT);
                CREATE TABLE verifyd_safety_managed_roster_settings(school_id TEXT PRIMARY KEY,school_code TEXT);
                INSERT INTO verifyd_safety_training_schools VALUES ('synthetic','Test School'),('other','Test School');
                INSERT INTO verifyd_identities VALUES ('p','principal'),('a','approved'),('b','backup'),('s','student');
                INSERT INTO verifyd_safety_managed_roster_settings VALUES ('synthetic','VFTST'),('other','OTHER');""")
        self.people={"p":"principal","a":"approved","b":"backup"}
        self.audit=Mock()
        self.enterContext(patch.dict("sys.modules",{"database":Mock(get_db=db),
            "trust_voice_school_safety_training":Mock(_audit=self.audit)}))
        self.enterContext(patch.dict(os.environ,{"VERIFYD_SAFETY_SCHOOL_NETWORK_ENABLED":"1",
            "VERIFYD_SAFETY_SCHOOL_NETWORK_SCHOOL_IDS":"synthetic"}))
        self.enterContext(patch.object(n,"authorized_call_role",side_effect=lambda cur,s,i:("admin",i=="p") if i in self.people else ("student",False)))
        self.enterContext(patch.object(n,"candidates",side_effect=lambda cur,s:dict(self.people)))
        self.enterContext(patch.object(n,"check_participants"))
        self.enterContext(patch("trust_voice_school_call_invites.check_participants"))

    def drop_schema(self,dsn):
        import psycopg2
        with psycopg2.connect(dsn) as con:
            con.cursor().execute("DROP SCHEMA IF EXISTS "+self.namespace+" CASCADE")

    def update(self,key,revision,assignee=None,enabled=True,caller="p"):
        return json.loads(n.update_destination("synthetic",key,
            n.DestinationUpdate(expected_revision=revision,assignee_handle=assignee,enabled=enabled),caller).body)

    def test_role_reassignment_retains_alias_and_does_not_duplicate_invitation(self):
        initial=self.update("office",0,"approved")
        role=next(d for d in initial["destinations"] if d["key"]=="office")
        self.assertEqual(role["handle"],"@VFTST_Office")
        tasks=BackgroundTasks()
        body=CallRequest(request_id=uuid4(),recipient_id="network:office",media="audio")
        first=invite("synthetic",body,tasks,"p")
        self.assertEqual(first["id"],invite("synthetic",body,tasks,"p")["id"])
        self.assertEqual(len(tasks.tasks),1)
        second=self.update("office",1,"backup")
        self.assertEqual(next(d for d in second["destinations"] if d["key"]=="office")["handle"],role["handle"])
        with self.assertRaises(HTTPException) as err:
            invite("synthetic",body,tasks,"p")
        self.assertEqual(err.exception.status_code,409)
        self.assertEqual(len(tasks.tasks),1)
        next_call=invite("synthetic",CallRequest(request_id=uuid4(),recipient_id="network:office",media="audio"),tasks,"p")
        with self.db() as con:
            cur=con.cursor()
            cur.execute("SELECT recipient FROM verifyd_school_call_invites WHERE id=%s",(str(next_call["id"]),))
            self.assertEqual(cur.fetchone()["recipient"],"b")
        self.update("office",2,enabled=False)
        with self.assertRaises(HTTPException):
            invite("synthetic",CallRequest(request_id=uuid4(),recipient_id="network:office",media="audio"),tasks,"p")

    def test_scope_station_inventory_and_revision(self):
        with self.assertRaises(HTTPException):
            self.update("office",0,"student")
        with self.assertRaises(HTTPException):
            self.update("office",0,"approved",caller="a")
        with self.assertRaises(HTTPException):
            n.get_network("other","p")
        data=self.update("room_101",0)
        station=next(d for d in data["destinations"] if d["kind"]=="classroom")
        self.assertEqual(station["handle"],"@VFTST_Room101")
        self.assertFalse(station["device_enrolled"])
        with self.assertRaises(HTTPException):
            self.update("room_101",0)
        with self.assertRaises(HTTPException):
            self.update("room_101",1,"approved")
        self.assertFalse(next(d for d in self.update("room_101",1,enabled=False)["destinations"] if d["key"]=="room_101")["enabled"])

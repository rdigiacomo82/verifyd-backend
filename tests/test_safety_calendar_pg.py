"""Opt-in disposable, loopback-only PostgreSQL integration test.
Run this file directly. No production env credentials and no provider calls.
"""
import ast
import contextlib
from datetime import datetime,timedelta,timezone
import os
from pathlib import Path
import sys
import types
import unittest
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi import HTTPException, FastAPI
from fastapi.testclient import TestClient
import psycopg2
from psycopg2.extras import RealDictCursor

if __name__ != "__main__":
    raise unittest.SkipTest("Run standalone with a dedicated loopback database")

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PORT=int(os.environ.get("CALENDAR_TEST_PORT","55492"))
SCHEMA="calendar_test_"+uuid.uuid4().hex
# Refuse external DSNs. Only the isolated instance's loopback port is accepted.
def connection():
    return psycopg2.connect(host="127.0.0.1",port=PORT,dbname="postgres",user=os.environ.get("CALENDAR_TEST_USER","agent"),connect_timeout=3,cursor_factory=RealDictCursor)

@contextlib.contextmanager
def db():
    c=connection()
    try:
        c.cursor().execute("SET search_path TO "+SCHEMA)
        yield c
        c.commit()
    except BaseException:
        c.rollback()
        raise
    finally:
        c.close()

def stub(name,**entries):
    m=types.ModuleType(name)
    m.__dict__.update(entries)
    sys.modules[name]=m
    return m
stub("database",get_db=db)
def who(auth):
    if not auth or not auth.startswith("Bearer "): raise HTTPException(401)
    uid=auth[7:]
    with db() as c:
        cur=c.cursor()
        cur.execute("SELECT * FROM verifyd_identities WHERE id=%s",(uid,))
        row=cur.fetchone()
    if not row: raise HTTPException(401)
    return row
stub("trust_voice_school_safety_training",_actor=who,_audit=lambda *a:None)
stub("trust_voice_school_communications",_BLOCKED=("911","emergency alert","active shooter","evacuate now","lockdown now"))
# Reuse the production role predicate and authorization function from source.
b=stub("trust_voice_school_broadcasts",POLICY_VERSION="test-v1",_school_accepted=lambda cur,school:school in {"one","two"},
       schema=lambda:None, gate=lambda cur,school:school in {"one","two"},
       fail=lambda code,reason: (_ for _ in ()).throw(HTTPException(code,detail={"error":reason})))
source=ast.parse((ROOT/"trust_voice_school_broadcasts.py").read_text())
for node in source.body:
    if (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="ROLE_SQL" for t in node.targets)) or (isinstance(node,ast.FunctionDef) and node.name=="role"):
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<production school role>","exec"),b.__dict__)
stub("trust_voice_school_student_device",_session=lambda session:{"school_id":"one","student_id":"student"} if session=="student-fixture" else (_ for _ in ()).throw(HTTPException(401)))
pushes=[]
def push(uid,**kw):
    pushes.append((uid,kw))
    return {"sent":1}
stub("trust_voice_push",notify_identity_push=push)
os.environ.update(VERIFYD_SAFETY_CALENDAR_ENABLED="1", VERIFYD_SAFETY_CALENDAR_PUSH_ENABLED="1")
import verifyd_safety_calendar as cal
from safety_notification_policy import notice_class,native_payloads
app=FastAPI(); app.include_router(cal.router)
client=TestClient(app)

def headers(uid):return {"Authorization":"Bearer "+uid}
def when(minutes=10):return (datetime.now(timezone.utc)+timedelta(minutes=minutes)).isoformat()
P="/trust-voice/calendar"

class CalendarPG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with connection() as c:
            c.cursor().execute("CREATE SCHEMA "+SCHEMA)
        with db() as c:
            cur=c.cursor();cur.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,status TEXT,email_verified BOOLEAN);
            CREATE TABLE verifyd_voice_sessions(session_id TEXT PRIMARY KEY,identity_id TEXT NOT NULL,revoked_at TEXT);
            CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT,response_accepted_at TIMESTAMPTZ,staff_accepted_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_school_admin_delegations(school_id TEXT,identity_id TEXT,accepted_at TIMESTAMPTZ,revoked_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_training_signoffs(school_id TEXT,actor_id TEXT,subject_id TEXT,kind TEXT,policy_version TEXT,revoked_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_training_guardians(school_id TEXT,guardian_id TEXT,child_id TEXT)""")
            for uid in ["admin","backup","staff","response","guardian","student","outside","pending"]:
                cur.execute("INSERT INTO verifyd_identities VALUES(%s,%s,TRUE)",(uid,"supervised_child" if uid=="student" else "active"))
                cur.execute("INSERT INTO verifyd_voice_sessions VALUES(%s,%s,NULL)",("fixture_"+uid,uid))
            for school,uid,role,response,staff in [("one","admin","principal",None,None),("one","backup","responder",None,None),("one","staff","responder",None,cal.now()),("one","response","responder",cal.now(),None),("one","pending","responder",None,None),("one","student","student",None,None),("one","guardian","guardian",None,None),("two","outside","principal",None,None)]:
                cur.execute("INSERT INTO verifyd_safety_training_members VALUES(%s,%s,%s,%s,%s)",(school,uid,role,response,staff))
            cur.execute("INSERT INTO verifyd_safety_school_admin_delegations VALUES('one','backup',NOW(),NULL)")
            cur.execute("""INSERT INTO verifyd_safety_training_guardians VALUES('one','guardian','student');
                INSERT INTO verifyd_safety_training_signoffs VALUES('one','guardian','student','guardian','test-v1',NULL),('one','student','student','student','test-v1',NULL)""")
        cal.schema()

    @classmethod
    def tearDownClass(cls):
        with connection() as c:
            c.cursor().execute("DROP SCHEMA "+SCHEMA+" CASCADE")

    def due(self,jid,delay=1):
        with db() as c:
            c.cursor().execute("UPDATE verifyd_safety_calendar_jobs SET run_at=NOW()-(%s*INTERVAL '1 minute'),start_at=NOW()-(%s*INTERVAL '1 minute') WHERE job_id=%s",(delay,delay,jid))

    def state(self,jid):
        with db() as c:
            return cal._job_view(c.cursor(),jid)

    def inbox(self,uid,product="safety"):
        return client.get(P+"/"+product+"/notices",headers=headers(uid)).json()["notices"]

    def school(self,audience,kind="school_notice",uid="admin",school="one"):
        return client.post(P+"/safety/schools/"+school+"/events",headers=headers(uid),json={"request_id":str(uuid.uuid4()),"kind":kind,"audience":audience,"title":"Fixture","body":"Fictional school notice","start_at":when(),"confirmed":True})

    def test_exact_school_audiences(self):
        for audience,expected in [("students",{"student"}),("students_guardians",{"student","guardian"}),("guardians",{"guardian"}),("staff",{"staff","response"}),("administrators",{"admin","backup"}),("everyone",{"student","guardian","staff","response","admin","backup"})]:
            r=self.school(audience);self.assertEqual(r.status_code,200,r.text);jid=r.json()["job_id"]
            with db() as c:
                cur=c.cursor();cur.execute("SELECT recipient_id FROM verifyd_safety_calendar_targets WHERE job_id=%s",(jid,))
                self.assertEqual({x["recipient_id"] for x in cur.fetchall()},expected)
            self.due(jid);cal._dispatch_due(["school_notice"])
            self.assertEqual(self.state(jid)["notice_count"],len(expected))
        self.assertEqual(self.school("students",uid="staff").status_code,403)
        self.assertEqual(self.school("students",uid="outside").status_code,403)
        self.assertEqual(client.get(P+"/safety/schools/one/events",headers=headers("outside")).status_code,403)
        self.assertEqual(len(self.inbox("outside","safety")),0)
        self.assertEqual(len(self.inbox("pending","safety")),0)
        student=client.get(P+"/safety/notices",headers={"X-VeriFYD-Safety-Session":"student-fixture"})
        self.assertEqual(student.status_code,200,student.text)
        self.assertEqual(len(student.json()["notices"]),3)

    def test_school_revoke_and_no_late_test(self):
        r=self.school("students_guardians","school_test")
        self.assertEqual(r.status_code,200,r.text);jid=r.json()["job_id"]
        with db() as c:c.cursor().execute("UPDATE verifyd_safety_training_signoffs SET revoked_at=NOW() WHERE kind='guardian'")
        self.due(jid);cal._dispatch_due(["school_test"])
        self.assertEqual(self.state(jid)["state"],"blocked")
        with db() as c:c.cursor().execute("UPDATE verifyd_safety_training_signoffs SET revoked_at=NULL WHERE kind='guardian'")
        r=self.school("students","school_test");jid=r.json()["job_id"]
        self.due(jid,delay=20);cal._dispatch_due(["school_test"])
        self.assertEqual(self.state(jid)["state"],"expired")
        r=self.school("students","school_test");jid=r.json()["job_id"]
        self.due(jid);cal._dispatch_due(["school_test"])
        while cal._push_one(["school_test"]):pass
        self.assertEqual(self.state(jid)["provider_accepted"],1)
        uid,kw=pushes[-1]; self.assertEqual(uid,"student");self.assertEqual(kw["student_school_id"],"one");self.assertIn("TEST",kw["title"])
        cat=notice_class(kw["notification_type"],kw["data"]);self.assertEqual(cat,"scheduled_test")
        apns,android=native_payloads(cat,kw["tag"],600,999999)
        self.assertEqual(android["priority"],"NORMAL");self.assertEqual(apns["aps"]["interruption-level"],"active")
        self.assertIn("TEST",apns["aps"]["alert"]["title"]);self.assertIn("TEST",android["notification"]["title"])


    def test_z_calendar_edit_cancel_retry_and_isolation(self):
        url=P+"/safety/schools/one/events"
        h=headers("admin")
        payload={"request_id":str(uuid.uuid4()), "kind":"school_test", "title":"Practice", "body":"Routine test only", "audience":"students", "confirmed":True, "start_at":when()}
        for change in ({"start_at":"2035-01-01T12:00"},{"title":"911"},{"confirmed":False},{"body":"  "}):
            self.assertEqual(client.post(url,headers=h,json={**payload,**change}).status_code,422)
        r=client.post(url,headers=h,json=payload)
        self.assertEqual(r.status_code,200,r.text)
        job=r.json()
        self.assertTrue(job["title"].startswith("TEST"))
        self.assertEqual(client.post(url,headers=h,json=payload).json(),job)
        self.assertEqual(client.post(url,headers=h,json={**payload,"title":"Changed"}).status_code,409)
        path=url+"/"+job["job_id"]
        local_time=(cal.now()+timedelta(hours=2)).astimezone(timezone(timedelta(hours=-5)))
        edit={**payload,"revision":job["revision"],"start_at":local_time.isoformat(),"audience":"guardians"}
        self.assertEqual(client.put(path,headers=headers("staff"),json=edit).status_code,403)
        self.assertEqual(client.put(path.replace("/one/","/two/"),headers=headers("outside"),json=edit).status_code,409)
        result=client.put(path,headers=h,json=edit)
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(datetime.fromisoformat(result.json()["start_at"].replace("Z","+00:00")),local_time)
        self.assertEqual(client.put(path,headers=h,json=edit).status_code,409)
        self.assertEqual(client.delete(path+"?revision=1",headers=h).status_code,409)
        self.assertEqual(client.delete(path+"?revision=2",headers=h).status_code,200)
        self.due(job["job_id"])
        cal._dispatch_due(["school_test"])
        self.assertEqual(self.state(job["job_id"])["notice_count"],0)
        self.assertEqual(client.put(path,headers=h,json=edit).status_code,409)
        self.assertEqual(client.get(url,headers=h).status_code,200)
        with patch.dict(os.environ,{"VERIFYD_SAFETY_CALENDAR_ENABLED":"0"}):
            self.assertEqual(client.get(url,headers=h).status_code,404)

    def test_z_duplicate_worker_no_unconfirmed_push(self):
        jid=self.school("administrators").json()["job_id"]
        self.due(jid)
        with patch.dict(os.environ,{"VERIFYD_SAFETY_CALENDAR_PUSH_ENABLED":"0"}):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _: cal.tick(),range(4)))
        self.assertEqual(self.state(jid)["notice_count"],2)
        n=next(n for n in self.inbox("admin") if n["job_id"]==jid)
        self.assertEqual(n["push_state"],"unavailable")
        url=P+"/safety/notices/"+n["notice_id"]+"/read"
        self.assertEqual(client.post(url,headers=headers("outside")).status_code,404)
        self.assertEqual(client.post(url,headers=headers("admin")).status_code,200)
        self.assertEqual(client.post(url,headers=headers("admin")).status_code,200)
        self.assertEqual(self.state(jid)["read_count"],1)


if __name__=="__main__":
    unittest.main()

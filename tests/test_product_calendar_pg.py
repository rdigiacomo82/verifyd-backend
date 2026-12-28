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
blocked=set()
stub("trust_voice_messages",_identity_from_bearer=who)
stub("trust_voice_permissions",ensure_trust_circle_schema=lambda:None)
stub("trust_voice_blocking",identities_blocked=lambda a,b:(a,b) in blocked)
professionals={"therapist"}
stub("trust_voice_therapy_professionals",professional_status=lambda x:"approved" if x in professionals else "revoked")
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
os.environ.update(VERIFYD_THERAPY_CALENDAR_ENABLED="1",VERIFYD_SAFETY_CALENDAR_ENABLED="1",VERIFYD_CIRCLE_THERAPY_PRACTICE_ENABLED="1")
import trust_voice_therapy_practice as practice
import verifyd_product_calendars as cal
from safety_notification_policy import notice_class,native_payloads
from cryptography.fernet import Fernet
fixture_cipher=Fernet(Fernet.generate_key())
def native_auth(auth,require_pilot=False):
    row=who(auth);uid=row["id"]
    return row, {"purpose":"trust_voice_session","session_id":"fixture_"+uid}
stub("trust_voice_native_calls",_auth=native_auth,_token_cipher=lambda:fixture_cipher)
import trust_voice_therapy_calendar_native as native

app=FastAPI(); app.include_router(cal.router);app.include_router(practice.router);app.include_router(native.router,prefix="/trust-voice")
client=TestClient(app)

def headers(uid):return {"Authorization":"Bearer "+uid}
def when(minutes=10):return (datetime.now(timezone.utc)+timedelta(minutes=minutes)).isoformat()
P="/trust-voice/calendar"
T="/trust-voice/therapy-practice"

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
            for uid in ["therapist","patient","other","admin","backup","staff","response","guardian","student","outside","pending"]:
                cur.execute("INSERT INTO verifyd_identities VALUES(%s,%s,TRUE)",(uid,"supervised_child" if uid=="student" else "active"))
                cur.execute("INSERT INTO verifyd_voice_sessions VALUES(%s,%s,NULL)",("fixture_"+uid,uid))
            for school,uid,role,response,staff in [("one","admin","principal",None,None),("one","backup","responder",None,None),("one","staff","responder",None,cal.now()),("one","response","responder",cal.now(),None),("one","pending","responder",None,None),("one","student","student",None,None),("one","guardian","guardian",None,None),("two","outside","principal",None,None)]:
                cur.execute("INSERT INTO verifyd_safety_training_members VALUES(%s,%s,%s,%s,%s)",(school,uid,role,response,staff))
            cur.execute("INSERT INTO verifyd_safety_school_admin_delegations VALUES('one','backup',NOW(),NULL)")
            cur.execute("""INSERT INTO verifyd_safety_training_guardians VALUES('one','guardian','student');
                INSERT INTO verifyd_safety_training_signoffs VALUES('one','guardian','student','guardian','test-v1',NULL),('one','student','student','student','test-v1',NULL)""")
        practice._schema();cal.schema()
        with db() as c:
            cur=c.cursor()
            cur.execute("INSERT INTO verifyd_therapy_programs(program_id,professional_id,title,focus) VALUES('prog','therapist','Practice','Test only')")
            cur.execute("INSERT INTO verifyd_therapy_members(program_id,client_id) VALUES('prog','patient')")

    @classmethod
    def tearDownClass(cls):
        with connection() as c:
            c.cursor().execute("DROP SCHEMA "+SCHEMA+" CASCADE")

    def task(self):
        res=client.post(T+"/programs/prog/tasks",headers=headers("therapist"),json={"title":"Practice sample","instructions":"Synthetic activity","recipient_ids":["patient"],"due_at":when(120)})
        self.assertEqual(res.status_code,200,res.text)
        return res.json()["task_id"]

    def due(self,jid,delay=1):
        with db() as c:
            c.cursor().execute("UPDATE verifyd_calendar_jobs SET run_at=NOW()-(%s*INTERVAL '1 minute'),start_at=NOW()-(%s*INTERVAL '1 minute') WHERE job_id=%s",(delay,delay,jid))
            c.cursor().execute("""UPDATE verifyd_therapy_tasks t SET scheduled_release_at=j.run_at
                FROM verifyd_calendar_jobs j WHERE j.job_id=%s AND t.task_id=j.task_id""",(jid,))

    def state(self,jid):
        with db() as c:
            return cal._job_view(c.cursor(),jid)

    def inbox(self,uid,product="therapy"):
        return client.get(P+"/"+product+"/notices",headers=headers(uid)).json()["notices"]

    def test_appointment_private_reminder_and_dedup(self):
        token=str(uuid.uuid4()); fields={"request_id":token,"title":"Private appointment","start_at":when(45),"reminder_minutes":15}
        self.assertEqual(client.post(P+"/therapy/appointments",json=fields).status_code,401)
        r=client.post(P+"/therapy/appointments",headers=headers("patient"),json=fields)
        self.assertEqual(r.status_code,200,r.text); jid=r.json()["job_id"]
        r=client.post(P+"/therapy/appointments",headers=headers("patient"),json=fields)
        self.assertEqual(r.json()["job_id"],jid)
        self.assertEqual(client.get(P+"/therapy/appointments",headers=headers("other")).json()["events"],[])
        self.assertEqual(client.delete(P+"/therapy/appointments/"+jid,headers=headers("other")).status_code,409)
        self.assertEqual(len(self.inbox("patient")),0)
        self.due(jid);cal._dispatch_due(["appointment"]);cal._dispatch_due(["appointment"])
        self.assertEqual(self.state(jid)["notice_count"],1)
        cal._push_one(["appointment"]);self.assertFalse(cal._push_one(["appointment"]))
        self.assertNotIn("Private appointment",str(pushes[-1]))
        n=self.inbox("patient")[0]
        self.assertEqual(client.post(P+"/therapy/notices/"+n["notice_id"]+"/read",headers=headers("other")).status_code,404)
        self.assertEqual(client.post(P+"/therapy/notices/"+n["notice_id"]+"/read",headers=headers("patient")).status_code,200)

    def test_assignment_scheduled_and_released(self):
        tid=self.task(); route=P+"/therapy/assignments/"+tid+"/schedule"; body={"program_id":"prog","release_at":when()}
        self.assertEqual(client.put(route,headers=headers("other"),json=body).status_code,403)
        r=client.put(route,headers=headers("therapist"),json=body);self.assertEqual(r.status_code,200,r.text)
        jid=r.json()["job_id"]
        self.assertEqual(client.post(T+"/programs/prog/tasks/"+tid+"/publish",headers=headers("therapist")).status_code,409)
        self.assertFalse(any(x["task_id"]==tid for x in client.get(T+"/programs/prog/tasks",headers=headers("patient")).json()["tasks"]))
        self.due(jid);cal._dispatch_due(["assignment"]);cal._dispatch_due(["assignment"])
        self.assertEqual(self.state(jid)["state"],"released")
        self.assertEqual(self.state(jid)["notice_count"],1)
        self.assertTrue(any(x["task_id"]==tid for x in client.get(T+"/programs/prog/tasks",headers=headers("patient")).json()["tasks"]))
        self.assertTrue(any(x["task_id"]==tid for x in self.inbox("patient")))
        self.assertFalse(any(x["task_id"]==tid for x in self.inbox("other")))
        # Access revocation after release removes both inbox visibility and queued push.
        blocked.add(("therapist","patient"))
        try:
            self.assertFalse(any(x["task_id"]==tid for x in self.inbox("patient")))
            while cal._push_one(["assignment"]):pass
        finally: blocked.clear()

    def test_cancel_and_revoked_therapist(self):
        tid=self.task(); route=P+"/therapy/assignments/"+tid+"/schedule"
        def schedule():
            r=client.put(route,headers=headers("therapist"),json={"program_id":"prog","release_at":when()});self.assertEqual(r.status_code,200,r.text);return r.json()["job_id"]
        jid=schedule()
        self.assertEqual(client.delete(route,headers=headers("therapist")).status_code,200)
        self.due(jid);cal._dispatch_due(["assignment"]); self.assertEqual(self.state(jid)["state"],"cancelled")
        jid=schedule(); professionals.clear()
        try:
            self.due(jid);cal._dispatch_due(["assignment"]);self.assertEqual(self.state(jid)["state"],"blocked")
            self.assertEqual(self.state(jid)["notice_count"],0)
        finally: professionals.add("therapist")

    def school(self,audience,kind="school_notice",uid="admin",school="one"):
        return client.post(P+"/safety/schools/"+school+"/events",headers=headers(uid),json={"request_id":str(uuid.uuid4()),"kind":kind,"audience":audience,"title":"Fixture","body":"Fictional school notice","start_at":when(),"confirmed":True})

    def test_exact_school_audiences(self):
        for audience,expected in [("students",{"student"}),("students_guardians",{"student","guardian"}),("guardians",{"guardian"}),("staff",{"staff","response"}),("administrators",{"admin","backup"}),("everyone",{"student","guardian","staff","response","admin","backup"})]:
            r=self.school(audience);self.assertEqual(r.status_code,200,r.text);jid=r.json()["job_id"]
            with db() as c:
                cur=c.cursor();cur.execute("SELECT recipient_id FROM verifyd_calendar_targets WHERE job_id=%s",(jid,))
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

    def appointment(self, uid, at, reminder=0, req=None):
        return client.post(P+"/therapy/appointments",headers=headers(uid),json={
            "request_id":str(req or uuid.uuid4()),"title":"Fictional appointment",
            "start_at":at,"reminder_minutes":reminder})
    def job_notices(self,jid):
        with db() as c:
            cur=c.cursor();cur.execute("SELECT recipient_id,push_state,provider_count FROM verifyd_calendar_notices WHERE job_id=%s",(jid,))
            return cur.fetchall()
    def test_z_phase2_feature_isolation(self):
        with patch.dict(os.environ,{"VERIFYD_THERAPY_CALENDAR_ENABLED":"0","VERIFYD_SAFETY_CALENDAR_ENABLED":"0"}):
            self.assertEqual(client.get(P+"/therapy/appointments",headers=headers("patient")).status_code,404)
            self.assertEqual(client.get(P+"/safety/schools/one/events",headers=headers("admin")).status_code,404)
            self.assertEqual(client.get(P+"/safety/notices",headers=headers("guardian")).status_code,404)
            stop=cal.start_worker();stop.set()
        with patch.dict(os.environ,{"VERIFYD_THERAPY_CALENDAR_ENABLED":"0","VERIFYD_SAFETY_CALENDAR_ENABLED":"1"}):
            self.assertEqual(client.get(P+"/therapy/appointments",headers=headers("patient")).status_code,404)
            self.assertEqual(client.get(P+"/safety/schools/one/events",headers=headers("admin")).status_code,200)
    def test_z_phase2_timezone_edit_cancel(self):
        at=datetime.now(timezone.utc)+timedelta(minutes=60)
        offset=timezone(timedelta(hours=-5))
        key=uuid.uuid4()
        r=self.appointment("patient",at.astimezone(offset).isoformat(),15,key)
        self.assertEqual(r.status_code,200,r.text)
        j=r.json(); jid=j["job_id"]
        self.assertEqual(datetime.fromisoformat(j["start_at"]),at)
        self.assertEqual(datetime.fromisoformat(j["run_at"]),at-timedelta(minutes=15))
        naive=at.replace(tzinfo=None).isoformat()
        self.assertEqual(self.appointment("patient",naive).status_code,422)
        self.assertEqual(self.appointment("patient",when(10),15).status_code,422)
        self.assertEqual(self.appointment("patient",when(-1)).status_code,422)
        shifted=at+timedelta(minutes=30)
        body={"request_id":str(key),"title":"Fictional appointment revised","start_at":shifted.isoformat(),"reminder_minutes":30}
        res=client.put(P+"/therapy/appointments/"+jid,headers=headers("patient"),json=body)
        self.assertEqual(res.status_code,200,res.text)
        self.assertEqual(datetime.fromisoformat(res.json()["start_at"]),shifted)
        self.assertNotEqual(client.put(P+"/therapy/appointments/"+jid,headers=headers("other"),json=body).status_code,200)
        self.assertEqual(client.delete(P+"/therapy/appointments/"+jid,headers=headers("patient")).status_code,200)
        cal.tick();self.assertEqual(self.state(jid)["state"],"cancelled")
        self.assertEqual(self.job_notices(jid),[])
    def test_z_phase2_scheduler_wall_clock_and_concurrency(self):
        # No simulated due timestamps: worker's actual clock and real polling loop.
        tid=self.task(); at=(datetime.now(timezone.utc)+timedelta(seconds=10)).isoformat()
        a=self.appointment("patient",at);self.assertEqual(a.status_code,200,a.text)
        b=client.put(P+"/therapy/assignments/"+tid+"/schedule",headers=headers("therapist"),json={"program_id":"prog","release_at":at})
        self.assertEqual(b.status_code,200,b.text)
        c=client.post(P+"/safety/schools/one/events",headers=headers("admin"),json={
            "request_id":str(uuid.uuid4()),"kind":"school_test","audience":"students_guardians",
            "title":"Practice calendar test","body":"Fictional scheduled exercise notice","start_at":at,"confirmed":True})
        self.assertEqual(c.status_code,200,c.text)
        jobs=[a.json()["job_id"],b.json()["job_id"],c.json()["job_id"]]
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda _:cal.tick(),range(2)))
        self.assertTrue(all(self.state(j)["state"]=="scheduled" and not self.job_notices(j) for j in jobs))
        # Recreate the schema setup state as at restart; rows must persist.
        cal._READY=False;cal.schema()
        self.assertTrue(all(self.state(j)["state"]=="scheduled" for j in jobs))
        stop1=cal.start_worker();stop2=cal.start_worker()
        started=time.monotonic()
        try:
            while time.monotonic()-started<46:
                if all(self.state(j)["state"]=="released" and all(n["push_state"]=="accepted" for n in self.job_notices(j)) for j in jobs):break
                time.sleep(.8)
            elapsed=round(time.monotonic()-started,2)
        finally:
            stop1.set();stop2.set()
        all_targets=[{n["recipient_id"] for n in self.job_notices(j)} for j in jobs]
        self.assertEqual(all_targets,[{"patient"},{"patient"},{"student","guardian"}])
        self.assertTrue(all(self.state(j)["state"]=="released" for j in jobs))
        self.assertTrue(all(self.state(j)["provider_accepted"]==n for j,n in zip(jobs,[1,1,2])))
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda _:cal.tick(),range(3)))
        self.assertEqual([len(self.job_notices(j)) for j in jobs],[1,1,2])
        print("Wall-clock concurrent worker result: %.2fs after worker start; exact 4 recipients, no duplicates."%elapsed,flush=True)
    def test_z_phase2_uncertain_delivery_not_retried(self):
        r=self.appointment("other",when(5));self.assertEqual(r.status_code,200,r.text)
        jid=r.json()["job_id"];self.due(jid);cal._dispatch_due(["appointment"])
        with patch("trust_voice_push.notify_identity_push",side_effect=TimeoutError("synthetic provider timeout")) as p:
            self.assertTrue(cal._push_one(["appointment"]));self.assertEqual(p.call_count,1)
        self.assertEqual(self.job_notices(jid)[0]["push_state"],"uncertain")
        with patch("trust_voice_push.notify_identity_push") as p:
            self.assertFalse(cal._push_one(["appointment"]));p.assert_not_called()
        self.assertEqual(self.state(jid)["notice_count"],1)
        self.assertTrue(any(n["job_id"]==jid for n in self.inbox("other")))
    def test_z_phase2_no_emergency_override(self):
        fields={"request_id":str(uuid.uuid4()),"kind":"school_test","audience":"students",
            "title":"TEST only","body":"This is a fictional scheduled practice notification","start_at":when(),"confirmed":False}
        path=P+"/safety/schools/one/events"
        self.assertNotEqual(client.post(path,headers=headers("admin"),json=fields).status_code,200)
        fields["confirmed"]=True
        fields["kind"]="emergency"
        self.assertNotEqual(client.post(path,headers=headers("admin"),json=fields).status_code,200)
        fields["kind"]="school_test";fields["body"]="Call 911 for an emergency alert"
        self.assertNotEqual(client.post(path,headers=headers("admin"),json=fields).status_code,200)
        fields["body"]="This is fictional scheduled practice"
        r=client.post(path,headers=headers("admin"),json=fields);self.assertEqual(r.status_code,200,r.text)
        jid=r.json()["job_id"]
        self.assertEqual(client.delete(path+"/"+jid,headers=headers("admin")).status_code,200)
        self.due(jid);cal.tick();self.assertEqual(self.state(jid)["state"],"cancelled")
        self.assertEqual(self.job_notices(jid),[])

    def test_z_therapy_native_registration_owner_and_revocation(self):
        path="/trust-voice/therapy/calendar-native/devices"
        install=str(uuid.uuid4())
        fixture="a"*121
        body={"installation":install,"transport":"fcm","app_id":"com.verifyd.therapy","token":fixture,"opted_in":True,"generation":100}
        self.assertEqual(client.put(path,headers=headers("patient"),json=body).status_code,404)
        mode={"VERIFYD_THERAPY_CALENDAR_NATIVE_PUSH_ENABLED":"true",
            "VERIFYD_THERAPY_CALENDAR_PILOT_ENABLED":"1",
            "VERIFYD_THERAPY_CALENDAR_PILOT_IDENTITIES":"patient,other"}
        with patch.dict(os.environ,mode):
            self.assertEqual(client.put(path,json=body).status_code,401)
            self.assertEqual(client.put(path,headers=headers("outside"),json=body).status_code,404)
            self.assertEqual(client.put(path,headers=headers("patient"),json={**body,"app_id":"com.verifyd.circle"}).status_code,422)
            self.assertEqual(client.put(path,headers=headers("patient"),json={**body,"opted_in":False}).status_code,422)
            self.assertEqual(client.put(path,headers=headers("patient"),json=body).status_code,200)
            d=native.devices("patient");self.assertEqual(len(d),1);self.assertNotEqual(d[0]["ciphertext"],fixture)
            self.assertEqual(native.devices("other"),[]);self.assertTrue(native.current(d[0],"patient"))
            # A different identity cannot remove this device.
            self.assertEqual(client.delete(path+"/"+install+"?generation=100",headers=headers("other")).status_code,200)
            self.assertTrue(native.current(d[0],"patient"))
            # Rebind same installation/token to the active session of the new account.
            self.assertEqual(client.put(path,headers=headers("other"),json={**body,"generation":101}).status_code,200)
            self.assertFalse(native.current(d[0],"patient"));self.assertEqual(native.devices("patient"),[])
            d2=native.devices("other");self.assertEqual(len(d2),1)
            with db() as conn:conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at='test' WHERE session_id='fixture_other'")
            try:
                self.assertEqual(native.devices("other"),[]);self.assertFalse(native.current(d2[0],"other"))
                self.assertEqual(client.put(path,headers=headers("other"),json=body).status_code,401)
            finally:
                with db() as conn:conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at=NULL WHERE session_id='fixture_other'")
            self.assertEqual(client.delete(path+"/"+install+"?generation=101",headers=headers("other")).status_code,200)
            self.assertEqual(native.devices("other"),[])
            self.assertEqual(client.put(path,headers=headers("other"),json={**body,"generation":101}).status_code,409)
            self.assertEqual(client.put(path,headers=headers("other"),json={**body,"generation":100}).status_code,409)
            self.assertEqual(native.devices("other"),[])
            self.assertEqual(client.put(path,headers=headers("other"),json={**body,"generation":102}).status_code,200)
            self.assertEqual(client.delete(path+"/"+install+"?generation=101",headers=headers("other")).status_code,409)
            self.assertEqual(len(native.devices("other")),1)
            self.assertEqual(client.delete(path+"/"+install+"?generation=102",headers=headers("other")).status_code,200)

    def test_zz_pilot_fails_closed_and_targets_only_approved_fixtures(self):
        # Deliberately create due jobs outside the pilot before toggling it.
        a=self.appointment("other",when(60));self.assertEqual(a.status_code,200,a.text);outside=a.json()["job_id"]
        self.due(outside)
        r=self.school("administrators",uid="outside",school="two");self.assertEqual(r.status_code,200,r.text);outside_school=r.json()["job_id"]
        self.due(outside_school)
        mode={
          "VERIFYD_THERAPY_CALENDAR_ENABLED":"0","VERIFYD_SAFETY_CALENDAR_ENABLED":"0",
          "VERIFYD_THERAPY_CALENDAR_PILOT_ENABLED":"1","VERIFYD_SAFETY_CALENDAR_PILOT_ENABLED":"1",
          "VERIFYD_THERAPY_CALENDAR_PILOT_IDENTITIES":"therapist,patient",
          "VERIFYD_THERAPY_CALENDAR_PILOT_PROGRAMS":"prog",
          "VERIFYD_SAFETY_CALENDAR_PILOT_IDENTITIES":"admin,guardian,student",
          "VERIFYD_SAFETY_CALENDAR_PILOT_SCHOOLS":"one",
        }
        with patch.dict(os.environ, mode, clear=False):
            self.assertEqual(self.appointment("other",when()).status_code,404)
            self.assertEqual(client.get(P+"/therapy/notices",headers=headers("other")).status_code,404)
            self.assertEqual(client.get(P+"/safety/schools/two/events",headers=headers("outside")).status_code,404)
            self.assertEqual(client.get(P+"/safety/notices",headers=headers("staff")).status_code,404)
            self.assertEqual(self.school("everyone").status_code,409) # unauthorized staff cannot be selected
            self.assertEqual(self.school("staff").status_code,409)
            with patch.dict(os.environ,{"VERIFYD_SAFETY_CALENDAR_PILOT_IDENTITIES":""}):
                self.assertEqual(self.school("students").status_code,404)
            with patch.dict(os.environ,{"VERIFYD_THERAPY_CALENDAR_PILOT_IDENTITIES":""}):
                self.assertEqual(self.appointment("patient",when()).status_code,404)
            a=self.appointment("patient",when(60));self.assertEqual(a.status_code,200,a.text);appointment=a.json()["job_id"]
            tid=self.task();path=P+"/therapy/assignments/"+tid+"/schedule"
            b=client.put(path,headers=headers("therapist"),json={"program_id":"prog","release_at":when()})
            self.assertEqual(b.status_code,200,b.text);assignment=b.json()["job_id"]
            c=self.school("students_guardians","school_test");self.assertEqual(c.status_code,200,c.text);school=c.json()["job_id"]
            for j in (appointment,assignment,school): self.due(j)
            cal.tick()
            self.assertEqual(self.state(outside)["state"],"scheduled")
            self.assertEqual(self.state(outside_school)["state"],"scheduled")
            self.assertEqual(self.job_notices(outside),[])
            self.assertEqual(self.job_notices(outside_school),[])
            for j, expected in ((appointment,{"patient"}),(assignment,{"patient"}),(school,{"student","guardian"})):
                self.assertEqual(self.state(j)["state"],"released")
                self.assertEqual({n["recipient_id"] for n in self.job_notices(j)},expected)
            # Removing a permitted guardian while an event is pending must block
            # the entire selected audience, not silently send to fewer people.
            c=self.school("students_guardians","school_test");self.assertEqual(c.status_code,200,c.text);revoked=c.json()["job_id"]
            self.due(revoked)
            with patch.dict(os.environ,{"VERIFYD_SAFETY_CALENDAR_PILOT_IDENTITIES":"admin,student"}):
                cal.tick()
            self.assertEqual(self.state(revoked)["state"],"blocked")
            self.assertEqual(self.job_notices(revoked),[])
        # Scope restriction is an additional guard, never a bypass of existing role gates.
        self.assertEqual(client.get(P+"/safety/schools/one/events",headers=headers("staff")).status_code,403)
        for jid in (outside,outside_school):
            with db() as c: c.cursor().execute("UPDATE verifyd_calendar_jobs SET state='cancelled' WHERE job_id=%s",(jid,))

if __name__=="__main__":unittest.main(verbosity=2)

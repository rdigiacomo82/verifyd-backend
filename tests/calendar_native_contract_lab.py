"""Offline contract lab: execute exact candidate scheduling, gateway and provider functions.
All DB records, tokens, web subscriptions and provider responses are synthetic.
No OS/device, real provider or network activity.
"""
from pathlib import Path
import ast, contextlib, datetime as dt, hashlib, importlib, json, logging, os, re, sys, time, types, uuid, unittest
from typing import Optional, Any
from fastapi import HTTPException
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import safety_notification_policy as policy
from trust_voice_push_localization import localize_notification
log=logging.getLogger("offline-calendar-notice")
NOW=dt.datetime(2026,12,28,17,0,tzinfo=dt.timezone.utc)
clock=NOW
jobs={}; notices={}; targets={}; roles={}; memberships=set()
provider=[]; web=[]; native_calls=[]
registrations={}; student_regs={}
web_enabled=False; fail_provider=False; cancel_on_claim=None; flip_role_on_claim=None
kinds=["appointment","assignment","school_notice","school_test"]

def namespace(file,func_names,other=None):
    tree=ast.parse((ROOT/file).read_text())
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in func_names]
    assert set(n.name for n in selected)==set(func_names)
    g=dict(globals()); g.update(other or {})
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(ROOT/file),"exec"),g)
    return g

def stub(name,**fields):
    m=types.ModuleType(name);m.__dict__.update(fields);sys.modules[name]=m;return m

def now():return clock
def fail(code,reason):raise HTTPException(code,detail=reason)
def _school_admin(cur,school,uid):
    if roles.get((school,uid))!="admin":fail(403,"not administrator")
def _professional_owner(cur,program,uid):
    if uid!="therapist" or program!="prog":fail(403,"not owner")
def _assignment_recipients(cur,task,program,owner):
    return {uid for p,uid in memberships if p==program}
def _active(cur,uid):return uid in {"patient","other"}
def role(cur,school,uid):
    k=roles.get((school,uid))
    if not k:fail(403,"not member")
    return k,None
def _membership(cur,program,uid):
    if (program,uid) not in memberships:fail(403,"not member")
def _visible_task(cur,program,task,uid):
    if not any(j.get("task_id")==task and j["state"]=="released" for j in jobs.values()):fail(404,"not published")

stub("trust_voice_school_broadcasts",role=role,gate=lambda cur,school:school=="one")
stub("trust_voice_therapy_practice",_require=lambda:None,_membership=_membership,_visible_task=_visible_task)
def _school_roster(cur,school,audience):
    return {(uid,k) for (s,uid),k in roles.items() if s==school and k in AUDIENCES[audience]}

# Read exact audience constants from the candidate (not a manually copied definition).
tree=ast.parse((ROOT/"verifyd_product_calendars.py").read_text())
AUDIENCES=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="AUDIENCES" for t in n.targets)))
class Cursor:
    def __init__(self):self.rows=[]
    def fetchone(self):return self.rows[0] if self.rows else None
    def fetchall(self):return list(self.rows)
    def execute(self,sql,p=()):
        global cancel_on_claim,flip_role_on_claim
        q=" ".join(sql.split());self.rows=[]
        if q.startswith("SELECT job_id,kind,task_id FROM verifyd_calendar_jobs"):
            self.rows=[dict(j) for j in jobs.values() if j["state"]=="scheduled" and j["kind"] in p[0] and j["run_at"]<=clock]
        elif q.startswith("SELECT task_id FROM verifyd_therapy_tasks"):self.rows=[{"task_id":p[0]}]
        elif q.startswith("SELECT * FROM verifyd_calendar_jobs WHERE job_id"):
            j=jobs[p[0]]
            if j["state"]=="scheduled" and j["run_at"]<=clock:self.rows=[dict(j)]
        elif q.startswith("UPDATE verifyd_therapy_tasks SET status="):self.rows=[{"task_id":p[0]}]
        elif q.startswith("SELECT recipient_id,role_kind FROM verifyd_calendar_targets"):
            self.rows=[dict(recipient_id=u,role_kind=k) for u,k in targets[p[0]]]
        elif q.startswith("INSERT INTO verifyd_calendar_notices"):
            jid,ids,recipients,rks=p
            for nid,uid,rk in zip(ids,recipients,rks):
                if any(n["job_id"]==jid and n["recipient_id"]==uid for n in notices.values()):continue
                notices[nid]=dict(notice_id=nid,job_id=jid,recipient_id=uid,role_kind=rk,push_state="pending",notice_at=clock,provider_count=0)
        elif q.startswith("UPDATE verifyd_calendar_jobs SET state=%s"):
            state,reason,jid=p;jobs[jid].update(state=state,reason=reason)
        elif q.startswith("UPDATE verifyd_calendar_notices n SET push_state='uncertain'"):pass
        elif q.startswith("SELECT j.*,n.notice_id"):
            self.rows=[{**jobs[n["job_id"]],**n} for n in notices.values() if n["push_state"]=="pending" and jobs[n["job_id"]]["kind"] in p[0]][:1]
        elif q.startswith("UPDATE verifyd_calendar_notices SET push_state='revoked'"):notices[p[0]]["push_state"]="revoked"
        elif q.startswith("UPDATE verifyd_calendar_notices SET push_state='unavailable'"):notices[p[0]]["push_state"]="unavailable"
        elif q.startswith("UPDATE verifyd_calendar_notices SET push_state='claimed'"):
            notices[p[0]]["push_state"]="claimed"
            if cancel_on_claim:
                jobs[cancel_on_claim]["state"]="cancelled";cancel_on_claim=None
            if flip_role_on_claim:
                roles.pop(flip_role_on_claim,None);flip_role_on_claim=None
        elif q.startswith("SELECT state FROM verifyd_calendar_jobs WHERE job_id"):self.rows=[{"state":jobs[p[0]]["state"]}]
        elif q.startswith("UPDATE verifyd_calendar_notices SET push_state=%s"):
            s,c,nid=p;notices[nid].update(push_state=s,provider_count=c)
        elif q.startswith("SELECT to_regclass('verifyd_safety_native_devices')"):self.rows=[{"devices":"fixture"}]
        elif q.startswith("SELECT d.* FROM verifyd_safety_native_devices"):
            self.rows=[dict(x) for x in registrations.get(p[0],[])]
        else:raise AssertionError("Unimplemented SQL in fixture: "+q)

class Conn:
    def cursor(self):return Cursor()
@contextlib.contextmanager
def get_db():yield Conn()

# Run actual provider serialization and dispatch. Only HTTP clients/registry/Cipher are doubles.
class Response:
    status_code=200;is_success=True
class FakeHTTP:
    def __init__(self,**kw):pass
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def post(self,url,headers,json):
        platform="Android" if "fcm.googleapis.com" in url else "Apple"
        identity=json["message"]["token"].split(":")[1] if platform=="Android" else url.rsplit("/",1)[-1].split(":")[1]
        provider.append(dict(platform=platform,identity=identity,payload=json,topic=headers.get("apns-topic")))
        return Response()
class Cipher:
    def decrypt(self,b):return b
stub("httpx",Client=FakeHTTP)
stub("trust_voice_native_calls",_provider_token=lambda:"fictional",_token_cipher=lambda:Cipher())
stub("trust_voice_android_calls",_access_token=lambda:"fictional",_fcm_error_code=lambda r:"")
def student_devices(uid,school):return list(student_regs.get((school,uid),[]))
native=namespace("trust_voice_safety_native_push.py",["deliver"],{"enabled":lambda:True,"_student_devices":student_devices,
    "_current_device":lambda d,identity,school:d["identity_id"]==identity and ("school" not in d or school==d["school"]),
    "native_payloads":policy.native_payloads,"delivery_timing":types.SimpleNamespace(timed_data=lambda v,_:v,provider_result=lambda *a:None)})
def deliver(*a,**k):native_calls.append((a,k));return native["deliver"](*a,**k)
stub("trust_voice_safety_native_push",deliver=deliver)
os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]="synthetic-example"
def webpush(**kw):
    if fail_provider:raise TimeoutError("fictional provider timeout")
    web.append(json.loads(kw["data"]))
class WebPushException(Exception):pass
push=namespace("trust_voice_push.py",["notify_identity_push"],{
    "_enabled":lambda:web_enabled,"_configured":lambda:web_enabled,
    "_active_subscriptions":lambda uid:[dict(subscription_id="fictional:"+uid,endpoint="https://example.invalid/fictional",p256dh="fictional",auth_secret="fictional")] if uid!="student" else [],
    "_student_subscriptions":lambda uid,school:[dict(subscription_id="fictional:student",student_school_id=school,endpoint="https://example.invalid/student",p256dh="fictional",auth_secret="fictional")],
    "_student_subscription_current":lambda sub,uid,school:uid=="student" and school=="one",
    "preferred_locale_for_identity":lambda uid:"en-US","localize_notification":localize_notification,
    "_now_iso":lambda:clock.isoformat(),"webpush":webpush,"WebPushException":WebPushException,
    "_vapid_private_key":lambda:"fictional","_vapid_subject":lambda:"mailto:fixture@example.invalid",
    "_mark_subscription_success":lambda *a,**k:None,"_mark_subscription_failure":lambda *a,**k:None})
stub("trust_voice_push",notify_identity_push=push["notify_identity_push"])
stub("database",get_db=get_db)
import trust_voice_therapy_calendar_native as therapy
therapy.enabled=lambda uid:uid=="patient"
therapy.devices=lambda uid:registrations.get(uid,[])
therapy.current=lambda device,uid:device["identity_id"]==uid
os.environ["VERIFYD_THERAPY_CALENDAR_FCM_PROJECT_ID"]="synthetic-therapy"
cal=namespace("verifyd_product_calendars.py",["_visible","_resolve","_make_notices","_release","_dispatch_due","_push_one","_adequate_targets"],
    {"timedelta":dt.timedelta,"_pilot_job_allowed":lambda row:True,"_pilot_allows":lambda *a,**k:True,"_pilot_recipients":lambda *a,**k:None,
     "_pilot_job_sql":lambda *a,**k:("",[])})

def register(uid,school=None):
    d=[dict(transport=t,identity_id=uid,ciphertext="fixture:"+uid+":"+t,installation="fixture") for t in ["fcm","apns-sandbox"]]
    if school:
        for x in d:x["school"]=school
        student_regs[(school,uid)]=d
    else:registrations[uid]=d

def add(kind,owner=None,audience=None,state="scheduled",run=None):
    jid="fixture_"+uuid.uuid4().hex
    j=dict(job_id=jid,kind=kind,owner_id=owner or ("patient" if kind=="appointment" else "therapist" if kind=="assignment" else "admin"),
    school_id="one" if kind.startswith("school") else None,program_id="prog" if kind=="assignment" else None,
    task_id="task_"+jid if kind=="assignment" else None,audience=audience,state=state,run_at=run or NOW+dt.timedelta(seconds=10),
    start_at=NOW+dt.timedelta(minutes=30),title="Fictional private title",body="Fictional body")
    jobs[jid]=j
    if audience:targets[jid]=_school_roster(None,"one",audience)
    return jid
def nfor(j):return [n for n in notices.values() if n["job_id"]==j]
def tick():
    cal["_dispatch_due"](kinds)
    for _ in range(50):
        if not cal["_push_one"](kinds):break
    else:raise AssertionError("Unexpected worker loop")

class LabTests(unittest.TestCase):
    def setUp(self):
        global clock,web_enabled,fail_provider,cancel_on_claim,flip_role_on_claim
        clock=NOW;web_enabled=False;fail_provider=False;cancel_on_claim=None;flip_role_on_claim=None
        for x in (jobs,notices,targets,roles,registrations,student_regs):x.clear()
        memberships.clear();provider.clear();web.clear();native_calls.clear()
        roles.update({("one","admin"):"admin",("one","staff"):"staff",("one","student"):"student",("one","guardian"):"guardian",
                      ("one","response"):"response",("two","outside"):"admin"})
        memberships.add(("prog","patient"))
        for uid in ["patient","other","admin","staff","guardian","response","outside"]:register(uid)
        register("student","one")
    def due(self):global clock;clock=NOW+dt.timedelta(seconds=11)
    def test_01_assignment_before_due_and_native_route(self):
        j=add("assignment");tick();self.assertEqual(nfor(j),[]);self.assertEqual(jobs[j]["state"],"scheduled")
        self.due();tick();self.assertEqual(jobs[j]["state"],"released");self.assertEqual([n["recipient_id"] for n in nfor(j)],["patient"])
        self.assertEqual(nfor(j)[0]["push_state"],"accepted");self.assertEqual(len(provider),2)
        for p in provider:
            self.assertEqual(p["identity"],"patient")
            if p["platform"]=="Android":
                a=p["payload"]["message"]["android"]
                self.assertEqual(a["restricted_package_name"],"com.verifyd.therapy")
                self.assertEqual(a["notification"]["channel_id"],"therapy-calendar")
                self.assertEqual(a["data"]["notice"],"assignment")
            else:
                self.assertEqual(p["topic"],"com.verifyd.therapy")
                self.assertEqual(p["payload"]["notice"],"assignment")
                self.assertEqual(p["payload"]["aps"]["interruption-level"],"active")
            self.assertNotIn("Fictional private title",str(p))
        tick();self.assertEqual(len(nfor(j)),1);self.assertEqual(len(provider),2)
    def test_02_appointment_native_and_web_fallback(self):
        global web_enabled
        web_enabled=True
        j=add("appointment");self.due();tick();self.assertEqual(nfor(j)[0]["push_state"],"accepted");self.assertEqual(len(provider),2);self.assertEqual(web,[])
        for p in provider:
            self.assertIn("appointment reminder",str(p))
            self.assertNotIn("Fictional private title",str(p))
        registrations.pop("patient")
        k=add("appointment",run=clock);tick()
        self.assertEqual(nfor(k)[0]["push_state"],"accepted");self.assertEqual(len(web),1)
        self.assertEqual(web[0]["body"],"You have an appointment reminder.");self.assertEqual(web[0]["url"],"/therapy")
        self.assertNotIn("Fictional private title",str(web));self.assertEqual(len(provider),2)
    def test_03_all_six_safety_audiences_both_platforms(self):
        expected={"students":{"student"},"students_guardians":{"student","guardian"},"guardians":{"guardian"},"staff":{"staff","response"},"administrators":{"admin"},"everyone":{"student","guardian","staff","response","admin"}}
        total=0
        for audience,uids in expected.items():
            provider.clear();j=add("school_notice",audience=audience,run=clock);tick()
            self.assertEqual({n["recipient_id"] for n in nfor(j)},uids)
            for platform in ("Android","Apple"):
                self.assertEqual({p["identity"] for p in provider if p["platform"]==platform},uids)
                self.assertEqual(len([p for p in provider if p["platform"]==platform]),len(uids))
            self.assertTrue(all(n["push_state"]=="accepted" and n["provider_count"]==2 for n in nfor(j)))
            total+=len(provider)
        print(f"OBSERVED: six Safety audiences, {total} synthetic provider envelopes, exact recipients on both platforms.",flush=True)
    def test_04_test_label_survival_and_nonemergency_policy(self):
        global web_enabled
        web_enabled=True;j=add("school_test",audience="students_guardians",run=clock);tick()
        self.assertEqual(len(provider),4);self.assertEqual(len(web),2)
        self.assertTrue(all("TEST" in p["title"] for p in web))
        for p in provider:
            if p["platform"]=="Android":
                d=p["payload"]["message"]["android"]
                self.assertEqual(d["priority"],"NORMAL");self.assertEqual(d["restricted_package_name"],"com.verifyd.safety")
                self.assertEqual(d["data"]["type"],"routine");self.assertEqual(d["data"]["notice"],"scheduled_test");self.assertIn("TEST",d["notification"]["title"]);self.assertEqual(d["notification"]["channel_id"],"school-updates")
            else:
                a=p["payload"]["aps"];self.assertEqual(a["interruption-level"],"active");self.assertEqual(a["sound"],"default")
                self.assertIn("TEST",a["alert"]["title"]);self.assertEqual(p["topic"],"com.verifyd.safety")
            self.assertNotIn("Fictional private title",str(p))
        print("OBSERVED: TEST label preserved in web, FCM and APNs; routine priority preserved.",flush=True)
    def test_05_cancelled_before_deadline_all_kinds(self):
        for kind in kinds:
            a=add(kind,audience="students_guardians" if kind.startswith("school") else None,state="cancelled")
        self.due();tick();self.assertEqual(notices,{});self.assertEqual(provider,[]);self.assertEqual(web,[])
        self.assertTrue(all(j["state"]=="cancelled" for j in jobs.values()))
    def test_06_cancel_after_claim_before_provider(self):
        global cancel_on_claim,web_enabled
        web_enabled=True
        for kind in ("appointment","school_test"):
            j=add(kind,audience="students" if kind.startswith("school") else None,run=clock);cancel_on_claim=j;tick()
            self.assertEqual(nfor(j)[0]["push_state"],"revoked");self.assertEqual(jobs[j]["state"],"cancelled")
        self.assertEqual(provider,[]);self.assertEqual(web,[])
    def test_07_revoked_role_and_expired_test_suppressed(self):
        global flip_role_on_claim
        j=add("school_notice",audience="students",run=clock)
        flip_role_on_claim=("one","student");tick();self.assertEqual(provider,[]);self.assertEqual(nfor(j)[0]["push_state"],"revoked")
        k=add("school_test",audience="guardians",run=clock);jobs[k]["start_at"]=clock-dt.timedelta(minutes=16)
        tick();self.assertEqual(jobs[k]["state"],"expired");self.assertEqual(nfor(k),[]);self.assertEqual(provider,[])

    def test_08_no_therapy_native_on_revoked_binding(self):
        with patch.object(therapy,"current",return_value=False):
            j=add("appointment",run=clock);tick()
        self.assertEqual(provider,[]);self.assertEqual(nfor(j)[0]["push_state"],"unavailable")
    def test_09_therapy_invalid_kind_or_key(self):
        with self.assertRaises(ValueError):therapy.payloads("call","notice_"+"a"*32,600,1000)
        with self.assertRaises(ValueError):therapy.payloads("assignment","bad",600,1000)
    def test_10_provider_timeout_no_browser_duplicate_or_retry(self):
        global web_enabled
        web_enabled=True
        j=add("appointment",run=clock)
        with patch.object(FakeHTTP,"post",side_effect=TimeoutError("fictional")) as attempt:
            tick();tick()
            self.assertEqual(attempt.call_count,2)
        self.assertEqual(web,[]);self.assertEqual(nfor(j)[0]["push_state"],"unavailable")

if __name__=="__main__":
    unittest.main(verbosity=2)

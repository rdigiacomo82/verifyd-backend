"""Disposable PostgreSQL integration gate. Never run against production."""
import os
from urllib.parse import urlparse
from unittest.mock import patch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import database
from trust_voice_identity import _ensure_identity_schema
from trust_voice_school_safety_registration import _application_schema
from trust_voice_school_safety_consents import POLICY_VERSION
import trust_voice_school_incident_chat as chat

url=urlparse(database.DATABASE_URL)
assert url.hostname=="127.0.0.1" and url.path=="/verifyd_legacy_ci"
assert not os.environ.get("RESEND_API_KEY")
os.environ["VERIFYD_SAFETY_TEST_NOTIFICATIONS_ENABLED"]="1"
os.environ["VERIFYD_SAFETY_TEST_NOTIFICATION_SCHOOL_IDS"]="closure-school"
_ensure_identity_schema()
_application_schema()
chat._schema()
chat._schema()

school="closure-school"
student="closure-student"
guardian="closure-guardian"
principal="closure-principal"
admin="closure-admin"
other="closure-outsider"
report="closure-report"
with database.get_db() as conn:
    cur=conn.cursor()
    for ident,status in ((student,"supervised_child"),(guardian,"active"),(principal,"active"),(admin,"active"),(other,"active")):
        cur.execute("""INSERT INTO verifyd_identities
            (id,email_lower,handle,handle_lower,display_name,status,created_at,updated_at)
            VALUES(%s,%s,%s,%s,%s,%s,'2026-12-02','2026-12-02')""",
            (ident,ident+"@example.invalid",ident,ident,ident,status))
    cur.execute("INSERT INTO verifyd_safety_training_schools(school_id,school_name,created_by) VALUES(%s,'Notice TEST ONLY',%s)",(school,principal))
    for ident,role in ((principal,"principal"),(admin,"responder"),(student,"student"),(guardian,"guardian")):
        cur.execute("INSERT INTO verifyd_safety_training_members(school_id,identity_id,role,verified_by) VALUES(%s,%s,%s,%s)",(school,ident,role,principal))
    cur.execute("INSERT INTO verifyd_safety_school_admin_delegations(school_id,identity_id,approved_by,accepted_at) VALUES(%s,%s,%s,NOW())",(school,admin,principal))
    cur.execute("INSERT INTO verifyd_safety_training_guardians(school_id,child_id,guardian_id,verified_by) VALUES(%s,%s,%s,%s)",(school,student,guardian,principal))
    for ident,kind,subject in ((principal,"school",""),(guardian,"guardian",student),(student,"student",student)):
        cur.execute("INSERT INTO verifyd_safety_training_signoffs(signoff_id,school_id,actor_id,kind,subject_id,policy_version) VALUES(%s,%s,%s,%s,%s,%s)",("closure-signoff-"+kind,school,ident,kind,subject,POLICY_VERSION))
    cur.execute("INSERT INTO verifyd_safety_training_incidents(incident_id,school_id,category,guardian_only) VALUES('closure-incident',%s,'other',TRUE)",(school,))
    cur.execute("""INSERT INTO verifyd_safety_training_reports
        (report_id,incident_id,school_id,student_id,client_key,category,description,report_mode)
        VALUES(%s,'closure-incident',%s,%s,'closure-client','other','Initial synthetic notice','test')""",(report,school,student))
    cur.execute("INSERT INTO verifyd_safety_training_recipients(report_id,recipient_id,reason) VALUES(%s,%s,'TRAINING_ONLY_NEVER_SENT')",(report,guardian))
    assert chat.queue_report(cur,report,school,student,{guardian})==3
    assert chat.queue_report(cur,report,school,student,{guardian})==0
    cur.execute("SELECT recipient_id,event_key FROM verifyd_safety_incident_outbox WHERE report_id=%s",(report,))
    assert {(r["recipient_id"],r["event_key"]) for r in cur.fetchall()}=={(guardian,"created"),(principal,"schoolnotice:created"),(admin,"schoolnotice:created")}
    cur.execute("SELECT recipient_id FROM verifyd_safety_training_recipients WHERE report_id=%s",(report,))
    assert {r["recipient_id"] for r in cur.fetchall()}=={guardian}
    cur.execute("INSERT INTO verifyd_safety_incident_messages(message_id,report_id,sender_id,client_id,body) VALUES('closure-msg',%s,%s,'private-client','SECRET PRIVATE REPLY')",(report,guardian))
    assert chat._queue_initial_notices(cur,report,school,"live")==0
    assert chat._queue_initial_notices(cur,report,"other-school","test")==0

app=FastAPI()
app.include_router(chat.router)
root="/trust-voice/school-safety"
def actor(header):
    return {"id":header}
with TestClient(app) as client, patch.object(chat,"_actor",side_effect=actor):
    for staff in (principal,admin):
        headers={"Authorization":staff}
        resp=client.get(root+"/alerts/initial-school-notices",headers=headers)
        assert resp.status_code==200,resp.text
        assert len(resp.json()["notices"])==1 and resp.json()["notices"][0]["description"]=="Initial synthetic notice"
        assert "SECRET PRIVATE REPLY" not in resp.text
        assert client.get(root+"/reports/"+report+"/conversation",headers=headers).status_code==403
        assert client.post(root+"/reports/"+report+"/conversation",headers=headers,json={"client_id":"synthetic-123","body":"not permitted"}).status_code==403
        assert client.post(root+"/alerts/initial-school-notices/"+report+"/acknowledge",headers=headers).status_code==200
    for ident in (student,guardian,other):
        headers={"Authorization":ident}
        assert client.get(root+"/alerts/initial-school-notices",headers=headers).json()["notices"]==[]
        assert client.post(root+"/alerts/initial-school-notices/"+report+"/acknowledge",headers=headers).status_code==403
    for ident in (student,guardian):
        resp=client.get(root+"/reports/"+report+"/conversation",headers={"Authorization":ident})
        assert resp.status_code==200 and "SECRET PRIVATE REPLY" in resp.text
    with database.get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_safety_school_admin_delegations SET revoked_at=NOW() WHERE school_id=%s AND identity_id=%s",(school,admin))
    assert client.get(root+"/alerts/initial-school-notices",headers={"Authorization":admin}).json()["notices"]==[]
    assert client.post(root+"/alerts/initial-school-notices/"+report+"/acknowledge",headers={"Authorization":admin}).status_code==403

# Exercise real dispatch authorization, but never contact any provider or device.
with patch.object(chat,"_active_subscriptions",return_value=True), patch.object(chat,"notify_identity_push",return_value={"sent":1}) as notify:
    result=chat.dispatch_report(report)
    assert result["push_provider_accepted"]==2,result
    assert {c.args[0] for c in notify.call_args_list}=={guardian,principal}
# Closure is a separate, per-report transaction and notice, not a schoolwide all-clear.
with patch.object(chat,"_active_subscriptions",return_value=True), patch.object(chat,"notify_identity_push",return_value={"sent":1}) as notify:
    result=chat.close_student_family_report(report,student,school,"Private final note")
    assert result["closed"] and result["closed_at"] and not result["schoolwide_all_clear"]
    assert {c.args[0] for c in notify.call_args_list}=={guardian,principal}
    assert chat.close_student_family_report(report,student,school,"Duplicate note")["already_closed"]
    assert len(notify.call_args_list)==2
with TestClient(app) as client, patch.object(chat,"_actor",side_effect=actor):
    for ident in (guardian,principal):
        headers={"Authorization":ident}
        resp=client.get(root+"/alerts/student-closures",headers=headers)
        assert resp.status_code==200 and len(resp.json()["closures"])==1,resp.text
        assert "Private final note" not in resp.text
        assert client.post(root+"/alerts/student-closures/"+report+"/acknowledge",headers=headers).status_code==200
        assert client.get(root+"/alerts/student-closures",headers=headers).json()["closures"][0]["acknowledged_at"]
    for ident in (admin,other,student):
        assert client.get(root+"/alerts/student-closures",headers={"Authorization":ident}).json()["closures"]==[]
    assert client.get(root+"/reports/"+report+"/conversation",headers={"Authorization":principal}).status_code==403
    for ident in (guardian,student):
        headers={"Authorization":ident}
        resp=client.get(root+"/reports/"+report+"/conversation",headers=headers)
        assert resp.status_code==200 and "Private final note" in resp.text and "Duplicate note" not in resp.text
        assert client.post(root+"/reports/"+report+"/conversation",headers=headers,json={"client_id":"after-close-123","body":"no more replies"}).status_code==409
    assert client.get(root+"/alerts/inbox",headers={"Authorization":guardian}).json()["reports"][0]["closed_at"]
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("SELECT status FROM verifyd_safety_training_incidents WHERE incident_id='closure-incident'")
    assert cur.fetchone()["status"]=="active"  # no global incident/all-clear mutation
    cur.execute("SELECT count(*) AS n FROM verifyd_safety_student_closure_notices WHERE report_id=%s",(report,))
    assert cur.fetchone()["n"]==2
database.close_db_pool()
print("PASS: student-confirmed closure, read-only family history, separate scoped green notices and duplicate prevention")

"""Independent emergency-response role regression against disposable PostgreSQL.
No real mail, push, school, or production credentials."""
import os,re,uuid
from urllib.parse import urlparse
from unittest.mock import patch
from fastapi import HTTPException,BackgroundTasks
import database
import trust_voice_school_staff_invites as i
import trust_voice_school_safety_registration as r
import trust_voice_school_broadcasts as b

url=urlparse(database.DATABASE_URL)
assert url.hostname=="127.0.0.1" and url.path=="/verifyd_legacy_ci"
assert not os.environ.get("RESEND_API_KEY")
os.environ.update(VERIFYD_SAFETY_TRAINING_ENABLED="1",VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED="1",VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED="1")
school,principal,admin,guardian,student="session-school","session-principal","session-admin","session-guardian","session-student"
i._schema()
b.schema()
# Exercise migration of pre-existing two-role/four-role database constraints.
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("ALTER TABLE verifyd_safety_staff_invites DROP CONSTRAINT verifyd_safety_staff_invites_access_kind_check")
    cur.execute("ALTER TABLE verifyd_safety_staff_invites ADD CONSTRAINT verifyd_safety_staff_invites_access_kind_check CHECK(access_kind IN ('administrator','staff'))")
    cur.execute("ALTER TABLE verifyd_safety_broadcast_recipients DROP CONSTRAINT verifyd_safety_broadcast_recipients_role_kind_check")
    cur.execute("ALTER TABLE verifyd_safety_broadcast_recipients ADD CONSTRAINT verifyd_safety_broadcast_recipients_role_kind_check CHECK(role_kind IN ('admin','staff','student','guardian'))")
i._ready=False;b._ready=False
i._schema();b.schema()
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("UPDATE verifyd_identities SET email_verified=TRUE WHERE id=ANY(%s)",([principal,admin,guardian],))
    # Fill all ten administrator positions; the response team has a separate allowance.
    for n in range(9):
        ident="response-smoke-admin-"+str(n)
        cur.execute("""INSERT INTO verifyd_identities
            (id,email_lower,handle,handle_lower,display_name,status,email_verified,created_at,updated_at)
            VALUES(%s,%s,%s,%s,%s,'active',TRUE,NOW()::text,NOW()::text)""",
            (ident,ident+"@example.invalid",ident,ident,ident))
        cur.execute("INSERT INTO verifyd_safety_training_members(school_id,identity_id,role,verified_by) VALUES(%s,%s,'responder',%s)",(school,ident,principal))
        cur.execute("INSERT INTO verifyd_safety_school_admin_delegations(school_id,identity_id,approved_by,accepted_at) VALUES(%s,%s,%s,NOW())",(school,ident,principal))
    teacher="response-smoke-teacher"
    cur.execute("""INSERT INTO verifyd_identities
        (id,email_lower,handle,handle_lower,display_name,status,email_verified,created_at,updated_at)
        VALUES(%s,%s,%s,%s,%s,'active',TRUE,NOW()::text,NOW()::text)""",
        (teacher,teacher+"@example.invalid",teacher,teacher,teacher))
    cur.execute("""INSERT INTO verifyd_safety_training_members
        (school_id,identity_id,role,verified_by,staff_accepted_at)
        VALUES(%s,%s,'responder',%s,NOW())""",(school,teacher,principal))

def rejected(fn,status):
    try:fn()
    except HTTPException as err:assert err.status_code==status,err.detail
    else:raise AssertionError("Forbidden request succeeded")

def invitation(kind, email):
    return i.StaffInvite(staff_name="Synthetic Employee",official_email=email,position="School Safety Coordinator",
        principal_verified_employment_and_authority=True,access_kind=kind)

with patch.object(i,"_actor",return_value={"id":principal}),patch.object(i,"_send",return_value=True) as send:
    rejected(lambda:i.create_staff_invite(school,invitation("administrator","admin-limit@example.invalid"),"synthetic"),409)
    created=i.create_staff_invite(school,invitation("response","response-smoke@example.invalid"),"synthetic")
    assert created["access_kind"]=="response" and not created["administrator_access_granted"] and not created["new_account_active"]
    code=re.search(r"#school-staff=([^\"]+)",send.call_args.args[0]["html"]).group(1)
    with patch.object(i,"verify_otp",return_value=(True,None)):
        rejected(lambda:i.staff_accept_invitation(i.StaffAccept(invitation_code=code,email_code="12345678",accept_school_administrator_responsibility=True)),422)
        accepted=i.staff_accept_invitation(i.StaffAccept(invitation_code=code,email_code="12345678",accept_school_administrator_responsibility=True,accept_emergency_response_responsibility=True))
    assert accepted["access_kind"]=="response"
    with database.get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT accepted_identity_id FROM verifyd_safety_staff_invites WHERE invite_id=%s",(created["invite_id"],))
        response=cur.fetchone()["accepted_identity_id"]
        rejected(lambda:r._school_admin(cur,school,response),403)
        assert b.role(cur,school,response)==("response",False)
        cur.execute("SELECT count(*) AS n FROM verifyd_safety_school_admin_delegations WHERE school_id=%s AND revoked_at IS NULL",(school,))
        assert cur.fetchone()["n"]==10
        for n in range(24):
            cur.execute("""INSERT INTO verifyd_safety_staff_invites
                (invite_id,school_id,staff_name,staff_email,position,proposed_handle,token_hash,invited_by,access_kind)
                VALUES(%s,%s,'Synthetic Pending',%s,'Safety Coordinator',%s,%s,%s,'response')""",
                ("response-smoke-pending-"+str(n),school,f"pending{n}@example.invalid",f"ERT_PENDING_{n}",f"synthetic-pending-hash-{n}",principal))
    rejected(lambda:i.create_staff_invite(school,invitation("response","response-limit@example.invalid"),"synthetic"),409)
    assert len([x for x in i.list_staff_invites(school,"synthetic")["staff"] if x.get("response_accepted_at")])==1
with patch.object(r,"_actor",return_value={"id":response}):
    rights=r.my_school_admin_rights(school,"synthetic")
    assert rights["response_team_accepted"] and not rights["roster_management_enabled"]
assert b.allowed_audiences("staff")==["students","staff"]
assert "everyone" in b.allowed_audiences("response")
ready={"approved":True,"suspended":False,"acknowledged":True,"accepted_backups":10,"push_configured":True,"automatic_enabled":True}
policy=b.BroadcastResponsePolicy(enabled=True,delay_seconds=60,responder_ids=[response],independently_verified=True)
auth=b.Authorization(policy_version=b.VERSION,district_authorized=True,lawful_student_guardian_delivery=True,controlled_delivery_verified=True,emergency_procedures_reviewed=True)
with patch.object(b,"_auto_ready",return_value=True),patch.object(b,"_readiness",return_value=ready),patch.object(b,"_actor",return_value={"id":principal}):
    b.authorize(school,auth,"synthetic")
    assert b.save_response_team(school,policy,"synthetic")["saved"]
    assert b.response_team(school,"synthetic")["can_configure"]
    send=b.Send(client_id=uuid.uuid4(),audience="everyone",category="other",instructions="Synthetic drill",hold_confirmed=True)
    alert=b.send(school,send,BackgroundTasks(),"synthetic")["alert_id"]
    b.ack_for(school,teacher,alert)
    b.ack_for(school,response,alert)
    with database.get_db() as conn:
        cur=conn.cursor()
        cur.execute("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '2 minutes' WHERE alert_id=%s",(alert,))
        b.queue_backups(cur,alert)
        cur.execute("SELECT backup_queued_at FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s AND recipient_id=%s",(alert,response))
        assert cur.fetchone()["backup_queued_at"] is not None
    # An ordinary teacher cannot claim response coordination or close the event.
    with patch.object(b,"_actor",return_value={"id":teacher}):
        rejected(lambda:b.coordinate(school,alert,b.Confirm(confirmed=True),"synthetic"),403)
        rejected(lambda:b.close(school,alert,b.Confirm(confirmed=True),"synthetic"),403)
    with patch.object(b,"_actor",return_value={"id":response}):
        assert not b.response_team(school,"synthetic")["can_configure"]
        rejected(lambda:b.save_response_team(school,policy,"synthetic"),403)
        assert b.coordinate(school,alert,b.Confirm(confirmed=True),"synthetic")["coordination_accepted"]
        view=b.read_for(school,response)
        assert view["role"]=="response" and any(a["my_coordination"] for a in view["alerts"] if a["alert_id"]==alert)
    rejected(lambda:b.coordinate(school,alert,b.Confirm(confirmed=True),"synthetic"),409)
    with patch.object(b,"_actor",return_value={"id":response}):
        assert b.release_coordination(school,alert,b.Confirm(confirmed=True),"synthetic")["coordination_released"]
        assert b.coordinate(school,alert,b.Confirm(confirmed=True),"synthetic")["coordination_accepted"]
        assert b.all_clear(school,alert,b.AllClear(client_id=uuid.uuid4(),instructions="Synthetic all-clear",hold_confirmed=True),BackgroundTasks(),"synthetic")["server_recorded"]
        next_alert=b.send(school,b.Send(client_id=uuid.uuid4(),audience="everyone",category="other",instructions="Synthetic second drill",hold_confirmed=True),BackgroundTasks(),"synthetic")["alert_id"]
        assert b.coordinate(school,next_alert,b.Confirm(confirmed=True),"synthetic")["coordination_accepted"]
    with patch.object(i,"_actor",return_value={"id":principal}):
        assert i.revoke_response_member(school,response,"synthetic")["response_access_revoked"]
    with patch.object(b,"_actor",return_value={"id":response}):
        rejected(lambda:b.coordinate(school,next_alert,b.Confirm(confirmed=True),"synthetic"),403)
    assert b.coordinate(school,next_alert,b.Confirm(confirmed=True),"synthetic")["coordination_accepted"]
database.close_db_pool()
print("PASS: separate 25-response allowance with ten admins, explicit OTP acceptance, no roster access, role-scoped broadcast, coordinator and revocation, backup escalation after staff receipt")

"""Real PostgreSQL session continuity test. Runs only against disposable localhost DB."""
import os
from urllib.parse import urlparse
from unittest.mock import patch
from fastapi import HTTPException
from datetime import datetime,timezone
import database
from trust_voice_identity import _ensure_identity_schema
from trust_voice_school_safety_registration import _application_schema
from trust_voice_school_safety_consents import POLICY_VERSION
import trust_voice_school_student_device as d
import trust_voice_signaling as v

url=urlparse(database.DATABASE_URL)
assert url.hostname=="127.0.0.1" and url.path=="/verifyd_legacy_ci"
assert not os.environ.get("RESEND_API_KEY")
os.environ.update(VERIFYD_SAFETY_TRAINING_ENABLED="1",VERIFYD_SAFETY_STUDENT_DEVICE_ENABLED="1",VERIFYD_SAFETY_STUDENT_DEVICE_SCHOOL_IDS="session-school",VERIFYD_SAFETY_PERSISTENT_STUDENT_SESSIONS_ENABLED="1",VERIFYD_TRUST_VOICE_ENABLED="1",VERIFYD_TRUST_VOICE_SIGNALING_ENABLED="1",VERIFYD_TRUST_VOICE_SESSION_SECRET="synthetic-only-verifyd-session-regression-1234567890")
_ensure_identity_schema()
_application_schema()
d._schema()
school="session-school"
student="session-student"
guardian="session-guardian"
principal="session-principal"
admin="session-admin"
other="session-outsider"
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
        cur.execute("INSERT INTO verifyd_safety_training_signoffs(signoff_id,school_id,actor_id,kind,subject_id,policy_version) VALUES(%s,%s,%s,%s,%s,%s)",("session-signoff-"+kind,school,ident,kind,subject,POLICY_VERSION))

def rejected(fn, codes):
    try: fn()
    except HTTPException as e:
        assert e.status_code in codes,e.detail
        return
    raise AssertionError("Unauthorized request succeeded")
# Create actual restricted sessions with distinct expiry states; never seed expired records as trusted.
tokens={"active":"synthetic-student-active-token","expired":"synthetic-student-expired-token","revoked":"synthetic-student-revoked-token"}
with database.get_db() as conn:
    cur=conn.cursor()
    for kind,token in tokens.items():
        cur.execute("""INSERT INTO verifyd_safety_student_device_sessions
          (session_hash,school_id,student_id,code_issued_by,expires_at,revoked_at)
          VALUES(%s,%s,%s,%s,
          CASE WHEN %s='expired' THEN NOW()-INTERVAL '1 day' ELSE NOW()+INTERVAL '45 minutes' END,
          CASE WHEN %s='revoked' THEN NOW() ELSE NULL END)""",(d._digest(token),school,student,principal,kind,kind))
assert not d._session(tokens["active"])["persistent"]
assert d.trust_student_device(tokens["active"])["persistent"]
assert d._session(tokens["active"])["persistent"]
assert d._session(tokens["active"])["expires_at"].startswith("9999-")
rejected(lambda:d.trust_student_device(tokens["expired"]),{401})
rejected(lambda:d.trust_student_device(tokens["revoked"]),{401})
# Drop the connection pool and schema cache as on a process restart, not session rows.
database.close_db_pool()
d._ready=False
assert d._session(tokens["active"])["persistent"]
# Turning off enrollment doesn't destroy existing trust.
os.environ["VERIFYD_SAFETY_PERSISTENT_STUDENT_SESSIONS_ENABLED"]="0"
assert d._session(tokens["active"])["persistent"]
rejected(lambda:d.trust_student_device(tokens["active"]),{503})
os.environ["VERIFYD_SAFETY_PERSISTENT_STUDENT_SESSIONS_ENABLED"]="1"
assert d.logout_device(tokens["active"])["revoked"]
rejected(lambda:d._session(tokens["active"]),{401})
# All adult roles use the same persistent, database-bound Voice credential.
adult_tokens={}
for actor in (guardian,principal,admin):
    sid=v._create_persistent_session(actor)
    token=v._sign({"purpose":"trust_voice_session","session_id":sid,"identity_id":actor,"iat":1})
    adult_tokens[actor]=(sid,token)
    assert v._verify_token(token)["identity_id"]==actor
database.close_db_pool()
v._persistent_session_schema_ready=False
for actor,(sid,token) in adult_tokens.items():
    assert v._verify_token(token)["identity_id"]==actor
with database.get_db() as conn:
    conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at=%s WHERE session_id=%s",(datetime.now(timezone.utc).isoformat(),adult_tokens[guardian][0]))
rejected(lambda:v._verify_token(adult_tokens[guardian][1]),{401})
assert v._verify_token(adult_tokens[principal][1])["identity_id"]==principal
assert v._verify_token(adult_tokens[admin][1])["identity_id"]==admin
database.close_db_pool()
print("PASS: real PostgreSQL student trust, restart persistence, expiry and revocation; persistent guardian and staff/admin credentials")

# Verify actual credential issuance, including older clients sending false.
# These synthetic fixtures never send email or call production services.
import trust_voice_school_student_email as e
os.environ.update(VERIFYD_SAFETY_STUDENT_EMAIL_ENABLED="1",VERIFYD_SAFETY_STUDENT_EMAIL_SCHOOL_IDS=school)
with patch.object(d,"_actor",return_value={"id":principal}):
    issued=d.issue_code(school,d.IssueCode(student_id=student),"synthetic")
activated=d.activate_device(d.ActivateCode(student_handle=student,code=issued["code"],remember_device=False))
assert activated["persistent"] is True
assert d._session(activated["session_token"])["persistent"] is True
assert d.logout_device(activated["session_token"])["revoked"]
e._schema()
email="session-persistent@example.invalid"
salt="synthetic-persistent-salt"
code="12345678"
with database.get_db() as conn:
    conn.cursor().execute("""INSERT INTO verifyd_safety_student_email_challenges
      (email_hash,school_id,student_id,salt,code_hash,expires_at)
      VALUES(%s,%s,%s,%s,%s,NOW()+INTERVAL '10 minutes')""",
      (e._digest(email),school,student,salt,e._hash_code(salt,code)))
with patch.object(e,"_candidate",return_value={"school_id":school,"student_id":student}):
    verified=e.verify_email_code(e.EmailVerify(email=email,code=code,remember_device=False))
assert verified["persistent"] is True
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("""SELECT expires_at='infinity'::timestamptz AS persistent,revoked_at
        FROM verifyd_safety_student_device_sessions WHERE session_hash=%s""",(d._digest(verified["session_token"]),))
    row=cur.fetchone()
    assert row["persistent"] and row["revoked_at"] is None
with database.get_db() as conn:
    conn.cursor().execute("DELETE FROM verifyd_safety_student_email_challenges WHERE email_hash=%s",(e._digest(email),))
database.close_db_pool()
print("PASS: both activation and email verification issue persistent student credentials even for legacy false requests")

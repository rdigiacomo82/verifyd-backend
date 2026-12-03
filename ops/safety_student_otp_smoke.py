"""Disposable PostgreSQL OTP quota regression. Never uses real email or production."""
import os
from datetime import datetime,timezone
from urllib.parse import urlparse
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException
import database
import trust_voice_school_student_email as e

url=urlparse(database.DATABASE_URL)
assert url.hostname=="127.0.0.1" and url.path=="/verifyd_legacy_ci"
assert not os.environ.get("RESEND_API_KEY")
os.environ.update(VERIFYD_SAFETY_TRAINING_ENABLED="1",VERIFYD_SAFETY_STUDENT_DEVICE_ENABLED="1",VERIFYD_SAFETY_STUDENT_DEVICE_SCHOOL_IDS="session-school",VERIFYD_SAFETY_STUDENT_EMAIL_ENABLED="1",VERIFYD_SAFETY_STUDENT_EMAIL_SCHOOL_IDS="session-school")
# Reuse synthetic school fixtures from the trusted-session smoke, already committed.
school,student,principal,admin,guardian="session-school","session-student","session-principal","session-admin","session-guardian"
address="otp-student@example.invalid"
child={"school_id":school,"student_id":student}
e._schema()
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("""INSERT INTO verifyd_safety_student_email_challenges
      (email_hash,school_id,student_id,salt,code_hash,sent_at,expires_at,window_start,window_count,used_at)
      VALUES(%s,%s,%s,'synthetic-salt','synthetic-hash',NOW()-INTERVAL '3 minutes',NOW()-INTERVAL '1 minute',NOW()-INTERVAL '4 hours',5,NOW())""",(e._digest(address),school,student))
def quota():
    with database.get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT * FROM verifyd_safety_student_otp_quota WHERE school_id=%s AND student_id=%s",(school,student))
        return cur.fetchone()
def age():
    with database.get_db() as conn:
        cur=conn.cursor()
        cur.execute("UPDATE verifyd_safety_student_otp_quota SET last_sent_at=NOW()-INTERVAL '3 minutes' WHERE school_id=%s AND student_id=%s",(school,student))
        cur.execute("UPDATE verifyd_safety_student_email_challenges SET sent_at=NOW()-INTERVAL '3 minutes' WHERE school_id=%s AND student_id=%s",(school,student))
def request(addr=address):
    return e.request_email_code(e.EmailRequest(email=addr))
def rejected(fn,status):
    try:fn()
    except HTTPException as err: assert err.status_code==status,err.detail
    else:raise AssertionError("unauthorized call succeeded")
with patch.object(e,"_candidate",return_value=child),patch.object(e,"_send_code",return_value=True) as send,patch.object(e,"log") as log:
    # Existing five requests remain charged under new fifteen limit.
    assert request()==e._GENERIC and send.call_count==1 and quota()["window_count"]==6
    request();assert send.call_count==1 and log.info.call_args.args[-1]=="cooldown"
    for i in range(7,16):
        age();request()
        assert quota()["window_count"]==i
    assert send.call_count==10
    age();request("new-student@example.invalid")
    assert send.call_count==10 and log.info.call_args.args[-1]=="quota_exhausted"
    # Same response for an unmatched address; never disclose identity to public callers.
    with patch.object(e,"_candidate",return_value=None):
        assert request("missing@example.invalid")==e._GENERIC
        assert log.info.call_args.args[-1]=="ineligible_or_unmatched"
    # Unauthorized guardian cannot reset; admin reset is scoped and audited.
    with patch.object(e,"_actor",return_value={"id":guardian}):
        rejected(lambda:e.reset_otp_quota(school,e.RevokeEmail(student_id=student),"synthetic"),403)
    with patch.object(e,"_actor",return_value={"id":admin}):
        assert e.reset_otp_quota(school,e.RevokeEmail(student_id=student),"synthetic")["quota_reset"]
        rejected(lambda:e.reset_otp_quota(school,e.RevokeEmail(student_id=student),"synthetic"),429)
    assert quota()["window_count"]==0
    age()
    # Simultaneous requests for this student serialize, even across addresses.
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(request,[address,"new-student@example.invalid"]))
    assert all(x==e._GENERIC for x in results)
    assert send.call_count==11 and quota()["window_count"]==1
    age()
    with patch.object(e,"_send_code",return_value=False):
        request()
        assert log.info.call_args.args[-1]=="provider_failed_or_unconfigured"
    with database.get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT used_at FROM verifyd_safety_student_email_challenges WHERE email_hash=%s",(e._digest(address),))
        assert cur.fetchone()["used_at"] is not None
        cur.execute("SELECT count(*) AS n FROM verifyd_safety_training_audit WHERE school_id=%s AND actor_id=%s AND action='student_otp_quota_reset' AND object_id=%s",(school,admin,student))
        assert cur.fetchone()["n"]==1
    # No sensitive values in diagnostic events.
    assert all("@" not in str(c) and student not in str(c) for c in log.info.call_args_list)
database.close_db_pool()
print("PASS: migrated 5/15 quota, 15 limit, cooldown, same-student concurrency, scoped audited reset, generic response and provider failure")

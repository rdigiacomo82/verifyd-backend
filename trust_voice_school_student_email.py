"""Email-verified, TEST-only supervised student Safety sign-in.

This is deliberately separate from VeriFYD /voice authentication. A school roster
email is NOT a verified credential until its mailbox code is successfully checked.
Never creates an active identity, changes the child's internal email sentinel,
or grants calling, SMS, 911, or non-school access.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from trust_voice_school_enrollment_access import in_enrollment_scope
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from database import get_db, is_valid_email
from trust_voice_school_safety_training import _actor, _audit
from trust_voice_school_safety_registration import _school_admin
from trust_voice_school_student_device import (
    _pilot, _school_allowed, _schema as _device_schema,
    _guardian_ready, _supervised, _digest, SESSION_MINUTES, _remember_student_device,
)

router = APIRouter(prefix="/trust-voice/school-safety/student-devices/email",
                   tags=["TEST Supervised Student Email"])
_GENERIC = {"ok": True, "test_only": True,
            "message": "If this is a verified school-approved student email, a sign-in code may be sent.",
            "no_account_information_disclosed": True}
_MAX_DAILY = 15
_COOLDOWN_SECONDS = 120
log = logging.getLogger("verifyd.safety.student_email")


def _enabled():
    _pilot()  # Existing default-off supervised-device feature gate
    if os.getenv("VERIFYD_SAFETY_STUDENT_EMAIL_ENABLED", "0").strip().lower() not in (
        "1", "true", "yes", "on"
    ):
        raise HTTPException(503, detail={"error": "student_email_test_pilot_not_enabled"})


def _allow_email_school(school_id: str, cur=None):
    _school_allowed(school_id, cur)
    allowed = {v.strip() for v in
               os.getenv("VERIFYD_SAFETY_STUDENT_EMAIL_SCHOOL_IDS", "").split(",") if v.strip()}
    if not in_enrollment_scope(school_id, allowed, cur):
        raise HTTPException(403, detail={"error": "student_email_school_not_authorized"})


def _schema():
    _device_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_student_email_bindings (
            school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id) ON DELETE CASCADE,
            student_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
            email_lower TEXT NOT NULL UNIQUE,
            verified_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            revoked_at TIMESTAMPTZ,
            PRIMARY KEY (school_id, student_id)
        )""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_student_email_challenges (
            email_hash TEXT PRIMARY KEY,
            school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id) ON DELETE CASCADE,
            student_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
            salt TEXT NOT NULL, code_hash TEXT NOT NULL,
            sent_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at TIMESTAMPTZ NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            window_start TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            window_count INTEGER NOT NULL DEFAULT 1,
            used_at TIMESTAMPTZ
        )""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_student_otp_quota (
            school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id) ON DELETE CASCADE,
            student_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
            window_start TIMESTAMPTZ NOT NULL,
            window_count INTEGER NOT NULL CHECK (window_count>=0),
            last_sent_at TIMESTAMPTZ,
            last_reset_at TIMESTAMPTZ,
            PRIMARY KEY(school_id,student_id)
        )""")


class EmailRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)

    @field_validator("email")
    @classmethod
    def normalize(cls, value: str) -> str:
        email = value.strip().lower()
        if not is_valid_email(email):
            raise ValueError("invalid_school_student_email")
        return email


class EmailVerify(EmailRequest):
    code: str = Field(pattern=r"^[0-9]{8}$")
    remember_device: bool = True


class RevokeEmail(BaseModel):
    student_id: str = Field(min_length=5, max_length=100)


def _candidate(cur, email: str):
    """Return exactly one authorized managed student; never trust client identity.

    Shared addresses, stale students and adult/guardian account emails are not
    eligible for direct student email authentication.
    """
    cur.execute("""SELECT s.school_id,s.local_ref,s.student_identity_id
        FROM verifyd_safety_managed_students s
        JOIN verifyd_safety_managed_student_contacts c
          ON c.school_id=s.school_id AND c.local_ref=s.local_ref
        JOIN verifyd_identities i
          ON i.id=s.student_identity_id AND i.status='supervised_child'
        JOIN verifyd_safety_training_members m
          ON m.school_id=s.school_id AND m.identity_id=s.student_identity_id
         AND m.role='student'
        WHERE lower(c.student_email)=%s AND s.enrollment_status='school_approved'
        LIMIT 2""", (email,))
    rows = cur.fetchall()
    if len(rows) != 1:
        return None
    row = rows[0]
    school_id, student_id = str(row["school_id"]), str(row["student_identity_id"])
    try:
        _allow_email_school(school_id, cur)
        _supervised(cur, school_id, student_id)
        _guardian_ready(cur, school_id, student_id)
    except HTTPException:
        return None
    cur.execute("""SELECT 1 FROM verifyd_identities
        WHERE email_lower=%s LIMIT 1""", (email,))
    if cur.fetchone():
        return None
    cur.execute("""SELECT 1 FROM verifyd_safety_managed_student_contacts
        WHERE primary_guardian_email=%s OR backup_guardian_email=%s LIMIT 1""",
                (email, email))
    if cur.fetchone():
        return None
    cur.execute("""SELECT 1 FROM verifyd_safety_student_email_bindings
        WHERE email_lower=%s AND (school_id<>%s OR student_id<>%s)
        LIMIT 1""", (email, school_id, student_id))
    if cur.fetchone():
        return None
    return {"school_id": school_id, "student_id": student_id}


def _hash_code(salt: str, code: str) -> str:
    return hashlib.sha256((salt + ":" + code).encode("ascii")).hexdigest()


def _send_code(email: str, code: str) -> bool:
    """Send only a generic, non-identifying TEST code; do not log student PII."""
    key = os.getenv("RESEND_API_KEY", "").strip()
    if not key:
        return False
    try:
        import resend
        resend.api_key = key
        msg = ("VeriFYD Safety TEST sign-in code: " + code +
               ". Expires in 10 minutes. Only use this code if you requested it. "
               "This does not contact emergency services.")
        result = resend.Emails.send({
            "from": "VeriFYD Safety <noreply@vfvid.com>",
            "to": [email],
            "subject": "VeriFYD Safety TEST sign-in code",
            "text": msg,
            "html": ("<p>Your <strong>VeriFYD Safety TEST</strong> sign-in code is:</p>"
                     "<p style='font-size:28px;letter-spacing:4px'><strong>" +
                     html.escape(code) + "</strong></p>"
                     "<p>Expires in 10 minutes. This is not a live emergency service. "
                     "Ignore the message if you did not request it.</p>"),
        })
        return bool(result and (result.get("id") if isinstance(result, dict) else
                                getattr(result, "id", None)))
    except Exception:
        return False


def _quota_lock(cur, school_id, student_id):
    # Seed once from the legacy challenge counters; switching email addresses
    # cannot create a new allowance. Concurrent first requests serialize on the
    # unique quota row. No existing verification challenge or session is changed.
    cur.execute("""INSERT INTO verifyd_safety_student_otp_quota
        (school_id,student_id,window_start,window_count,last_sent_at)
        SELECT %s,%s,
          COALESCE(MIN(window_start) FILTER (WHERE window_start>NOW()-INTERVAL '1 day'),NOW()),
          COALESCE(SUM(window_count) FILTER (WHERE window_start>NOW()-INTERVAL '1 day'),0),
          MAX(sent_at)
        FROM verifyd_safety_student_email_challenges
        WHERE school_id=%s AND student_id=%s
        ON CONFLICT(school_id,student_id) DO NOTHING""",
        (school_id,student_id,school_id,student_id))
    cur.execute("""SELECT window_start,window_count,last_sent_at,last_reset_at
        FROM verifyd_safety_student_otp_quota
        WHERE school_id=%s AND student_id=%s FOR UPDATE""",(school_id,student_id))
    return cur.fetchone()


@router.post("/request", status_code=202)
def request_email_code(payload: EmailRequest):
    _enabled()
    _schema()
    email = payload.email
    email_hash = _digest(email)
    code_str = f"{secrets.randbelow(100000000):08d}"
    salt = secrets.token_hex(16)
    send = False
    outcome = "ineligible_or_unmatched"
    with get_db() as conn:
        cur = conn.cursor()
        child = _candidate(cur, email)
        if child is not None:
            sid,student_id=child["school_id"],child["student_id"]
            quota=_quota_lock(cur,sid,student_id)
            # Also retain the mailbox cooldown if a school changes its assignment.
            cur.execute("""SELECT sent_at FROM verifyd_safety_student_email_challenges
                WHERE email_hash=%s FOR UPDATE""",(email_hash,))
            previous=cur.fetchone()
            now=datetime.now(timezone.utc)
            same_window=now-quota["window_start"]<timedelta(days=1)
            count=quota["window_count"] if same_window else 0
            recent=any(t and (now-t).total_seconds()<_COOLDOWN_SECONDS
                for t in (quota["last_sent_at"],previous["sent_at"] if previous else None))
            if recent:
                outcome="cooldown"
            elif count>=_MAX_DAILY:
                outcome="quota_exhausted"
            else:
                cur.execute("""UPDATE verifyd_safety_student_otp_quota
                    SET window_start=%s,window_count=%s,last_sent_at=%s
                    WHERE school_id=%s AND student_id=%s""",
                    (quota["window_start"] if same_window else now,count+1,now,sid,student_id))
                cur.execute("""INSERT INTO verifyd_safety_student_email_challenges
                    (email_hash,school_id,student_id,salt,code_hash,expires_at,
                     window_start,window_count)
                    VALUES(%s,%s,%s,%s,%s,NOW()+INTERVAL '10 minutes',%s,%s)
                    ON CONFLICT(email_hash) DO UPDATE SET
                       school_id=EXCLUDED.school_id,student_id=EXCLUDED.student_id,
                       salt=EXCLUDED.salt,code_hash=EXCLUDED.code_hash,
                       sent_at=NOW(),expires_at=EXCLUDED.expires_at,
                       attempts=0,used_at=NULL,
                       window_start=EXCLUDED.window_start,window_count=EXCLUDED.window_count""",
                    (email_hash,sid,student_id,salt,_hash_code(salt,code_str),
                     quota["window_start"] if same_window else now,count+1))
                send=True
    if send:
        if _send_code(email,code_str):
            outcome="provider_accepted"
        else:
            outcome="provider_failed_or_unconfigured"
            # Failed sends consume the request allowance but cannot be redeemed.
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_safety_student_email_challenges
                    SET used_at=NOW() WHERE email_hash=%s AND code_hash=%s AND used_at IS NULL""",
                    (email_hash,_hash_code(salt,code_str)))
    # Fixed outcome vocabulary only: no email, handle, hash, code, token or exception body.
    log.info("student_otp_request outcome=%s",outcome)
    return dict(_GENERIC)


@router.post("/schools/{school_id}/reset-otp-quota")
def reset_otp_quota(school_id:str,payload:RevokeEmail,authorization:Optional[str]=Header(default=None)):
    _enabled()
    _allow_email_school(school_id)
    actor=_actor(authorization)
    _schema()
    with get_db() as conn:
        cur=conn.cursor()
        _school_admin(cur,school_id,str(actor["id"]))
        _supervised(cur,school_id,payload.student_id)
        quota=_quota_lock(cur,school_id,payload.student_id)
        now=datetime.now(timezone.utc)
        if quota["last_reset_at"] and now-quota["last_reset_at"]<timedelta(days=1):
            raise HTTPException(429,detail={"error":"student_otp_reset_limit","message":"A quota reset is allowed once per student per 24 hours."})
        # The reset does not change last_sent_at, any code, attempts, or existing sessions.
        cur.execute("""UPDATE verifyd_safety_student_otp_quota
            SET window_start=NOW(),window_count=0,last_reset_at=NOW()
            WHERE school_id=%s AND student_id=%s""",(school_id,payload.student_id))
        _audit(cur,school_id,str(actor["id"]),"student_otp_quota_reset",payload.student_id)
    log.info("student_otp_quota_reset outcome=success")
    return {"ok":True,"test_only":True,"daily_limit":_MAX_DAILY,"cooldown_seconds":_COOLDOWN_SECONDS,
            "quota_reset":True}


@router.post("/verify")
def verify_email_code(payload: EmailVerify):
    _enabled()
    _schema()
    email_hash = _digest(payload.email)
    result = None
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT school_id,student_id,salt,code_hash,attempts,
                       expires_at,used_at
            FROM verifyd_safety_student_email_challenges
            WHERE email_hash=%s FOR UPDATE""", (email_hash,))
        challenge = cur.fetchone()
        if challenge:
            cur.execute("""UPDATE verifyd_safety_student_email_challenges
                SET attempts=attempts+1 WHERE email_hash=%s""", (email_hash,))
            valid = (challenge["used_at"] is None
                     and challenge["expires_at"] > datetime.now(timezone.utc)
                     and challenge["attempts"] < 5
                     and hmac.compare_digest(challenge["code_hash"],
                                             _hash_code(challenge["salt"],payload.code)))
            if valid:
                child = _candidate(cur,payload.email)
                if (child and child["school_id"] == str(challenge["school_id"])
                        and child["student_id"] == str(challenge["student_id"])):
                    cur.execute("""SELECT identity_id FROM verifyd_safety_training_members
                        WHERE school_id=%s AND role='principal'
                        ORDER BY verified_at DESC LIMIT 1""", (child["school_id"],))
                    principal = cur.fetchone()
                    if principal:
                        try:
                            _school_admin(cur,child["school_id"],str(principal["identity_id"]))
                        except HTTPException:
                            principal = None
                    if principal:
                        cur.execute("""INSERT INTO verifyd_safety_student_email_bindings
                            (school_id,student_id,email_lower,verified_at,revoked_at)
                            VALUES(%s,%s,%s,NOW(),NULL)
                            ON CONFLICT(school_id,student_id) DO UPDATE SET
                            email_lower=EXCLUDED.email_lower,verified_at=NOW(),revoked_at=NULL""",
                            (child["school_id"],child["student_id"],payload.email))
                        cur.execute("""UPDATE verifyd_safety_student_email_challenges
                            SET used_at=NOW() WHERE email_hash=%s""",(email_hash,))
                        session = secrets.token_urlsafe(32)
                        persistent = _remember_student_device(payload.remember_device)
                        cur.execute("""INSERT INTO verifyd_safety_student_device_sessions
                            (session_hash,school_id,student_id,code_issued_by,expires_at,
                             auth_method,bound_email)
                            VALUES(%s,%s,%s,%s,CASE WHEN %s THEN 'infinity'::timestamptz ELSE NOW()+INTERVAL '45 minutes' END,
                             'student_email',%s)
                            RETURNING expires_at""",
                            (_digest(session),child["school_id"],child["student_id"],
                             str(principal["identity_id"]),persistent,payload.email))
                        expires = cur.fetchone()["expires_at"]
                        _audit(cur,child["school_id"],child["student_id"],
                               "student_email_test_session_verified",child["student_id"])
                        result = {"ok":True,"test_only":True,"restricted_safety_only":True,
                                  "email_verified_for_safety":True,
                                  "session_token":session,"expires_at":expires.isoformat(),"persistent":persistent,
                                  "school_id":child["school_id"],"normal_voice_login_enabled":False,
                                  "emergency_dispatch":False}
    if result is None:
        raise HTTPException(403,detail={"error":"invalid_or_expired_school_student_email_code"})
    return result


@router.post("/schools/{school_id}/revoke")
def revoke_email_access(school_id: str,payload: RevokeEmail,
                        authorization: Optional[str]=Header(default=None)):
    _enabled()
    _allow_email_school(school_id)
    actor = _actor(authorization)
    _schema()
    with get_db() as conn:
        cur=conn.cursor()
        _school_admin(cur,school_id,str(actor["id"]))
        _supervised(cur,school_id,payload.student_id)
        cur.execute("""UPDATE verifyd_safety_student_email_bindings
            SET revoked_at=NOW() WHERE school_id=%s AND student_id=%s""",
            (school_id,payload.student_id))
        cur.execute("""UPDATE verifyd_safety_student_email_challenges
            SET used_at=NOW() WHERE school_id=%s AND student_id=%s""",
            (school_id,payload.student_id))
        cur.execute("""UPDATE verifyd_safety_student_device_sessions
            SET revoked_at=NOW() WHERE school_id=%s AND student_id=%s
              AND revoked_at IS NULL""",(school_id,payload.student_id))
        _audit(cur,school_id,str(actor["id"]),"student_email_test_access_revoked",payload.student_id)
    return {"ok":True,"test_only":True,"revoked":True}

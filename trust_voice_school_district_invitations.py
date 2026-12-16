"""Principal-originated, identity-bound district invitations. Default off.

No school-wide district grant: each recipient must hold verified district
membership, accept the invitation and receive explicit principal approval.
"""
import os
import re
import uuid
import secrets
import json
import logging
from urllib.error import HTTPError, URLError
from urllib import request as urlrequest
from typing import Optional, Literal
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db, is_valid_email
from trust_voice_school_district_registration import prepare
from trust_voice_school_safety_training import _operator
from trust_voice_school_safety_registration import _school_admin
from trust_voice_school_comms_extensions_policy import enabled

router=APIRouter(prefix="/trust-voice/school-safety",tags=["District invitations"])
log=logging.getLogger(__name__)

def fail(status,code):
    raise HTTPException(status,detail={"error":code})

def setup(authorization):
    if os.getenv("VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED","").lower() not in {"1","true","yes","on"}:
        fail(404,"not_found")
    actor=prepare(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_district_invites_v1'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_invitations (
            invitation_id TEXT PRIMARY KEY,
            school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
            invited_by TEXT NOT NULL REFERENCES verifyd_identities(id),
            full_name TEXT NOT NULL,email TEXT NOT NULL,handle_lower TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL CHECK(role IN ('superintendent','deputy','safety_coordinator','communications')),
            recipient_id TEXT REFERENCES verifyd_identities(id),
            district_id TEXT REFERENCES verifyd_safety_districts(district_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW()+interval '7 days',
            accepted_at TIMESTAMPTZ,approved_at TIMESTAMPTZ,
            approved_by TEXT REFERENCES verifyd_identities(id),
            revoked_at TIMESTAMPTZ,
            email_status TEXT NOT NULL DEFAULT 'pending'
        )""")
        cur.execute("""ALTER TABLE verifyd_safety_district_invitations
            ADD COLUMN IF NOT EXISTS email_attempts INTEGER NOT NULL DEFAULT 1,
            ADD COLUMN IF NOT EXISTS email_last_attempt_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS email_failure_category TEXT""")
        cur.execute("""ALTER TABLE verifyd_safety_district_invitations
            ADD COLUMN IF NOT EXISTS conditional_approved_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS conditional_approved_by TEXT REFERENCES verifyd_identities(id)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS district_invitation_school_idx
            ON verifyd_safety_district_invitations(school_id,created_at)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS district_invitation_email_idx
            ON verifyd_safety_district_invitations(email)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_member_requests (
            invitation_id TEXT PRIMARY KEY REFERENCES verifyd_safety_district_invitations(invitation_id),
            identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
            district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
            authority_reference TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','approved','rejected')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            reviewed_at TIMESTAMPTZ, reviewed_by TEXT REFERENCES verifyd_identities(id))""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_school_approvals(
            invitation_id TEXT PRIMARY KEY REFERENCES verifyd_safety_district_invitations(invitation_id),
            district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
            identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
            leader_id TEXT NOT NULL REFERENCES verifyd_identities(id), role TEXT NOT NULL,
            approved_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), attempted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            attempts INTEGER NOT NULL DEFAULT 1, email_status TEXT NOT NULL)""")
        district_team_schema(cur)
    return actor

def principal(cur,sid,aid):
    if not enabled(sid,"district_connect"):
        fail(404,"not_found")
    if _school_admin(cur,sid,aid)!="principal":
        fail(403,"principal_required")

class Invite(BaseModel):
    full_name:str=Field(min_length=2,max_length=150)
    email:str=Field(min_length=6,max_length=254)
    handle:str=Field(default="",max_length=40)
    role:Literal["superintendent","deputy","safety_coordinator","communications"]

class Acceptance(BaseModel):
    district_id:str=Field(min_length=1,max_length=128)

def member(cur,did,aid,role):
    cur.execute("""SELECT 1 FROM verifyd_safety_district_members m
        JOIN verifyd_safety_districts d ON d.district_id=m.district_id
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE m.district_id=%s AND m.identity_id=%s AND m.role=%s
        AND i.status='active' AND i.email_verified
        AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
        AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL
        AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL""",
        (did,aid,role))
    return bool(cur.fetchone())

def send_invitation_email(iid,email,*,approved_handle=None):
    # Stable provider idempotency key and identical message for all retries.
    # Never log recipients, message contents, URLs, provider bodies or secrets.
    try:
        key=os.getenv("RESEND_API_KEY","").strip()
        if not key:
            return "failed","resend_not_configured"
        data=json.dumps({"from":"VeriFYD Safety <noreply@vfvid.com>","to":[email],
            "subject":"VeriFYD Safety district invitation",
            "text":("Your superintendent has invited you to join district administration. Sign in with the invited verified email at https://vfvid.com/Safety/district/setup?invitation="+iid+" . If you have no account, verify your email to receive a handle. Accept the invitation; your superintendent approves district membership. School access is separate." if iid.startswith("dteam_") else "A school principal has invited you to register as a district representative. Sign in with this verified email at https://vfvid.com/Safety/district/setup?invitation="+iid+" . If you have no account, verify your email to receive a new handle. Independent district verification and school approval are required. No school access has been granted.")}).encode()
        if approved_handle:
            data=json.dumps({"from":"VeriFYD Safety <noreply@vfvid.com>","to":[email],
                "subject":"Your VeriFYD Safety district role is approved",
                "text":("Your superintendent approved your district role. Your VeriFYD ID is @"+
                    approved_handle.lstrip("@")+".\n\nSign in with this email address, then select "
                    "Accept role and school connection under My district invitations.\n"
                    "https://vfvid.com/Safety/district/setup?invitation="+iid+
                    "\n\nIf you were not expecting this invitation, contact your school before accepting.")}).encode()
            iid="district-role-"+iid
        req=urlrequest.Request("https://api.resend.com/emails",data=data,method="POST",
            headers={"Authorization":"Bearer "+key,"Content-Type":"application/json",
                "User-Agent":"VeriFYD-Safety-Transactional/1.0","Idempotency-Key":iid})
        with urlrequest.urlopen(req,timeout=8) as resp:
            if not 200<=resp.status<300:
                return "failed","provider_rejected"
            provider_id=json.loads(resp.read(4096)).get("id")
            if not provider_id:
                return "failed","provider_response_missing_id"
        return "provider_accepted",None
    except HTTPError as exc:
        return "failed","provider_http_"+str(exc.code) if 400<=exc.code<=599 else "provider_http_other"
    except (URLError,TimeoutError):
        return "failed","provider_network_error"
    except Exception:
        return "failed","provider_other_error"


@router.post("/schools/{school_id}/district-invitations")
def invite(school_id:str,payload:Invite,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    email=payload.email.strip().lower()
    handle=payload.handle.strip().lstrip("@").lower()
    name=payload.full_name.strip()
    if not is_valid_email(email) or not name or (handle and not re.fullmatch(r"[a-z0-9_.-]{1,40}",handle)):
        fail(422,"invalid_invitation")
    if email==str(actor.get("email_lower") or "").lower():
        fail(403,"self_invitation_forbidden")
    with get_db() as conn:
        cur=conn.cursor();principal(cur,school_id,aid)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_invites:"+school_id,))
        cur.execute("""SELECT *,COALESCE(email_last_attempt_at,created_at)>NOW()-interval '60 seconds' AS cooling
            FROM verifyd_safety_district_invitations
            WHERE school_id=%s AND email=%s AND revoked_at IS NULL
            AND (approved_at IS NOT NULL OR expires_at>NOW()) FOR UPDATE""",(school_id,email))
        existing=cur.fetchone()
        retry=False
        if existing:
            # Only recover a failed, unaccepted, unchanged invitation. Do not
            # create another record, extend expiration or grant any access.
            if (existing["email_status"]!="failed" or existing["accepted_at"] or existing["approved_at"]
                or existing["role"]!=payload.role or existing["full_name"]!=name
                or existing["handle_lower"]!=handle):
                fail(409,"existing_invitation")
            if existing["email_attempts"]>=3 or existing["cooling"]:
                fail(429,"district_invitation_retry_limit")
            iid=existing["invitation_id"];retry=True
            cur.execute("""UPDATE verifyd_safety_district_invitations SET email_status='sending',
                email_attempts=email_attempts+1,email_last_attempt_at=NOW(),email_failure_category=NULL
                WHERE invitation_id=%s""",(iid,))
        else:
            cur.execute("""SELECT COUNT(*) AS n FROM verifyd_safety_district_invitations
                WHERE school_id=%s AND created_at>NOW()-interval '24 hours'""",(school_id,))
            if cur.fetchone()["n"]>=5:
                fail(429,"district_invitation_daily_limit")
            if handle:
                cur.execute("""SELECT 1 FROM verifyd_identities WHERE email_lower=%s
                    AND handle_lower=%s AND status='active' AND email_verified""",(email,handle))
                if not cur.fetchone():
                    fail(422,"invitation_handle_email_mismatch")
            iid="dinv_"+uuid.uuid4().hex
            cur.execute("""INSERT INTO verifyd_safety_district_invitations
                (invitation_id,school_id,invited_by,full_name,email,handle_lower,role,email_status,email_last_attempt_at)
                VALUES(%s,%s,%s,%s,%s,%s,%s,'sending',NOW())""",(iid,school_id,aid,name,email,handle,payload.role))
    status,category=send_invitation_email(iid,email)
    if category:
        log.warning("district_invitation_email_failed category=%s",category)
    with get_db() as conn:
        conn.cursor().execute("""UPDATE verifyd_safety_district_invitations
            SET email_status=%s,email_failure_category=%s WHERE invitation_id=%s AND email_status='sending'""",
            (status,category,iid))
    return {"ok":True,"invitation_id":iid,"email_status":status,"email_retried":retry,
            "handle_status":"provided" if handle else "assigned_after_verification","school_access_granted":False}


@router.get("/schools/{school_id}/district-invitations")
def school_invites(school_id:str,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization)
    with get_db() as conn:
        cur=conn.cursor();principal(cur,school_id,str(actor["id"]))
        cur.execute("""SELECT v.invitation_id,v.full_name,v.email,v.handle_lower,v.role,v.created_at,v.expires_at,
            v.accepted_at,v.approved_at,v.revoked_at,v.email_status,v.email_attempts,v.email_failure_category,
            v.conditional_approved_at,v.conditional_approved_by,
            a.status AS connection_application_status,a.connection_requested_at
            FROM verifyd_safety_district_invitations v
            LEFT JOIN LATERAL (SELECT status,connection_requested_at FROM verifyd_safety_district_applications
                WHERE invitation_id=v.invitation_id ORDER BY created_at DESC LIMIT 1) a ON TRUE
            WHERE v.school_id=%s ORDER BY v.created_at DESC LIMIT 100""",(school_id,))
        rows=[dict(r) for r in cur.fetchall()]
        # A badge counts only school-side work, not a recipient's remaining
        # verification. Keep the previous informational totals for older clients.
        cur.execute("""SELECT
            COUNT(*) FILTER (WHERE approved_at IS NULL AND accepted_at IS NOT NULL) AS approval_count,
            COUNT(*) FILTER (WHERE approved_at IS NULL AND accepted_at IS NULL) AS waiting_count,
            COUNT(*) FILTER (WHERE approved_at IS NULL AND accepted_at IS NULL AND email_status='failed') AS failed_count,
            COUNT(*) FILTER (WHERE approved_at IS NULL AND accepted_at IS NULL AND conditional_approved_at IS NULL) AS advance_count,
            COUNT(*) FILTER (WHERE approved_at IS NULL AND accepted_at IS NULL AND conditional_approved_at IS NOT NULL) AS advance_recorded_count,
            COUNT(*) FILTER (WHERE approved_at IS NULL AND
                (accepted_at IS NOT NULL OR conditional_approved_at IS NULL OR email_status='failed')) AS action_count,
            COUNT(*) FILTER (WHERE approved_at IS NOT NULL OR conditional_approved_at IS NOT NULL) AS configured_count
            FROM verifyd_safety_district_invitations
            WHERE school_id=%s AND revoked_at IS NULL
            AND (approved_at IS NOT NULL OR expires_at>NOW())""",(school_id,))
        counts=cur.fetchone()
    return {"ok":True,"invitations":rows,"pending_approval_count":counts["approval_count"],
            "pending_recipient_count":counts["waiting_count"],
            "pending_invitation_count":counts["approval_count"]+counts["waiting_count"],
            "pending_email_failure_count":counts["failed_count"],
            "pending_advance_approval_count":counts["advance_count"],
            "conditional_approval_waiting_count":counts["advance_recorded_count"],
            "principal_action_count":counts["action_count"],
            "configured_invitation_count":counts["configured_count"]}

@router.get("/districts/invitations/mine")
def my_invites(authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization)
    email=str(actor.get("email_lower") or "").lower()
    handle=str(actor.get("handle_lower") or "").lower()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT v.invitation_id,v.role,v.created_at,v.expires_at,v.accepted_at,v.approved_at,
            v.conditional_approved_at,s.school_name,
            a.application_id AS connection_application_id,a.status AS connection_application_status,
            recovery.recovery_id,recovery.display_name AS recovery_district_name,
            EXISTS(SELECT 1 FROM verifyd_safety_district_applications legacy
                WHERE legacy.status='pending' AND legacy.invitation_id IS NULL
                AND lower(legacy.office_email)=v.email AND legacy.applicant_id<>%s)
                AS prior_application_needs_review,
            d.district_id AS linked_district_id,d.display_name AS district_name,
            q.status AS membership_request_status,m.verified_at AS membership_verified_at,
            m.accepted_at AS membership_accepted_at,
            EXISTS(SELECT 1 FROM verifyd_safety_district_school_approvals x
              WHERE x.invitation_id=v.invitation_id AND x.district_id=d.district_id
              AND x.identity_id=%s AND x.role=v.role AND v.accepted_at IS NULL) AS leader_approved
            FROM verifyd_safety_district_invitations v
            JOIN verifyd_safety_training_schools s ON s.school_id=v.school_id
            LEFT JOIN LATERAL (SELECT r.recovery_id,source.display_name
                FROM verifyd_safety_district_application_recoveries r
                JOIN verifyd_safety_district_applications source ON source.application_id=r.source_application_id
                WHERE r.invitation_id=v.invitation_id AND r.recipient_id=%s
                AND r.confirmed_at IS NULL AND source.status='pending'
                AND lower(source.office_email)=v.email LIMIT 1) recovery ON TRUE
            LEFT JOIN LATERAL (SELECT application_id,status FROM verifyd_safety_district_applications
                WHERE invitation_id=v.invitation_id AND applicant_id=%s
                ORDER BY created_at DESC LIMIT 1) a ON TRUE
            LEFT JOIN verifyd_safety_district_school_links l ON l.school_id=v.school_id AND l.revoked_at IS NULL
                AND l.verified_at IS NOT NULL AND l.verified_by IS NOT NULL AND l.dashboard_allowed
                AND l.school_accepted_at IS NOT NULL AND l.district_accepted_at IS NOT NULL
            LEFT JOIN verifyd_safety_districts d ON d.district_id=l.district_id AND d.revoked_at IS NULL
                AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL
            LEFT JOIN verifyd_safety_district_member_requests q ON q.invitation_id=v.invitation_id
            LEFT JOIN verifyd_safety_district_members m ON m.district_id=d.district_id AND m.identity_id=%s
                AND m.role=v.role AND m.revoked_at IS NULL AND m.verified_by IS NOT NULL
            WHERE v.email=%s AND (v.handle_lower='' OR v.handle_lower=%s) AND v.revoked_at IS NULL
            AND (v.recipient_id IS NULL OR v.recipient_id=%s)
            AND (v.approved_at IS NOT NULL OR v.expires_at>NOW()) ORDER BY v.created_at DESC LIMIT 100""",(str(actor["id"]),str(actor["id"]),str(actor["id"]),str(actor["id"]),str(actor["id"]),email,handle,str(actor["id"])))
        rows=[dict(r) for r in cur.fetchall()]
        cur.execute("""SELECT COUNT(*) AS n FROM verifyd_safety_district_invitations
            WHERE email=%s AND (handle_lower='' OR handle_lower=%s)
            AND recipient_id IS NULL AND accepted_at IS NULL AND revoked_at IS NULL AND expires_at>NOW()""",(email,handle))
        count=cur.fetchone()["n"]
    return {"ok":True,"invitations":rows,"pending_acceptance_count":count}

def current_principal(cur,school_id,principal_id):
    if not principal_id:
        return False
    cur.execute("""SELECT 1 FROM verifyd_identities WHERE id=%s
        AND status='active' AND email_verified""",(principal_id,))
    if not cur.fetchone():
        return False
    try:
        principal(cur,school_id,principal_id)
    except HTTPException:
        return False
    return True


def finalize_principal_approval(cur,school_id,row,principal_id):
    # Caller holds the invitation lock. An advance approval is never itself
    # an access grant. Recheck current principal, recipient and district role.
    if (not row["accepted_at"] or row["recipient_id"]==principal_id
        or not current_principal(cur,school_id,principal_id)
        or not member(cur,row["district_id"],row["recipient_id"],row["role"])):
        return False
    cur.execute("""SELECT 1 FROM verifyd_identities WHERE id=%s
        AND status='active' AND email_verified AND email_lower=%s
        AND (%s='' OR handle_lower=%s)""",
        (row["recipient_id"],row["email"],row["handle_lower"],row["handle_lower"]))
    if not cur.fetchone():
        return False
    # Owner agreement verification remains a separate mandatory gate for a
    # new school link. Never replace an existing, conflicting or revoked link.
    cur.execute("""INSERT INTO verifyd_safety_district_school_links
        (school_id,district_id,proposed_by,school_accepted_at,district_accepted_at)
        VALUES(%s,%s,%s,NOW(),NOW()) ON CONFLICT(school_id) DO NOTHING""",
        (school_id,row["district_id"],principal_id))
    cur.execute("SELECT district_id,revoked_at FROM verifyd_safety_district_school_links WHERE school_id=%s FOR UPDATE",(school_id,))
    link=cur.fetchone()
    if not link or link["district_id"]!=row["district_id"] or link["revoked_at"]:
        return False
    cur.execute("""UPDATE verifyd_safety_district_invitations SET approved_at=COALESCE(approved_at,NOW()),
        approved_by=COALESCE(approved_by,%s) WHERE invitation_id=%s""",(principal_id,row["invitation_id"]))
    return True


@router.post("/schools/{school_id}/district-invitations/{invitation_id}/preapprove")
def preapprove(school_id:str,invitation_id:str,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor();principal(cur,school_id,aid)
        cur.execute("""SELECT * FROM verifyd_safety_district_invitations WHERE school_id=%s
            AND invitation_id=%s AND revoked_at IS NULL AND expires_at>NOW() FOR UPDATE""",
            (school_id,invitation_id))
        row=cur.fetchone()
        if not row or row["email"]==str(actor.get("email_lower") or "").lower() or row["recipient_id"]==aid:
            fail(403,"distinct_current_invitation_required")
        if row["approved_at"]:
            fail(409,"invitation_already_approved")
        if row["accepted_at"]:
            fail(409,"use_final_principal_approval")
        cur.execute("""UPDATE verifyd_safety_district_invitations SET
            conditional_approved_at=NOW(),conditional_approved_by=%s WHERE invitation_id=%s""",
            (aid,invitation_id))
    return {"ok":True,"conditional_approval_recorded":True,
            "school_access_granted":False,"recipient_acceptance_required":True}


class ConnectionRequest(BaseModel, extra="forbid"):
    display_name: str = Field(min_length=3,max_length=150)
    office_email: str = Field(min_length=6,max_length=254)
    office_phone: str = Field(min_length=10,max_length=32)
    authority_reference: str = Field(min_length=10,max_length=800)
    confirm_connection: Literal[True]


@router.post("/districts/invitations/{invitation_id}/request-connection")
def request_connection(invitation_id:str,payload:ConnectionRequest,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    email=str(actor.get("email_lower") or "").lower()
    handle=str(actor.get("handle_lower") or "").lower()
    office=payload.office_email.strip().lower()
    if office!=email or not is_valid_email(office) or len(payload.display_name.strip())<3 or len(payload.authority_reference.strip())<10 or len(re.sub(r"\D","",payload.office_phone))<10:
        fail(422,"connection_requires_invited_verified_email_and_authority_reference")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_application:"+aid,))
        cur.execute("""SELECT * FROM verifyd_safety_district_invitations
            WHERE invitation_id=%s AND role='superintendent' AND email=%s
            AND (handle_lower='' OR handle_lower=%s)
            AND (recipient_id IS NULL OR recipient_id=%s)
            AND revoked_at IS NULL AND expires_at>NOW() AND accepted_at IS NULL
            AND approved_at IS NULL FOR UPDATE""",(invitation_id,email,handle,aid))
        v=cur.fetchone()
        if not v or v["invited_by"]==aid or not enabled(v["school_id"],"district_connect"):
            fail(404,"current_superintendent_invitation_required")
        cur.execute("""SELECT application_id,status FROM verifyd_safety_district_applications
            WHERE applicant_id=%s AND invitation_id=%s AND status='pending'""",(aid,invitation_id))
        existing=cur.fetchone()
        if existing:
            return {"ok":True,"application_id":existing["application_id"],"status":"pending",
                    "school_access_granted":False}
        cur.execute("""SELECT 1 FROM verifyd_safety_district_applications WHERE applicant_id=%s
            AND (status='pending' OR created_at>NOW()-interval '24 hours')""",(aid,))
        if cur.fetchone():
            fail(409,"existing_or_recent_application")
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_office:"+office,))
        cur.execute("""SELECT 1 FROM verifyd_safety_districts WHERE lower(office_email)=%s
            AND revoked_at IS NULL""",(office,))
        if cur.fetchone():
            fail(409,"district_office_already_registered")
        key="dapp_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_applications
            (application_id,applicant_id,display_name,office_email,office_phone,authority_reference,
            invitation_id,connection_requested_at) VALUES(%s,%s,%s,%s,%s,%s,%s,NOW())""",
            (key,aid,payload.display_name.strip(),office,payload.office_phone.strip(),
            payload.authority_reference.strip(),invitation_id))
    return {"ok":True,"application_id":key,"status":"pending","school_access_granted":False}


class RecoveryConfirmation(BaseModel, extra="forbid"):
    confirm_connection: Literal[True]


@router.post("/districts/application-recoveries/{recovery_id}/confirm")
def confirm_application_recovery(recovery_id:str,payload:RecoveryConfirmation,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    email=str(actor.get("email_lower") or "").lower()
    handle=str(actor.get("handle_lower") or "").lower()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_application:"+aid,))
        cur.execute("""SELECT * FROM verifyd_safety_district_application_recoveries
            WHERE recovery_id=%s AND recipient_id=%s""",(recovery_id,aid))
        recovery=cur.fetchone()
        if not recovery:
            fail(404,"application_recovery_not_found")
        cur.execute("""SELECT * FROM verifyd_safety_district_applications
            WHERE application_id=%s FOR UPDATE""",(recovery["source_application_id"],))
        source=cur.fetchone()
        cur.execute("""SELECT * FROM verifyd_safety_district_application_recoveries
            WHERE recovery_id=%s AND recipient_id=%s FOR UPDATE""",(recovery_id,aid))
        recovery=cur.fetchone()
        if recovery["confirmed_at"]:
            cur.execute("""SELECT application_id,status FROM verifyd_safety_district_applications
                WHERE application_id=%s AND applicant_id=%s""",(recovery["replacement_application_id"],aid))
            existing=cur.fetchone()
            if not existing:
                fail(409,"application_recovery_not_current")
            return {"ok":True,**dict(existing),"school_access_granted":False}
        if not source or source["status"]!="pending" or source["invitation_id"] or source["applicant_id"]==aid or source["office_email"].strip().lower()!=email:
            fail(409,"current_original_application_required")
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_office:"+email,))
        cur.execute("""SELECT * FROM verifyd_safety_district_invitations
            WHERE invitation_id=%s AND email=%s AND role='superintendent'
            AND (handle_lower='' OR handle_lower=%s)
            AND (recipient_id IS NULL OR recipient_id=%s)
            AND revoked_at IS NULL AND expires_at>NOW() AND accepted_at IS NULL
            AND approved_at IS NULL FOR UPDATE""",(recovery["invitation_id"],email,handle,aid))
        v=cur.fetchone()
        if (not v or not v["conditional_approved_at"]
            or not current_principal(cur,v["school_id"],v["conditional_approved_by"])
            or aid in {v["invited_by"],v["conditional_approved_by"],recovery["proposed_by"]}):
            fail(409,"current_matching_invitation_required")
        cur.execute("""SELECT 1 FROM verifyd_safety_district_applications WHERE
            (applicant_id=%s AND status='pending') OR (invitation_id=%s AND status IN ('pending','approved'))""",
            (aid,v["invitation_id"]))
        if cur.fetchone():
            fail(409,"connection_application_already_exists")
        cur.execute("""SELECT 1 FROM verifyd_safety_districts WHERE lower(office_email)=%s AND revoked_at IS NULL""",(email,))
        if cur.fetchone():
            fail(409,"district_office_already_registered")
        key="dapp_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_applications
            (application_id,applicant_id,display_name,office_email,office_phone,authority_reference,
            invitation_id,connection_requested_at) VALUES(%s,%s,%s,%s,%s,%s,%s,NOW())""",
            (key,aid,source["display_name"],email,source["office_phone"],source["authority_reference"],v["invitation_id"]))
        # The owner proposed retiring the mistaken submission only after the
        # invited representative consented. Retain the source and audit trail.
        cur.execute("""UPDATE verifyd_safety_district_applications SET status='rejected',
            reviewed_at=NOW(),reviewed_by=%s WHERE application_id=%s""",(recovery["proposed_by"],source["application_id"]))
        cur.execute("""UPDATE verifyd_safety_district_application_recoveries SET confirmed_at=NOW(),
            replacement_application_id=%s WHERE recovery_id=%s""",(key,recovery_id))
    return {"ok":True,"application_id":key,"status":"pending","school_access_granted":False}


def complete_connection_application(cur,application,owner_id,decision):
    # Called only by the independently authorized owner application review.
    # The recipient explicitly requested both district membership and this
    # precise school connection. Do not manufacture acceptance from email OTP.
    if not decision.authority_verified or not decision.school_agreement_verified or not application["connection_requested_at"]:
        fail(422,"independent_authority_and_school_agreement_required")
    cur.execute("""SELECT v.*,i.email_lower AS current_email,i.handle_lower AS current_handle
        FROM verifyd_safety_district_invitations v JOIN verifyd_identities i ON i.id=%s
        WHERE v.invitation_id=%s AND v.role='superintendent'
        AND i.status='active' AND i.email_verified AND v.email=i.email_lower
        AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
        AND (v.recipient_id IS NULL OR v.recipient_id=i.id)
        AND v.revoked_at IS NULL AND v.expires_at>NOW()
        AND v.accepted_at IS NULL AND v.approved_at IS NULL FOR UPDATE OF v""",
        (application["applicant_id"],application["invitation_id"]))
    v=cur.fetchone()
    if not v or v["current_email"]!=application["office_email"].lower():
        fail(409,"current_matching_invitation_required")
    principal_id=v["conditional_approved_by"]
    if (not v["conditional_approved_at"] or not current_principal(cur,v["school_id"],principal_id)
        or owner_id in {application["applicant_id"],v["invited_by"],principal_id}
        or application["applicant_id"] in {v["invited_by"],principal_id}):
        fail(403,"independent_owner_and_current_principal_approval_required")
    cur.execute("""SELECT 1 FROM verifyd_safety_district_school_links WHERE school_id=%s FOR UPDATE""",(v["school_id"],))
    if cur.fetchone():
        fail(409,"existing_school_link_requires_owner_review")
    did="district_"+uuid.uuid4().hex
    cur.execute("""INSERT INTO verifyd_safety_districts
        (district_id,display_name,office_phone,office_email,verified_at,verified_by)
        VALUES(%s,%s,%s,%s,NOW(),%s)""",(did,application["display_name"],application["office_phone"],application["office_email"],owner_id))
    cur.execute("""INSERT INTO verifyd_safety_district_members
        (district_id,identity_id,role,verified_at,verified_by,accepted_at)
        VALUES(%s,%s,'superintendent',NOW(),%s,%s)""",
        (did,application["applicant_id"],owner_id,application["connection_requested_at"]))
    cur.execute("""UPDATE verifyd_safety_district_invitations SET recipient_id=%s,district_id=%s,
        accepted_at=%s,handle_lower=%s WHERE invitation_id=%s RETURNING *""",
        (application["applicant_id"],did,application["connection_requested_at"],v["current_handle"],v["invitation_id"]))
    current=cur.fetchone()
    if not finalize_principal_approval(cur,v["school_id"],current,principal_id):
        fail(409,"school_link_requires_owner_review")
    cur.execute("""UPDATE verifyd_safety_district_school_links SET verified_at=NOW(),
        verified_by=%s,dashboard_allowed=TRUE WHERE school_id=%s AND district_id=%s
        AND revoked_at IS NULL""",(owner_id,v["school_id"],did))
    return did


@router.post("/districts/invitations/{invitation_id}/accept")
def accept_invite(invitation_id:str,payload:Acceptance,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT * FROM verifyd_safety_district_invitations WHERE invitation_id=%s
            AND email=%s AND (handle_lower='' OR handle_lower=%s)
            AND (recipient_id IS NULL OR recipient_id=%s)
            AND revoked_at IS NULL AND expires_at>NOW() FOR UPDATE""",
            (invitation_id,str(actor.get("email_lower") or "").lower(),str(actor.get("handle_lower") or "").lower(),aid))
        row=cur.fetchone()
        if not row or row["invited_by"]==aid or not enabled(row["school_id"],"district_connect"):
            fail(404,"invitation_not_found")
        if not member(cur,payload.district_id,aid,row["role"]):
            fail(403,"verified_district_role_required")
        if row["accepted_at"] and row["district_id"]!=payload.district_id:
            fail(409,"invitation_already_accepted")
        cur.execute("""UPDATE verifyd_safety_district_invitations SET recipient_id=%s,district_id=%s,
            accepted_at=COALESCE(accepted_at,NOW()),handle_lower=%s WHERE invitation_id=%s RETURNING *""",(aid,payload.district_id,str(actor.get("handle_lower") or "").lower(),invitation_id))
        current=cur.fetchone()
        finalized=bool(current["approved_at"])
        if not finalized and current["conditional_approved_at"]:
            finalized=finalize_principal_approval(cur,current["school_id"],current,current["conditional_approved_by"])
    return {"ok":True,"principal_approved":finalized,"school_access_granted":False,
            "owner_link_review_may_be_required":finalized}

@router.post("/schools/{school_id}/district-invitations/{invitation_id}/approve")
def approve(school_id:str,invitation_id:str,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor();principal(cur,school_id,aid)
        cur.execute("""SELECT * FROM verifyd_safety_district_invitations WHERE school_id=%s AND invitation_id=%s
            AND accepted_at IS NOT NULL AND revoked_at IS NULL AND expires_at>NOW() FOR UPDATE""",(school_id,invitation_id))
        row=cur.fetchone()
        if not row or row["recipient_id"]==aid or not member(cur,row["district_id"],row["recipient_id"],row["role"]):
            fail(403,"verified_accepted_invitation_required")
        if not finalize_principal_approval(cur,school_id,row,aid):
            fail(409,"school_link_requires_owner_review")
    return {"ok":True,"principal_approved":True,"school_access_granted":False,"owner_link_review_required":True}

@router.post("/schools/{school_id}/district-invitations/{invitation_id}/revoke")
def revoke(school_id:str,invitation_id:str,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization)
    with get_db() as conn:
        cur=conn.cursor();principal(cur,school_id,str(actor["id"]))
        cur.execute("""UPDATE verifyd_safety_district_invitations SET revoked_at=COALESCE(revoked_at,NOW())
            WHERE school_id=%s AND invitation_id=%s RETURNING invitation_id""",(school_id,invitation_id))
        if not cur.fetchone():
            fail(404,"invitation_not_found")
    return {"ok":True,"revoked":True}

class LinkReview(BaseModel):
    authority_verified: bool = False

@router.post("/districts/owner/schools/{school_id}/verify-link")
def verify_link(school_id:str,payload:LinkReview,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization)
    _operator(actor)
    aid=str(actor["id"])
    if not payload.authority_verified or not enabled(school_id,"district_connect"):
        fail(403,"independent_agreement_verification_required")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT * FROM verifyd_safety_district_school_links
            WHERE school_id=%s AND revoked_at IS NULL FOR UPDATE""",(school_id,))
        link=cur.fetchone()
        if not link or not link["school_accepted_at"] or not link["district_accepted_at"]:
            fail(409,"accepted_school_link_required")
        cur.execute("""SELECT v.recipient_id,v.role FROM verifyd_safety_district_invitations v
            JOIN verifyd_safety_training_members p ON p.school_id=v.school_id
                AND p.identity_id=v.approved_by AND p.role='principal'
            JOIN verifyd_identities i ON i.id=p.identity_id AND i.status='active' AND i.email_verified
            WHERE v.school_id=%s AND v.district_id=%s
              AND v.accepted_at IS NOT NULL AND v.approved_at IS NOT NULL AND v.revoked_at IS NULL
              AND v.approved_by<>%s AND v.recipient_id<>%s""",
            (school_id,link["district_id"],aid,aid))
        candidates=cur.fetchall()
        if not any(member(cur,link["district_id"],v["recipient_id"],v["role"]) for v in candidates):
            fail(403,"independent_current_invitation_required")
        cur.execute("""UPDATE verifyd_safety_district_school_links SET verified_at=NOW(),
            verified_by=%s,dashboard_allowed=TRUE WHERE school_id=%s""",(aid,school_id))
    return {"ok":True,"link_verified":True,"individual_invitation_required":True}


@router.get("/districts/owner/school-links")
def owner_school_links(authorization:Optional[str]=Header(default=None)):
    """Independent owner queue. No student or guardian data."""
    actor=setup(authorization)
    _operator(actor)
    aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT l.school_id,s.school_name,l.district_id,d.display_name AS district_name,
            l.proposed_at,l.school_accepted_at,l.district_accepted_at
            FROM verifyd_safety_district_school_links l
            JOIN verifyd_safety_training_schools s ON s.school_id=l.school_id
            JOIN verifyd_safety_districts d ON d.district_id=l.district_id
            WHERE l.revoked_at IS NULL AND l.verified_at IS NULL
            AND l.school_accepted_at IS NOT NULL AND l.district_accepted_at IS NOT NULL
            AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL
            AND EXISTS (SELECT 1 FROM verifyd_safety_district_invitations v
                JOIN verifyd_safety_training_members p ON p.school_id=v.school_id
                    AND p.identity_id=v.approved_by AND p.role='principal'
                JOIN verifyd_identities pi ON pi.id=p.identity_id AND pi.status='active' AND pi.email_verified
                JOIN verifyd_safety_district_members m ON m.district_id=v.district_id
                    AND m.identity_id=v.recipient_id AND m.role=v.role
                JOIN verifyd_identities i ON i.id=m.identity_id AND i.status='active' AND i.email_verified
                WHERE v.school_id=l.school_id AND v.district_id=l.district_id
                AND v.accepted_at IS NOT NULL AND v.approved_at IS NOT NULL AND v.revoked_at IS NULL
                AND v.approved_by<>%s AND v.recipient_id<>%s
                AND v.email=i.email_lower AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
                AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
                AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL)
            ORDER BY l.proposed_at""",(aid,aid))
        rows=[dict(row) for row in cur.fetchall() if enabled(row["school_id"],"district_connect")]
    return {"ok":True,"links":rows[:100],"pending_review_count":len(rows)}


# Invitation-scoped identity onboarding. The ordinary identity service remains
# the sole allocator and OTP verifier; this endpoint grants NO district role.
class InviteCode(BaseModel):
    invitation_id: str = Field(pattern=r"^(dinv|dteam)_[0-9a-f]{32}$")
    email: str = Field(min_length=6,max_length=254)

class InviteClaim(InviteCode):
    code: str = Field(min_length=6,max_length=12)
    display_name: str = Field(min_length=1,max_length=80)
    confirm_registration: bool = False

def onboarding_invitation(payload):
    from trust_voice_school_district_dashboard import dashboard_enabled
    if not dashboard_enabled() or os.getenv("VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED","").lower() not in {"1","true","yes","on"}:
        fail(404,"not_found")
    email=payload.email.strip().lower()
    if not is_valid_email(email):
        fail(422,"invalid_email")
    # Table is created by the principal's invitation path.
    with get_db() as conn:
        cur=conn.cursor()
        if payload.invitation_id.startswith("dteam_"):
            cur.execute("SELECT to_regclass('verifyd_safety_district_team_invites') AS present")
            if not cur.fetchone()["present"]:
                fail(404,"invitation_not_found")
            cur.execute("""SELECT v.* FROM verifyd_safety_district_team_invites v
                WHERE invitation_id=%s AND email=%s AND revoked_at IS NULL
                AND accepted_at IS NULL AND expires_at>NOW()""",(payload.invitation_id,email))
            row=cur.fetchone()
            if not row or not team_leader(cur,row["district_id"],row["invited_by"]):
                fail(404,"invitation_not_found")
            return email,row
        cur.execute("SELECT to_regclass('public.verifyd_safety_district_invitations') AS present")
        if not cur.fetchone()["present"]:
            fail(404,"invitation_not_found")
        cur.execute("""SELECT school_id,role,handle_lower FROM verifyd_safety_district_invitations
            WHERE invitation_id=%s AND email=%s AND revoked_at IS NULL
            AND accepted_at IS NULL AND expires_at>NOW()""",(payload.invitation_id,email))
        row=cur.fetchone()
        if not row or not enabled(row["school_id"],"district_connect"):
            fail(404,"invitation_not_found")
    return email,row

def new_district_handle(role):
    # Role is a cosmetic naming hint, not proof of authority. Never use a
    # school-managed prefix (those namespaces protect student identities).
    prefix={"superintendent":"VFD_SUP","deputy":"VFD_DEP",
            "safety_coordinator":"VFD_DSC","communications":"VFD_DCS"}[role]
    return prefix+secrets.token_hex(6).upper()

@router.post("/districts/invitation-registration/request-code")
def invitation_registration_code(payload:InviteCode):
    from trust_voice_identity import request_identity_code, RequestIdentityCode
    email,_=onboarding_invitation(payload)
    result=request_identity_code(RequestIdentityCode(email=email))
    return {"ok":True,"expires_minutes":result["expires_minutes"]}

@router.post("/districts/invitation-registration/claim")
def invitation_registration_claim(payload:InviteClaim):
    from trust_voice_identity import claim_identity, ClaimIdentityRequest, handle_availability
    if not payload.confirm_registration:
        fail(422,"registration_confirmation_required")
    email,row=onboarding_invitation(payload)
    # A supplied existing handle is never replaced. Existing users sign in
    # with the ordinary account flow; no identity ownership is disclosed.
    if row["handle_lower"]:
        fail(409,"existing_account_sign_in_required")
    for _ in range(8):
        handle=new_district_handle(row["role"])
        if handle_availability(handle)["available"]:
            break
    else:
        fail(503,"handle_allocation_unavailable")
    # The canonical claim checks OTP, existing email, retired handles,
    # universal registry and school namespaces again before insertion.
    result=claim_identity(ClaimIdentityRequest(email=email,code=payload.code,
        handle=handle,display_name=payload.display_name,display_emoji=""))
    if not result.get("created"):
        fail(409,"existing_account_sign_in_required")
    # Bind the newly registered handle only to the exact still-current
    # invitation. This does not accept it or create a district membership.
    assigned=str(result["identity"]["handle"]).strip().lstrip("@").lower()
    with get_db() as conn:
        cur=conn.cursor()
        table="verifyd_safety_district_team_invites" if payload.invitation_id.startswith("dteam_") else "verifyd_safety_district_invitations"
        cur.execute(f"""UPDATE {table} SET handle_lower=%s
            WHERE invitation_id=%s AND email=%s AND handle_lower='' AND revoked_at IS NULL
            AND accepted_at IS NULL AND expires_at>NOW()""",(assigned,payload.invitation_id,email))
    return {"ok":True,"handle":result["identity"]["handle"],"sign_in_required":True,
            "school_access_granted":False}


class MemberRequest(BaseModel):
    authority_reference: str = Field(min_length=10,max_length=800)

class MemberDecision(BaseModel):
    decision: Literal["approve","reject"]
    authority_verified: bool = False

def linked_invitation(cur, invitation_id):
    cur.execute("""SELECT v.*,l.district_id AS linked_district_id
        FROM verifyd_safety_district_invitations v
        JOIN verifyd_safety_district_school_links l ON l.school_id=v.school_id
        JOIN verifyd_safety_districts d ON d.district_id=l.district_id
        WHERE v.invitation_id=%s AND v.revoked_at IS NULL AND v.expires_at>NOW()
        AND v.accepted_at IS NULL AND l.revoked_at IS NULL AND l.verified_at IS NOT NULL
        AND l.verified_by IS NOT NULL AND l.dashboard_allowed AND l.school_accepted_at IS NOT NULL
        AND l.district_accepted_at IS NOT NULL AND d.revoked_at IS NULL
        AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL FOR UPDATE OF v,l,d""",(invitation_id,))
    row=cur.fetchone()
    if not row or not enabled(row["school_id"],"district_connect"):
        fail(404,"verified_linked_invitation_required")
    return row

@router.post("/districts/invitations/{invitation_id}/request-membership")
def request_membership(invitation_id:str,payload:MemberRequest,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    if len(payload.authority_reference.strip())<10:
        fail(422,"authority_reference_required")
    with get_db() as conn:
        cur=conn.cursor();v=linked_invitation(cur,invitation_id)
        cur.execute("SELECT 1 FROM verifyd_safety_district_school_approvals WHERE invitation_id=%s",(invitation_id,))
        if cur.fetchone():
            fail(409,"district_approval_ready_refresh")
        if (v["invited_by"]==aid or v["email"]!=str(actor.get("email_lower") or "").lower()
            or (v["handle_lower"] and v["handle_lower"]!=str(actor.get("handle_lower") or "").lower())
            or (v["recipient_id"] and v["recipient_id"]!=aid)):
            fail(404,"invitation_not_found")
        cur.execute("""SELECT 1 FROM verifyd_safety_district_members WHERE district_id=%s AND identity_id=%s""",
                    (v["linked_district_id"],aid))
        if cur.fetchone():
            fail(409,"existing_district_membership_requires_review")
        cur.execute("""INSERT INTO verifyd_safety_district_member_requests
            (invitation_id,identity_id,district_id,authority_reference) VALUES(%s,%s,%s,%s)
            ON CONFLICT(invitation_id) DO NOTHING RETURNING invitation_id""",
            (invitation_id,aid,v["linked_district_id"],payload.authority_reference.strip()))
        if not cur.fetchone():
            fail(409,"membership_request_already_submitted")
    return {"ok":True,"school_access_granted":False}

@router.get("/districts/owner/member-requests")
def member_requests(authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);_operator(actor)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT q.invitation_id,q.authority_reference,v.full_name,v.email,v.role,
            i.handle,d.display_name AS district_name
            FROM verifyd_safety_district_member_requests q
            JOIN verifyd_safety_district_invitations v USING(invitation_id)
            JOIN verifyd_identities i ON i.id=q.identity_id
            JOIN verifyd_safety_districts d ON d.district_id=q.district_id
            JOIN verifyd_safety_district_school_links l ON l.school_id=v.school_id AND l.district_id=q.district_id
            WHERE q.status='pending' AND v.revoked_at IS NULL AND v.expires_at>NOW()
            AND i.status='active' AND i.email_verified AND v.email=i.email_lower
            AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
            AND l.verified_at IS NOT NULL AND l.revoked_at IS NULL AND d.revoked_at IS NULL
            ORDER BY q.created_at LIMIT 100""")
        return {"ok":True,"requests":[dict(r) for r in cur.fetchall()]}

@router.post("/districts/owner/member-requests/{invitation_id}/review")
def review_membership(invitation_id:str,payload:MemberDecision,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);_operator(actor);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor();v=linked_invitation(cur,invitation_id)
        cur.execute("""SELECT q.*,i.email_lower,i.handle_lower FROM verifyd_safety_district_member_requests q
            JOIN verifyd_identities i ON i.id=q.identity_id
            WHERE q.invitation_id=%s AND q.status='pending' AND i.status='active' AND i.email_verified
            FOR UPDATE OF q""",(invitation_id,))
        q=cur.fetchone()
        if not q or q["district_id"]!=v["linked_district_id"] or q["email_lower"]!=v["email"] or (v["handle_lower"] and v["handle_lower"]!=q["handle_lower"]):
            fail(409,"current_membership_request_required")
        if aid in {q["identity_id"],v["invited_by"]}:
            fail(403,"independent_owner_required")
        status="rejected"
        if payload.decision=="approve":
            if not payload.authority_verified:
                fail(422,"independent_authority_verification_required")
            cur.execute("""INSERT INTO verifyd_safety_district_members
                (district_id,identity_id,role,verified_at,verified_by)
                VALUES(%s,%s,%s,NOW(),%s) ON CONFLICT(district_id,identity_id) DO NOTHING
                RETURNING identity_id""",(q["district_id"],q["identity_id"],v["role"],aid))
            if not cur.fetchone():
                fail(409,"existing_district_membership_requires_review")
            status="approved"
        cur.execute("""UPDATE verifyd_safety_district_member_requests
            SET status=%s,reviewed_at=NOW(),reviewed_by=%s WHERE invitation_id=%s""",
            (status,aid,invitation_id))
    return {"ok":True,"status":status,"school_access_granted":False}


# District-office membership only. Never create or extend a school grant.
def district_team_schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_team_invites(
        invitation_id TEXT PRIMARY KEY,district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
        invited_by TEXT NOT NULL REFERENCES verifyd_identities(id),full_name TEXT NOT NULL,email TEXT NOT NULL,
        handle_lower TEXT NOT NULL DEFAULT '',role TEXT NOT NULL CHECK(role IN ('deputy','safety_coordinator','communications')),
        recipient_id TEXT REFERENCES verifyd_identities(id),created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW()+interval '7 days',
        accepted_at TIMESTAMPTZ,approved_at TIMESTAMPTZ,approved_by TEXT REFERENCES verifyd_identities(id),
        revoked_at TIMESTAMPTZ,email_status TEXT NOT NULL DEFAULT 'pending')""")
    cur.execute("""CREATE INDEX IF NOT EXISTS district_team_invite_email_idx
        ON verifyd_safety_district_team_invites(email,created_at)""")


def team_leader(cur,did,aid):
    cur.execute("""SELECT 1 FROM verifyd_safety_district_members m
        JOIN verifyd_safety_districts d USING(district_id)
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE m.district_id=%s AND m.identity_id=%s AND m.role='superintendent'
        AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL AND m.accepted_at IS NOT NULL
        AND m.revoked_at IS NULL AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL
        AND d.revoked_at IS NULL AND i.status='active' AND i.email_verified""",(did,aid))
    return bool(cur.fetchone())


class TeamInvite(BaseModel,extra="forbid"):
    full_name:str=Field(min_length=2,max_length=150)
    email:str=Field(min_length=6,max_length=254)
    role:Literal["deputy","safety_coordinator","communications"]
    handle:str=Field(default="",max_length=80)


class TeamConfirm(BaseModel,extra="forbid"):
    confirmed:Literal[True]


@router.get("/districts/{district_id}/team-invitations")
def team_invites(district_id:str,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        if not team_leader(cur,district_id,aid):
            fail(403,"superintendent_required")
        cur.execute("""SELECT invitation_id,full_name,email,role,handle_lower,accepted_at,approved_at,
            revoked_at,expires_at,email_status FROM verifyd_safety_district_team_invites
            WHERE district_id=%s ORDER BY created_at DESC LIMIT 100""",(district_id,))
        rows=[dict(x) for x in cur.fetchall()]
        requests=school_requests(cur,district_id,aid)
    return {"ok":True,"invitations":rows,"school_requests":requests,"school_access_granted":False}


@router.post("/districts/{district_id}/team-invitations")
def invite_team(district_id:str,payload:TeamInvite,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    email=payload.email.strip().lower();name=payload.full_name.strip();handle=payload.handle.strip().lstrip("@").lower()
    if not is_valid_email(email) or len(name)<2 or email==str(actor.get("email_lower") or "").lower():
        fail(422,"invalid_distinct_invitee")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_team:"+district_id,))
        if not team_leader(cur,district_id,aid):
            fail(403,"superintendent_required")
        cur.execute("""SELECT 1 FROM verifyd_safety_district_members m JOIN verifyd_identities i ON i.id=m.identity_id
            WHERE m.district_id=%s AND i.email_lower=%s""",(district_id,email))
        if cur.fetchone():
            fail(409,"existing_membership_requires_review")
        cur.execute("""SELECT 1 FROM verifyd_safety_district_team_invites
            WHERE district_id=%s AND email=%s AND revoked_at IS NULL AND expires_at>NOW()""",(district_id,email))
        if cur.fetchone():
            fail(409,"invitation_already_exists")
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_district_team_invites
            WHERE district_id=%s AND created_at>NOW()-interval '24 hours'""",(district_id,))
        if cur.fetchone()["n"]>=10:
            fail(429,"district_invitation_daily_limit")
        iid="dteam_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_team_invites
            (invitation_id,district_id,invited_by,full_name,email,handle_lower,role)
            VALUES(%s,%s,%s,%s,%s,%s,%s)""",(iid,district_id,aid,name,email,handle,payload.role))
    status,_=send_invitation_email(iid,email)
    with get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_safety_district_team_invites SET email_status=%s WHERE invitation_id=%s",(status,iid))
    return {"ok":True,"invitation_id":iid,"email_status":status,"school_access_granted":False}


@router.get("/districts/team-invitations/mine")
def my_team_invites(authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"]);email=str(actor.get("email_lower") or "").lower()
    handle=str(actor.get("handle_lower") or "").lower()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT v.invitation_id,v.district_id,d.display_name,v.role,v.accepted_at,v.approved_at,
            v.invited_by FROM verifyd_safety_district_team_invites v JOIN verifyd_safety_districts d USING(district_id)
            WHERE v.email=%s AND (v.handle_lower='' OR v.handle_lower=%s)
            AND (v.recipient_id IS NULL OR v.recipient_id=%s) AND v.revoked_at IS NULL
            AND (v.approved_at IS NOT NULL OR v.expires_at>NOW()) AND d.revoked_at IS NULL
            ORDER BY v.created_at DESC LIMIT 50""",(email,handle,aid))
        rows=[{k:value for k,value in row.items() if k!="invited_by"} for row in cur.fetchall()
            if row["approved_at"] or team_leader(cur,row["district_id"],row["invited_by"])]
    return {"ok":True,"invitations":rows}


@router.post("/districts/team-invitations/{invitation_id}/accept")
def accept_team(invitation_id:str,payload:TeamConfirm,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT * FROM verifyd_safety_district_team_invites WHERE invitation_id=%s
            AND email=%s AND (handle_lower='' OR handle_lower=%s)
            AND (recipient_id IS NULL OR recipient_id=%s) AND revoked_at IS NULL
            AND expires_at>NOW() FOR UPDATE""",(invitation_id,str(actor.get("email_lower") or "").lower(),
            str(actor.get("handle_lower") or "").lower(),aid))
        v=cur.fetchone()
        if not v or v["invited_by"]==aid or not team_leader(cur,v["district_id"],v["invited_by"]):
            fail(404,"current_team_invitation_required")
        cur.execute("""UPDATE verifyd_safety_district_team_invites SET recipient_id=%s,
            handle_lower=%s,accepted_at=COALESCE(accepted_at,NOW()) WHERE invitation_id=%s""",
            (aid,str(actor.get("handle_lower") or "").lower(),invitation_id))
    return {"ok":True,"accepted":True,"school_access_granted":False}


@router.post("/districts/{district_id}/team-invitations/{invitation_id}/approve")
def approve_team(district_id:str,invitation_id:str,payload:TeamConfirm,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_team:"+district_id,))
        if not team_leader(cur,district_id,aid):
            fail(403,"superintendent_required")
        cur.execute("""SELECT v.* FROM verifyd_safety_district_team_invites v JOIN verifyd_identities i ON i.id=v.recipient_id
            WHERE v.invitation_id=%s AND v.district_id=%s AND v.accepted_at IS NOT NULL
            AND v.revoked_at IS NULL AND (v.approved_at IS NOT NULL OR v.expires_at>NOW())
            AND i.status='active' AND i.email_verified AND i.email_lower=v.email AND i.handle_lower=v.handle_lower
            FOR UPDATE OF v""",(invitation_id,district_id))
        v=cur.fetchone()
        if not v or v["recipient_id"]==aid:
            fail(409,"accepted_verified_team_invitation_required")
        if v["approved_at"]:
            return {"ok":True,"approved":True,"school_access_granted":False}
        cur.execute("""INSERT INTO verifyd_safety_district_members
            (district_id,identity_id,role,verified_at,verified_by,accepted_at)
            VALUES(%s,%s,%s,NOW(),%s,%s) ON CONFLICT DO NOTHING RETURNING identity_id""",
            (district_id,v["recipient_id"],v["role"],aid,v["accepted_at"]))
        if not cur.fetchone():
            fail(409,"existing_membership_requires_review")
        cur.execute("""UPDATE verifyd_safety_district_team_invites SET approved_at=NOW(),approved_by=%s
            WHERE invitation_id=%s""",(aid,invitation_id))
    return {"ok":True,"approved":True,"school_access_granted":False}


@router.post("/districts/{district_id}/team-invitations/{invitation_id}/revoke")
def revoke_team(district_id:str,invitation_id:str,payload:TeamConfirm,authorization:Optional[str]=Header(default=None)):
    actor=setup(authorization);aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_team:"+district_id,))
        if not team_leader(cur,district_id,aid):
            fail(403,"superintendent_required")
        cur.execute("""SELECT * FROM verifyd_safety_district_team_invites WHERE invitation_id=%s
            AND district_id=%s FOR UPDATE""",(invitation_id,district_id))
        v=cur.fetchone()
        if not v:
            fail(404,"team_invitation_not_found")
        if not v["revoked_at"]:
            if v["approved_at"]:
                cur.execute("""UPDATE verifyd_safety_district_members SET revoked_at=NOW()
                    WHERE district_id=%s AND identity_id=%s AND role=%s AND verified_by=%s AND revoked_at IS NULL""",
                    (district_id,v["recipient_id"],v["role"],v["approved_by"]))
            cur.execute("UPDATE verifyd_safety_district_team_invites SET revoked_at=NOW() WHERE invitation_id=%s",(invitation_id,))
    return {"ok":True,"revoked":True}


# School requests are distinct from district-only team invitations. Bind the
# approval to a verified identity and consume it only on that person's login.
def school_requests(cur,did,aid):
    cur.execute("""SELECT v.invitation_id,v.full_name,v.role,v.school_id,
        s.school_name,i.handle,a.email_status AS approval_email_status
        FROM verifyd_safety_district_school_links l
        JOIN verifyd_safety_training_schools s USING(school_id)
        JOIN verifyd_safety_district_invitations v USING(school_id)
        JOIN verifyd_identities i ON i.email_lower=v.email AND i.email_verified AND i.status='active'
          AND (v.handle_lower='' OR i.handle_lower=v.handle_lower)
        LEFT JOIN verifyd_safety_district_school_approvals a ON a.invitation_id=v.invitation_id
        WHERE l.district_id=%s AND l.dashboard_allowed AND l.revoked_at IS NULL
          AND l.verified_by IS NOT NULL AND l.verified_at IS NOT NULL
          AND l.school_accepted_at IS NOT NULL AND l.district_accepted_at IS NOT NULL
          AND v.role IN ('communications','safety_coordinator','deputy')
          AND v.conditional_approved_at IS NOT NULL AND v.conditional_approved_by IS NOT NULL
          AND v.revoked_at IS NULL AND v.expires_at>NOW() AND v.accepted_at IS NULL
          AND v.approved_at IS NULL AND v.recipient_id IS NULL AND i.id<>%s
          AND (a.invitation_id IS NULL OR (a.district_id=l.district_id AND a.identity_id=i.id))
          AND NOT EXISTS (SELECT 1 FROM verifyd_safety_district_member_requests q
                          WHERE q.invitation_id=v.invitation_id AND q.status IN ('rejected','approved'))
          AND NOT EXISTS (SELECT 1 FROM verifyd_safety_district_members m
                          WHERE m.district_id=l.district_id AND m.identity_id=i.id
                          AND (m.role<>v.role OR m.revoked_at IS NOT NULL))
        ORDER BY v.created_at DESC LIMIT 100""",(did,aid))
    return [dict(row) for row in cur.fetchall() if enabled(row["school_id"],"district_connect")]


def check_school_request(cur,v,did,leader):
    if v["linked_district_id"]!=did or not team_leader(cur,did,leader):
        fail(403,"superintendent_required")
    if (v["role"] not in {"communications","safety_coordinator","deputy"}
        or not v["conditional_approved_at"] or v["approved_at"] or v["recipient_id"]
        or not current_principal(cur,v["school_id"],v["conditional_approved_by"])):
        fail(409,"current_school_approval_required")
    cur.execute("""SELECT id,handle,handle_lower FROM verifyd_identities
        WHERE email_lower=%s AND email_verified AND status='active'
        AND (%s='' OR handle_lower=%s) FOR SHARE""",(v["email"],v["handle_lower"],v["handle_lower"]))
    rows=cur.fetchall()
    if len(rows)!=1 or not rows[0]["handle"] or rows[0]["id"] in {leader,v["invited_by"],v["conditional_approved_by"]}:
        fail(409,"distinct_verified_recipient_required")
    person=rows[0]
    cur.execute("""SELECT * FROM verifyd_safety_district_member_requests WHERE invitation_id=%s FOR UPDATE""",
                (v["invitation_id"],))
    q=cur.fetchone()
    if q and (q["status"]!="pending" or q["identity_id"]!=person["id"] or q["district_id"]!=did):
        fail(409,"conflicting_role_review")
    cur.execute("""SELECT role,revoked_at FROM verifyd_safety_district_members
                  WHERE district_id=%s AND identity_id=%s FOR UPDATE""",(did,person["id"]))
    old=cur.fetchone()
    if old and (old["role"]!=v["role"] or old["revoked_at"]):
        fail(409,"existing_membership_requires_review")
    return person


@router.post("/districts/{district_id}/school-invitations/{invitation_id}/approve")
def approve_school_contact(district_id:str,invitation_id:str,payload:TeamConfirm,authorization:Optional[str]=Header(default=None)):
    leader=str(setup(authorization)["id"])
    with get_db() as conn:
        cur=conn.cursor()
        if not team_leader(cur,district_id,leader):
            fail(403,"superintendent_required")
        v=linked_invitation(cur,invitation_id)
        person=check_school_request(cur,v,district_id,leader)
        cur.execute("""INSERT INTO verifyd_safety_district_school_approvals AS a
            (invitation_id,district_id,identity_id,leader_id,role,email_status)
            VALUES(%s,%s,%s,%s,%s,'sending')
            ON CONFLICT(invitation_id) DO UPDATE SET email_status='sending',
              attempted_at=NOW(),attempts=a.attempts+1
            WHERE a.district_id=excluded.district_id AND a.identity_id=excluded.identity_id
              AND a.leader_id=excluded.leader_id AND a.role=excluded.role AND a.attempts<3
              AND (a.email_status='failed' OR (a.email_status='sending' AND a.attempted_at<NOW()-interval '2 minutes'))
            RETURNING attempts""",(invitation_id,district_id,person["id"],leader,v["role"]))
        attempt=cur.fetchone()
        if not attempt:
            fail(409,"approval_already_sent_or_retry_limit")
    status,_=send_invitation_email(invitation_id,v["email"],approved_handle=person["handle"])
    with get_db() as conn:
        conn.cursor().execute("""UPDATE verifyd_safety_district_school_approvals SET email_status=%s
            WHERE invitation_id=%s AND attempts=%s""",(status,invitation_id,attempt["attempts"]))
    return {"ok":True,"email_status":status,"school_access_granted":False}


@router.post("/districts/invitations/{invitation_id}/confirm-role")
def confirm_school_contact(invitation_id:str,payload:TeamConfirm,authorization:Optional[str]=Header(default=None)):
    aid=str(setup(authorization)["id"])
    with get_db() as conn:
        cur=conn.cursor()
        v=linked_invitation(cur,invitation_id)
        did=v["linked_district_id"]
        cur.execute("""SELECT leader_id FROM verifyd_safety_district_school_approvals
            WHERE invitation_id=%s AND identity_id=%s AND district_id=%s AND role=%s FOR UPDATE""",
            (invitation_id,aid,did,v["role"]))
        a=cur.fetchone()
        if not a:
            fail(403,"district_approval_required")
        person=check_school_request(cur,v,did,a["leader_id"])
        if person["id"]!=aid:
            fail(403,"invited_account_required")
        cur.execute("""INSERT INTO verifyd_safety_district_members AS m
            (district_id,identity_id,role,verified_by,verified_at,accepted_at)
            VALUES(%s,%s,%s,%s,NOW(),NOW())
            ON CONFLICT(district_id,identity_id) DO UPDATE SET accepted_at=COALESCE(m.accepted_at,NOW()),
            verified_at=COALESCE(m.verified_at,NOW()),verified_by=COALESCE(m.verified_by,excluded.verified_by)
            WHERE m.role=excluded.role AND m.revoked_at IS NULL RETURNING identity_id""",
            (did,aid,v["role"],a["leader_id"]))
        if not cur.fetchone():
            fail(409,"existing_membership_requires_review")
        cur.execute("""UPDATE verifyd_safety_district_member_requests SET status='approved',
            reviewed_at=NOW(),reviewed_by=%s WHERE invitation_id=%s AND status='pending'""",
            (a["leader_id"],invitation_id))
        cur.execute("""UPDATE verifyd_safety_district_invitations SET accepted_at=NOW(),
            recipient_id=%s,district_id=%s,handle_lower=%s WHERE invitation_id=%s RETURNING *""",
            (aid,did,person["handle_lower"],invitation_id))
        if not finalize_principal_approval(cur,v["school_id"],cur.fetchone(),v["conditional_approved_by"]):
            fail(409,"school_approval_changed")
    return {"ok":True,"principal_approved":True}

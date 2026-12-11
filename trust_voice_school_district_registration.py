"""District authority applications: owner approval, applicant acceptance, no school grants."""
import uuid
from typing import Optional, Literal
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db, is_valid_email
from trust_voice_school_safety_training import _actor, _operator
from trust_voice_school_safety_consents import _consent_schema
from trust_voice_school_district_store import ensure_schema
from trust_voice_school_district_dashboard import dashboard_enabled

router = APIRouter(prefix="/trust-voice/school-safety", tags=["District registration"])

def fail(status, code):
    raise HTTPException(status, detail={"error":code})

def prepare(authorization):
    if not dashboard_enabled():
        fail(404,"not_found")
    actor = _actor(authorization)
    if not actor.get("email_verified"):
        fail(403,"verified_email_required")
    _consent_schema()
    ensure_schema()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_district_applications_v1'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_applications(
            application_id TEXT PRIMARY KEY,
            applicant_id TEXT NOT NULL REFERENCES verifyd_identities(id),
            display_name TEXT NOT NULL, office_email TEXT NOT NULL, office_phone TEXT NOT NULL,
            authority_reference TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','approved','rejected')),
            district_id TEXT REFERENCES verifyd_safety_districts(district_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            reviewed_at TIMESTAMPTZ, reviewed_by TEXT REFERENCES verifyd_identities(id))""")
        cur.execute("""ALTER TABLE verifyd_safety_district_applications
            ADD COLUMN IF NOT EXISTS invitation_id TEXT REFERENCES verifyd_safety_district_invitations(invitation_id),
            ADD COLUMN IF NOT EXISTS connection_requested_at TIMESTAMPTZ""")
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS district_one_current_connection_application
            ON verifyd_safety_district_applications(invitation_id)
            WHERE invitation_id IS NOT NULL AND status IN ('pending','approved')""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_application_recoveries(
            recovery_id TEXT PRIMARY KEY,
            source_application_id TEXT NOT NULL UNIQUE REFERENCES verifyd_safety_district_applications(application_id),
            invitation_id TEXT NOT NULL UNIQUE REFERENCES verifyd_safety_district_invitations(invitation_id),
            recipient_id TEXT NOT NULL REFERENCES verifyd_identities(id),
            proposed_by TEXT NOT NULL REFERENCES verifyd_identities(id),
            proposed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            confirmed_at TIMESTAMPTZ,
            replacement_application_id TEXT REFERENCES verifyd_safety_district_applications(application_id))""")
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS district_one_pending_application
            ON verifyd_safety_district_applications(applicant_id) WHERE status='pending'""")
    return actor

class Application(BaseModel):
    display_name: str = Field(min_length=3,max_length=150)
    office_email: str = Field(min_length=6,max_length=254)
    office_phone: str = Field(min_length=10,max_length=32)
    authority_reference: str = Field(min_length=10,max_length=800)

class Decision(BaseModel):
    decision: Literal["approve","reject"]
    authority_verified: bool = False
    school_agreement_verified: bool = False

@router.post("/districts/applications")
def apply(payload: Application, authorization: Optional[str]=Header(default=None)):
    actor=prepare(authorization)
    aid=str(actor["id"])
    if not is_valid_email(payload.office_email.strip()) or not payload.display_name.strip() or not payload.authority_reference.strip():
        fail(422,"invalid_district_application")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_application:"+aid,))
        cur.execute("""SELECT COUNT(*) AS n FROM verifyd_safety_district_applications
            WHERE applicant_id=%s AND (status='pending' OR created_at>NOW()-interval '24 hours')""",(aid,))
        if cur.fetchone()["n"]:
            fail(409,"existing_or_recent_application")
        key="dapp_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_applications
            (application_id,applicant_id,display_name,office_email,office_phone,authority_reference)
            VALUES(%s,%s,%s,%s,%s,%s)""",(key,aid,payload.display_name.strip(),payload.office_email.strip(),payload.office_phone.strip(),payload.authority_reference.strip()))
    return {"ok":True,"application_id":key,"status":"pending","school_access_granted":False}

@router.get("/districts/applications/mine")
def mine(authorization: Optional[str]=Header(default=None)):
    actor=prepare(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT a.application_id,a.display_name,a.status,a.district_id,m.accepted_at,a.invitation_id,a.connection_requested_at
            FROM verifyd_safety_district_applications a LEFT JOIN verifyd_safety_district_members m
            ON m.district_id=a.district_id AND m.identity_id=a.applicant_id
            WHERE a.applicant_id=%s ORDER BY a.created_at DESC LIMIT 20""",(str(actor["id"]),))
        rows=[dict(r) for r in cur.fetchall()]
        for row in rows:
            row["own_recovery_candidates"]=[]
            if row["status"]!="pending" or row["invitation_id"]:
                continue
            # Only the original applicant's own submission and their own
            # principal-approved invitation are discoverable here.
            cur.execute("""SELECT v.invitation_id,s.school_name,i.handle,v.email,
                r.recovery_id,r.confirmed_at
                FROM verifyd_safety_district_applications a
                JOIN verifyd_safety_district_invitations v ON v.email=lower(trim(a.office_email))
                JOIN verifyd_safety_training_schools s ON s.school_id=v.school_id
                JOIN verifyd_identities i ON i.email_lower=v.email
                JOIN verifyd_safety_training_members p ON p.school_id=v.school_id AND p.identity_id=a.applicant_id AND p.role='principal'
                LEFT JOIN verifyd_safety_district_application_recoveries r ON r.invitation_id=v.invitation_id
                WHERE a.application_id=%s AND a.applicant_id=%s
                AND v.invited_by=a.applicant_id AND to_jsonb(v)->>'conditional_approved_by'=a.applicant_id
                AND to_jsonb(v)->>'conditional_approved_at' IS NOT NULL
                AND i.id<>a.applicant_id AND i.status='active' AND i.email_verified
                AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
                AND (v.recipient_id IS NULL OR v.recipient_id=i.id)
                AND v.role='superintendent' AND v.revoked_at IS NULL
                AND v.accepted_at IS NULL AND v.approved_at IS NULL AND v.expires_at>NOW()
                AND (r.recovery_id IS NULL OR r.source_application_id=a.application_id)
                AND NOT EXISTS (SELECT 1 FROM verifyd_safety_district_applications linked
                    WHERE linked.invitation_id=v.invitation_id AND linked.status IN ('pending','approved'))
                ORDER BY v.created_at DESC LIMIT 20""",(row["application_id"],str(actor["id"])))
            row["own_recovery_candidates"]=[dict(v) for v in cur.fetchall()]
        return {"ok":True,"applications":rows}

@router.get("/districts/owner/applications")
def owner_queue(authorization: Optional[str]=Header(default=None)):
    actor=prepare(authorization)
    _operator(actor)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT a.application_id,a.display_name,a.office_email,a.office_phone,
            a.authority_reference,i.handle,a.invitation_id,a.connection_requested_at,
            i.email_lower AS applicant_email,s.school_name,
            to_jsonb(v)->>'conditional_approved_at' AS conditional_approved_at
            FROM verifyd_safety_district_applications a
            JOIN verifyd_identities i ON i.id=a.applicant_id
            LEFT JOIN verifyd_safety_district_invitations v ON v.invitation_id=a.invitation_id
            LEFT JOIN verifyd_safety_training_schools s ON s.school_id=v.school_id
            WHERE a.status='pending'
            ORDER BY a.created_at LIMIT 100""")
        rows=[dict(r) for r in cur.fetchall()]
        for row in rows:
            row["recovery_candidates"]=[]
            if row["invitation_id"] or row["applicant_email"]==row["office_email"].strip().lower():
                continue
            cur.execute("""SELECT v.invitation_id,s.school_name,i.handle,
                r.recovery_id,r.confirmed_at
                FROM verifyd_safety_district_invitations v
                JOIN verifyd_safety_training_schools s ON s.school_id=v.school_id
                JOIN verifyd_identities i ON i.email_lower=v.email
                LEFT JOIN verifyd_safety_district_application_recoveries r ON r.invitation_id=v.invitation_id
                WHERE v.email=%s AND i.status='active' AND i.email_verified
                AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
                AND (v.recipient_id IS NULL OR v.recipient_id=i.id)
                AND v.role='superintendent' AND v.revoked_at IS NULL
                AND v.accepted_at IS NULL AND v.approved_at IS NULL AND v.expires_at>NOW()
                AND to_jsonb(v)->>'conditional_approved_at' IS NOT NULL
                AND (r.recovery_id IS NULL OR r.source_application_id=%s)
                ORDER BY v.created_at DESC LIMIT 20""",(row["office_email"].strip().lower(),row["application_id"]))
            row["recovery_candidates"]=[dict(v) for v in cur.fetchall()]
        return {"ok":True,"applications":rows}

class RecoveryProposal(BaseModel, extra="forbid"):
    invitation_id: str = Field(pattern=r"^dinv_[0-9a-f]{32}$")
    correction_verified: Literal[True]


@router.post("/districts/owner/applications/{application_id}/propose-recovery")
def propose_recovery(application_id: str,payload: RecoveryProposal,authorization: Optional[str]=Header(default=None)):
    return _propose_recovery(application_id,payload,authorization,own=False)


@router.post("/districts/applications/{application_id}/request-recovery")
def request_own_recovery(application_id:str,payload:RecoveryProposal,authorization:Optional[str]=Header(default=None)):
    return _propose_recovery(application_id,payload,authorization,own=True)


def _propose_recovery(application_id,payload,authorization,own):
    # This records a correction request only. The original applicant may
    # release their own submission to the recipient of their own approved
    # invitation; the recipient must still consent and an independent owner
    # must independently verify authority and school agreement.
    from trust_voice_school_district_invitations import setup,current_principal
    from trust_voice_school_comms_extensions_policy import enabled
    actor=setup(authorization);aid=str(actor["id"])
    if not own:
        _operator(actor)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT a.*,i.email_lower AS source_email
            FROM verifyd_safety_district_applications a
            JOIN verifyd_identities i ON i.id=a.applicant_id
            WHERE a.application_id=%s AND a.status='pending'
            AND a.invitation_id IS NULL FOR UPDATE OF a""",(application_id,))
        source=cur.fetchone()
        if not source or (own and source["applicant_id"]!=aid) or (not own and source["applicant_id"]==aid):
            fail(403,"eligible_pending_application_required")
        email=source["office_email"].strip().lower()
        if email==source["source_email"]:
            fail(409,"application_identity_correction_not_required")
        cur.execute("""SELECT v.*,i.id AS target_id FROM verifyd_safety_district_invitations v
            JOIN verifyd_identities i ON i.email_lower=v.email
            WHERE v.invitation_id=%s AND v.email=%s AND v.role='superintendent'
            AND i.status='active' AND i.email_verified
            AND (v.handle_lower='' OR v.handle_lower=i.handle_lower)
            AND (v.recipient_id IS NULL OR v.recipient_id=i.id)
            AND v.revoked_at IS NULL AND v.expires_at>NOW()
            AND v.accepted_at IS NULL AND v.approved_at IS NULL FOR UPDATE OF v""",
            (payload.invitation_id,email))
        v=cur.fetchone()
        if (not v or not v["conditional_approved_at"]
            or not current_principal(cur,v["school_id"],v["conditional_approved_by"])
            or not enabled(v["school_id"],"district_connect")
            or v["target_id"] in {source["applicant_id"],v["invited_by"],v["conditional_approved_by"]}):
            fail(403,"independent_matching_invitation_required")
        if own:
            if v["invited_by"]!=aid or v["conditional_approved_by"]!=aid:
                fail(403,"own_principal_invitation_required")
        elif aid in {v["target_id"],v["invited_by"],v["conditional_approved_by"]}:
            fail(403,"independent_owner_required")
        cur.execute("""SELECT 1 FROM verifyd_safety_district_applications WHERE invitation_id=%s
            AND status IN ('pending','approved')""",(v["invitation_id"],))
        if cur.fetchone():
            fail(409,"connection_application_already_exists")
        cur.execute("""SELECT * FROM verifyd_safety_district_application_recoveries
            WHERE source_application_id=%s OR invitation_id=%s FOR UPDATE""",(application_id,v["invitation_id"]))
        existing=cur.fetchall()
        if existing:
            if len(existing)==1 and existing[0]["source_application_id"]==application_id and existing[0]["invitation_id"]==v["invitation_id"] and existing[0]["recipient_id"]==v["target_id"] and not existing[0]["confirmed_at"]:
                return {"ok":True,"recovery_id":existing[0]["recovery_id"],"school_access_granted":False}
            fail(409,"application_recovery_already_exists")
        key="drec_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_application_recoveries
            (recovery_id,source_application_id,invitation_id,recipient_id,proposed_by)
            VALUES(%s,%s,%s,%s,%s)""",(key,application_id,v["invitation_id"],v["target_id"],aid))
    return {"ok":True,"recovery_id":key,"school_access_granted":False}


@router.post("/districts/owner/applications/{application_id}/review")
def review(application_id: str,payload: Decision,authorization: Optional[str]=Header(default=None)):
    actor=prepare(authorization)
    _operator(actor)
    aid=str(actor["id"])
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT * FROM verifyd_safety_district_applications WHERE application_id=%s FOR UPDATE",(application_id,))
        row=cur.fetchone()
        if not row or row["status"]!="pending":
            fail(409,"application_not_pending")
        if row["applicant_id"]==aid:
            fail(403,"independent_owner_required")
        did=None
        status="rejected"
        if payload.decision=="approve":
            if not payload.authority_verified:
                fail(422,"independent_authority_verification_required")
            cur.execute("SELECT id FROM verifyd_identities WHERE id=%s AND status='active' AND email_verified",(row["applicant_id"],))
            if not cur.fetchone():
                fail(403,"applicant_not_verified")
            # Serialize district establishment by office address, including the
            # legacy standalone workflow. Never transfer another applicant's record.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_office:"+row["office_email"].strip().lower(),))
            cur.execute("""SELECT 1 FROM verifyd_safety_districts WHERE lower(office_email)=%s
                AND revoked_at IS NULL""",(row["office_email"].strip().lower(),))
            if cur.fetchone():
                fail(409,"district_office_already_registered")
            if row["invitation_id"]:
                from trust_voice_school_district_invitations import complete_connection_application
                did=complete_connection_application(cur,row,aid,payload)
                cur.execute("""UPDATE verifyd_safety_district_applications SET status='approved',
                    district_id=%s,reviewed_at=NOW(),reviewed_by=%s WHERE application_id=%s""",
                    (did,aid,application_id))
                return {"ok":True,"status":"approved","school_access_granted":True,
                        "district_id":did,"media_authorized":False}
            cur.execute("""SELECT 1 FROM verifyd_safety_district_application_recoveries
                WHERE source_application_id=%s""",(application_id,))
            if cur.fetchone():
                fail(409,"application_recovery_requires_recipient_confirmation")
            cur.execute("""SELECT 1 FROM verifyd_safety_district_applications
                WHERE lower(office_email)=%s AND invitation_id IS NOT NULL AND status='pending'""",
                (row["office_email"].strip().lower(),))
            if cur.fetchone():
                fail(409,"invitation_bound_application_requires_review")
            did="district_"+uuid.uuid4().hex
            cur.execute("""INSERT INTO verifyd_safety_districts(district_id,display_name,office_phone,office_email,verified_at,verified_by)
                VALUES(%s,%s,%s,%s,NOW(),%s)""",(did,row["display_name"],row["office_phone"],row["office_email"],aid))
            cur.execute("""INSERT INTO verifyd_safety_district_members(district_id,identity_id,role,verified_at,verified_by)
                VALUES(%s,%s,'superintendent',NOW(),%s)""",(did,row["applicant_id"],aid))
            status="approved"
        cur.execute("""UPDATE verifyd_safety_district_applications SET status=%s,district_id=%s,
            reviewed_at=NOW(),reviewed_by=%s WHERE application_id=%s""",(status,did,aid,application_id))
    return {"ok":True,"status":status,"school_access_granted":False}

@router.post("/districts/{district_id}/accept")
def accept(district_id: str,authorization: Optional[str]=Header(default=None)):
    actor=prepare(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_safety_district_members m SET accepted_at=COALESCE(m.accepted_at,NOW())
            FROM verifyd_safety_districts d WHERE m.district_id=d.district_id AND m.district_id=%s AND m.identity_id=%s
            AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL AND m.revoked_at IS NULL
            AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL RETURNING m.district_id""",(district_id,str(actor["id"])))
        if not cur.fetchone():
            fail(404,"verified_membership_not_found")
    return {"ok":True,"school_access_granted":False}

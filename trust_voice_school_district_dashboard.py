"""Verified district directory and read-only routing readiness. No incident grants."""
import os
import uuid
from typing import Optional, Literal
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_school_safety_training import _actor
from trust_voice_school_safety_consents import _consent_schema, _school_accepted
from trust_voice_school_district_store import ensure_schema, dashboard_schools
from trust_voice_school_comms_extensions_policy import enabled

router = APIRouter(prefix="/trust-voice/school-safety", tags=["District dashboard"])

def dashboard_enabled():
    return all(os.getenv(key,"").strip().lower() in {"1","true","yes","on"}
               for key in ("VERIFYD_SAFETY_LIVE_COMMS_ENABLED","VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED"))

@router.get("/districts/dashboard")
def district_dashboard(authorization: Optional[str] = Header(default=None)):
    if not dashboard_enabled():
        raise HTTPException(404, detail={"error":"not_found"})
    actor = _actor(authorization)
    aid = str(actor["id"])
    _consent_schema()
    ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT d.district_id,d.display_name,m.role
            FROM verifyd_safety_districts d
            JOIN verifyd_safety_district_members m ON m.district_id=d.district_id
            JOIN verifyd_identities i ON i.id=m.identity_id
            WHERE m.identity_id=%s AND i.status='active' AND i.email_verified
              AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL
              AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
              AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL
            ORDER BY d.district_id""", (aid,))
        districts = [dict(row) for row in cur.fetchall()]
        result = []
        for district in districts:
            schools = []
            for sid in dashboard_schools(cur,district["district_id"],aid):
                if not enabled(sid,"district_connect") or not _school_accepted(cur,sid):
                    continue
                cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(sid,))
                row = cur.fetchone()
                if row:
                    schools.append({"school_id":sid,"school_name":row["school_name"]})
            # Only expose directory entries in the viewer's verified district.
            # A shared current, consented school connection is required for
            # other members. No emails, phone numbers or student records.
            school_ids={school["school_id"] for school in schools}
            cur.execute("""SELECT m.identity_id,m.role,i.handle
                FROM verifyd_safety_district_members m
                JOIN verifyd_identities i ON i.id=m.identity_id
                WHERE m.district_id=%s AND m.verified_at IS NOT NULL
                AND m.verified_by IS NOT NULL AND m.accepted_at IS NOT NULL
                AND m.revoked_at IS NULL AND i.status='active' AND i.email_verified
                ORDER BY m.role,i.handle LIMIT 100""",(district["district_id"],))
            team=[]
            for member in cur.fetchall():
                shared=school_ids.intersection(dashboard_schools(cur,district["district_id"],member["identity_id"]))
                if member["identity_id"]==aid or shared:
                    team.append({"handle":member["handle"],"role":member["role"],
                        "is_self":member["identity_id"]==aid,"authorized_school_count":len(shared)})
            # Transport diagnostics are deliberately separate from authorization,
            # and do not claim device, drill or emergency-system certification.
            from trust_voice_school_test_live_media import pilot_enabled,district_transport_readiness,district_outgoing_enabled,authorize
            for school in schools:
                sid=school["school_id"]
                if school["school_name"].strip().casefold()!="test school" or not pilot_enabled(sid):
                    school["district_audio"]={"communications_available":False,
                        "blockers":["test_school_audio_not_enabled"]}
                else:
                    school["district_audio"]=district_transport_readiness(cur,True,[aid])
                school["principal_contacts"]=[]
                if (school["district_audio"]["communications_available"] and district_outgoing_enabled()
                    and district["role"] in {"superintendent","deputy"}):
                    cur.execute("""SELECT DISTINCT i.id AS identity_id,i.handle
                        FROM verifyd_safety_training_members p JOIN verifyd_identities i ON i.id=p.identity_id
                        WHERE p.school_id=%s AND p.role='principal' AND i.status='active'
                        AND i.email_verified AND i.id<>%s ORDER BY i.handle LIMIT 20""",(sid,aid))
                    for candidate in cur.fetchall():
                        try:
                            if authorize(cur,sid,candidate["identity_id"]):
                                school["principal_contacts"].append({**dict(candidate),
                                    "role":"principal","district_id":district["district_id"]})
                        except HTTPException as exc:
                            if exc.status_code not in (401,403,404,409):
                                raise

            result.append({**district,"schools":schools,"team":team,
                "directory_available":True,"readiness_available":True,
                "written_notices_available":district_notices_enabled() and district["role"] in {"superintendent","deputy"} and any(notice_school_enabled(cur,s["school_id"]) for s in schools),
                "communications_available":any(s["district_audio"]["communications_available"] for s in schools)})
    return {"ok":True,"districts":result,"incident_status_available":False,
            "communications_available":any(d["communications_available"] for d in result),
            "readiness_available":bool(result)}


# Written district notices are a separate, default-off, synthetic-school
# feature. They do not initiate media, emergency alerts, or native push.
def district_notices_enabled():
    return dashboard_enabled() and os.getenv("VERIFYD_SAFETY_TEST_DISTRICT_NOTICES_ENABLED")=="1"


def notice_fail(status,code):
    raise HTTPException(status,detail={"error":code})


def notice_actor(authorization):
    if not district_notices_enabled():
        notice_fail(404,"not_found")
    identity=_actor(authorization)
    _consent_schema()
    ensure_schema()
    return str(identity["id"])


def notice_schema(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_district_notices_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_notices (
        notice_id TEXT PRIMARY KEY, district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
        sender_id TEXT NOT NULL REFERENCES verifyd_identities(id), client_id UUID NOT NULL,
        message TEXT NOT NULL, school_ids TEXT[] NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), expires_at TIMESTAMPTZ NOT NULL,
        UNIQUE(district_id,sender_id,client_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_district_notice_recipients (
        notice_id TEXT NOT NULL REFERENCES verifyd_safety_district_notices(notice_id),
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        acknowledged_at TIMESTAMPTZ, PRIMARY KEY(notice_id,school_id,identity_id))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS district_notice_inbox_idx
        ON verifyd_safety_district_notice_recipients(school_id,identity_id,notice_id)""")


def notice_leadership(cur,district_id,aid):
    cur.execute("""SELECT 1 FROM verifyd_safety_district_members m
        JOIN verifyd_safety_districts d USING(district_id)
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE m.district_id=%s AND m.identity_id=%s AND m.role IN ('superintendent','deputy')
        AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL AND m.accepted_at IS NOT NULL
        AND m.revoked_at IS NULL AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL
        AND d.revoked_at IS NULL AND i.status='active' AND i.email_verified""",(district_id,aid))
    return bool(cur.fetchone())


def notice_school_enabled(cur,school_id):
    from trust_voice_school_test_live_media import pilot_enabled
    if not enabled(school_id,"district_connect") or not pilot_enabled(school_id) or not _school_accepted(cur,school_id):
        return False
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school_id,))
    row=cur.fetchone()
    return bool(row and row["school_name"].strip().casefold()=="test school")


def notice_sender_scope(cur,district_id,sender_id,school_id):
    return (notice_leadership(cur,district_id,sender_id)
        and school_id in dashboard_schools(cur,district_id,sender_id)
        and notice_school_enabled(cur,school_id))


def notice_principal(cur,school_id,aid):
    from trust_voice_school_test_live_media import authorize
    if not notice_school_enabled(cur,school_id):
        return False
    try:
        return bool(authorize(cur,school_id,aid))
    except HTTPException as exc:
        if exc.status_code in (401,403,404,409):
            return False
        raise


class DistrictNoticeRequest(BaseModel,extra="forbid"):
    client_id: uuid.UUID
    school_ids: list[str] = Field(min_length=1,max_length=10)
    message: str = Field(min_length=1,max_length=1500)
    confirm_routine_test_notice: Literal[True]


@router.post("/districts/{district_id}/notices")
def send_district_notice(district_id:str,body:DistrictNoticeRequest,authorization:Optional[str]=Header(default=None)):
    aid=notice_actor(authorization)
    schools=sorted(set(body.school_ids))
    message=body.message.strip()
    if not message or any(not s or len(s)>128 for s in schools):
        notice_fail(422,"invalid_notice")
    with get_db() as conn:
        cur=conn.cursor()
        notice_schema(cur)
        # Serialize sender submissions for idempotency and rate limits.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("district_notice:"+district_id+":"+aid,))
        if not notice_leadership(cur,district_id,aid):
            notice_fail(403,"district_leadership_required")
        authorized=set(dashboard_schools(cur,district_id,aid))
        if not set(schools).issubset(authorized) or any(not notice_school_enabled(cur,s) for s in schools):
            notice_fail(403,"current_test_school_connection_required")
        cur.execute("""SELECT notice_id,message,school_ids FROM verifyd_safety_district_notices
            WHERE district_id=%s AND sender_id=%s AND client_id=%s""",(district_id,aid,str(body.client_id)))
        existing=cur.fetchone()
        if existing:
            if existing["message"]!=message or existing["school_ids"]!=schools:
                notice_fail(409,"client_id_conflict")
            return {"ok":True,"notice_id":existing["notice_id"],"created":False,
                "test_only":True,"push_sent":False}
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_district_notices
            WHERE district_id=%s AND sender_id=%s AND created_at>NOW()-interval '24 hours'""",(district_id,aid))
        if cur.fetchone()["n"]>=10:
            notice_fail(429,"district_notice_daily_limit")
        recipients=[]
        for school in schools:
            cur.execute("""SELECT DISTINCT i.id FROM verifyd_safety_training_members p
                JOIN verifyd_identities i ON i.id=p.identity_id
                WHERE p.school_id=%s AND p.role='principal' AND i.status='active'
                AND i.email_verified AND i.id<>%s ORDER BY i.id LIMIT 21""",(school,aid))
            candidates=[x["id"] for x in cur.fetchall()]
            if len(candidates)>20:
                notice_fail(409,"principal_recipient_limit")
            current=[x for x in candidates if notice_principal(cur,school,x)]
            if not current:
                notice_fail(409,"no_authorized_principal")
            recipients.extend((school,x) for x in current)
        nid="dnotice_"+uuid.uuid4().hex
        cur.execute("""INSERT INTO verifyd_safety_district_notices
            (notice_id,district_id,sender_id,client_id,message,school_ids,expires_at)
            VALUES(%s,%s,%s,%s,%s,%s,NOW()+interval '24 hours')""",(nid,district_id,aid,str(body.client_id),message,schools))
        for school,recipient in recipients:
            cur.execute("""INSERT INTO verifyd_safety_district_notice_recipients
                (notice_id,school_id,identity_id) VALUES(%s,%s,%s)""",(nid,school,recipient))
    return {"ok":True,"notice_id":nid,"created":True,"recipient_count":len(recipients),
        "test_only":True,"push_sent":False}


@router.get("/schools/{school_id}/district-notices")
def district_notice_inbox(school_id:str,authorization:Optional[str]=Header(default=None)):
    aid=notice_actor(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        notice_schema(cur)
        if not notice_principal(cur,school_id,aid):
            notice_fail(403,"principal_required")
        cur.execute("""SELECT n.notice_id,n.district_id,n.sender_id,n.message,n.created_at,n.expires_at,
            d.display_name AS district_name,r.acknowledged_at
            FROM verifyd_safety_district_notice_recipients r JOIN verifyd_safety_district_notices n USING(notice_id)
            JOIN verifyd_safety_districts d USING(district_id)
            WHERE r.school_id=%s AND r.identity_id=%s AND n.expires_at>NOW()
            ORDER BY n.created_at DESC LIMIT 100""",(school_id,aid))
        notices=[]
        for row in cur.fetchall():
            if notice_sender_scope(cur,row["district_id"],row["sender_id"],school_id):
                notices.append({k:v for k,v in row.items() if k not in {"sender_id","district_id"}})
    return {"ok":True,"notices":notices,"test_only":True,"push_available":False}


@router.post("/schools/{school_id}/district-notices/{notice_id}/acknowledge")
def acknowledge_district_notice(school_id:str,notice_id:str,authorization:Optional[str]=Header(default=None)):
    aid=notice_actor(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        notice_schema(cur)
        if not notice_principal(cur,school_id,aid):
            notice_fail(403,"principal_required")
        cur.execute("""SELECT n.district_id,n.sender_id FROM verifyd_safety_district_notice_recipients r
            JOIN verifyd_safety_district_notices n USING(notice_id)
            WHERE r.notice_id=%s AND r.school_id=%s AND r.identity_id=%s AND n.expires_at>NOW()
            FOR UPDATE OF r""",(notice_id,school_id,aid))
        row=cur.fetchone()
        if not row or not notice_sender_scope(cur,row["district_id"],row["sender_id"],school_id):
            notice_fail(404,"current_notice_required")
        cur.execute("""UPDATE verifyd_safety_district_notice_recipients
            SET acknowledged_at=COALESCE(acknowledged_at,NOW())
            WHERE notice_id=%s AND school_id=%s AND identity_id=%s RETURNING acknowledged_at""",(notice_id,school_id,aid))
        ack=cur.fetchone()["acknowledged_at"]
    return {"ok":True,"acknowledged_at":ack,"emergency_status_changed":False}


@router.get("/districts/{district_id}/notices")
def district_notice_history(district_id:str,authorization:Optional[str]=Header(default=None)):
    aid=notice_actor(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        notice_schema(cur)
        if not notice_leadership(cur,district_id,aid):
            notice_fail(403,"district_leadership_required")
        schools=set(dashboard_schools(cur,district_id,aid))
        cur.execute("""SELECT notice_id,message,created_at,expires_at,school_ids FROM verifyd_safety_district_notices
            WHERE district_id=%s AND sender_id=%s AND expires_at>NOW()
            ORDER BY created_at DESC LIMIT 50""",(district_id,aid))
        history=[]
        for row in cur.fetchall():
            if not set(row["school_ids"]).issubset(schools) or any(not notice_school_enabled(cur,s) for s in row["school_ids"]):
                continue
            cur.execute("""SELECT school_id,identity_id,acknowledged_at FROM verifyd_safety_district_notice_recipients
                WHERE notice_id=%s ORDER BY school_id,identity_id""",(row["notice_id"],))
            recipients=[x for x in cur.fetchall() if notice_principal(cur,x["school_id"],x["identity_id"])]
            history.append({**dict(row),"recipient_count":len(recipients),
                "acknowledged_count":sum(x["acknowledged_at"] is not None for x in recipients)})
    return {"ok":True,"notices":history,"test_only":True,"push_available":False}

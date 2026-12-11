"""Verified district directory and read-only routing readiness. No incident grants."""
import os
from typing import Optional
from fastapi import APIRouter, Header, HTTPException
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
            # other members, except office staff approved by the superintendent.
            # No emails, phone numbers or student records.
            school_ids={school["school_id"] for school in schools}
            cur.execute("""SELECT m.identity_id,m.role,i.handle
                FROM verifyd_safety_district_members m
                JOIN verifyd_identities i ON i.id=m.identity_id
                WHERE m.district_id=%s AND m.verified_at IS NOT NULL
                AND m.verified_by IS NOT NULL AND m.accepted_at IS NOT NULL
                AND m.revoked_at IS NULL AND i.status='active' AND i.email_verified
                ORDER BY m.role,i.handle LIMIT 100""",(district["district_id"],))
            members=cur.fetchall()
            managed=set()
            if district["role"]=="superintendent":
                cur.execute("SELECT to_regclass('verifyd_safety_district_team_invites') AS present")
                if (cur.fetchone() or {}).get("present"):
                    cur.execute("""SELECT recipient_id FROM verifyd_safety_district_team_invites
                        WHERE district_id=%s AND approved_at IS NOT NULL AND revoked_at IS NULL""",
                        (district["district_id"],))
                    managed={row["recipient_id"] for row in cur.fetchall()}
            team=[]
            for member in members:
                shared=school_ids.intersection(dashboard_schools(cur,district["district_id"],member["identity_id"]))
                if member["identity_id"]==aid or shared or member["identity_id"] in managed:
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
                "communications_available":any(s["district_audio"]["communications_available"] for s in schools)})
    return {"ok":True,"districts":result,"incident_status_available":False,
            "communications_available":any(d["communications_available"] for d in result),
            "readiness_available":bool(result)}

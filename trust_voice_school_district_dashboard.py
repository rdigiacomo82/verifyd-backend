"""Read-only district dashboard. Disabled by default; no incident or media access."""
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
            result.append({**district,"schools":schools})
    return {"ok":True,"districts":result,"incident_status_available":False,
            "communications_available":False,"readiness_available":False}

"""School command readiness evidence. Opt-in per school; no notification side effects."""
import os
from typing import Literal, Optional
from fastapi import APIRouter, Header
from pydantic import BaseModel
from database import get_db
from trust_voice_school_safety_training import _actor, _audit
from trust_voice_school_broadcasts import schema, role, fail

router = APIRouter(prefix="/trust-voice/school-safety", tags=["Command readiness"])
CHECKS = ("foreground_notification", "locked_screen_notification", "sound", "vibration",
          "offline_recovery", "coordinator_escalation_drill", "all_clear_drill")
def available(school_id):
    return (os.getenv("VERIFYD_SAFETY_COMMAND_READINESS_ENABLED", "").lower() == "true"
            and school_id in os.getenv("VERIFYD_SAFETY_COMMAND_READINESS_SCHOOL_IDS", "").split(","))
def authorize(cur, school_id, aid, write=False):
    kind, principal = role(cur, school_id, aid)
    if kind not in {"admin", "response"} or (write and not principal):
        fail(403, "command_readiness_forbidden")
def setup(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_command_readiness (
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        check_key TEXT NOT NULL, outcome TEXT NOT NULL CHECK(outcome IN ('passed','failed','not_tested')),
        platform TEXT NOT NULL CHECK(platform IN ('ios','android','chromebook','web','district_drill')),
        recorded_by TEXT NOT NULL REFERENCES verifyd_identities(id),
        recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY(school_id,check_key,platform))""")
class Evidence(BaseModel):
    check_key: Literal["foreground_notification","locked_screen_notification","sound","vibration",
                       "offline_recovery","coordinator_escalation_drill","all_clear_drill"]
    outcome: Literal["passed","failed","not_tested"]
    platform: Literal["ios","android","chromebook","web","district_drill"]
    observed_by_school: Literal[True]

@router.get("/schools/{school_id}/command/readiness")
def read(school_id: str, authorization: Optional[str] = Header(default=None)):
    if not available(school_id): fail(404,"not_found")
    aid = str(_actor(authorization)["id"])
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        authorize(cur,school_id,aid)
        setup(cur)
        cur.execute("""SELECT check_key,outcome,platform,recorded_at FROM verifyd_safety_command_readiness
                       WHERE school_id=%s ORDER BY check_key,platform""",(school_id,))
        return {"ok":True,"records":[dict(r) for r in cur.fetchall()],
                "checks":CHECKS,"evidence_type":"school_attested","automatic_verification":False}

@router.put("/schools/{school_id}/command/readiness")
def save(school_id: str, payload: Evidence, authorization: Optional[str] = Header(default=None)):
    if not available(school_id): fail(404,"not_found")
    aid = str(_actor(authorization)["id"])
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        authorize(cur,school_id,aid,write=True)
        setup(cur)
        cur.execute("""INSERT INTO verifyd_safety_command_readiness
           (school_id,check_key,outcome,platform,recorded_by) VALUES(%s,%s,%s,%s,%s)
           ON CONFLICT(school_id,check_key,platform) DO UPDATE SET
           outcome=EXCLUDED.outcome,recorded_by=EXCLUDED.recorded_by,recorded_at=NOW()""",
           (school_id,payload.check_key,payload.outcome,payload.platform,aid))
        _audit(cur,school_id,aid,"command_readiness_recorded",payload.check_key)
    return {"ok":True,"saved":True,"notifications_sent":False,"automatic_verification":False}

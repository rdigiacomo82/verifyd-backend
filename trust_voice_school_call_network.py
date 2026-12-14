"""Phase-one private school communication destinations. No new calling privileges.
Aliases are school-local routing labels, NOT personal/public VeriFYD identities.
Classroom records reserve a school-local destination; devices are not enrolled here.
"""
import os
import re
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from trust_voice_school_call_invites import actor, authorized_call_role, check_participants

router = APIRouter()
ROLES = {
    "office": ("Main Office", "Office"),
    "principal": ("Principal", "Principal"),
    "assistant": ("Assistant Principal", "Assistant"),
    "nurse": ("School Nurse", "Nurse"),
    "guidance": ("Guidance Counselor", "Guidance"),
    "transportation": ("Transportation", "Transportation"),
    "facilities": ("Facilities", "Facilities"),
}
ROOM = re.compile(r"room_[a-z0-9]{1,16}")
CODE = re.compile(r"[A-Za-z0-9]{2,12}")

def fail(status, code):
    raise HTTPException(status, detail={"error": code})

def enabled(school):
    return (os.getenv("VERIFYD_SAFETY_SCHOOL_NETWORK_ENABLED", "").lower() in {"1","true"}
            and school != "*" and school in {s.strip() for s in os.getenv(
                "VERIFYD_SAFETY_SCHOOL_NETWORK_SCHOOL_IDS","").split(",") if s.strip() and s.strip() != "*"})

def authorize(cur, school, identity, *, write=False):
    if not enabled(school):
        fail(404,"school_network_not_enabled")
    # Phase one is intentionally synthetic-only, even if an operator misconfigures the allowlist.
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school,))
    record = cur.fetchone()
    if not record or record["school_name"].strip().casefold() != "test school":
        fail(403,"school_network_test_scope_required")
    kind, principal = authorized_call_role(cur,school,identity)
    if kind != "admin" or (write and not principal):
        fail(403,"school_network_administrator_required")
    return principal

def schema(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_school_network_schema'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_school_network_destinations(
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        destination_key TEXT NOT NULL, alias TEXT NOT NULL, label TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('role','classroom')),
        assignee_id TEXT REFERENCES verifyd_identities(id),
        enabled BOOLEAN NOT NULL DEFAULT TRUE, revision INTEGER NOT NULL DEFAULT 1,
        updated_by TEXT NOT NULL REFERENCES verifyd_identities(id),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY(school_id,destination_key), UNIQUE(school_id,alias),
        CHECK(kind='role' OR assignee_id IS NULL))""")

def naming(cur,school):
    cur.execute("SELECT to_regclass('verifyd_safety_managed_roster_settings') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        fail(409,"school_network_prefix_required")
    cur.execute("SELECT school_code FROM verifyd_safety_managed_roster_settings WHERE school_id=%s",(school,))
    row = cur.fetchone()
    code = str(row["school_code"]) if row else ""
    if not CODE.fullmatch(code):
        fail(409,"school_network_prefix_required")
    return code.upper()

def label_for(key):
    if key in ROLES:
        name,suffix=ROLES[key]
        return "role",name,suffix
    if ROOM.fullmatch(key):
        room=key[5:].upper()
        return "classroom","Classroom "+room,"Room"+room
    fail(422,"invalid_school_network_destination")

def candidates(cur,school):
    from trust_voice_school_broadcasts import ROLE_SQL,POLICY_VERSION
    cur.execute("SELECT q.identity_id,i.handle FROM ("+ROLE_SQL+") q JOIN verifyd_identities i ON i.id=q.identity_id WHERE q.kind='admin' ORDER BY i.handle LIMIT 250",
                (POLICY_VERSION,POLICY_VERSION,school))
    return {str(x["identity_id"]):str(x["handle"]) for x in cur.fetchall()}

def snapshot(cur,school,principal):
    code=naming(cur,school)
    people=candidates(cur,school)
    cur.execute("""SELECT destination_key,alias,label,kind,assignee_id,enabled,revision
        FROM verifyd_safety_school_network_destinations WHERE school_id=%s ORDER BY destination_key""",(school,))
    rows={r["destination_key"]:dict(r) for r in cur.fetchall()}
    output=[]
    for key in list(ROLES)+sorted(k for k in rows if k not in ROLES):
        kind,label,suffix=label_for(key)
        r=rows.get(key,{"destination_key":key,"alias":"@"+code+"_"+suffix,"label":label,
                        "kind":kind,"assignee_id":None,"enabled":True,"revision":0})
        owner=people.get(str(r["assignee_id"])) if r["assignee_id"] else None
        output.append({"key":key,"handle":r["alias"],"label":r["label"],"kind":r["kind"],
                       "assignee_handle":owner if principal else None,"assigned":bool(owner),
                       "enabled":r["enabled"],"revision":r["revision"],
                       "device_enrolled":False if kind=="classroom" else None})
    return {"ok":True,"school_id":school,"can_manage":principal,"destinations":output,
            "administrator_handles":list(people.values()) if principal else [],
            "pilot_only":True,"physical_delivery_verified":False,"classroom_device_activation":False}

class DestinationUpdate(BaseModel,extra="forbid"):
    assignee_handle: Optional[str]=Field(default=None,max_length=80)
    enabled: bool=True
    expected_revision: int=Field(ge=0)

@router.get("/schools/{school}/network")
def get_network(school: str, caller: str=Depends(actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        principal=authorize(cur,school,caller)
        schema(cur)
        return JSONResponse(snapshot(cur,school,principal),headers={"Cache-Control":"no-store"})

@router.put("/schools/{school}/network/destinations/{key}")
def update_destination(school: str,key: str,body: DestinationUpdate,caller: str=Depends(actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    kind,label,suffix=label_for(key)
    with get_db() as conn:
        cur=conn.cursor()
        authorize(cur,school,caller,write=True)
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-network:"+school,))
        code=naming(cur,school)
        cur.execute("""SELECT revision,alias FROM verifyd_safety_school_network_destinations
            WHERE school_id=%s AND destination_key=%s FOR UPDATE""",(school,key))
        prior=cur.fetchone()
        if body.expected_revision != (prior["revision"] if prior else 0):
            fail(409,"school_network_revision_conflict")
        if kind=="classroom" and body.assignee_handle:
            fail(422,"classroom_device_activation_unavailable")
        if not prior and kind=="classroom":
            cur.execute("SELECT count(*) AS n FROM verifyd_safety_school_network_destinations WHERE school_id=%s AND kind='classroom'",(school,))
            if cur.fetchone()["n"]>=50:
                fail(409,"school_network_classroom_limit")
        owner=None
        if body.assignee_handle:
            h=body.assignee_handle.lstrip("@").casefold()
            owner=next((i for i,v in candidates(cur,school).items() if v.lstrip("@").casefold()==h),None)
            if not owner:
                fail(403,"school_network_assignee_not_authorized")
        # A disabled destination keeps its permanent alias, and grants no routing.
        alias=prior["alias"] if prior else "@"+code+"_"+suffix
        cur.execute("""INSERT INTO verifyd_safety_school_network_destinations
            (school_id,destination_key,alias,label,kind,assignee_id,enabled,updated_by)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(school_id,destination_key) DO UPDATE SET
            assignee_id=EXCLUDED.assignee_id,enabled=EXCLUDED.enabled,updated_by=EXCLUDED.updated_by,
            revision=verifyd_safety_school_network_destinations.revision+1,updated_at=now()""",
            (school,key,alias,label,kind,owner,body.enabled,caller))
        _audit(cur,school,caller,"school_network_destination_updated",key)
        return JSONResponse(snapshot(cur,school,True),headers={"Cache-Control":"no-store"})

def resolve(cur,school,caller,recipient,room):
    """Only explicit school-network keys resolve; never shadow a personal handle."""
    authorize(cur,school,caller)
    key=recipient.removeprefix("network:")
    if key not in ROLES or room:
        fail(403,"school_network_destination_unavailable")
    cur.execute("SELECT to_regclass('verifyd_safety_school_network_destinations') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        fail(403,"school_network_destination_unavailable")
    cur.execute("""SELECT assignee_id FROM verifyd_safety_school_network_destinations
        WHERE school_id=%s AND destination_key=%s AND kind='role' AND enabled AND assignee_id IS NOT NULL
        FOR SHARE""",(school,key))
    record=cur.fetchone()
    if not record:
        fail(403,"school_network_destination_unavailable")
    assignee=str(record["assignee_id"])
    check_participants(cur,school,caller,assignee,None)
    return assignee

def callable_destinations(cur,school,caller,contacts):
    if not enabled(school):
        return []
    authorize(cur,school,caller)
    cur.execute("SELECT to_regclass('verifyd_safety_school_network_destinations') AS registry")
    if not (cur.fetchone() or {}).get("registry"):
        return []
    cur.execute("""SELECT d.destination_key,d.alias,d.label,i.handle AS assignee_handle
        FROM verifyd_safety_school_network_destinations d JOIN verifyd_identities i ON i.id=d.assignee_id
        WHERE d.school_id=%s AND d.kind='role' AND d.enabled AND d.assignee_id<>%s ORDER BY d.destination_key""",(school,caller))
    by_handle={c["handle"]:c for c in contacts}
    return [dict(by_handle[r["assignee_handle"]],handle=r["alias"],label=r["label"],
                 route_id="network:"+r["destination_key"])
            for r in cur.fetchall() if r["destination_key"] in ROLES and r["assignee_handle"] in by_handle]

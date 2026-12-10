"""School-scoped communications preparation. Preferences never grant access.

Separate default-off pilot: no incident creation, dispatch, media, device
authorization, trip activation or notification transmission from these routes.
"""
from __future__ import annotations
import os
from datetime import datetime, timedelta
from typing import Annotated, Literal, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from psycopg2.extras import Json
from database import get_db
from trust_voice_school_safety_training import _actor
from trust_voice_school_safety_registration import _school_admin
from trust_voice_school_broadcasts import schema, ROLE_SQL, POLICY_VERSION

router=APIRouter(prefix="/trust-voice/school-safety",tags=["Communications preparation"])
Channel=Literal["school","emergency"]
Tool=Literal["direct","announcement","radio","room","intercom","trip"]

IdentityRef=Annotated[str,Field(min_length=1,max_length=128)]

class Strict(BaseModel):
    model_config=ConfigDict(extra="forbid",str_strip_whitespace=True)

class Direct(Strict):
    favorites:list[IdentityRef]=Field(default_factory=list,max_length=20)
    backups:list[IdentityRef]=Field(default_factory=list,max_length=20)

class Announcement(Strict):
    audience:Literal["administrators","response","staff","students","guardians","everyone"]="staff"
    instructions:str=Field(default="",max_length=1500)
    acknowledgment_required:bool=True

class Group(Strict):
    name:str=Field(min_length=1,max_length=80)
    members:list[IdentityRef]=Field(default_factory=list,max_length=30)

class Radio(Strict):
    groups:list[Group]=Field(default_factory=list,max_length=10)
    individuals:list[IdentityRef]=Field(default_factory=list,max_length=30)

class Room(Strict):
    participants:list[IdentityRef]=Field(default_factory=list,max_length=30)
    coordinator:str=Field(default="",max_length=128)
    video_requested:bool=False

class Endpoint(Strict):
    label:str=Field(min_length=1,max_length=100)
    staff_id:str=Field(min_length=1,max_length=128)
    device_reference:str=Field(default="",max_length=100)

class Intercom(Strict):
    assignments:list[Endpoint]=Field(default_factory=list,max_length=50)

class Trip(Strict):
    name:str=Field(default="",max_length=120)
    destination:str=Field(default="",max_length=180)
    departure:datetime|None=None
    return_at:datetime|None=None
    staff_ids:list[IdentityRef]=Field(default_factory=list,max_length=30)
    student_ids:list[IdentityRef]=Field(default_factory=list,max_length=250)

    @model_validator(mode="after")
    def dates(self):
        if any(d is not None and d.tzinfo is None for d in (self.departure,self.return_at)):
            raise ValueError("schedule_requires_timezone")
        if self.departure and self.return_at and self.departure>=self.return_at:
            raise ValueError("return_must_follow_departure")
        return self

MODELS={"direct":Direct,"announcement":Announcement,"radio":Radio,
        "room":Room,"intercom":Intercom,"trip":Trip}

class Save(Strict):
    revision:int=Field(ge=0,le=2147483646)
    settings:dict

def fail(status,code):
    raise HTTPException(status,detail={"error":code})

def setup_enabled(school_id):
    return bool(school_id and os.getenv("VERIFYD_SAFETY_COMMS_SETUP_ENABLED","").strip().lower() in {"1","true","yes","on"}
        and school_id in {x.strip() for x in os.getenv("VERIFYD_SAFETY_COMMS_SETUP_SCHOOL_IDS","").split(",") if x.strip()})

def prepare(sid,authorization):
    if not setup_enabled(sid):
        fail(404,"not_found")
    actor=_actor(authorization)
    if not actor.get("email_verified"):
        fail(403,"verified_email_required")
    schema()
    return str(actor["id"])

def ensure(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_comms_setup_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_comms_setup(
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        channel TEXT NOT NULL CHECK(channel IN ('school','emergency')),
        tool TEXT NOT NULL CHECK(tool IN ('direct','announcement','radio','room','intercom','trip')),
        settings JSONB NOT NULL,
        revision INTEGER NOT NULL CHECK(revision>0),
        updated_by TEXT NOT NULL REFERENCES verifyd_identities(id),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY(school_id,channel,tool))""")

def roster(cur,sid):
    cur.execute("SELECT q.identity_id,q.kind,i.handle,CASE WHEN q.kind='admin' THEN CASE WHEN EXISTS (SELECT 1 FROM verifyd_safety_training_members m WHERE m.school_id=%s AND m.identity_id=q.identity_id AND m.role='principal') THEN 'principal' ELSE 'approved_admin' END ELSE NULL END AS admin_kind FROM ("+ROLE_SQL+
        ") q JOIN verifyd_identities i ON i.id=q.identity_id WHERE q.kind IN ('admin','response','staff','student') AND (q.kind='student' OR i.email_verified) ORDER BY i.handle",
        (sid,POLICY_VERSION,POLICY_VERSION,sid))
    return [{"identity_id":str(x["identity_id"]),"role":x["kind"],"handle":str(x["handle"]),"admin_kind":x.get("admin_kind")} for x in cur.fetchall()]

def student_setup_allowed(cur,school_id):
    if os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_ENABLED")!="1" or os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_STUDENT_RECEIVE_ENABLED")!="1":
        return False
    from trust_voice_school_call_invites import test_call_school
    if not test_call_school(school_id):
        return False
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school_id,))
    row=cur.fetchone()
    return bool(row and row["school_name"].strip().casefold()=="test school")


def trip_pilot_available(cur,school_id):
    if os.getenv("VERIFYD_SAFETY_TEST_TRIP_ENABLED")!="1" or os.getenv("VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED")!="1":
        return False
    from trust_voice_school_call_invites import test_call_school
    if not test_call_school(school_id):
        return False
    cur.execute("SELECT school_name FROM verifyd_safety_training_schools WHERE school_id=%s",(school_id,))
    row=cur.fetchone()
    return bool(row and row["school_name"].strip().casefold()=="test school")


def validate(tool,channel,settings,people,*,student_allowed=False,trip_pilot=False):
    model=MODELS[tool].model_validate(settings)
    roles={p["identity_id"]:p["role"] for p in people}
    adults={"admin","response","staff"}
    response={"admin","response"}
    def check(ids,allowed):
        if len(ids)!=len(set(ids)) or any(roles.get(x) not in allowed for x in ids):
            raise ValueError("invalid_or_revoked_roster_selection")
    if tool=="direct":
        allowed=response if channel=="emergency" else adults
        check(model.favorites+model.backups,allowed)
    elif tool=="announcement":
        if channel=="emergency" and not model.acknowledgment_required:
            raise ValueError("emergency_acknowledgment_required")
    elif tool=="radio":
        check(model.individuals,response)
        names=[g.name.casefold() for g in model.groups]
        if len(names)!=len(set(names)):
            raise ValueError("duplicate_group_name")
        for group in model.groups:
            check(group.members,response)
    elif tool=="room":
        check(model.participants,response)
        if model.coordinator and model.coordinator not in model.participants:
            raise ValueError("coordinator_must_be_participant")
    elif tool=="intercom":
        labels=[a.label.casefold() for a in model.assignments]
        if len(labels)!=len(set(labels)):
            raise ValueError("duplicate_endpoint_label")
        for item in model.assignments:
            check([item.staff_id],adults|({"student"} if student_allowed and channel=="school" else set()))
    elif tool=="trip":
        check(model.staff_ids,{"admin"} if trip_pilot and channel=="school" else adults)
        check(model.student_ids,{"student"})
        if trip_pilot and channel=="school":
            if not model.name or not model.departure or not model.return_at:
                raise ValueError("trip_name_and_schedule_required")
            if model.return_at-model.departure>timedelta(hours=12):
                raise ValueError("trip_schedule_exceeds_day_limit")
            if not model.staff_ids or len(model.staff_ids)>9 or not model.student_ids:
                raise ValueError("trip_authorized_roster_required")
    return model.model_dump(mode="json")

@router.get("/schools/{school_id}/live-comms/setup")
def get_setup(school_id:str,authorization:Optional[str]=Header(default=None)):
    aid=prepare(school_id,authorization)
    with get_db() as conn:
        cur=conn.cursor()
        role=_school_admin(cur,school_id,aid)
        ensure(cur)
        people=roster(cur,school_id)
        student_allowed=student_setup_allowed(cur,school_id)
        trip_available=trip_pilot_available(cur,school_id)
        cur.execute("""SELECT channel,tool,settings,revision,updated_at
            FROM verifyd_safety_comms_setup WHERE school_id=%s ORDER BY channel,tool""",(school_id,))
        configs=[]
        for row in cur.fetchall():
            item=dict(row)
            try:
                validate(item["tool"],item["channel"],item["settings"],people,student_allowed=student_allowed,trip_pilot=trip_available)
                item["needs_review"]=False
            except (ValidationError,ValueError):
                item["needs_review"]=True
            configs.append(item)
    return {"ok":True,"school_id":school_id,"role":role,"roster":people,"configs":configs,
            "operational_ready":False,"media_available":False,
            "device_assignments_verified":False,"trip_activation_available":trip_available,"trip_max_hours":12 if trip_available else None,
            "intercom_adult_roles_enabled":os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_ENABLED")=="1" and os.getenv("VERIFYD_SAFETY_TEST_INTERCOM_ADULT_ROLES_ENABLED")=="1",
            "intercom_student_receive_available":student_allowed,"intercom_district_routing_available":False}

@router.put("/schools/{school_id}/live-comms/setup/{channel}/{tool}")
def save_setup(school_id:str,channel:Channel,tool:Tool,payload:Save,authorization:Optional[str]=Header(default=None)):
    aid=prepare(school_id,authorization)
    with get_db() as conn:
        cur=conn.cursor();_school_admin(cur,school_id,aid);ensure(cur)
        people=roster(cur,school_id)
        try:
            data=validate(tool,channel,payload.settings,people,student_allowed=student_setup_allowed(cur,school_id),trip_pilot=(tool=="trip" and channel=="school" and trip_pilot_available(cur,school_id)))
        except ValidationError:
            fail(422,"invalid_setup_or_roster_selection")
        except ValueError as exc:
            code=str(exc)
            fail(422,code if tool=="trip" and code in {"trip_name_and_schedule_required","trip_schedule_exceeds_day_limit","trip_authorized_roster_required","invalid_or_revoked_roster_selection"} else "invalid_setup_or_roster_selection")
        cur.execute("""SELECT revision FROM verifyd_safety_comms_setup
            WHERE school_id=%s AND channel=%s AND tool=%s FOR UPDATE""",(school_id,channel,tool))
        current=cur.fetchone()
        if (current["revision"] if current else 0)!=payload.revision:
            fail(409,"setup_changed_refresh_required")
        cur.execute("""INSERT INTO verifyd_safety_comms_setup
            (school_id,channel,tool,settings,revision,updated_by)
            VALUES(%s,%s,%s,%s,1,%s)
            ON CONFLICT(school_id,channel,tool) DO UPDATE SET
            settings=EXCLUDED.settings,revision=verifyd_safety_comms_setup.revision+1,
            updated_by=EXCLUDED.updated_by,updated_at=NOW()
            RETURNING channel,tool,settings,revision,updated_at""",(school_id,channel,tool,Json(data),aid))
        result=dict(cur.fetchone())
    return {"ok":True,"config":{**result,"needs_review":False},"operational_ready":False}

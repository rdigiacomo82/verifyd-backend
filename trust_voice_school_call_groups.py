"""School-local private communications pilot; separate from personal Circle data.

Only existing authorized administrators; no external email, student messaging,
emergency dispatch, attachment upload, or public group discovery.
"""
import os
from itertools import combinations
from typing import Literal, Optional
from uuid import UUID, uuid4
from fastapi import APIRouter, Depends, HTTPException, Header
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, model_validator
from trust_voice_school_call_invites import actor, check_participants
from trust_voice_school_call_network import authorize as network_authorize, candidates, naming

router=APIRouter()

def fail(status,code):
    raise HTTPException(status,detail={"error":code})

def authorize(cur,school,identity,write=False):
    if os.getenv("VERIFYD_SAFETY_SCHOOL_NETWORK_GROUPS_ENABLED","")!="1":
        fail(404,"school_network_groups_not_enabled")
    return network_authorize(cur,school,identity,write=write)

def schema(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_school_network_groups_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_network_groups(
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        group_id UUID PRIMARY KEY, creator_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        request_id UUID NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('direct','group')),
        label TEXT NOT NULL, alias TEXT NOT NULL, direct_key TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        archived_at TIMESTAMPTZ, UNIQUE(school_id,group_id), UNIQUE(school_id,creator_id,request_id),
        UNIQUE(school_id,alias))""")
    cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS safety_network_active_direct
        ON verifyd_safety_network_groups(school_id,direct_key) WHERE archived_at IS NULL AND direct_key IS NOT NULL""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_network_group_members(
        school_id TEXT NOT NULL, group_id UUID NOT NULL, identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        PRIMARY KEY(group_id,identity_id), FOREIGN KEY(school_id,group_id)
        REFERENCES verifyd_safety_network_groups(school_id,group_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_network_messages(
        school_id TEXT NOT NULL, group_id UUID NOT NULL, message_id UUID PRIMARY KEY,
        sender_id TEXT NOT NULL REFERENCES verifyd_identities(id), request_id UUID NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('text','mail')), subject TEXT NOT NULL DEFAULT '', body TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        UNIQUE(group_id,sender_id,request_id), FOREIGN KEY(school_id,group_id)
        REFERENCES verifyd_safety_network_groups(school_id,group_id))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_network_messages_order
        ON verifyd_safety_network_messages(school_id,group_id,created_at DESC,message_id DESC)""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_network_sender_rate
        ON verifyd_safety_network_messages(school_id,sender_id,created_at)""")

def member_ids(cur,school,gid):
    cur.execute("SELECT identity_id FROM verifyd_safety_network_group_members WHERE school_id=%s AND group_id=%s ORDER BY identity_id",(school,str(gid)))
    return {str(r["identity_id"]) for r in cur.fetchall()}

def checked_members(cur,school,members):
    if not 2<=len(members)<=10:
        fail(403,"school_network_group_scope_changed")
    people=candidates(cur,school)
    if not members.issubset(people):
        fail(403,"school_network_group_scope_changed")
    # Reuse existing school calling authorization and blocking rules. All peers
    # must remain eligible; an invalid peer freezes the group until replacement.
    for a,b in combinations(sorted(members),2):
        check_participants(cur,school,a,b,None)
    return people

def group(cur,school,gid,identity,*,lock=True):
    authorize(cur,school,identity)
    cur.execute("""SELECT g.* FROM verifyd_safety_network_groups g
      JOIN verifyd_safety_network_group_members m USING(school_id,group_id)
      WHERE g.school_id=%s AND g.group_id=%s AND m.identity_id=%s AND g.archived_at IS NULL"""
      +(" FOR SHARE OF g" if lock else ""),(school,str(gid),identity))
    row=cur.fetchone()
    if not row:
        fail(404,"school_network_group_not_found")
    members=member_ids(cur,school,gid)
    people=checked_members(cur,school,members)
    return row,members,people

def conference_valid(cur,school,gid,creator,media_members):
    # Called by existing media lifecycle worker and before any token grant.
    try:
        _,members,_=group(cur,school,gid,creator)
        return members==set(media_members)
    except HTTPException as exc:
        if exc.status_code in (401,403,404,409):return False
        raise

def response(value):
    return JSONResponse(jsonable_encoder(value),headers={"Cache-Control":"no-store"})

def public(row,members,people,identity,principal=False):
    return {"group_id":str(row["group_id"]),"kind":row["kind"],"label":row["label"],
            "handle":row["alias"],"members":[people[i] for i in sorted(members)],
            "can_archive":identity==row["creator_id"] or (principal and row["kind"]=="group"),
            "created_at":row["created_at"]}

class Create(BaseModel,extra="forbid"):
    request_id: UUID
    kind: Literal["direct","group"]
    label: str=Field(default="",max_length=70)
    member_handles: list[str]=Field(min_length=1,max_length=9)
    @model_validator(mode="after")
    def validate_label(self):
        self.label=" ".join(self.label.split())
        if self.kind=="group" and not self.label:raise ValueError("Group name required")
        if self.kind=="direct" and (len(self.member_handles)!=1 or self.label):raise ValueError("Choose one recipient")
        if any(len(h)>80 or not h.strip() for h in self.member_handles):raise ValueError("Invalid member")
        return self

class Message(BaseModel,extra="forbid"):
    request_id: UUID
    kind: Literal["text","mail"]="text"
    subject: str=Field(default="",max_length=150)
    body: str=Field(min_length=1,max_length=4000)
    @model_validator(mode="after")
    def validate_content(self):
        self.body=self.body.strip()
        self.subject=" ".join(self.subject.split())
        if not self.body or (self.kind=="mail")!=bool(self.subject):raise ValueError("Invalid message or subject")
        return self

class Conference(BaseModel,extra="forbid"):
    request_id: UUID

@router.get("/schools/{school}/network/groups")
def list_groups(school:str,caller:str=Depends(actor)):
    from database import get_db
    from trust_voice_school_test_live_media import pilot_enabled
    with get_db() as conn:
        cur=conn.cursor()
        principal=authorize(cur,school,caller)
        schema(cur)
        cur.execute("""SELECT g.* FROM verifyd_safety_network_groups g JOIN verifyd_safety_network_group_members m
          USING(school_id,group_id) WHERE g.school_id=%s AND m.identity_id=%s AND g.archived_at IS NULL
          ORDER BY g.created_at DESC LIMIT 100""",(school,caller))
        rows=cur.fetchall(); result=[]
        for row in rows:
            members=member_ids(cur,school,row["group_id"])
            try:people=checked_members(cur,school,members)
            except HTTPException:continue
            result.append(public(row,members,people,caller,principal))
        peers=candidates(cur,school)
        contacts=[]
        for uid,handle in peers.items():
            if uid==caller:continue
            try:check_participants(cur,school,caller,uid,None)
            except HTTPException:continue
            contacts.append(handle)
    return response({"ok":True,"school_id":school,"groups":result,"contacts":contacts,
                     "can_create_group":principal,"conference_pilot_enabled":pilot_enabled(school),
                     "external_email_enabled":False,"background_message_delivery":False})

@router.post("/schools/{school}/network/groups")
def create_group(school:str,body:Create,caller:str=Depends(actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    from hashlib import sha256
    with get_db() as conn:
        cur=conn.cursor()
        principal=authorize(cur,school,caller,write=body.kind=="group")
        schema(cur)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-network-groups:"+school,))
        people=candidates(cur,school)
        by_handle={h.lstrip("@").casefold():i for i,h in people.items()}
        selected=[by_handle.get(h.lstrip("@").casefold()) for h in body.member_handles]
        if None in selected or caller in selected or len(set(selected))!=len(selected):
            fail(403,"school_network_member_not_authorized")
        members=set(selected)|{caller}
        checked_members(cur,school,members)
        key=sha256(("\x00".join(sorted(members))).encode()).hexdigest() if body.kind=="direct" else None
        cur.execute("""SELECT * FROM verifyd_safety_network_groups WHERE school_id=%s AND creator_id=%s AND request_id=%s""",(school,caller,str(body.request_id)))
        prior=cur.fetchone()
        if prior:
            if prior["archived_at"] or prior["kind"]!=body.kind or (body.kind=="group" and prior["label"]!=body.label) or member_ids(cur,school,prior["group_id"])!=members:
                fail(409,"school_network_group_request_conflict")
            return response({"ok":True,"group":public(prior,members,people,caller,principal)})
        if key:
            cur.execute("SELECT * FROM verifyd_safety_network_groups WHERE school_id=%s AND direct_key=%s AND archived_at IS NULL",(school,key))
            prior=cur.fetchone()
            if prior:return response({"ok":True,"group":public(prior,members,people,caller,principal)})
        cur.execute("SELECT count(*) AS n FROM verifyd_safety_network_groups WHERE school_id=%s AND archived_at IS NULL",(school,))
        if cur.fetchone()["n"]>=100:fail(409,"school_network_group_limit")
        gid=uuid4()
        alias="@"+naming(cur,school)+"_G"+gid.hex.upper()
        cur.execute("""INSERT INTO verifyd_safety_network_groups(school_id,group_id,creator_id,request_id,kind,label,alias,direct_key)
          VALUES(%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",(school,str(gid),caller,str(body.request_id),body.kind,body.label or "Direct conversation",alias,key))
        row=cur.fetchone()
        for member in sorted(members):
            cur.execute("INSERT INTO verifyd_safety_network_group_members(school_id,group_id,identity_id) VALUES(%s,%s,%s)",(school,str(gid),member))
        _audit(cur,school,caller,"school_network_group_created",str(gid))
        return response({"ok":True,"group":public(row,members,people,caller,principal)})

@router.post("/schools/{school}/network/groups/{gid}/archive")
def archive(school:str,gid:UUID,caller:str=Depends(actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    with get_db() as conn:
        cur=conn.cursor()
        principal=authorize(cur,school,caller)
        schema(cur)
        # Archive must remain possible when a member has lost authorization.
        cur.execute("""SELECT g.* FROM verifyd_safety_network_groups g JOIN verifyd_safety_network_group_members m
          USING(school_id,group_id) WHERE g.school_id=%s AND g.group_id=%s AND m.identity_id=%s FOR UPDATE OF g""",(school,str(gid),caller))
        row=cur.fetchone()
        if not row or not (row["creator_id"]==caller or (principal and row["kind"]=="group")):
            fail(404,"school_network_group_not_found")
        cur.execute("UPDATE verifyd_safety_network_groups SET archived_at=COALESCE(archived_at,now()) WHERE school_id=%s AND group_id=%s",(school,str(gid)))
        _audit(cur,school,caller,"school_network_group_archived",str(gid))
    return response({"ok":True,"archived":True})

def public_message(row,people,caller):
    return {"message_id":str(row["message_id"]),"kind":row["kind"],"subject":row["subject"],"body":row["body"],
            "sender_handle":people[str(row["sender_id"])],"mine":row["sender_id"]==caller,"created_at":row["created_at"]}

@router.get("/schools/{school}/network/groups/{gid}/messages")
def messages(school:str,gid:UUID,kind:Literal["text","mail"]="text",caller:str=Depends(actor)):
    from database import get_db
    with get_db() as conn:
        cur=conn.cursor()
        authorize(cur,school,caller);schema(cur)
        _,_,people=group(cur,school,gid,caller)
        cur.execute("""SELECT * FROM verifyd_safety_network_messages WHERE school_id=%s AND group_id=%s AND kind=%s
          ORDER BY created_at DESC,message_id DESC LIMIT 100""",(school,str(gid),kind))
        result=[public_message(r,people,caller) for r in reversed(cur.fetchall())]
    return response({"ok":True,"group_id":str(gid),"messages":result,"limit":100})

@router.post("/schools/{school}/network/groups/{gid}/messages")
def send(school:str,gid:UUID,body:Message,caller:str=Depends(actor)):
    from database import get_db
    from trust_voice_school_safety_training import _audit
    with get_db() as conn:
        cur=conn.cursor()
        authorize(cur,school,caller);schema(cur)
        _,_,people=group(cur,school,gid,caller)
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-network-send:"+school+":"+caller,))
        cur.execute("""SELECT * FROM verifyd_safety_network_messages WHERE school_id=%s AND group_id=%s AND sender_id=%s AND request_id=%s""",(school,str(gid),caller,str(body.request_id)))
        row=cur.fetchone()
        if row:
            if (row["kind"],row["subject"],row["body"])!=(body.kind,body.subject,body.body):
                fail(409,"school_network_message_request_conflict")
        else:
            cur.execute("""SELECT count(*) AS n FROM verifyd_safety_network_messages WHERE school_id=%s AND sender_id=%s AND created_at>clock_timestamp()-interval '1 minute'""",(school,caller))
            if cur.fetchone()["n"]>=30:fail(429,"school_network_message_rate")
            mid=str(uuid4())
            cur.execute("""INSERT INTO verifyd_safety_network_messages(school_id,group_id,message_id,sender_id,request_id,kind,subject,body)
              VALUES(%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",(school,str(gid),mid,caller,str(body.request_id),body.kind,body.subject,body.body))
            row=cur.fetchone()
            _audit(cur,school,caller,"school_network_message_created",mid)
    return response({"ok":True,"message":public_message(row,people,caller),"stored":True,"notification_sent":False,"external_email_sent":False})

@router.post("/schools/{school}/network/groups/{gid}/conference")
def conference(school:str,gid:UUID,body:Conference,authorization:Optional[str]=Header(None)):
    from database import get_db
    from trust_voice_school_test_live_media import (prepare,session_ref,ensure,require_worker,record_grant,public as media_public)
    from trust_voice_group_video import _configured
    caller=prepare(school,authorization)
    ref=session_ref(authorization,caller)
    if not _configured():fail(503,"school_call_media_unavailable")
    with get_db() as conn:
        cur=conn.cursor()
        ensure(cur);require_worker(cur)
        authorize(cur,school,caller);schema(cur)
        row,members,_=group(cur,school,gid,caller)
        if row["kind"]!="group":fail(403,"official_group_required")
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("school-network-conference:"+school,))
        cur.execute("""SELECT * FROM verifyd_safety_test_live_media WHERE school_id=%s AND creator_id=%s AND client_id=%s""",(school,caller,str(body.request_id)))
        existing=cur.fetchone()
        if existing:
            if str(existing.get("network_group_id"))!=str(gid) or existing["mode"]!="response_room":
                fail(409,"client_id_conflict")
            return response({"ok":True,"session":media_public(existing,caller),"created":False})
        cur.execute("""SELECT * FROM verifyd_safety_test_live_media WHERE school_id=%s AND network_group_id=%s
          AND closed_at IS NULL AND expires_at>clock_timestamp() LIMIT 1""",(school,str(gid)))
        existing=cur.fetchone()
        if existing:return response({"ok":True,"session":media_public(existing,caller),"created":False})
        cur.execute("""SELECT count(*) AS n FROM verifyd_safety_test_live_media WHERE school_id=%s AND closed_at IS NULL AND expires_at>clock_timestamp()""",(school,))
        if cur.fetchone()["n"]>=2:fail(409,"pilot_session_limit")
        sid=str(uuid4())
        cur.execute("""INSERT INTO verifyd_safety_test_live_media(school_id,session_id,creator_id,client_id,mode,written_instruction,expires_at,network_group_id)
          VALUES(%s,%s,%s,%s,'response_room','',clock_timestamp()+interval '15 minutes',%s) RETURNING *""",(school,sid,caller,str(body.request_id),str(gid)))
        room=cur.fetchone()
        for member in sorted(members):
            cur.execute("INSERT INTO verifyd_safety_test_live_media_members(school_id,session_id,identity_id) VALUES(%s,%s,%s)",(school,sid,member))
        record_grant(cur,school,sid,caller,ref)
    return response({"ok":True,"session":media_public(room,caller),"created":True,"notification_sent":False})

"""Safety Anywhere practice pilot. No live dispatch, tracking or student release.
School allowlist + accepted school administrator authorization on every request.
"""
from __future__ import annotations
import json
import os
import uuid
import math
import threading
from datetime import datetime, timezone, timedelta
from typing import Literal, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from database import get_db
from trust_voice_school_safety_training import _actor, _audit, _schema as training_schema
from trust_voice_school_safety_registration import _school_admin, _application_schema

router = APIRouter(prefix='/trust-voice/school-safety', tags=['Safety Anywhere practice'])
BASE = '/schools/{school_id}/anywhere'
_schema_ready = False
_schema_lock = threading.Lock()

def fail(status, code):
    raise HTTPException(status, detail={'error': code})

def enabled(school_id):
    if os.getenv('VERIFYD_SAFETY_ANYWHERE_PILOT_ENABLED','').lower().strip() not in {'1','true','yes','on'} or school_id not in {s.strip() for s in os.getenv('VERIFYD_SAFETY_ANYWHERE_PILOT_SCHOOL_IDS','').split(',') if s.strip()}:
        fail(403, 'anywhere_pilot_not_enabled')

def actor_for(school_id, authorization):
    actor = _actor(authorization)
    enabled(school_id)
    return str(actor['id'])

def schema():
    global _schema_ready
    if _schema_ready: return
    with _schema_lock:
        if _schema_ready: return
        training_schema()
        _application_schema()
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute('''CREATE TABLE IF NOT EXISTS verifyd_safety_anywhere_sessions (
                session_id TEXT PRIMARY KEY, school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
                creator_id TEXT NOT NULL REFERENCES verifyd_identities(id), kind TEXT NOT NULL CHECK(kind IN ('assembly','trip','transport','reunification','assistance')),
                group_name TEXT NOT NULL, site TEXT NOT NULL, expected_count INTEGER NOT NULL CHECK(expected_count BETWEEN 0 AND 250),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), expires_at TIMESTAMPTZ NOT NULL DEFAULT (NOW()+INTERVAL '8 hours'), closed_at TIMESTAMPTZ,
                client_id TEXT NOT NULL, UNIQUE(school_id,creator_id,client_id))''')
            cur.execute('''CREATE TABLE IF NOT EXISTS verifyd_safety_anywhere_events (
                event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES verifyd_safety_anywhere_sessions(session_id) ON DELETE CASCADE,
                actor_id TEXT NOT NULL REFERENCES verifyd_identities(id), client_id TEXT NOT NULL,
                kind TEXT NOT NULL, payload JSONB NOT NULL, request_hash TEXT NOT NULL, student_id TEXT REFERENCES verifyd_identities(id),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), UNIQUE(session_id,actor_id,client_id))''')
            cur.execute('''CREATE UNIQUE INDEX IF NOT EXISTS safety_anywhere_one_practice_handoff
                ON verifyd_safety_anywhere_events(session_id,student_id) WHERE kind='reunification' ''')
            cur.execute('''CREATE INDEX IF NOT EXISTS safety_anywhere_session_school
                ON verifyd_safety_anywhere_sessions(school_id,created_at DESC)''')
            cur.execute('''CREATE TABLE IF NOT EXISTS verifyd_safety_anywhere_acknowledgments (
                event_id TEXT NOT NULL REFERENCES verifyd_safety_anywhere_events(event_id) ON DELETE CASCADE,
                staff_id TEXT NOT NULL REFERENCES verifyd_identities(id),
                acknowledged_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), PRIMARY KEY(event_id,staff_id))''')
        _schema_ready = True

def housekeeping(cur, school_id):
    # Request-driven cleanup; schedule a separate retention job before any real deployment.
    cur.execute('''UPDATE verifyd_safety_anywhere_events e SET payload=payload-'location'
        FROM verifyd_safety_anywhere_sessions s WHERE e.session_id=s.session_id AND s.school_id=%s
        AND e.payload ? 'location' AND (e.created_at<=NOW()-INTERVAL '2 hours' OR s.closed_at IS NOT NULL OR s.expires_at<=NOW())''',(school_id,))
    cur.execute('''DELETE FROM verifyd_safety_anywhere_sessions WHERE school_id=%s AND created_at<=NOW()-INTERVAL '24 hours' ''',(school_id,))

class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid')
class Create(Strict):
    client_id: uuid.UUID
    kind: Literal['assembly','trip','transport','reunification','assistance']
    group_name: str=Field(min_length=1,max_length=80)
    site: str=Field(min_length=1,max_length=120)
    expected_count: int=Field(ge=0,le=250)
    practice_confirmed: Literal[True]
class Location(Strict):
    latitude: float=Field(ge=-90,le=90)
    longitude: float=Field(ge=-180,le=180)
    accuracy_m: float=Field(ge=0,le=10000)
    captured_at: datetime
    explicit_opt_in: Literal[True]
class Event(Strict):
    client_id: uuid.UUID
    kind: Literal['assembly','location','assistance','message','reunification']
    count: Optional[int]=Field(default=None,ge=0,le=250)
    headcount_confirmed: bool=False
    arrived: bool=False
    location: Optional[Location]=None
    assistance: Optional[Literal['mobility','communication','medical','staff_support']]=None
    message: str=Field(default='',max_length=240)
    student_handle: str=Field(default='',max_length=40)
    guardian_handle: str=Field(default='',max_length=40)
    identity_checked: bool=False
    custody_checked: bool=False
    practice_confirmed: Literal[True]

def validate_event(e, session):
    if e.location:
        loc=e.location
        if not all(math.isfinite(v) for v in (loc.latitude,loc.longitude,loc.accuracy_m)) or loc.captured_at.tzinfo is None:
            fail(422,'invalid_location')
        age=datetime.now(timezone.utc)-loc.captured_at.astimezone(timezone.utc)
        if age>timedelta(minutes=5) or age<timedelta(seconds=-30): fail(422,'location_stale_capture_again')
        if e.kind not in ('assembly','location','assistance'): fail(422,'location_not_allowed_for_event')
    if e.kind=='assembly' and (session['kind']!='assembly' or not e.arrived or not e.headcount_confirmed or e.count is None or e.count>session['expected_count']):
        fail(422,'confirm_arrival_and_manual_headcount')
    if e.kind=='location' and (session['kind'] not in ('trip','transport','assembly') or not e.location): fail(422,'location_requires_active_trip_or_assembly')
    if e.kind=='assistance' and not e.assistance: fail(422,'assistance_category_required')
    if e.kind=='message' and not e.message.strip(): fail(422,'short_message_required')
    if e.kind=='reunification' and (session['kind']!='reunification' or not e.student_handle.strip() or not e.guardian_handle.strip() or not e.identity_checked or not e.custody_checked):
        fail(422,'practice_identity_and_custody_checks_required')
    # Reject irrelevant fields rather than storing unnecessary personal information.
    if e.kind!='reunification' and (e.student_handle or e.guardian_handle or e.identity_checked or e.custody_checked): fail(422,'unexpected_reunification_fields')
    if e.kind!='assembly' and (e.count is not None or e.headcount_confirmed or e.arrived): fail(422,'unexpected_headcount_fields')
    if e.kind!='assistance' and e.assistance: fail(422,'unexpected_assistance_fields')
    if e.kind not in ('message','assistance') and e.message: fail(422,'unexpected_message')

def authorize(cur, school_id, aid):
    return _school_admin(cur, school_id, aid)

def get_session(cur, school_id, sid):
    cur.execute('''SELECT *, (closed_at IS NULL AND expires_at>NOW()) AS active
        FROM verifyd_safety_anywhere_sessions WHERE school_id=%s AND session_id=%s FOR UPDATE''',(school_id,sid))
    row=cur.fetchone()
    if not row: fail(404,'practice_session_not_found')
    return row

def checked_guardian(cur, school_id, student, guardian):
    # Existing approved school link + current designated primary/backup; not a legal custody determination.
    cur.execute('''SELECT s.id AS student_id,g.id AS guardian_id,s.handle AS student_handle,g.handle AS guardian_handle
        FROM verifyd_safety_training_guardians l
        JOIN verifyd_identities s ON s.id=l.child_id AND s.status='active'
        JOIN verifyd_identities g ON g.id=l.guardian_id AND g.status='active' AND g.email_verified=TRUE
        JOIN verifyd_safety_training_members sm ON sm.school_id=l.school_id AND sm.identity_id=s.id AND sm.role='student'
        JOIN verifyd_safety_training_members gm ON gm.school_id=l.school_id AND gm.identity_id=g.id AND gm.role='guardian'
        JOIN verifyd_safety_training_contacts c ON c.school_id=l.school_id AND c.student_id=s.id AND (c.primary_id=g.id OR c.backup_id=g.id)
        WHERE l.school_id=%s AND lower(s.handle)=lower(%s) AND lower(g.handle)=lower(%s)''',
        (school_id,student.strip().lstrip('@'),guardian.strip().lstrip('@')))
    row=cur.fetchone()
    if not row: fail(403,'guardian_not_currently_verified_for_student')
    return row

@router.get(BASE)
def read(school_id: str, authorization: Optional[str]=Header(None)):
    aid=actor_for(school_id,authorization); schema()
    with get_db() as conn:
        cur=conn.cursor(); role=authorize(cur,school_id,aid); housekeeping(cur,school_id)
        cur.execute('''SELECT session_id,kind,group_name,site,expected_count,created_at,expires_at,closed_at,
            (closed_at IS NULL AND expires_at>NOW()) AS active FROM verifyd_safety_anywhere_sessions
            WHERE school_id=%s ORDER BY created_at DESC LIMIT 50''',(school_id,))
        sessions=[dict(x) for x in cur.fetchall()]
        cur.execute('''SELECT e.event_id,e.session_id,e.kind,e.payload,e.created_at,i.handle AS staff_handle,
            (e.actor_id=%s) AS my_record,
            (SELECT count(*) FROM verifyd_safety_anywhere_acknowledgments a WHERE a.event_id=e.event_id) AS acknowledgment_count,
            EXISTS(SELECT 1 FROM verifyd_safety_anywhere_acknowledgments a WHERE a.event_id=e.event_id AND a.staff_id=%s) AS acknowledged_by_me
            FROM verifyd_safety_anywhere_events e JOIN verifyd_safety_anywhere_sessions s ON s.session_id=e.session_id
            JOIN verifyd_identities i ON i.id=e.actor_id WHERE s.school_id=%s
            ORDER BY e.created_at DESC LIMIT 200''',(aid,aid,school_id))
        events=[dict(x) for x in cur.fetchall()]
        _audit(cur,school_id,aid,'anywhere_practice_viewed',school_id)
    return {'ok':True,'practice_only':True,'role':role,'sessions':sessions,'events':events,'event_limit':200}

@router.post(BASE+'/sessions')
def create(school_id:str, payload:Create, authorization:Optional[str]=Header(None)):
    aid=actor_for(school_id,authorization); schema()
    with get_db() as conn:
        cur=conn.cursor()
        if authorize(cur,school_id,aid)!='principal': fail(403,'principal_required')
        housekeeping(cur,school_id)
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('anywhere:'+school_id,))
        cur.execute('''SELECT session_id,kind,group_name,site,expected_count FROM verifyd_safety_anywhere_sessions
            WHERE school_id=%s AND creator_id=%s AND client_id=%s''',(school_id,aid,str(payload.client_id)))
        prior=cur.fetchone()
        if prior:
            if any(prior[k]!=getattr(payload,k) for k in ('kind','expected_count')) or prior['group_name']!=payload.group_name.strip() or prior['site']!=payload.site.strip(): fail(409,'client_id_payload_mismatch')
            return {'ok':True,'session_id':prior['session_id'],'duplicate':True,'practice_only':True}
        if not payload.group_name.strip() or not payload.site.strip(): fail(422,'group_and_site_required')
        cur.execute('''SELECT count(*) AS n FROM verifyd_safety_anywhere_sessions WHERE school_id=%s AND closed_at IS NULL AND expires_at>NOW()''',(school_id,))
        if cur.fetchone()['n']>=20: fail(409,'practice_session_limit')
        sid='sany_'+uuid.uuid4().hex
        cur.execute('''INSERT INTO verifyd_safety_anywhere_sessions(session_id,school_id,creator_id,kind,group_name,site,expected_count,client_id)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s)''',(sid,school_id,aid,payload.kind,payload.group_name.strip(),payload.site.strip(),payload.expected_count,str(payload.client_id)))
        _audit(cur,school_id,aid,'anywhere_practice_session_created',sid)
    return {'ok':True,'session_id':sid,'practice_only':True}

@router.post(BASE+'/sessions/{session_id}/events')
def post(school_id:str,session_id:str,payload:Event,authorization:Optional[str]=Header(None)):
    import hashlib
    aid=actor_for(school_id,authorization); schema()
    request_hash=hashlib.sha256(payload.model_dump_json().encode()).hexdigest()
    with get_db() as conn:
        cur=conn.cursor(); role=authorize(cur,school_id,aid); housekeeping(cur,school_id)
        s=get_session(cur,school_id,session_id)
        cur.execute('''SELECT event_id,request_hash FROM verifyd_safety_anywhere_events WHERE session_id=%s AND actor_id=%s AND client_id=%s''',(session_id,aid,str(payload.client_id)))
        prior=cur.fetchone()
        if prior:
            if prior['request_hash']!=request_hash: fail(409,'client_id_payload_mismatch')
            return {'ok':True,'event_id':prior['event_id'],'duplicate':True,'practice_only':True,'staff_acknowledged':False}
        if not s['active']: fail(409,'practice_session_closed')
        validate_event(payload,s)
        cur.execute('''SELECT count(*) AS n FROM verifyd_safety_anywhere_events WHERE session_id=%s''',(session_id,))
        if cur.fetchone()['n']>=1000: fail(409,'practice_event_limit')
        cur.execute('''SELECT count(*) AS n FROM verifyd_safety_anywhere_events WHERE session_id=%s AND actor_id=%s AND created_at>NOW()-INTERVAL '1 minute' ''',(session_id,aid))
        if cur.fetchone()['n']>=20: fail(429,'practice_rate_limit')
        data={}; student_id=None
        if payload.location: data['location']=payload.location.model_dump(mode='json')
        if payload.kind=='assembly': data.update(count=payload.count,expected=s['expected_count'],arrived=True,headcount_confirmed=True)
        if payload.kind=='assistance': data['assistance']=payload.assistance
        if payload.kind in ('message','assistance'): data['message']=payload.message.strip()
        if payload.kind=='reunification':
            if role!='principal': fail(403,'principal_required_for_practice_reunification')
            pair=checked_guardian(cur,school_id,payload.student_handle,payload.guardian_handle)
            student_id=pair['student_id']
            cur.execute('''SELECT 1 FROM verifyd_safety_anywhere_events WHERE session_id=%s AND student_id=%s AND kind='reunification' ''',(session_id,student_id))
            if cur.fetchone(): fail(409,'practice_handoff_already_recorded')
            data.update(student_handle=pair['student_handle'],guardian_handle=pair['guardian_handle'],identity_checked=True,custody_checked=True,practice_only=True)
        eid='sanye_'+uuid.uuid4().hex
        cur.execute('''INSERT INTO verifyd_safety_anywhere_events(event_id,session_id,actor_id,client_id,kind,payload,request_hash,student_id)
            VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s)''',(eid,session_id,aid,str(payload.client_id),payload.kind,json.dumps(data),request_hash,student_id))
        _audit(cur,school_id,aid,'anywhere_practice_'+payload.kind,eid)
    return {'ok':True,'event_id':eid,'practice_only':True,'staff_acknowledged':False,'emergency_dispatch':False}

@router.post(BASE+'/sessions/{session_id}/close')
def close(school_id:str,session_id:str,authorization:Optional[str]=Header(None)):
    aid=actor_for(school_id,authorization); schema()
    with get_db() as conn:
        cur=conn.cursor()
        if authorize(cur,school_id,aid)!='principal': fail(403,'principal_required')
        get_session(cur,school_id,session_id)
        cur.execute('''UPDATE verifyd_safety_anywhere_sessions SET closed_at=NOW() WHERE session_id=%s AND closed_at IS NULL''',(session_id,))
        if cur.rowcount: _audit(cur,school_id,aid,'anywhere_practice_closed',session_id)
        housekeeping(cur,school_id)
    return {'ok':True,'practice_only':True}

@router.post(BASE+'/events/{event_id}/acknowledge')
def acknowledge(school_id:str,event_id:str,authorization:Optional[str]=Header(None)):
    aid=actor_for(school_id,authorization); schema()
    with get_db() as conn:
        cur=conn.cursor(); authorize(cur,school_id,aid); housekeeping(cur,school_id)
        cur.execute("""SELECT e.actor_id FROM verifyd_safety_anywhere_events e
            JOIN verifyd_safety_anywhere_sessions s ON s.session_id=e.session_id
            WHERE e.event_id=%s AND s.school_id=%s FOR UPDATE OF e""",(event_id,school_id))
        row=cur.fetchone()
        if not row: fail(404,'practice_event_not_found')
        if str(row['actor_id'])==aid: fail(403,'separate_staff_acknowledgment_required')
        cur.execute("""INSERT INTO verifyd_safety_anywhere_acknowledgments(event_id,staff_id)
            VALUES(%s,%s) ON CONFLICT DO NOTHING""",(event_id,aid))
        if cur.rowcount: _audit(cur,school_id,aid,'anywhere_practice_record_acknowledged',event_id)
    return {'ok':True,'practice_only':True,'staff_acknowledged':True}

@router.delete(BASE+'/sessions/{session_id}/my-location')
def withdraw_location(school_id:str,session_id:str,authorization:Optional[str]=Header(None)):
    aid=actor_for(school_id,authorization); schema()
    with get_db() as conn:
        cur=conn.cursor(); authorize(cur,school_id,aid); get_session(cur,school_id,session_id)
        cur.execute("""UPDATE verifyd_safety_anywhere_events SET payload=payload-'location'
            WHERE session_id=%s AND actor_id=%s AND payload ? 'location'""",(session_id,aid))
        _audit(cur,school_id,aid,'anywhere_practice_location_withdrawn',session_id)
    return {'ok':True,'practice_only':True,'location_withdrawn':True}

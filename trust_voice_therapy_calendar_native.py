"""Dedicated, default-off, pilot-only native Therapy calendar notices.

No call control, PushKit, school push registry, clinical content or emergency
priority. Provider acceptance is not device display. Normal APNs token only.
"""
import hashlib
import os
import logging
import re
import time
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db

router = APIRouter(prefix="/therapy/calendar-native", tags=["Therapy calendar native notifications"])
log = logging.getLogger(__name__)
BUNDLE = "com.verifyd.therapy"
TITLE = "VeriFYD Therapy"
BODIES = {"assignment": "An assignment is ready. Open Therapy to view it.",
          "appointment": "You have an appointment reminder. Open Therapy to view it."}

def enabled(uid):
    from verifyd_product_calendars import pilot_enabled, _pilot_allows
    # No general release via this flag: only an explicit, restricted pilot.
    return (os.getenv("VERIFYD_THERAPY_CALENDAR_NATIVE_PUSH_ENABLED","").lower() == "true"
            and pilot_enabled("therapy") and _pilot_allows("therapy",uid))

class Registration(BaseModel, extra="forbid"):
    installation: UUID
    transport: Literal["fcm","apns-sandbox","apns-production"]
    app_id: Literal["com.verifyd.therapy"]
    token: str = Field(min_length=32,max_length=4096)
    opted_in: Literal[True]
    generation: int = Field(ge=1,le=9007199254740991,strict=True)

def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_native_devices (
        installation UUID NOT NULL, transport TEXT NOT NULL, identity_id TEXT NOT NULL,
        session_id TEXT NOT NULL, digest TEXT NOT NULL, ciphertext TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY(installation,transport), UNIQUE(transport,digest))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_native_order (
        installation UUID NOT NULL, session_id TEXT NOT NULL, generation BIGINT NOT NULL,
        opted_in BOOLEAN NOT NULL, PRIMARY KEY(installation,session_id))""")

def ordered(cur,installation,sid,generation,opted_in):
    # The caller holds the installation lock. A completed disconnect is a
    # tombstone: it cannot be undone by a delayed or replayed PUT of the same
    # or any older generation. A new explicit consent uses a newer generation.
    cur.execute("""SELECT generation,opted_in FROM verifyd_therapy_calendar_native_order
        WHERE installation=%s AND session_id=%s""",(str(installation),sid))
    row=cur.fetchone()
    if row and (generation<row["generation"] or
        (generation==row["generation"] and opted_in and not row["opted_in"])):
        raise HTTPException(409,"Calendar operation superseded")
    cur.execute("""INSERT INTO verifyd_therapy_calendar_native_order
        (installation,session_id,generation,opted_in) VALUES(%s,%s,%s,%s)
        ON CONFLICT(installation,session_id) DO UPDATE SET
        generation=EXCLUDED.generation,opted_in=EXCLUDED.opted_in""",
        (str(installation),sid,generation,opted_in))


def identity(authorization):
    from trust_voice_native_calls import _auth
    who, session = _auth(authorization,require_pilot=False)
    # Exclude Apple review scoped sessions; normal persistent full sign-in only.
    if session.get("purpose") != "trust_voice_session" or not session.get("session_id"):
        raise HTTPException(401,"Persistent Therapy session required")
    return str(who["id"]),str(session["session_id"])

def token_value(transport,token):
    if transport.startswith("apns"):
        if not re.fullmatch(r"(?:[0-9a-fA-F]{2}){16,128}",token):
            raise HTTPException(422,"Invalid APNs token")
        return token.lower()
    if not re.fullmatch(r"[A-Za-z0-9_:.-]{32,4096}",token):
        raise HTTPException(422,"Invalid FCM token")
    return token

@router.put("/devices")
def register(body: Registration, authorization: Optional[str]=Header(None)):
    from trust_voice_native_calls import _token_cipher
    uid,sid=identity(authorization)
    if not enabled(uid):
        raise HTTPException(404,"Therapy calendar native pilot unavailable")
    token=token_value(body.transport,body.token)
    digest=hashlib.sha256(token.encode()).hexdigest()
    ciphertext=_token_cipher().encrypt(token.encode()).decode()
    with get_db() as conn:
        cur=conn.cursor();schema(cur)
        # Fixed lock order, then verify current persistent session, not client identity.
        for key in sorted({"therapy-cal-id:"+uid,"therapy-cal-install:"+str(body.installation),
                           "therapy-cal-token:"+body.transport+":"+digest}):
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",(key,))
        cur.execute("""SELECT 1 FROM verifyd_voice_sessions WHERE session_id=%s
            AND identity_id=%s AND revoked_at IS NULL""",(sid,uid))
        if not cur.fetchone(): raise HTTPException(401,"Session no longer active")
        ordered(cur,body.installation,sid,body.generation,True)
        cur.execute("""SELECT count(*) AS n FROM verifyd_therapy_calendar_native_devices d
            JOIN verifyd_voice_sessions s USING(identity_id,session_id)
            WHERE d.identity_id=%s AND s.revoked_at IS NULL
              AND d.installation<>%s AND NOT(d.transport=%s AND d.digest=%s)""",
            (uid,str(body.installation),body.transport,digest))
        if cur.fetchone()["n"]>=8: raise HTTPException(409,"Device limit")
        cur.execute("""DELETE FROM verifyd_therapy_calendar_native_devices
            WHERE transport=%s AND digest=%s AND installation<>%s""",
            (body.transport,digest,str(body.installation)))
        cur.execute("""INSERT INTO verifyd_therapy_calendar_native_devices
            (installation,transport,identity_id,session_id,digest,ciphertext)
            VALUES(%s,%s,%s,%s,%s,%s)
            ON CONFLICT(installation,transport) DO UPDATE SET identity_id=EXCLUDED.identity_id,
              session_id=EXCLUDED.session_id,digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext,updated_at=now()""",
            (str(body.installation),body.transport,uid,sid,digest,ciphertext))
    return {"registered":True,"identity_id":uid,"app_id":BUNDLE}

@router.delete("/devices/{installation}")
def unregister(installation: UUID, generation: int, authorization: Optional[str]=Header(None)):
    uid,sid=identity(authorization)
    if not 1<=generation<=9007199254740991:
        raise HTTPException(422,"Invalid calendar operation")
    with get_db() as conn:
        cur=conn.cursor();schema(cur)
        for key in sorted({"therapy-cal-id:"+uid,"therapy-cal-install:"+str(installation)}):
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",(key,))
        ordered(cur,installation,sid,generation,False)
        cur.execute("""DELETE FROM verifyd_therapy_calendar_native_devices
            WHERE installation=%s AND identity_id=%s AND session_id=%s""",(str(installation),uid,sid))
    return {"registered":False}

def devices(uid):
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_therapy_calendar_native_devices') AS devices")
        if not cur.fetchone()["devices"]:return []
        cur.execute("""SELECT d.* FROM verifyd_therapy_calendar_native_devices d
            JOIN verifyd_voice_sessions s USING(identity_id,session_id)
            WHERE d.identity_id=%s AND s.revoked_at IS NULL ORDER BY d.updated_at DESC LIMIT 8""",(uid,))
        return cur.fetchall()

def current(device,uid):
    if not enabled(uid):return False
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT 1 FROM verifyd_therapy_calendar_native_devices d
            JOIN verifyd_voice_sessions s USING(identity_id,session_id)
            WHERE d.installation=%s AND d.transport=%s AND d.digest=%s AND d.identity_id=%s
              AND d.session_id=%s AND s.revoked_at IS NULL""",
            (device["installation"],device["transport"],device["digest"],uid,device["session_id"]))
        return bool(cur.fetchone())

def payloads(kind,tag,ttl,expires):
    if kind not in BODIES or not re.fullmatch(r"notice_[0-9a-f]{32}",tag):
        raise ValueError("Invalid calendar notice")
    key=hashlib.sha256(tag.encode()).hexdigest()
    # User-visible routine reminder. No task title, appointment title, account,
    # school, patient or therapist identifiers. No emergency sound or takeover.
    data={"type":"therapy_calendar_notice","notice":kind,"key":key,"expires_at":str(expires)}
    android={"priority":"HIGH","ttl":f"{ttl}s","restricted_package_name":BUNDLE,"data":data,
             "notification":{"title":TITLE,"body":BODIES[kind],"channel_id":"therapy-calendar",
                             "visibility":"PRIVATE","tag":key}}
    apns={"aps":{"alert":{"title":TITLE,"body":BODIES[kind]},"sound":"default","interruption-level":"active"},
          "type":"therapy_calendar_notice","notice":kind,"key":key,"expires_at":str(expires)}
    return key,android,apns

def deliver(uid,kind,tag,ttl):
    if not enabled(uid):return 0,0
    attempted=accepted=0
    try:
        import httpx
        from trust_voice_native_calls import _token_cipher,_provider_token
        from trust_voice_android_calls import _access_token,_fcm_error_code
        ttl=max(1,min(int(ttl),600));expires=int(time.time())+ttl
        key,android,apns=payloads(kind,tag,ttl,expires)
        with httpx.Client(http2=True,timeout=3) as client:
            for device in devices(uid):
                if not current(device,uid):continue
                attempted+=1
                try:
                    token=_token_cipher().decrypt(device["ciphertext"].encode()).decode()
                    if device["transport"]=="fcm":
                        project=os.environ["VERIFYD_THERAPY_CALENDAR_FCM_PROJECT_ID"]
                        resp=client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                            headers={"Authorization":"Bearer "+_access_token()},
                            json={"message":{"token":token,"android":android}})
                        invalid=not resp.is_success and _fcm_error_code(resp)=="UNREGISTERED"
                    else:
                        host="api.sandbox.push.apple.com" if device["transport"]=="apns-sandbox" else "api.push.apple.com"
                        resp=client.post(f"https://{host}/3/device/{token}",
                            headers={"authorization":"bearer "+_provider_token(),"apns-push-type":"alert",
                                     "apns-topic":BUNDLE,"apns-expiration":str(expires),"apns-collapse-id":key},json=apns)
                        invalid=resp.status_code==410
                    accepted+=int(resp.is_success)
                    if invalid:
                        with get_db() as conn:
                            conn.cursor().execute("""DELETE FROM verifyd_therapy_calendar_native_devices
                                WHERE installation=%s AND transport=%s AND ciphertext=%s""",
                                (device["installation"],device["transport"],device["ciphertext"]))
                except Exception as exc:log.warning("Therapy calendar native provider unavailable (%s)",type(exc).__name__)
    except Exception as exc:log.warning("Therapy calendar native dispatch unavailable (%s)",type(exc).__name__)
    return attempted,accepted

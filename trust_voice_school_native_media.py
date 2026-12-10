"""Separately gated Test School native receiving. No VoIP notification abuse.

Android native listeners are subscribe-only; iOS receives ordinary notification
attention until its Push to Talk channel integration is approved. A provider
acceptance is not a physical receipt or proof of audible delivery.
"""
import hashlib
import logging
import os
import time
import uuid
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from database import get_db
import trust_voice_school_test_live_media as pilot

router=APIRouter()
log=logging.getLogger(__name__)
MODES={"announcement","radio","intercom"}


def native_listen_enabled(school):
    return os.getenv("VERIFYD_SAFETY_TEST_NATIVE_MEDIA_ENABLED")=="1" and pilot.pilot_enabled(school)


def native_device_valid(cur,school,identity,digest):
    cur.execute("""SELECT 1 FROM verifyd_school_call_devices d
      JOIN verifyd_voice_sessions v ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
      WHERE d.school=%s AND d.identity_id=%s AND d.credential_hash=%s
      AND d.transport='fcm' AND NOT d.student AND v.revoked_at IS NULL""",(school,identity,digest))
    return bool(cur.fetchone())


def device(cur,school,credential):
    if not native_listen_enabled(school):
        pilot.fail(404,"not_found")
    if not credential or len(credential)!=64 or any(c not in "0123456789abcdef" for c in credential):
        pilot.fail(401,"invalid_native_listener")
    digest=hashlib.sha256(credential.encode()).hexdigest()
    cur.execute("""SELECT d.identity_id,d.session_ref,d.credential_hash
      FROM verifyd_school_call_devices d JOIN verifyd_voice_sessions v
        ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
      WHERE d.school=%s AND d.credential_hash=%s AND d.transport='fcm' AND NOT d.student
      AND v.revoked_at IS NULL""",(school,digest))
    row=cur.fetchone()
    if not row:
        pilot.fail(401,"invalid_native_listener")
    return row


def scoped_session(cur,school,sid,identity):
    row=pilot.member_session(cur,school,sid,identity)
    if row["mode"] not in MODES or (row["mode"]!="radio" and row["creator_id"]==identity) or row.get("district_id"):
        pilot.fail(403,"native_listener_recipient_required")
    if pilot.invalid_room(cur,{**row,"expired":False}):
        pilot.fail(409,"current_media_scope_changed")
    return row


@router.get("/schools/{school}/native-listen/{sid}")
def status(school:str,sid:uuid.UUID,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    with get_db() as conn:
        cur=conn.cursor()
        d=device(cur,school,credential)
        pilot.ensure(cur);pilot.require_worker(cur)
        row=scoped_session(cur,school,sid,d["identity_id"])
        return pilot.json_response({"ok":True,"mode":row["mode"],"expires_at":row["expires_at"],"receive_only":True})


@router.post("/schools/{school}/native-listen/{sid}/connect")
def connect(school:str,sid:uuid.UUID,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    from livekit import api
    from trust_voice_group_video import _configured,_livekit_url,_livekit_key,_livekit_secret
    with get_db() as conn:
        cur=conn.cursor()
        d=device(cur,school,credential)
        pilot.ensure(cur);pilot.require_worker(cur)
        row=scoped_session(cur,school,sid,d["identity_id"])
        if not _configured():
            pilot.fail(503,"school_call_media_unavailable")
        pilot.record_grant(cur,school,sid,d["identity_id"],d["session_ref"])
        cur.execute("""INSERT INTO verifyd_safety_test_native_media_grants
            (school_id,session_id,identity_id,device_hash) VALUES(%s,%s,%s,%s)
            ON CONFLICT DO NOTHING""",(school,str(sid),d["identity_id"],d["credential_hash"]))
        room=pilot.room_name(school,sid)
        rights=pilot.student_receive_permissions()
        # Separate identity from the browser publisher; never gets the radio floor.
        participant=hashlib.sha256((room+"/native-listener/"+d["credential_hash"]).encode()).hexdigest()
        token=(api.AccessToken(_livekit_key(),_livekit_secret()).with_identity(participant)
               .with_grants(api.VideoGrants(room_join=True,room=room,**rights))
               .with_ttl(timedelta(seconds=pilot.GRANT_TTL_SECONDS)).to_jwt())
    return pilot.json_response({"ok":True,"server_url":_livekit_url(),"participant_token":token,
          "permissions":rights,"mode":row["mode"],"expires_at":row["expires_at"]})


def dispatch_native_notice(school,sid,sender,radio_repeat=False):
    """Best-effort attention/wake request, never an emergency or VoIP event.

    Recheck exact room membership, creator/role, expiry and native registration
    before sending. Repeat radio wakes at most once per 20 seconds per session.
    """
    if not native_listen_enabled(school):
        return
    try:
        import httpx
        from trust_voice_native_calls import _token_cipher
        from trust_voice_android_calls import _access_token
        from trust_voice_safety_native_push import deliver
        with get_db() as conn:
            cur=conn.cursor();pilot.ensure(cur)
            cur.execute("""SELECT *,expires_at<=clock_timestamp() AS expired,
                floor_expires_at<=clock_timestamp() AS floor_expired
                FROM verifyd_safety_test_live_media WHERE school_id=%s AND session_id=%s
                AND closed_at IS NULL AND expires_at>clock_timestamp()""",(school,str(sid)))
            row=cur.fetchone()
            if not row or row["mode"] not in MODES or row.get("district_id") or pilot.invalid_room(cur,row):
                return
            if radio_repeat and (row["mode"]!="radio" or row.get("floor_owner")!=sender or not row.get("floor_ready")):
                return
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_native_notice_throttle(
                session_id UUID PRIMARY KEY,last_sent TIMESTAMPTZ NOT NULL)""")
            cur.execute("""INSERT INTO verifyd_safety_test_native_notice_throttle VALUES(%s,clock_timestamp())
               ON CONFLICT(session_id) DO UPDATE SET last_sent=EXCLUDED.last_sent
               WHERE verifyd_safety_test_native_notice_throttle.last_sent<clock_timestamp()-interval '20 seconds'
               RETURNING session_id""",(str(sid),))
            if not cur.fetchone():
                return
            cur.execute("""SELECT identity_id FROM verifyd_safety_test_live_media_members
                WHERE school_id=%s AND session_id=%s AND identity_id<>%s""",
                (school,str(sid),sender))
            recipients=[]
            for member in cur.fetchall():
                if row["mode"]!="radio" and member["identity_id"]==row["creator_id"]:
                    continue
                try:
                    pilot.authorize_media_member(cur,school,member["identity_id"],row["mode"])
                    recipients.append(member["identity_id"])
                except HTTPException:
                    continue
            cur.execute("""SELECT to_regclass('verifyd_school_call_devices') AS registry""")
            registry=cur.fetchone()
            devices=[]
            if registry and registry["registry"] and recipients:
                cur.execute("""SELECT d.identity_id,d.credential_hash,d.ciphertext FROM verifyd_school_call_devices d
                   JOIN verifyd_voice_sessions v ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
                   WHERE d.school=%s AND d.identity_id=ANY(%s) AND d.transport='fcm' AND NOT d.student
                   AND v.revoked_at IS NULL LIMIT 80""",(school,recipients))
                devices=cur.fetchall()
        expires=min(int(row["expires_at"].timestamp()),int(time.time())+30)
        with httpx.Client(timeout=3) as client:
            for d in devices:
                ttl=expires-int(time.time())
                if ttl<=0:
                    break
                try:
                    with get_db() as conn:
                        cur=conn.cursor()
                        if not native_device_valid(cur,school,d["identity_id"],d["credential_hash"]):
                            continue
                        scoped_session(cur,school,sid,d["identity_id"])
                    token=_token_cipher().decrypt(d["ciphertext"].encode()).decode()
                    data={"type":"school_media","school":school,"session_id":str(sid),
                          "mode":row["mode"],"expires_at":str(expires)}
                    response=client.post("https://fcm.googleapis.com/v1/projects/"+os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]+"/messages:send",
                        headers={"Authorization":"Bearer "+_access_token()},
                        json={"message":{"token":token,"android":{"priority":"HIGH","ttl":f"{ttl}s","restricted_package_name":"com.verifyd.safety"},"data":data}})
                    log.info("native_school_media provider=fcm accepted=%s",response.is_success)
                except Exception as exc:
                    log.warning("native_school_media fcm failed: %s",type(exc).__name__)
        # Ordinary APNs alerts only; no PushKit or claims of background playback.
        # Limit to initial room notification rather than every radio transmission.
        if not radio_repeat:
            for identity in recipients:
                ttl=expires-int(time.time())
                if ttl<=0:break
                try:
                    with get_db() as conn:
                        scoped_session(conn.cursor(),school,sid,identity)
                    deliver(identity,"school_media","school-media:"+str(sid),ttl,apns_only=True)
                except Exception as exc:
                    log.warning("native_school_media apns failed: %s",type(exc).__name__)
    except Exception as exc:
        log.warning("native_school_media dispatch unavailable: %s",type(exc).__name__)

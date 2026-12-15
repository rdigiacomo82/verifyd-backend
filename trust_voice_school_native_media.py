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
NOTICE_MODES=MODES | {"response_room","trip"}


def native_listen_enabled(school):
    return os.getenv("VERIFYD_SAFETY_TEST_NATIVE_MEDIA_ENABLED")=="1" and pilot.pilot_enabled(school)


def native_device_valid(cur,school,identity,digest):
    cur.execute("""SELECT 1 FROM verifyd_school_call_devices d
      JOIN verifyd_voice_sessions v ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
      WHERE d.school=%s AND d.identity_id=%s AND d.credential_hash=%s
      AND d.transport='fcm' AND NOT d.student AND v.revoked_at IS NULL""",(school,identity,digest))
    if cur.fetchone():
        return True
    if not ptt_enabled(school):
        return False
    cur.execute("""SELECT 1 FROM verifyd_safety_test_ptt_channels p
      JOIN verifyd_school_call_devices d ON d.school=p.school_id AND d.credential_hash=p.device_hash AND d.identity_id=p.identity_id
      JOIN verifyd_voice_sessions v ON v.identity_id=d.identity_id AND v.session_id=d.session_ref
      WHERE p.school_id=%s AND p.identity_id=%s AND p.device_hash=%s AND p.expires_at>clock_timestamp()
        AND d.transport IN ('voip-production','voip-sandbox') AND NOT d.student AND v.revoked_at IS NULL""",(school,identity,digest))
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
        log.warning("native_school_media skipped disabled")
        return
    log.warning("native_school_media dispatch started repeat=%s",radio_repeat)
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
            if not row or row["mode"] not in NOTICE_MODES or pilot.invalid_room(cur,row):
                log.warning("native_school_media skipped inactive_or_invalid_room")
                return
            district=bool(row.get("district_id"))
            if district and (radio_repeat or sender!=row["creator_id"]):
                return
            notice_mode="district" if district else row["mode"]
            if radio_repeat and (row["mode"]!="radio" or row.get("floor_owner")!=sender or not row.get("floor_ready")):
                return
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_test_native_notice_throttle(
                session_id UUID PRIMARY KEY,last_sent TIMESTAMPTZ NOT NULL)""")
            cur.execute("""INSERT INTO verifyd_safety_test_native_notice_throttle VALUES(%s,clock_timestamp())
               ON CONFLICT(session_id) DO UPDATE SET last_sent=EXCLUDED.last_sent
               WHERE verifyd_safety_test_native_notice_throttle.last_sent<clock_timestamp()-interval '20 seconds'
               RETURNING session_id""",(str(sid),))
            if not cur.fetchone():
                log.warning("native_school_media skipped throttle mode=%s",notice_mode)
                return
            cur.execute("""SELECT identity_id FROM verifyd_safety_test_live_media_members
                WHERE school_id=%s AND session_id=%s AND identity_id<>%s""",
                (school,str(sid),sender))
            recipients=[]
            for member in cur.fetchall():
                if row["mode"]!="radio" and member["identity_id"]==row["creator_id"]:
                    continue
                try:
                    if district:
                        pilot.district_session(cur,school,sid,member["identity_id"])
                    else:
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
            log.warning("native_school_media targets mode=%s recipients=%s devices=%s",notice_mode,len(recipients),len(devices))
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
                            log.warning("native_school_media skipped invalid_device")
                            continue
                        if district:
                            pilot.district_session(cur,school,sid,d["identity_id"])
                        else:
                            pilot.member_session(cur,school,sid,d["identity_id"])
                    token=_token_cipher().decrypt(d["ciphertext"].encode()).decode()
                    data={"type":"school_media","school":school,"session_id":str(sid),
                          "mode":notice_mode,"expires_at":str(expires)}
                    response=client.post("https://fcm.googleapis.com/v1/projects/"+os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]+"/messages:send",
                        headers={"Authorization":"Bearer "+_access_token()},
                        json={"message":{"token":token,"android":{"priority":"HIGH","ttl":f"{ttl}s","restricted_package_name":"com.verifyd.safety"},"data":data}})
                    log.warning("native_school_media provider=fcm mode=%s accepted=%s status=%s",notice_mode,response.is_success,response.status_code)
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
                        if district:
                            pilot.district_session(conn.cursor(),school,sid,identity)
                        else:
                            pilot.member_session(conn.cursor(),school,sid,identity)
                    deliver(identity,"school_media","school-media:"+str(sid),ttl,apns_only=True)
                except Exception as exc:
                    log.warning("native_school_media apns failed: %s",type(exc).__name__)
    except Exception as exc:
        log.warning("native_school_media dispatch unavailable: %s",type(exc).__name__)


# Apple Push to Talk is restricted to an explicitly joined radio channel,
# not reused for intercom, announcements, district calls or emergency alerts.
from pydantic import BaseModel, Field

def ptt_enabled(school):
    return native_listen_enabled(school) and os.getenv("VERIFYD_SAFETY_TEST_IOS_PTT_ENABLED")=="1" and pilot.mode_enabled("radio")


def ptt_device(cur,school,credential,*,require_channel=False):
    if not ptt_enabled(school):
        pilot.fail(404,"not_found")
    if not credential or len(credential)!=64 or any(c not in "0123456789abcdef" for c in credential):
        pilot.fail(401,"invalid_ptt_device")
    digest=hashlib.sha256(credential.encode()).hexdigest()
    cur.execute("""SELECT d.identity_id,d.session_ref,d.credential_hash,d.transport
        FROM verifyd_school_call_devices d JOIN verifyd_voice_sessions v
        ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
        WHERE d.school=%s AND d.credential_hash=%s AND d.transport IN ('voip-production','voip-sandbox')
          AND NOT d.student AND v.revoked_at IS NULL""",(school,digest))
    d=cur.fetchone()
    if not d:
        pilot.fail(401,"invalid_ptt_device")
    pilot.authorize(cur,school,d["identity_id"])
    if require_channel and not native_device_valid(cur,school,d["identity_id"],digest):
        pilot.fail(403,"ptt_channel_required")
    return d


class PTTChannel(BaseModel,extra="forbid"):
    channel_id:uuid.UUID
    token:str=Field(min_length=32,max_length=256,pattern=r"^(?:[0-9a-fA-F]{2})+$")


@router.put("/schools/{school}/native-radio/channel")
def register_ptt(school:str,body:PTTChannel,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    from trust_voice_native_calls import _token_cipher
    with get_db() as conn:
        cur=conn.cursor();pilot.ensure(cur)
        d=ptt_device(cur,school,credential)
        cipher=_token_cipher().encrypt(body.token.lower().encode()).decode()
        cur.execute("""INSERT INTO verifyd_safety_test_ptt_channels(school_id,device_hash,identity_id,channel_id,ciphertext,expires_at)
            VALUES(%s,%s,%s,%s,%s,clock_timestamp()+interval '24 hours')
            ON CONFLICT(school_id,device_hash) DO UPDATE SET identity_id=EXCLUDED.identity_id,
              channel_id=EXCLUDED.channel_id,ciphertext=EXCLUDED.ciphertext,expires_at=EXCLUDED.expires_at""",
            (school,d["credential_hash"],d["identity_id"],str(body.channel_id),cipher))
    return pilot.json_response({"ok":True,"registered":True,"receive_only":True})


@router.delete("/schools/{school}/native-radio/channel/{channel}")
def unregister_ptt(school:str,channel:uuid.UUID,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    # Leaving is safe even if the feature is disabled; the credential is still
    # needed to identify the exact device registration being removed.
    if not credential or len(credential)!=64 or any(c not in "0123456789abcdef" for c in credential):
        pilot.fail(401,"invalid_ptt_device")
    digest=hashlib.sha256(credential.encode()).hexdigest()
    with get_db() as conn:
        cur=conn.cursor();pilot.ensure(cur)
        cur.execute("DELETE FROM verifyd_safety_test_ptt_channels WHERE school_id=%s AND device_hash=%s AND channel_id=%s",
                    (school,digest,str(channel)))
    return pilot.json_response({"ok":True})


def ptt_floor(cur,school,sid,identity,lease):
    row=pilot.member_session(cur,school,sid,identity)
    if (row["mode"]!="radio" or row.get("district_id") or not row.get("floor_ready") or row.get("floor_expired")
        or not row.get("floor_owner") or row["floor_owner"]==identity or str(row.get("floor_id"))!=str(lease)):
        pilot.fail(409,"active_remote_radio_floor_required")
    return row


@router.get("/schools/{school}/native-radio/{sid}/{lease}")
def ptt_status(school:str,sid:uuid.UUID,lease:uuid.UUID,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    with get_db() as conn:
        cur=conn.cursor();pilot.ensure(cur);pilot.require_worker(cur)
        d=ptt_device(cur,school,credential,require_channel=True)
        row=ptt_floor(cur,school,sid,d["identity_id"],lease)
    return pilot.json_response({"ok":True,"receive_only":True,"expires_at":row["expires_at"]})


@router.post("/schools/{school}/native-radio/{sid}/{lease}/connect")
def ptt_connect(school:str,sid:uuid.UUID,lease:uuid.UUID,credential:Optional[str]=Header(None,alias="X-VeriFYD-Call-Device")):
    from livekit import api
    from trust_voice_group_video import _configured,_livekit_url,_livekit_key,_livekit_secret
    with get_db() as conn:
        cur=conn.cursor();pilot.ensure(cur);pilot.require_worker(cur)
        d=ptt_device(cur,school,credential,require_channel=True)
        row=ptt_floor(cur,school,sid,d["identity_id"],lease)
        if not _configured():
            pilot.fail(503,"school_call_media_unavailable")
        pilot.record_grant(cur,school,sid,d["identity_id"],d["session_ref"])
        cur.execute("""INSERT INTO verifyd_safety_test_native_media_grants(school_id,session_id,identity_id,device_hash)
              VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING""",(school,str(sid),d["identity_id"],d["credential_hash"]))
        room=pilot.room_name(school,sid)
        rights=pilot.student_receive_permissions()
        participant=hashlib.sha256((room+"/native-listener/"+d["credential_hash"]).encode()).hexdigest()
        token=(api.AccessToken(_livekit_key(),_livekit_secret()).with_identity(participant)
               .with_grants(api.VideoGrants(room_join=True,room=room,**rights))
               .with_ttl(timedelta(seconds=pilot.GRANT_TTL_SECONDS)).to_jwt())
    return pilot.json_response({"ok":True,"server_url":_livekit_url(),"participant_token":token,
       "permissions":rights,"expires_at":row["expires_at"]})


def dispatch_ptt_radio(school,sid,sender,lease):
    if not ptt_enabled(school):
        return
    try:
        import httpx
        from trust_voice_native_calls import _provider_token,_token_cipher
        with get_db() as conn:
            cur=conn.cursor();pilot.ensure(cur)
            row=pilot.member_session(cur,school,sid,sender)
            if row["mode"]!="radio" or row.get("floor_owner")!=sender or not row.get("floor_ready") or row.get("floor_expired") or str(row.get("floor_id"))!=str(lease):
                return
            cur.execute("""SELECT p.*,d.transport FROM verifyd_safety_test_ptt_channels p
              JOIN verifyd_school_call_devices d ON d.school=p.school_id AND d.credential_hash=p.device_hash AND d.identity_id=p.identity_id
              JOIN verifyd_voice_sessions v ON v.session_id=d.session_ref AND v.identity_id=d.identity_id
              JOIN verifyd_safety_test_live_media_members m ON m.school_id=p.school_id AND m.identity_id=p.identity_id
              WHERE p.school_id=%s AND m.session_id=%s AND p.identity_id<>%s AND p.expires_at>clock_timestamp()
              AND d.transport IN ('voip-production','voip-sandbox') AND NOT d.student AND v.revoked_at IS NULL LIMIT 80""",(school,str(sid),sender))
            devices=cur.fetchall()
        with httpx.Client(http2=True,timeout=3) as client:
            for d in devices:
                try:
                    with get_db() as conn:
                        cur=conn.cursor()
                        if not native_device_valid(cur,school,d["identity_id"],d["device_hash"]):
                            continue
                        ptt_floor(cur,school,sid,d["identity_id"],lease)
                    token=_token_cipher().decrypt(d["ciphertext"].encode()).decode()
                    host="api.sandbox.push.apple.com" if d["transport"]=="voip-sandbox" else "api.push.apple.com"
                    response=client.post(f"https://{host}/3/device/{token}",headers={
                      "authorization":"bearer "+_provider_token(),"apns-push-type":"pushtotalk",
                      "apns-topic":"com.verifyd.safety.voip-ptt","apns-priority":"10","apns-expiration":"0"},
                      json={"school":school,"channel":str(d["channel_id"]),"session_id":str(sid),"lease":str(lease),
                            "activeSpeaker":"School response radio"})
                    log.info("native_ptt_radio provider_accepted=%s",response.is_success)
                    if response.status_code==410:
                        with get_db() as conn:
                            conn.cursor().execute("DELETE FROM verifyd_safety_test_ptt_channels WHERE school_id=%s AND device_hash=%s AND ciphertext=%s",
                              (school,d["device_hash"],d["ciphertext"]))
                except Exception as exc:
                    log.warning("native_ptt_radio delivery skipped: %s",type(exc).__name__)
    except Exception as exc:
        log.warning("native_ptt_radio dispatch unavailable: %s",type(exc).__name__)

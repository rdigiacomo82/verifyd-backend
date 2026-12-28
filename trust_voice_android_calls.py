"""VeriFYD Circle Android FCM *pilot* (disabled by default).

FCM acceptance is not proof that a device rang, or that media is connected.
Device registration is bound to an existing verified, revocable Trust Voice session.
No OAuth secrets, tokens, addresses or user PII are included in push payloads.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import android_delivery_timing as delivery_timing
import os
import re
import secrets
import threading
import time
import uuid
from typing import Literal, Optional
from uuid import UUID

import httpx
from trust_voice_android_enrollment import router as enrollment_router
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Header, HTTPException, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from database import get_db
from native_call_contract import CALL_ID_PATTERN, build_invite, fcm_data

log = logging.getLogger('verifyd.android_calls')
router = APIRouter(prefix='/trust-voice', tags=['Android Native Calls'])
router.include_router(enrollment_router)
router.include_router(delivery_timing.router)
_schema_lock = threading.Lock()
_schema_ready = False
PAIRING_TTL_SECONDS = 120
PAIR_CODE_PATTERN = re.compile(r'ap_[A-Za-z0-9_-]{43}')
DEVICE_TOKEN_PATTERN = re.compile(r'ac_[A-Za-z0-9_-]{43}')
PACKAGE = 'com.verifyd.circle'
THERAPY_PACKAGE = 'com.verifyd.therapy'
CIRCLE_PACKAGES = {PACKAGE, f'{PACKAGE}.dev', f'{PACKAGE}.pilot', f'{PACKAGE}.pilot.dev'}
DETECTOR_PILOT_PACKAGE = 'com.verifyd.app.pilot.dev'
TOKEN_PATTERN = r'^[a-zA-Z0-9_:\-]{80,4096}$'


class AndroidDeviceRegistration(BaseModel):
    installation_id: UUID
    fcm_token: str = Field(min_length=80, max_length=4096, pattern=TOKEN_PATTERN)
    package_name: str = Field(min_length=3, max_length=255)
    opted_in: Literal[True]


class AndroidDeviceTokenUpdate(BaseModel):
    fcm_token: str = Field(min_length=80, max_length=4096, pattern=TOKEN_PATTERN)


def enabled() -> bool:
    return os.getenv('VERIFYD_ANDROID_CALLS_ENABLED', 'false').lower() in {'true','1','yes'}


def pilot_allowed(identity: dict) -> bool:
    """Permit explicit pilot users or, when rolled out, registered opted-in users.

    Device delivery still requires a bound, unrevoked session, an encrypted
    live device token, and an allowed package. No per-user environment list.
    """
    if not enabled():
        return False
    handle = str(identity.get('handle_lower') or identity.get('handle') or '').strip().lower().lstrip('@')
    if not handle:
        return False
    if os.getenv('VERIFYD_ANDROID_CALLS_ALL_OPTED_IN_ENABLED', '0').strip().lower() in {'1', 'true', 'yes', 'on'}:
        return True
    allowlist = {v.strip().lower().lstrip('@') for v in
                 os.getenv('VERIFYD_ANDROID_CALLS_PILOT_HANDLES', '').split(',') if v.strip()}
    return handle in allowlist


def allowed_packages() -> set[str]:
    raw = os.getenv('VERIFYD_ANDROID_CALLS_ALLOWED_PACKAGES', PACKAGE)
    supported = CIRCLE_PACKAGES
    if (os.getenv('VERIFYD_ANDROID_DETECTOR_CALLS_ENABLED') == '1'
            and os.getenv('VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED') == '1'):
        supported = supported | {DETECTOR_PILOT_PACKAGE}
    packages = supported.intersection(p.strip() for p in raw.split(','))
    if os.getenv('VERIFYD_ANDROID_THERAPY_CALLS_ENABLED') == '1':
        packages.add(THERAPY_PACKAGE)
    return packages


def _device_scope(device: dict) -> str:
    return 'therapy' if device['package_name'] == THERAPY_PACKAGE else 'circle'


def _require_enabled() -> None:
    from trust_voice_signaling import _require_enabled as signaling_required
    signaling_required()
    if not enabled():
        raise HTTPException(404, detail={'error': 'not_found'})


def _auth(authorization: Optional[str], *, pilot: bool=True) -> tuple[dict, dict]:
    from trust_voice_signaling import _identity_by_id, _token_from_authorization, _verify_token
    payload = _verify_token(_token_from_authorization(authorization))
    session_id = str(payload.get('session_id') or '')
    if not session_id:
        raise HTTPException(401, detail={'error':'persistent_session_required'})
    identity = _identity_by_id(str(payload.get('identity_id') or ''))
    if not identity:
        raise HTTPException(401, detail={'error':'invalid_session'})
    if pilot and not pilot_allowed(identity):
        raise HTTPException(403, detail={'error':'android_call_pilot_required'})
    return identity, payload


def _cipher() -> Fernet:
    try:
        return Fernet(os.environ['VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY'].encode())
    except (KeyError, ValueError):
        raise HTTPException(503, detail={'error':'token_encryption_unavailable'}) from None


def ensure_schema() -> None:
    global _schema_ready
    if _schema_ready: return
    from trust_voice_signaling import ensure_persistent_session_schema
    ensure_persistent_session_schema()
    with _schema_lock:
        if _schema_ready: return
        with get_db() as conn:
            conn.cursor().execute('''CREATE TABLE IF NOT EXISTS verifyd_android_call_devices (
              installation_id TEXT NOT NULL, package_name TEXT NOT NULL,
              identity_id TEXT NOT NULL, session_id TEXT NOT NULL,
              token_hash TEXT NOT NULL, token_ciphertext TEXT NOT NULL,
              updated_at DOUBLE PRECISION NOT NULL, disabled_at DOUBLE PRECISION,
              PRIMARY KEY(installation_id,package_name), UNIQUE(token_hash,package_name))''')
            conn.cursor().execute('''CREATE INDEX IF NOT EXISTS idx_android_call_identity
              ON verifyd_android_call_devices(identity_id,disabled_at)''')
            conn.cursor().execute('''ALTER TABLE verifyd_android_call_devices
              ADD COLUMN IF NOT EXISTS control_token_hash TEXT''')
            conn.cursor().execute('''ALTER TABLE verifyd_android_call_devices
              ADD COLUMN IF NOT EXISTS fcm_token_invalidated_at DOUBLE PRECISION''')
            conn.cursor().execute('''ALTER TABLE verifyd_android_call_devices
              ADD COLUMN IF NOT EXISTS bridge_key_digest TEXT''')
            conn.cursor().execute('''CREATE UNIQUE INDEX IF NOT EXISTS idx_android_call_control_token
              ON verifyd_android_call_devices(control_token_hash) WHERE control_token_hash IS NOT NULL''')
            conn.cursor().execute('''CREATE TABLE IF NOT EXISTS verifyd_android_call_pairings (
              session_id TEXT PRIMARY KEY, identity_id TEXT NOT NULL,
              code_hash TEXT NOT NULL UNIQUE, expires_at DOUBLE PRECISION NOT NULL)''')
        _schema_ready = True


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _check_android_capacity(cur, identity_id, installation_id):
    # Invalidated tokens cannot receive invites. Keep the authorization record
    # so a handset can renew, but require capacity before it becomes active.
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('android-device:'+identity_id,))
    cur.execute('''SELECT COUNT(*) AS n FROM verifyd_android_call_devices d
      JOIN verifyd_voice_sessions s ON s.session_id=d.session_id
        AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
      WHERE d.identity_id=%s AND d.disabled_at IS NULL AND d.fcm_token_invalidated_at IS NULL
        AND d.installation_id<>%s''',
      (identity_id,str(installation_id)))
    if int(cur.fetchone()['n']) >= 8:
        log.warning("Android enrollment refused reason=native_device_limit")
        raise HTTPException(409,detail={'error':'native_device_limit'})


def _write_device(cur, body: AndroidDeviceRegistration, identity_id: str, session_id: str,
                  control_token_hash: str) -> None:
    if body.package_name not in allowed_packages():
        raise HTTPException(422, detail={'error': 'invalid_package'})
    encrypted = _cipher().encrypt(body.fcm_token.encode()).decode()
    digest = _digest(body.fcm_token)
    _check_android_capacity(cur, identity_id, body.installation_id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('android-fcm:'+digest,))
    cur.execute('''SELECT installation_id, identity_id FROM verifyd_android_call_devices
      WHERE token_hash=%s AND package_name=%s''', (digest, body.package_name))
    token_owner = cur.fetchone()
    if token_owner and (
        token_owner['identity_id'] != identity_id
        or token_owner['installation_id'] != str(body.installation_id)
    ):
        raise HTTPException(409, detail={'error': 'native_device_conflict'})
    cur.execute('''INSERT INTO verifyd_android_call_devices
      (installation_id,package_name,identity_id,session_id,token_hash,token_ciphertext,updated_at,disabled_at,control_token_hash)
      VALUES (%s,%s,%s,%s,%s,%s,%s,NULL,%s)
      ON CONFLICT(installation_id,package_name) DO UPDATE SET
      session_id=EXCLUDED.session_id,
      token_hash=EXCLUDED.token_hash,token_ciphertext=EXCLUDED.token_ciphertext,
      updated_at=EXCLUDED.updated_at,disabled_at=NULL,
      fcm_token_invalidated_at=CASE
        WHEN verifyd_android_call_devices.token_hash<>EXCLUDED.token_hash THEN NULL
        ELSE verifyd_android_call_devices.fcm_token_invalidated_at END,
      control_token_hash=EXCLUDED.control_token_hash, bridge_key_digest=NULL
      WHERE verifyd_android_call_devices.identity_id=EXCLUDED.identity_id
      RETURNING installation_id''',
      (str(body.installation_id),body.package_name,identity_id,session_id,digest,encrypted,time.time(),control_token_hash))
    if cur.fetchone() is None:
        raise HTTPException(409, detail={'error': 'native_device_conflict'})


@router.get('/android-call-pairings')
def pairing_available(authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    _auth(authorization)
    return {'available': True}


@router.post('/android-call-pairings')
def issue_pairing(response: Response, authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    identity, session = _auth(authorization)
    ensure_schema()
    code = 'ap_' + secrets.token_urlsafe(32)
    with get_db() as conn:
        cur = conn.cursor()
        now = time.time()
        cur.execute('DELETE FROM verifyd_android_call_pairings WHERE expires_at <= %s', (now,))
        cur.execute('''INSERT INTO verifyd_android_call_pairings (session_id, identity_id, code_hash, expires_at)
          VALUES (%s,%s,%s,%s) ON CONFLICT (session_id) DO UPDATE SET
          identity_id=EXCLUDED.identity_id, code_hash=EXCLUDED.code_hash, expires_at=EXCLUDED.expires_at''',
          (str(session['session_id']), str(identity['id']), _digest(code), now + PAIRING_TTL_SECONDS))
    response.headers['Cache-Control'] = 'no-store'
    return {'code': code, 'expires_in_seconds': PAIRING_TTL_SECONDS}


@router.post('/android-call-pairings/redeem')
def redeem_pairing(body: AndroidDeviceRegistration, response: Response,
                   authorization: Optional[str] = Header(default=None)):
    from trust_voice_signaling import _token_from_authorization
    _require_enabled()
    if body.package_name == THERAPY_PACKAGE:
        raise HTTPException(422, detail={'error': 'invalid_package'})
    code = _token_from_authorization(authorization)
    if not PAIR_CODE_PATTERN.fullmatch(code):
        raise HTTPException(401, detail={'error': 'invalid_pairing'})
    ensure_schema()
    device_token = 'ac_' + secrets.token_urlsafe(32)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('''DELETE FROM verifyd_android_call_pairings p USING verifyd_voice_sessions s
          WHERE p.code_hash=%s AND p.expires_at > EXTRACT(EPOCH FROM clock_timestamp())
            AND s.session_id=p.session_id
            AND s.identity_id=p.identity_id AND s.revoked_at IS NULL
          RETURNING p.identity_id, p.session_id''', (_digest(code),))
        pairing = cur.fetchone()
        if not pairing:
            raise HTTPException(401, detail={'error': 'invalid_pairing'})
        cur.execute("SELECT handle_lower FROM verifyd_identities WHERE id=%s AND status='active'",
                    (pairing['identity_id'],))
        identity = cur.fetchone()
        if not identity or not pilot_allowed(identity):
            raise HTTPException(403, detail={'error': 'android_call_pilot_required'})
        _write_device(cur, body, pairing['identity_id'], pairing['session_id'], _digest(device_token))
    response.headers['Cache-Control'] = 'no-store'
    return {'device_token': device_token}


@router.post('/android-call-devices/auto-register')
def register_authenticated_device(
    body: AndroidDeviceRegistration,
    response: Response,
    authorization: Optional[str] = Header(default=None),
):
    """One-step opt-in native registration using a verified authenticated session.

    This is NOT called from an arbitrary browser WebView or a URL that carries
    a session token. It is for a future verified native bridge that receives
    scoped credentials from the signed-in user through a trusted channel.
    Retains existing per-installation ownership, encryption, revocation and
    device-cap checks. Off until the native bridge is shipped and verified.
    """
    _require_enabled()
    auto_flag = os.getenv('VERIFYD_ANDROID_CALLS_AUTO_REGISTRATION_ENABLED', '0').strip().lower()
    if auto_flag not in {'1', 'true', 'yes', 'on'}:
        raise HTTPException(404, detail={'error': 'not_found'})
    if body.package_name == THERAPY_PACKAGE:
        raise HTTPException(422, detail={'error': 'invalid_package'})
    identity, session = _auth(authorization)
    return _register_session_device(body, response, identity, session)


@router.post('/therapy/android-call-devices/register')
def register_therapy_device(body: AndroidDeviceRegistration, response: Response,
                            authorization: Optional[str] = Header(default=None)):
    """Enroll an opted-in Therapy installation using its signed-in user's revocable session."""
    _require_enabled()
    if THERAPY_PACKAGE not in allowed_packages():
        raise HTTPException(404, detail={'error': 'not_found'})
    if body.package_name != THERAPY_PACKAGE:
        raise HTTPException(422, detail={'error': 'invalid_package'})
    if not configured():
        raise HTTPException(503, detail={'error': 'native_push_not_configured'})
    identity, session = _auth(authorization)
    if session.get('purpose') != 'trust_voice_session':
        raise HTTPException(401, detail={'error': 'persistent_session_required'})
    registered = _register_session_device(body, response, identity, session)
    return {**registered, 'identity_id': str(identity['id'])}


def _register_session_device(body, response, identity, session):
    ensure_schema()
    device_token = 'ac_' + secrets.token_urlsafe(32)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute('''SELECT 1 FROM verifyd_voice_sessions
          WHERE session_id=%s AND identity_id=%s AND revoked_at IS NULL
          FOR UPDATE''', (str(session['session_id']), str(identity['id'])))
        if not cur.fetchone():
            raise HTTPException(401, detail={'error': 'invalid_session'})
        _write_device(cur, body, str(identity['id']), str(session['session_id']), _digest(device_token))
    response.headers['Cache-Control'] = 'no-store'
    return {'device_token': device_token}




def _control_token_hash(authorization: Optional[str]) -> str:
    from trust_voice_signaling import _token_from_authorization
    token = _token_from_authorization(authorization)
    if not DEVICE_TOKEN_PATTERN.fullmatch(token):
        raise HTTPException(401, detail={'error': 'invalid_android_device'})
    return _digest(token)


def _paired_device(cur, control_token_hash: str) -> dict:
    cur.execute('''SELECT d.identity_id, d.package_name, d.control_token_hash,
                 d.installation_id, d.session_id, d.fcm_token_invalidated_at
      FROM verifyd_android_call_devices d JOIN verifyd_voice_sessions s
        ON s.session_id=d.session_id AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
      WHERE d.control_token_hash=%s AND d.disabled_at IS NULL''', (control_token_hash,))
    device = cur.fetchone()
    if not device:
        raise HTTPException(401, detail={'error': 'invalid_android_device'})
    return device


def _authorized_device(authorization: Optional[str], *, circle_video=False) -> dict:
    """Authenticate the installed device, not a client-supplied identity or installation."""
    from trust_voice_signaling import _identity_by_id
    control_token_hash = _control_token_hash(authorization)
    ensure_schema()
    with get_db() as conn:
        device = _paired_device(conn.cursor(), control_token_hash)
    identity = _identity_by_id(device['identity_id'])
    if not identity or not pilot_allowed(identity) or device['package_name'] not in allowed_packages():
        raise HTTPException(403, detail={'error': 'android_call_pilot_required'})
    if circle_video and device['package_name'] not in CIRCLE_PACKAGES | {THERAPY_PACKAGE}:
        raise HTTPException(403, detail={'error': 'unsupported_video_device'})
    return dict(device)


def _paired_identity(authorization: Optional[str], *, circle_video=False) -> str:
    return _authorized_device(authorization, circle_video=circle_video)['identity_id']


def device_resume_context(authorization: Optional[str], connection_id: str, *, circle_video=False) -> dict:
    """Internal recovery context. connection_id MUST be generated by the server.
    Control credential rotation or re-pairing intentionally invalidates old proofs.
    No public route returns this context.
    """
    device = _authorized_device(authorization, circle_video=circle_video)
    return {
        "identity_id": str(device["identity_id"]),
        "session_id": str(device["session_id"]),
        "device_binding": device["control_token_hash"],
        "transport": "android_native",
        "connection_id": connection_id,
    }


def resume_binding_current(leg: dict) -> bool:
    """Authoritative recheck of the exact registered control credential."""
    from trust_voice_signaling import _identity_by_id
    try:
        _require_enabled()
        ensure_schema()
        with get_db() as conn:
            device = _paired_device(conn.cursor(), leg["android_device_binding"])
        identity = _identity_by_id(str(device["identity_id"]))
        return bool(identity and pilot_allowed(identity)
                    and device["package_name"] in {PACKAGE, THERAPY_PACKAGE} & allowed_packages()
                    and str(device["identity_id"]) == leg["identity_id"]
                    and str(device["session_id"]) == leg["session_id"])
    except HTTPException:
        return False


@router.get('/android-call-devices/current/readiness')
def current_device_readiness(response: Response, authorization: Optional[str] = Header(default=None)):
    """Inspect only the enrolled phone authenticated by its control credential.
    This is not a proof of OS permission, delivery, ringing or media.
    """
    _require_enabled()
    device = _authorized_device(authorization)
    response.headers["Cache-Control"] = "no-store"
    return {
        **({"identity_id": str(device["identity_id"])} if device["package_name"] == THERAPY_PACKAGE else {}),
        "enrolled": True,
        "push_configured": configured(),
        "token_not_invalidated": device["fcm_token_invalidated_at"] is None,
        "native_audio_enabled": os.getenv("VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED") == "1",
        "native_video_enabled": (
            device["package_name"] in CIRCLE_PACKAGES | {THERAPY_PACKAGE}
            and os.getenv("VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED") == "1"
        ),
        "physical_ringing_verified": False,
    }


@router.put('/android-call-devices/current/token')
def refresh_device_token(body: AndroidDeviceTokenUpdate,
                         authorization: Optional[str] = Header(default=None)):
    from psycopg2.errors import UniqueViolation
    _require_enabled()
    _paired_identity(authorization)
    try:
        with get_db() as conn:
            cur = conn.cursor()
            device = _paired_device(cur, _control_token_hash(authorization))
            _check_android_capacity(cur, device['identity_id'], device['installation_id'])
            cur.execute('''UPDATE verifyd_android_call_devices d
              SET token_hash=%s, token_ciphertext=%s, updated_at=%s,
                  fcm_token_invalidated_at=CASE WHEN d.token_hash<>%s THEN NULL
                    ELSE d.fcm_token_invalidated_at END
              FROM verifyd_voice_sessions s WHERE d.control_token_hash=%s
                AND s.session_id=d.session_id AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
                AND d.disabled_at IS NULL''', (_digest(body.fcm_token),
                    _cipher().encrypt(body.fcm_token.encode()).decode(), time.time(),
                    _digest(body.fcm_token), device['control_token_hash']))
            if cur.rowcount != 1:
                raise HTTPException(401, detail={'error': 'invalid_android_device'})
    except UniqueViolation:
        raise HTTPException(409, detail={'error': 'native_device_conflict'}) from None
    return {'ok': True}


@router.delete('/android-call-devices/current')
def unlink_paired_device(authorization: Optional[str] = Header(default=None)):
    control_token_hash = _control_token_hash(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_android_call_devices') AS registry")
        if cur.fetchone()['registry'] is None:
            raise HTTPException(401, detail={'error': 'invalid_android_device'})
        # The phone can erase its own Therapy binding even after its user session is revoked.
        # All call actions, token refresh and reads still require a live session.
        cur.execute("DELETE FROM verifyd_android_call_devices WHERE package_name=%s AND control_token_hash=%s",
                    (THERAPY_PACKAGE, control_token_hash))
        if cur.rowcount != 1:
            device = _paired_device(cur, control_token_hash)
            cur.execute('DELETE FROM verifyd_android_call_devices WHERE control_token_hash=%s',
                        (device['control_token_hash'],))
    return {'ok': True}


@router.delete('/android-call-devices/{installation_id}')
def unregister(installation_id:UUID, authorization: Optional[str]=Header(default=None)):
    identity, session = _auth(authorization,pilot=False)
    with get_db() as conn:
        cursor = conn.cursor()
        # Unregister is still available after disabling the pilot.
        cursor.execute("SELECT to_regclass('verifyd_android_call_devices') AS registry")
        if cursor.fetchone()['registry'] is None:
            return {'ok': True}
        cursor.execute('''DELETE FROM verifyd_android_call_devices
          WHERE installation_id=%s AND identity_id=%s AND session_id=%s''',
          (str(installation_id),str(identity['id']),str(session['session_id'])))
    return {'ok':True}


def active_devices(identity_id:str) -> list[dict]:
    ensure_schema()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute('''SELECT d.* FROM verifyd_android_call_devices d
          JOIN verifyd_voice_sessions s ON s.session_id=d.session_id
            AND s.identity_id=d.identity_id AND s.revoked_at IS NULL
          WHERE d.identity_id=%s AND d.disabled_at IS NULL AND d.control_token_hash IS NOT NULL
            AND d.fcm_token_invalidated_at IS NULL
          ORDER BY d.updated_at DESC LIMIT 8''',(identity_id,))
        rows=[dict(r) for r in cur.fetchall()]
    result=[]
    cipher=_cipher()
    for r in rows:
        if r['package_name'] not in allowed_packages():continue
        try:r['fcm_token']=cipher.decrypt(r['token_ciphertext'].encode()).decode();result.append(r)
        except (InvalidToken,UnicodeError):log.warning('Android token decryption failed')
    return result


def configured() -> bool:
    return bool(os.getenv('VERIFYD_ANDROID_FIREBASE_PROJECT_ID')
                and os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
                and os.getenv('VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY'))


def _devices_for_call(identity_id: str, call_type: str, app_scope: str = 'circle') -> list[dict]:
    if call_type == 'video' and os.getenv('VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED') != '1':
        return []
    if call_type not in {'audio', 'video'}:
        return []
    return [d for d in active_devices(identity_id) if _device_scope(d) == app_scope
            and (call_type == 'audio' or d['package_name'] in CIRCLE_PACKAGES | {THERAPY_PACKAGE})]


def reachable(identity:dict, call_type: str = 'audio', app_scope: str = 'circle') -> bool:
    if not pilot_allowed(identity) or not configured():return False
    try:return bool(_devices_for_call(str(identity['id']), call_type, app_scope))
    except Exception:
        log.warning('Android push registry unavailable')
        return False


def _access_token() -> str:
    # Google service-account credentials remain server-side. Do not log access tokens.
    from google.auth import default
    from google.auth.transport.requests import Request
    credentials, _ = default(scopes=['https://www.googleapis.com/auth/firebase.messaging'])
    credentials.refresh(Request())
    if not credentials.token:
        raise RuntimeError('FCM authorization unavailable')
    return str(credentials.token)


def _fcm_error_code(response: httpx.Response) -> str:
    """Extract only documented FCM detail codes. Never log the response body."""
    try:
        payload = response.json()
    except ValueError:
        return 'UNKNOWN'
    error = payload.get('error') if isinstance(payload, dict) else None
    details = error.get('details') if isinstance(error, dict) else None
    if not isinstance(details, list):
        return 'UNKNOWN'
    for detail in details:
        if not isinstance(detail, dict) or detail.get('@type') != 'type.googleapis.com/google.firebase.fcm.v1.FcmError':
            continue
        code = detail.get('errorCode')
        if isinstance(code, str) and code in {
            'UNREGISTERED', 'INVALID_ARGUMENT', 'SENDER_ID_MISMATCH', 'QUOTA_EXCEEDED',
            'UNAVAILABLE', 'INTERNAL', 'THIRD_PARTY_AUTH_ERROR', 'UNSPECIFIED_ERROR',
        }:
            return code
    return 'UNKNOWN'


def _invalidate_fcm_token(device: dict) -> None:
    with get_db() as conn:
        cur = conn.cursor()
        # FCM may respond after the handset has refreshed its token.
        # Update only the exact token that was rejected.
        cur.execute('''UPDATE verifyd_android_call_devices SET fcm_token_invalidated_at=%s
          WHERE installation_id=%s AND package_name=%s AND token_hash=%s
            AND fcm_token_invalidated_at IS NULL''',
          (time.time(), device['installation_id'], device['package_name'], device['token_hash']))


async def dispatch_invite(identity:dict,call:dict,is_current) -> bool:
    """Send only an existing live call with bounded original TTL (no retry)."""
    if not pilot_allowed(identity) or not configured():return False
    try:
        invite=build_invite(call['call_id'],call['call_type'],call['created_at'])
        devices=await asyncio.to_thread(_devices_for_call, str(identity['id']), invite.call_type, call.get('app_scope', 'circle'))
        if not devices or not await is_current():return False
        bearer=await asyncio.to_thread(_access_token)
        project=os.environ['VERIFYD_ANDROID_FIREBASE_PROJECT_ID']
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{5,62}',project):return False
        url=f'https://fcm.googleapis.com/v1/projects/{project}/messages:send'
        async with httpx.AsyncClient(timeout=2.0,follow_redirects=False) as client:
            async def send(d):
                # Same preflight boundary as APNs: a sign-out, opt-out, or token
                # rotation after the initial lookup cannot authorize a stale push.
                current = await asyncio.to_thread(_devices_for_call, str(identity['id']), invite.call_type, call.get('app_scope', 'circle'))
                if d not in current or not await is_current():
                    return False
                time_left = invite.expires_at - time.time()
                if time_left <= 0:
                    return False
                remaining = min(30, int(time_left))
                request={'message':{'token':d['fcm_token'],'data':delivery_timing.timed_data(fcm_data(invite), 'T' if call.get('app_scope')=='therapy' else 'C'),
                    'android':{'priority':'HIGH','ttl':f'{remaining}s',
                               'restricted_package_name':d['package_name']}}}
                try:
                    r=await client.post(url,json=request,headers={'Authorization':f'Bearer {bearer}'})
                    delivery_timing.provider_result(request['message']['data'],r.status_code)
                    if r.status_code == 200:
                        return True
                    error_code = _fcm_error_code(r)
                    log.warning('Android FCM refused incoming invite, status=%d code=%s', r.status_code, error_code)
                    if r.status_code == 404 and error_code == 'UNREGISTERED':
                        try:
                            await asyncio.to_thread(_invalidate_fcm_token, d)
                        except Exception:
                            log.warning('Android FCM token invalidation failed')
                except httpx.HTTPError:
                    log.warning('Android FCM request failed')
                return False
            results=await asyncio.wait_for(asyncio.gather(*(send(d) for d in devices), return_exceptions=True), timeout=5.0)
            accepted=sum(r is True for r in results)
            log.info('Android FCM incoming invite provider acceptance=%d/%d; device presentation unverified', accepted, len(devices))
            return accepted > 0
    except Exception:
        log.warning('Android native push dispatch unavailable',exc_info=False)
        return False


async def _device_call_snapshot(call_id, authorization):
    from trust_voice_signaling import native_call_snapshot
    device = await asyncio.to_thread(_authorized_device, authorization)
    identity_id = str(device['identity_id'])
    snapshot = await native_call_snapshot(call_id, identity_id, app_scope=_device_scope(device))
    if not snapshot['is_callee']:
        raise HTTPException(404, detail={'error': 'call_not_found'})
    return device, snapshot


@router.get('/android-calls/{call_id}')
async def call_status(call_id:str,response:Response,authorization:Optional[str]=Header(default=None)):
    _require_enabled()
    _, snapshot = await _device_call_snapshot(call_id, authorization)
    response.headers["Cache-Control"] = "no-store"
    from trust_voice_call_resume import native_enabled
    from trust_voice_signaling import _shared_state_enabled, _get_call_state
    if native_enabled() and _shared_state_enabled() and snapshot['state'] == 'ringing':
        record = await _get_call_state(call_id)
        snapshot["native_resume_available"] = bool(record.get("resume_caller_offer")
            and record.get("state") == "ringing"
            and os.getenv("VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED") == "1"
            and (snapshot["call_type"] == "audio" or os.getenv("VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED") == "1"))
    return snapshot


@router.post('/android-calls/{call_id}/ice')
async def therapy_callee_ice(call_id: str, authorization: Optional[str] = Header(default=None)):
    from fastapi.responses import JSONResponse
    from trust_voice_circle_turn import get_ice_servers
    from trust_voice_signaling import _webrtc_enabled
    _require_enabled()
    if not _webrtc_enabled() or THERAPY_PACKAGE not in allowed_packages():
        raise HTTPException(404, detail={'error': 'not_found'})
    device, snapshot = await _device_call_snapshot(call_id, authorization)
    if device['package_name'] != THERAPY_PACKAGE or snapshot['state'] not in {'ringing', 'answered'}:
        raise HTTPException(404, detail={'error': 'call_not_found'})
    servers = await asyncio.to_thread(get_ice_servers, call_id, str(device['identity_id']))
    if not servers:
        raise HTTPException(503, detail={'error': 'turn_unavailable'})
    return JSONResponse({'iceServers': servers}, headers={'Cache-Control': 'no-store'})


@router.post('/android-calls/{call_id}/{action}')
async def call_action(call_id:str,action:Literal['answer','decline','end'],
                      authorization:Optional[str]=Header(default=None)):
    _require_enabled()
    from trust_voice_signaling import apply_call_action
    device, _ = await _device_call_snapshot(call_id, authorization)
    identity_id = str(device['identity_id'])
    if action != 'decline':
        raise HTTPException(409, detail={'error': 'native_media_not_ready'})
    return await apply_call_action(call_id, identity_id, 'call_decline')


@router.websocket('/android-calls/{call_id}/media')
async def android_call_media(websocket: WebSocket, call_id: str):
    """A paired device can answer one audio call and exchange only its media signals."""
    from trust_voice_signaling import apply_call_action, native_call_snapshot, relay_call_media

    if not enabled() or os.getenv('VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED') != '1':
        await websocket.close(code=4404)
        return
    if not CALL_ID_PATTERN.fullmatch(call_id):
        await websocket.close(code=4404)
        return

    authorization = websocket.headers.get('authorization')
    identity_id = None
    owner = None
    attempted_claim = False
    try:
        _require_enabled()
        device, snapshot = await _device_call_snapshot(call_id, authorization)
        identity_id = str(device['identity_id'])
        video = snapshot['call_type'] == 'video' and os.getenv('VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED') == '1'
        if video:
            await asyncio.to_thread(_paired_identity, authorization, circle_video=True)
        if not snapshot['is_callee'] or snapshot['state'] != 'ringing' or not (video or snapshot['call_type'] == 'audio'):
            await websocket.close(code=4404)
            return

        await websocket.accept()
        # The client prepares its native peer connection before explicitly
        # sending call_answer. A connected socket alone cannot accept a call.
        ready = await asyncio.wait_for(websocket.receive_json(), timeout=5)
        if not isinstance(ready, dict) or ready != {'type': 'call_answer'}:
            await websocket.close(code=4400)
            return
        if await asyncio.to_thread(_paired_identity, authorization) != identity_id:
            await websocket.close(code=4403)
            return
        # Bind Circle and Therapy native media to an exact owner on this worker.
        # The owner ID is shared with Redis call state so a browser offer handled
        # on another worker can fan out to the native socket without depending
        # on ordinary browser WebSocket presence. Authorization and answer
        # ownership are still enforced atomically by apply_call_action.
        from trust_voice_signaling import _native_resume_sockets
        owner = uuid.uuid4().hex
        _native_resume_sockets[owner] = (identity_id, call_id, websocket)
        attempted_claim = True
        await apply_call_action(call_id, identity_id, 'call_answer', android_socket=websocket, android_owner=owner,
                                check_endpoint=[str(device.get("session_id") or ""),owner] if device.get("session_id") else None)

        # Recheck revocation on a monotonic schedule even on a busy connection.
        next_auth = time.monotonic() + 20
        while True:
            if time.monotonic() >= next_auth:
                if await asyncio.to_thread(_paired_identity, authorization) != identity_id:
                    await websocket.close(code=4403)
                    return
                next_auth = time.monotonic() + 20
                await native_call_snapshot(call_id, identity_id, app_scope=_device_scope(device))
            try:
                message = await asyncio.wait_for(websocket.receive_json(),
                                                 timeout=max(0.01, next_auth - time.monotonic()))
            except asyncio.TimeoutError:
                continue
            if not isinstance(message, dict) or 'call_id' in message:
                await websocket.close(code=4400)
                return
            kind = message.get('type')
            if kind == 'call_end':
                return
            if kind == "caller_check":
                import trust_voice_caller_check as checks
                if await asyncio.to_thread(_paired_identity, authorization) != identity_id:
                    await websocket.close(code=4403)
                    return
                await checks.handle(websocket,call_id,_device_scope(device),identity_id,
                                    {"session_id":device.get("session_id"),"connection_id":owner},message)
            elif kind == 'ping':
                await websocket.send_json({'type': 'pong'})
            elif kind in ('webrtc_answer', 'webrtc_ice'):
                await relay_call_media(call_id, identity_id, message, android_socket=websocket, android_owner=owner)
            else:
                await websocket.close(code=4400)
                return
    except HTTPException as exc:
        code = 4401 if exc.status_code == 401 else 4403 if exc.status_code == 403 else 4409
        await websocket.close(code=code)
    except asyncio.TimeoutError:
        await websocket.close(code=4408)
    except (WebSocketDisconnect, ValueError, RuntimeError):
        pass
    finally:
        if attempted_claim:
            try:
                await apply_call_action(call_id, identity_id, 'call_end', android_socket=websocket, android_owner=owner)
            except HTTPException:
                pass
        if owner:
            _native_resume_sockets.pop(owner, None)


@router.websocket('/android-calls/{call_id}/resume-media')
async def android_resume_media(websocket: WebSocket, call_id: str):
    await scoped_native_resume_media(websocket,call_id,"android")


async def scoped_native_resume_media(websocket: WebSocket, call_id: str, platform: str):
    """Opt-in scoped native callee; no legacy fallback or automatic answer."""
    import trust_voice_signaling as voice
    import trust_voice_call_resume as resume
    if platform == "ios":
        import trust_voice_native_calls as ios
        platform_ready = ios.enabled()
        current_binding = ios.resume_binding_current
    else:
        platform_ready = enabled() and os.getenv("VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED") == "1"
        current_binding = resume_binding_current
    if not resume.native_enabled(platform) or not voice._shared_state_enabled() or not platform_ready or not CALL_ID_PATTERN.fullmatch(call_id):
        await websocket.close(code=4404)
        return
    authorization = websocket.headers.get("authorization")
    connection_id = uuid.uuid4().hex
    ctx = None
    state = None
    try:
        if platform == "ios":
            ctx = await asyncio.to_thread(ios.device_resume_context,authorization,
                websocket.headers.get("x-verifyd-device-proof"),connection_id)
        else:
            _require_enabled()
            device = await asyncio.to_thread(_authorized_device, authorization)
            if device["package_name"] not in {PACKAGE, THERAPY_PACKAGE}:
                await websocket.close(code=4403)
                return
            ctx = dict(identity_id=str(device["identity_id"]),session_id=str(device["session_id"]),
                       device_binding=device["control_token_hash"],connection_id=connection_id)
        call = await voice._get_call_state(call_id)
        app_scope = "circle" if platform == "ios" else _device_scope(device)
        if not call or app_scope != call.get("app_scope", "circle") or call.get("callee_id") != ctx["identity_id"] or call.get("state") not in {"ringing","answered"} or (platform == "android" and call.get("call_type") == "video" and os.getenv("VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED") != "1"):
            await websocket.close(code=4404)
            return
        state = await voice._shared_state()
        await websocket.accept()
        initial = await asyncio.wait_for(websocket.receive_json(),timeout=5)
        if not isinstance(initial,dict) or set(initial) != {"type","resume_key"}:
            await websocket.close(code=4400)
            return
        proof = resume.binding(ctx["identity_id"],ctx["session_id"],connection_id,initial["resume_key"],device_binding=ctx["device_binding"],platform=platform)
        if not proof:
            await websocket.close(code=4403)
            return
        voice._native_resume_sockets[connection_id]=(ctx["identity_id"],call_id,websocket)

        def change(record,now,action,secret=None):
            return resume.transition(record,now,ctx["identity_id"],ctx["session_id"],
                connection_id,action,secret,device_binding=ctx["device_binding"],platform=platform)

        async def verified(action,secret=None):
            record=await state.get_call(call_id)
            import copy
            if not record or not change(copy.deepcopy(record),time.time(),action,secret):
                raise HTTPException(409,detail={"error":"call_resume_rejected"})
            if not await asyncio.to_thread(voice._resume_sessions_valid,record):
                raise HTTPException(403,detail={"error":"call_resume_rejected"})
            updated=await state.update_call(call_id,expected_state="answered",transform=lambda r,n:change(r,n,action,secret))
            if not updated:
                raise HTTPException(409,detail={"error":"call_resume_rejected"})
            return updated

        if initial["type"] == "call_answer" and call["state"] == "ringing":
            if not await asyncio.to_thread(current_binding,proof):
                raise HTTPException(403,detail={"error":"call_resume_rejected"})
            await voice.apply_call_action(call_id,ctx["identity_id"],"call_answer",
                                          transport=platform+"_resume",resume_binding=proof)
        elif initial["type"] == "call_resume" and call["state"] == "answered":
            updated=await verified("resume",initial["resume_key"])
            peer=resume.leg_for(updated,updated["caller_id"])
            await websocket.send_json({"type":"call_resumed","call_id":call_id,
                "peer_connected":bool(peer["connection_id"]),"lease_seconds":resume.LEASE_SECONDS})
            if peer["connection_id"]:
                await voice._send_call_event(updated, updated["caller_id"],{"type":"call_peer_resumed",
                    "call_id":call_id,"_resume_target_connection":peer["connection_id"]})
        else:
            raise HTTPException(409,detail={"error":"call_resume_rejected"})
        # Every subsequent message rechecks session/registration/block status.
        while True:
            message=await asyncio.wait_for(websocket.receive_json(),timeout=resume.LEASE_SECONDS)
            if not isinstance(message,dict) or "call_id" in message:
                await websocket.close(code=4400)
                return
            kind=message.get("type")
            record=await state.get_call(call_id)
            leg=resume.leg_for(record or {},ctx["identity_id"])
            if not record or record.get("state")!="answered" or resume.expired(record,time.time()) or not leg or leg["connection_id"]!=connection_id:
                raise HTTPException(409,detail={"error":"call_resume_rejected"})
            if not await asyncio.to_thread(voice._resume_sessions_valid,record):
                raise HTTPException(403,detail={"error":"call_resume_rejected"})
            if kind=="caller_check":
                import trust_voice_caller_check as checks
                await checks.handle(websocket,call_id,record.get("app_scope","circle"),ctx["identity_id"],ctx,message)
            elif kind=="call_resume_heartbeat":
                updated=await verified("heartbeat")
                peer=resume.leg_for(updated,updated["caller_id"])
                await websocket.send_json({"type":"call_resume_alive","call_id":call_id,
                    "peer_connected":bool(peer["connection_id"]),"lease_seconds":resume.LEASE_SECONDS})
            elif kind in {"webrtc_answer","webrtc_ice"}:
                await voice.relay_call_media(call_id,ctx["identity_id"],message,web_connection_id=connection_id)
            elif kind=="call_end":
                ended=await state.update_call(call_id,expected_state="answered",
                    transform=lambda r,n: r if change(__import__("copy").deepcopy(r),n,"heartbeat") else None,
                    changes={"state":"ended"},remove=True)
                if not ended:
                    raise HTTPException(409,detail={"error":"call_resume_rejected"})
                await asyncio.to_thread(voice._record_call_terminal,call_id,"ended","ended")
                for identity in (ended["caller_id"],ended["callee_id"]):
                    await voice._send_call_event(ended, identity,{"type":"call_ended","call_id":call_id,"reason":"ended"})
                return
            else:
                await websocket.close(code=4400)
                return
    except HTTPException as exc:
        try: await websocket.close(code=4401 if exc.status_code==401 else 4403 if exc.status_code==403 else 4409)
        except RuntimeError: pass
    except (asyncio.TimeoutError,WebSocketDisconnect,ValueError,RuntimeError):
        pass
    finally:
        voice._native_resume_sockets.pop(connection_id,None)
        if state is not None and ctx is not None:
            # A disconnect never terminates or extends the native leg; the
            # existing shared reaper enforces the lease. A stale socket is fenced.
            try:
                await state.update_call(call_id,expected_state="answered",
                    transform=lambda r,n:resume.transition(r,n,ctx["identity_id"],ctx["session_id"],
                        connection_id,"disconnect",device_binding=ctx["device_binding"],platform=platform))
            except Exception:
                log.warning("Native recovery disconnect reconciliation unavailable")

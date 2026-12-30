"""Transport for isolated Safety practice calls. No directory or school lookup.

Only the practice router may supply authenticated roles, accepted call IDs and
decrypted target devices. Helpers here have no access to standard call tables.
"""
import asyncio
import os
import re
import time
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import httpx

_SCHOOLS = ("ccs-school", "demo-school", "ptg-school", "schoolfront-school", "novus-school", "clg-school", "pstech-school",
            "vivacity-school", "edana-school", "ondatasuite-school", "mcci-school", "captech-school",
            "cpsi-school", "docunav-school", "resultant-school", "veracity-school", "learn-school",
            "otop-school", "midtown-school", "upd-school", "leveldata-school", "vizor-school")
_ROLES = ("principal", "admin", "guardian", "student")
_VOIP = {"voip-production": "api.push.apple.com",
         "voip-sandbox": "api.sandbox.push.apple.com"}


def _room(school: str, call_id: str) -> str:
    if school not in _SCHOOLS or str(UUID(str(call_id))) != str(call_id).lower():
        raise ValueError("invalid practice call")
    binding = f"{school}/{str(call_id).lower()}"
    return "safety-practice-" + sha256(binding.encode()).hexdigest()


def _media_ready() -> bool:
    from trust_voice_group_video import _configured, _livekit_url
    return bool(_configured() and _livekit_url().startswith("wss://"))


def ready(transport: str) -> bool:
    """Configuration presence only. A device check still requires a real call."""
    try:
        from trust_voice_native_calls import _token_cipher, configured
        if not _media_ready():
            return False
        _token_cipher()
        if transport == "fcm":
            project = os.getenv("VERIFYD_SAFETY_FCM_PROJECT_ID", "")
            credentials = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
            return bool(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", project)
                        and credentials and Path(credentials).is_file())
        return bool(transport in _VOIP and configured()
                    and Path(os.environ["VERIFYD_APNS_PRIVATE_KEY_FILE"]).is_file())
    except Exception:
        return False


def _send(url: str, headers: dict, payload: dict) -> bool:
    # APNs places the device token in the path. Sending via the transport
    # avoids httpx.Client's INFO request URL logging and redirect handling.
    req = httpx.Request("POST", url, headers=headers, json=payload,
                        extensions={"timeout": httpx.Timeout(3.0).as_dict()})
    with httpx.HTTPTransport(http2=True, retries=0) as transport:
        response = transport.handle_request(req)
        try:
            return response.is_success
        finally:
            response.close()


def push(transport: str, token: str, school: str, call_id: str, media: str,
         expires_at: int) -> bool:
    """Send one direct call invite. Success denotes provider acceptance only."""
    try:
        _room(school, call_id)
        if (media not in ("audio", "video") or type(expires_at) is not int
                or not 0 < expires_at - int(time.time()) <= 30 or not ready(transport)):
            return False
        data = {"type": "school_call", "school": school, "call_id": str(call_id).lower(),
                "media": media, "expires_at": str(expires_at)}
        if transport == "fcm":
            if not re.fullmatch(r"[A-Za-z0-9_:.-]{32,4096}", token):
                return False
            from trust_voice_android_calls import _access_token
            project = os.environ["VERIFYD_SAFETY_FCM_PROJECT_ID"]
            auth = _access_token()
            ttl = expires_at - int(time.time())
            if not auth or not 0 < ttl <= 30:
                return False
            return _send(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                         {"Authorization": "Bearer " + auth},
                         {"message": {"token": token, "data": data, "android": {
                             "priority": "HIGH", "ttl": f"{ttl}s",
                             "restricted_package_name": "com.verifyd.safety"}}})
        if transport not in _VOIP or not re.fullmatch(r"(?:[a-fA-F0-9]{2}){16,128}", token):
            return False
        from trust_voice_native_calls import _provider_token
        auth = _provider_token()
        if not auth or expires_at <= time.time():
            return False
        return _send(f"https://{_VOIP[transport]}/3/device/{token.lower()}",
                     {"authorization": "bearer " + auth, "apns-push-type": "voip",
                      "apns-topic": "com.verifyd.safety.voip",
                      "apns-priority": "10", "apns-expiration": "0"},
                     {"aps": {}, **data})
    except Exception:
        # Exceptions and provider payloads can include the target device token.
        return False


def connection(school: str, call_id: str, role: str, media: str,
               screen_share: bool = False) -> dict:
    """Issue a 30-second join grant restricted to the accepted practice call."""
    room = _room(school, call_id)
    if role not in _ROLES or media not in ("audio", "video") or type(screen_share) is not bool:
        raise ValueError("invalid practice participant")
    participant = sha256(f"{room}/{role}".encode()).hexdigest()
    sources = ["microphone"]
    if media == "video":
        sources.append("camera")
        if screen_share:
            sources.append("screen_share")
    permissions = {"can_publish": True, "can_publish_sources": sources,
                   "can_subscribe": True, "can_publish_data": False}
    try:
        from livekit import api
        from trust_voice_group_video import _livekit_key, _livekit_secret, _livekit_url
        if not _media_ready():
            raise RuntimeError
        grants = api.VideoGrants(room_join=True, room=room, **permissions)
        token = (api.AccessToken(_livekit_key(), _livekit_secret())
                 .with_identity(participant).with_grants(grants)
                 .with_ttl(timedelta(seconds=30)).to_jwt())
        result = {"server_url": _livekit_url(), "participant_token": token}
        if screen_share:
            result["permissions"] = permissions
        return result
    except Exception:
        raise RuntimeError("practice media unavailable") from None


async def _delete(room: str) -> None:
    from livekit import api
    from trust_voice_group_video import _livekit_api_url, _livekit_key, _livekit_secret
    async with api.LiveKitAPI(_livekit_api_url(), api_key=_livekit_key(),
                              api_secret=_livekit_secret()) as client:
        await client.room.delete_room(api.DeleteRoomRequest(room=room))


def close_room(school: str, call_id: str) -> None:
    """Best effort after state revocation. Run as a synchronous background task."""
    room = _room(school, call_id)

    async def cleanup():
        await asyncio.wait_for(_delete(room), timeout=3)

    try:
        if _media_ready():
            asyncio.run(cleanup())
    except Exception:
        # Cleanup failures must not roll back the local end/revoke transaction.
        pass

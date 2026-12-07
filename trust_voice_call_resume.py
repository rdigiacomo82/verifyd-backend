"""Opt-in web call recovery state; no credentials or call media in events."""
import hashlib
import hmac
import os
import re

HEARTBEAT_SECONDS = 5
LEASE_SECONDS = 20
KEY_RE = re.compile(r"^[0-9a-fA-F]{64}$")

def enabled():
    return os.getenv("VERIFYD_TRUST_VOICE_CALL_RESUME_ENABLED", "").lower() in {"1","true","yes","on"}

def native_enabled(platform="android"):
    flags = {'1','true','yes','on'}
    if platform not in {"android","ios"}:
        return False
    return (enabled() and os.getenv('VERIFYD_NATIVE_CALL_RESUME_ENABLED','').strip().lower() in flags
            and (platform == "android" or os.getenv('VERIFYD_IOS_NATIVE_CALL_RESUME_ENABLED','').strip().lower() in flags))

def binding(identity_id, session_id, connection_id, secret, *, device_binding=None, platform="android"):
    if not session_id or not connection_id or not isinstance(secret,str) or not KEY_RE.fullmatch(secret):
        return None
    result = {"identity_id": str(identity_id), "session_id": str(session_id),
              "connection_id": str(connection_id),
              "secret_hash": hashlib.sha256(secret.encode()).hexdigest()}
    if device_binding is not None:
        if not isinstance(device_binding,str) or not KEY_RE.fullmatch(device_binding):
            return None
        if platform not in {"android","ios"}:
            return None
        result[platform+"_device_binding"] = device_binding
    return result

def leg_for(call, identity_id):
    return next((leg for leg in call.get("resume_legs", []) if leg["identity_id"] == identity_id), None)

def expired(call, now):
    return bool(call.get("resume_legs")) and any(float(leg["deadline"]) <= now for leg in call["resume_legs"])

def transition(call, now, identity_id, session_id, connection_id, action, secret=None, *, device_binding=None, platform="android"):
    """Pure compare-and-update callback; Redis WATCH retries on competing writes."""
    if call.get("state") != "answered" or expired(call,now):
        return None
    leg = leg_for(call,identity_id)
    if not leg or leg["session_id"] != session_id:
        return None
    if device_binding is None:
        if leg.get("android_device_binding") or leg.get("ios_device_binding"):
            return None
    elif (platform not in {"android","ios"} or leg.get(platform+"_device_binding") != device_binding
          or not native_enabled(platform)):
        return None
    if action == "resume":
        candidate = binding(identity_id,session_id,connection_id,secret,device_binding=device_binding,platform=platform)
        if not candidate or not hmac.compare_digest(candidate["secret_hash"],leg["secret_hash"]):
            return None
        # A valid recovery secret can fence a dead or partitioned socket,
        # even if its process died before recording a disconnect.
        leg["connection_id"] = connection_id
    elif action in ("heartbeat","disconnect"):
        if leg["connection_id"] != connection_id:
            return None
        if action == "disconnect":
            leg["connection_id"] = ""
    else:
        return None
    if action != "disconnect" or device_binding is None:
        leg["deadline"] = now + LEASE_SECONDS
    return call

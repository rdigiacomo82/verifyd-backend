"""Opt-in web call recovery state; no credentials or call media in events."""
import hashlib
import hmac
import os
import re

HEARTBEAT_SECONDS = 5
LEASE_SECONDS = 20
KEY_RE = re.compile(r"^[0-9a-fA-F]{32,64}$")

def enabled():
    return os.getenv("VERIFYD_TRUST_VOICE_CALL_RESUME_ENABLED", "").lower() in {"1","true","yes","on"}

def binding(identity_id, session_id, connection_id, secret):
    if not session_id or not connection_id or not isinstance(secret,str) or not KEY_RE.fullmatch(secret):
        return None
    return {"identity_id": str(identity_id), "session_id": str(session_id),
            "connection_id": str(connection_id),
            "secret_hash": hashlib.sha256(secret.encode()).hexdigest()}

def leg_for(call, identity_id):
    return next((leg for leg in call.get("resume_legs", []) if leg["identity_id"] == identity_id), None)

def expired(call, now):
    return bool(call.get("resume_legs")) and any(float(leg["deadline"]) <= now for leg in call["resume_legs"])

def transition(call, now, identity_id, session_id, connection_id, action, secret=None):
    """Pure compare-and-update callback; Redis WATCH retries on competing writes."""
    if call.get("state") != "answered" or expired(call,now):
        return None
    leg = leg_for(call,identity_id)
    if not leg or leg["session_id"] != session_id:
        return None
    if action == "resume":
        candidate = binding(identity_id,session_id,connection_id,secret)
        if not candidate or not hmac.compare_digest(candidate["secret_hash"],leg["secret_hash"]):
            return None
        # Only a disconnected leg may transfer ownership. Allow same owner
        # to repeat a resume acknowledgement after a lost response.
        if leg["connection_id"] not in ("",connection_id):
            return None
        leg["connection_id"] = connection_id
    elif action in ("heartbeat","disconnect"):
        if leg["connection_id"] != connection_id:
            return None
        if action == "disconnect":
            leg["connection_id"] = ""
    else:
        return None
    leg["deadline"] = now + LEASE_SECONDS
    return call

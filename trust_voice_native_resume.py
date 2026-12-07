"""Draft native resume proof/lease primitive, not connected to live routes.

All identity/session/device/connection arguments MUST be server-derived
from authenticated registered-device context. The call store must execute
transitions atomically, and routes must recheck revocation and blocks before
using a successful transition. No native recovery is enabled by this module.
"""
import copy
import hashlib
import hmac
import math
import re
import time

LEASE_SECONDS = 20
HEARTBEAT_SECONDS = 5
KEY_RE = re.compile(r"[0-9a-f]{64}")
TRANSPORTS = {"android_native", "ios_native"}

def _digest(secret):
    if not isinstance(secret, str) or not KEY_RE.fullmatch(secret):
        return None
    return hashlib.sha256(secret.encode("ascii")).hexdigest()

def _valid_context(ctx):
    return (isinstance(ctx, dict) and ctx.get("transport") in TRANSPORTS
            and all(isinstance(ctx.get(k), str) and ctx[k]
                    for k in ("identity_id", "session_id", "device_binding", "connection_id")))

def bind(ctx, secret, now):
    proof = _digest(secret)
    if not _valid_context(ctx) or not proof or not math.isfinite(now):
        return None
    return {k: ctx[k] for k in ("identity_id", "session_id", "device_binding",
                                 "transport", "connection_id")} | {
        "secret_hash": proof, "deadline": now + LEASE_SECONDS}

def transition(call, ctx, action, now, secret=None, *, authorization_current=False):
    """Return a fresh call record or None; never mutate input or resurrect calls.

    authorization_current is a required result of an external authoritative
    revocation, enrollment and block check. A stale close may never detach
    the new owner. An already disconnected lease is never extended by close.
    """
    if (not authorization_current or not _valid_context(ctx)
            or call.get("state") != "answered" or not math.isfinite(now)):
        return None
    legs = call.get("native_resume_legs") or []
    if not legs or any(leg["deadline"] <= now for leg in legs):
        return None
    result = copy.deepcopy(call)
    leg = next((x for x in result["native_resume_legs"]
                if x["identity_id"] == ctx["identity_id"]), None)
    if not leg or any(leg[k] != ctx[k] for k in ("session_id", "device_binding", "transport")):
        return None
    if action == "resume":
        digest = _digest(secret)
        if not digest or not hmac.compare_digest(digest, leg["secret_hash"]):
            return None
        leg["connection_id"] = ctx["connection_id"]
        leg["deadline"] = now + LEASE_SECONDS
    elif action == "heartbeat":
        if leg["connection_id"] != ctx["connection_id"]:
            return None
        leg["deadline"] = now + LEASE_SECONDS
    elif action == "disconnect":
        if leg["connection_id"] != ctx["connection_id"]:
            return None
        leg["connection_id"] = ""
        # A close is not a heartbeat; preserve the original lease deadline.
    else:
        return None
    return result

def _ownership(call):
    """Immutable authorization scope; a CAS retry may change sockets, never participants."""
    return (call.get("call_id"), call.get("caller_id"), call.get("callee_id"),
            tuple((leg["identity_id"], leg["session_id"], leg["device_binding"],
                   leg["transport"], leg["secret_hash"])
                  for leg in call.get("native_resume_legs", [])))


async def atomic_transition(store, call_id, ctx, action, authorize, secret=None):
    """Draft integration adapter using the existing shared-state WATCH transaction.

    The caller MUST supply a server-authenticated ctx and an authoritative async
    authorize(call) that checks all participants, their device/session revocations
    and current blocks. No endpoint is wired to this adapter yet. Authorization
    and Redis are separate systems: revocation may race a successful Redis commit,
    so future transport handlers must also fence media and recheck on heartbeat.
    """
    current = await store.get_call(call_id)
    if not current or current.get("call_id") != call_id:
        return None
    if transition(current, ctx, action, time.time(), secret,
                  authorization_current=True) is None:
        return None
    # Prove the current caller's ownership before checking peer authorization.
    if not await authorize(copy.deepcopy(current)):
        return None
    scope = _ownership(current)

    def change(record, now):
        if _ownership(record) != scope:
            return None
        return transition(record, ctx, action, now, secret,
                          authorization_current=True)

    return await store.update_call(call_id, expected_state="answered", transform=change)

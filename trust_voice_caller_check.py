"""One explicit passkey check per answered direct call. No login or audio access."""

import asyncio
import json
import os
import re
import secrets
import time

import trust_voice_call_resume as resume


def enabled(scope):
    return (
        scope in ("circle", "therapy")
        and os.getenv("VERIFYD_CALLER_CHECK_" + scope.upper(), "0") == "1"
        and os.getenv("VERIFYD_PASSKEYS_ENABLED", "1").lower()
        in {"1", "true", "on", "yes"}
    )


def endpoint(meta):
    if meta and meta.get("session_id") and meta.get("connection_id"):
        return [str(meta["session_id"]), str(meta["connection_id"])]


def bound(call, now):
    if (
        not call
        or call.get("state") != "answered"
        or not enabled(call.get("app_scope"))
    ):
        return False
    if (
        not call.get("check_from")
        or not call.get("check_to")
        or call["caller_id"] == call["callee_id"]
    ):
        return False
    if call.get("resume_legs"):
        if resume.expired(call, now):
            return False
        for who, key in (("caller_id", "check_from"), ("callee_id", "check_to")):
            if endpoint(resume.leg_for(call, call[who])) != call[key]:
                return False
    if (
        call.get("android_media_owner")
        and call["android_media_owner"] != call["check_to"][1]
    ):
        return False
    return True


def transition(c, now, original, action, item):
    if not bound(c, now) or any(
        c.get(k) != original.get(k)
        for k in (
            "caller_id",
            "callee_id",
            "check_from",
            "check_to",
            "call_id",
            "app_scope",
            "created_at",
        )
    ):
        return None
    old = c.get("caller_check")
    if action == "request":
        if old or now >= item["until"]:
            return None
        c["caller_check"] = item
    else:
        if (
            not old
            or old["id"] != item["id"]
            or old["status"]
            != ("checking" if action in ("confirmed", "failed") else "pending")
        ):
            return None
        if now >= old["until"]:
            return None
        c["caller_check"] = {**old, "status": action}
        if action != "checking":
            c["caller_check"].pop("challenge", None)
    return c


def authorize(c):
    import trust_voice_signaling as v
    import trust_voice_access as access

    if c.get("resume_legs") and not v._resume_sessions_valid(c):
        raise ValueError()
    caller, callee = v._authorized_call_contacts(c)
    for owner, key in ((caller, "check_from"), (callee, "check_to")):
        row = v._persistent_session_row(c[key][0])
        if (
            not row
            or row.get("revoked_at")
            or str(row["identity_id"]) != str(owner["id"])
            or not access._eligible(owner)
        ):
            raise ValueError()
    return caller, callee


def keys(c):
    from database import get_db
    import trust_voice_access as access

    access._schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT credential_id FROM verifyd_access_keys WHERE identity_id=%s
            AND revoked_at IS NULL AND created_at < to_timestamp(%s) ORDER BY last_used_at DESC NULLS LAST LIMIT 16""",
            (c["caller_id"], c["created_at"]),
        )
        return [r["credential_id"] for r in cur.fetchall()]


def verify(c, item, proof):
    import webauthn
    from webauthn.helpers import (
        parse_authentication_credential_json,
        bytes_to_base64url,
    )
    import trust_voice_access as access
    from database import get_db

    credential = parse_authentication_credential_json(proof)
    access._check_context(credential)
    if bytes_to_base64url(credential.raw_id) != credential.id:
        raise ValueError()
    origins = list(access.ORIGINS)
    android = os.getenv(
        "VERIFYD_CALLER_CHECK_" + c["app_scope"].upper() + "_ANDROID_ORIGIN", ""
    )
    if re.fullmatch(r"android:apk-key-hash:[a-zA-Z0-9_-]{43}", android):
        origins.append(android)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """SELECT * FROM verifyd_access_keys WHERE identity_id=%s AND credential_id=%s
            AND revoked_at IS NULL AND created_at < to_timestamp(%s) FOR UPDATE""",
            (c["caller_id"], credential.id, c["created_at"]),
        )
        key = cur.fetchone()
        if not key:
            raise ValueError()
        cur.execute(
            "SELECT * FROM verifyd_identities WHERE id=%s FOR SHARE", (c["caller_id"],)
        )
        owner = cur.fetchone()
        user = credential.response.user_handle
        if (
            not access._eligible(owner)
            or access._user(owner) != key["user_handle"]
            or (user and user.hex() != key["user_handle"])
        ):
            raise ValueError()
        result = webauthn.verify_authentication_response(
            credential=credential,
            expected_origin=origins,
            expected_challenge=webauthn.base64url_to_bytes(item["challenge"]),
            expected_rp_id=access.RP,
            credential_public_key=bytes(key["public_key"]),
            credential_current_sign_count=key["sign_count"],
            require_user_verification=True,
        )
        if not result.user_verified or result.credential_id != credential.raw_id:
            raise ValueError()
        cur.execute(
            "UPDATE verifyd_access_keys SET sign_count=%s,last_used_at=now() WHERE credential_id=%s",
            (result.new_sign_count, credential.id),
        )


_LIMIT = """
for _,k in ipairs(KEYS) do
 if redis.call('exists',k..':cool')==1 or tonumber(redis.call('get',k) or 0)>=3 then return 0 end
end
for _,k in ipairs(KEYS) do
 redis.call('set',k..':cool',1,'EX',30)
 if redis.call('incr',k)==1 then redis.call('expire',k,600) end
end
return 1
"""


async def handle(ws, cid, scope, uid, meta, msg):
    import trust_voice_signaling as v

    try:
        if (
            not enabled(scope)
            or not isinstance(cid, str)
            or not re.fullmatch("tvcall_[0-9a-f]{32}", cid)
        ):
            raise ValueError()
        state = await v._shared_state()
        c = await state.get_call(cid)
        if not bound(c, time.time()) or c["app_scope"] != scope:
            raise ValueError()
        action = msg.get("action")
        recipient = action in ("request", "cancel")
        if (
            str(c["callee_id" if recipient else "caller_id"]) != str(uid)
            or endpoint(meta) != c["check_to" if recipient else "check_from"]
        ):
            raise ValueError()

        async def change(op, item):
            updated = await state.update_call(
                cid,
                expected_state="answered",
                transform=lambda record, now: transition(record, now, c, op, item),
            )
            if not updated:
                raise ValueError()
            return updated

        async def send(to_caller, status, **extra):
            await v._send_call_event(
                c,
                c["caller_id" if to_caller else "callee_id"],
                {
                    "type": "caller_check",
                    "status": status,
                    "call_id": cid,
                    "id": item["id"],
                    "_resume_target_connection": c[
                        "check_from" if to_caller else "check_to"
                    ][1],
                    **extra,
                },
            )

        if action == "request":
            if c.get("caller_check"):
                raise ValueError()
            if not await state._redis.eval(
                _LIMIT,
                2,
                *["verifyd:cc:v1:" + str(c[x]) for x in ("caller_id", "callee_id")]
            ):
                raise ValueError()
            caller, callee = await asyncio.to_thread(authorize, c)
            ids = await asyncio.to_thread(keys, c)
            if not ids:
                raise ValueError()
            item = {
                "challenge": secrets.token_urlsafe(32),
                "id": secrets.token_urlsafe(24),
                "status": "pending",
                "until": time.time() + 90,
            }
            await change("request", item)
            await send(False, "pending", peer=caller["handle"])
            await send(
                True,
                "prompt",
                peer=callee["handle"],
                options={
                    "rpId": "vfvid.com",
                    "challenge": item["challenge"],
                    "allowCredentials": [{"type": "public-key", "id": x} for x in ids],
                    "timeout": 90000,
                    "userVerification": "required",
                },
            )
            return
        item = c.get("caller_check")
        if not item or msg.get("id") != item["id"] or item["status"] != "pending":
            raise ValueError()
        if action in ("cancel", "decline"):
            status = "cancelled" if recipient else "declined"
            await change(status, item)
        elif action == "approve":
            if len(json.dumps(msg)) > 65536:
                raise ValueError()
            await change("checking", item)
            status = "failed"
            try:
                await asyncio.to_thread(authorize, c)
                await asyncio.to_thread(verify, c, item, msg.get("proof"))
                await asyncio.to_thread(authorize, c)
                status = "confirmed"
            except Exception:
                pass
            await change(status, item)
        else:
            raise ValueError()
        await send(False, status)
        await send(True, status)
    except Exception:
        # Never propagate verifier failures into the media channel or log credential data.
        await v._send(
            ws,
            {
                "type": "caller_check",
                "call_id": cid if isinstance(cid, str) and len(cid) < 80 else "",
                "status": "unavailable",
            },
        )

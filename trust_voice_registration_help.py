"""Temporary sign-in assistance for installed clients without a signup button.

Set VERIFYD_REGISTRATION_HELP_ENABLED=0 to retire the email without changing
the login endpoint. No sessions, verification codes or accounts are issued.
"""
import hashlib
import hmac
import logging
import os
from functools import lru_cache

from starlette.background import BackgroundTask
from starlette.responses import JSONResponse

import emailer
from database import get_db, get_email_typo_suggestion

log = logging.getLogger("verifyd.registration_help")
REGISTER_URL = "https://vfvid.com/handle?register=1"
REVIEW_MAILBOXES = {
    "principal@vfvid.com", "appreview@vfvid.com", "slpdemo@vfvid.com", "safetyreview@vfvid.com",
}


def missing_identity_response(email: str, client_host: str) -> JSONResponse:
    # Same response for every missing identity, including protected addresses,
    # suppressed requests and delivery failures. Do not claim an email was sent.
    return JSONResponse(
        status_code=404,
        headers={"Cache-Control": "no-store"},
        content={"detail": {
            "error": "identity_not_found",
            "message": "Check your email address. New to VeriFYD? Look for setup instructions "
                       "in your inbox or visit " + REGISTER_URL + ".",
            "registration_url": REGISTER_URL,
        }},
        background=BackgroundTask(_send_if_eligible, email, client_host),
    )


def _eligible_address(email: str) -> bool:
    # Called only after the normal shared sign-in validation and normalization.
    local, _, domain = email.partition("@")
    if not local.split("+", 1)[0] or len(local) > 64 or local.startswith(".") or local.endswith(".") or ".." in local:
        return False
    if any(not part or len(part) > 63 or part.startswith("-") or part.endswith("-")
           for part in domain.split(".")):
        return False
    if get_email_typo_suggestion(email) or local.split("+", 1)[0] + "@" + domain in REVIEW_MAILBOXES:
        return False
    return domain not in {"example.com", "example.net", "example.org"} and not domain.endswith(
        (".invalid", ".test", ".localhost", ".example")
    )


def _protected(email: str) -> bool:
    # Login looks up only active identities. Recheck all states, including a
    # concurrent signup and the standalone Handle registry's opaque owner key.
    owner = "handle-only:" + hashlib.sha256(email.encode()).hexdigest()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SET LOCAL statement_timeout = '2s'")
        cur.execute("""SELECT 1 FROM verifyd_identities WHERE email_lower IN (%s, %s)
                       UNION ALL
                       SELECT 1 FROM email_otp WHERE email_lower=%s
                         AND expires_at::timestamptz > NOW() LIMIT 1""", (email, owner, email))
        if cur.fetchone():
            return True
        # These tables are provisioned lazily. Include staged and revoked
        # student records, even before they have an ordinary identity.
        cur.execute("""SELECT
            to_regclass('public.verifyd_safety_managed_student_contacts') AS contacts,
            to_regclass('public.verifyd_safety_student_email_bindings') AS bindings""")
        tables = cur.fetchone()
        if tables["contacts"]:
            cur.execute("""SELECT 1 FROM public.verifyd_safety_managed_student_contacts
                           WHERE lower(trim(student_email))=%s LIMIT 1""", (email,))
            if cur.fetchone():
                return True
        if tables["bindings"]:
            cur.execute("""SELECT 1 FROM public.verifyd_safety_student_email_bindings
                           WHERE email_lower=%s LIMIT 1""", (email,))
            if cur.fetchone():
                return True
    return False


@lru_cache(maxsize=1)
def _limiter():
    from redis import Redis
    return Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=1,
                          socket_timeout=1, max_connections=8)


# Check and claim all limits atomically across workers. Rejected attempts do
# not consume a quota or extend its expiry. Never touch OTP or call-state keys.
_RESERVE = """
for i, key in ipairs(KEYS) do
    if tonumber(redis.call('GET', key) or '0') >= tonumber(ARGV[2*i-1]) then
        return 0
    end
end
for i, key in ipairs(KEYS) do
    if redis.call('INCR', key) == 1 then
        redis.call('EXPIRE', key, ARGV[2*i])
    end
end
return 1
"""


def _reserve(email: str, client_host: str) -> bool:
    secret = os.environ["VERIFYD_TRUST_VOICE_SESSION_SECRET"].encode()

    def digest(value):
        return hmac.new(secret, ("registration-help:" + value).encode(), hashlib.sha256).hexdigest()

    # Collapse aliases for throttling only. Deliver to the exact requested mailbox.
    local, domain = email.split("@")
    local = local.split("+", 1)[0]
    if domain in ("gmail.com", "googlemail.com"):
        local, domain = local.replace(".", ""), "gmail.com"
    mailbox = digest(local + "@" + domain)
    prefix = "verifyd:{registration-help-v1}:"
    keys = [prefix + "gap:" + mailbox, prefix + "day:" + mailbox,
            prefix + "source:" + digest(client_host), prefix + "total"]
    return bool(_limiter().eval(_RESERVE, len(keys), *keys,
                                1, 1800, 2, 86400, 12, 3600, 60, 86400))


def _message(email: str) -> dict:
    intro = ("Someone requested a sign-in code using this email address. "
             "If that was you and you're new to VeriFYD, create your free account first.")
    steps = ("Use this same email address and follow the verification steps on the registration page. "
             "Then return to your app, choose Sign In and request a new code. "
             "This email does not contain a sign-in code.")
    school = ("For school access, follow your school's invitation or ask your school for help. "
              "If you are under 13, ask a parent or guardian for help instead of registering. Registration does not grant school access.")
    footer = "If you didn't request this, ignore this email. No account was created by this request."
    action = "Create my VeriFYD account"
    return {
        "from": f"{emailer.FROM_NAME} <{emailer.FROM_ADDRESS}>",
        "to": [email],
        "subject": "How to create your VeriFYD account",
        "text": "\n\n".join([intro, action + "\n" + REGISTER_URL, steps, school, footer]),
        "html": f"""<div style="font:16px/1.55 Arial,sans-serif;color:#17233b;max-width:540px;margin:auto;padding:20px">
            <h2>Welcome to VeriFYD</h2><p>{intro}</p>
            <p><a href="{REGISTER_URL}" style="display:inline-block;background:#075985;color:white;
                font-weight:bold;padding:14px 20px;border-radius:8px;text-decoration:none">{action}</a></p>
            <p>{steps}</p><p>{school}</p><p>{footer}</p></div>""",
    }


def _send_if_eligible(email: str, client_host: str) -> None:
    try:
        if os.getenv("VERIFYD_REGISTRATION_HELP_ENABLED", "1").strip().lower() not in {"1", "true", "on", "yes"}:
            return
        if os.getenv("VERIFYD_TRUST_VOICE_ENABLED", "").strip().lower() not in {"1", "true", "on", "yes"}:
            return
        if not client_host or not _eligible_address(email):
            return
        if not _reserve(email, client_host) or _protected(email):
            return
        if emailer._send(_message(email)):
            log.info("Registration guidance accepted by email provider")
        else:
            log.warning("Registration guidance was not accepted by email provider")
    except Exception as exc:
        # Fail closed, never fall back to unthrottled mail or expose request data.
        log.warning("Registration guidance skipped (%s)", type(exc).__name__)

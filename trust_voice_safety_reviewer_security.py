"""Safety reviewer security primitives. Not registered as a live endpoint.
Separate opaque credentials; never accepted as Trust Voice bearer tokens.
"""
import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone

ROLES = {
    "safetyreview@vfvid.com": "principal",
    "safetyguardian@vfvid.com": "guardian",
    "safetystudent@vfvid.com": "student",
}
DEMO_SCHOOL_ID = "sschool_apple_review_v1"
ITERATIONS = 600_000
SESSION_TTL = timedelta(hours=8)

def password_hash(password):
    if not isinstance(password, str) or not 16 <= len(password) <= 256:
        raise ValueError("Password must contain 16–256 characters")
    salt = secrets.token_bytes(32)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"

def verify_password(password, spec):
    try:
        if not isinstance(password, str) or not 16 <= len(password) <= 256:
            return False
        algorithm, rounds, salt, digest = spec.split("$")
        if algorithm != "pbkdf2_sha256" or rounds != str(ITERATIONS):
            return False
        salt, digest = bytes.fromhex(salt), bytes.fromhex(digest)
        if len(salt) != 32 or len(digest) != 32:
            return False
        return hmac.compare_digest(hashlib.pbkdf2_hmac(
            "sha256", password.encode(), salt, ITERATIONS), digest)
    except (ValueError, TypeError, AttributeError):
        return False

def new_session(now=None):
    now = now or datetime.now(timezone.utc)
    token = "safetyreview_" + secrets.token_urlsafe(32)
    return token, session_digest(token), now + SESSION_TTL

def session_digest(token):
    if not isinstance(token, str) or not re.fullmatch(r"safetyreview_[A-Za-z0-9_-]{43}", token):
        raise ValueError("Invalid reviewer token")
    return hashlib.sha256(token.encode("ascii")).hexdigest()

def permits(email, role, school_id, memberships, *, revoked, expires_at, now=None):
    """Require current membership in exactly the one synthetic school.
    Caller must load memberships and revocation state from trusted storage.
    """
    now = now or datetime.now(timezone.utc)
    return (
        not revoked
        and expires_at > now
        and ROLES.get(email) == role
        and role in ROLES.values()
        and school_id == DEMO_SCHOOL_ID
        and list(memberships) == [(DEMO_SCHOOL_ID, role)]
    )

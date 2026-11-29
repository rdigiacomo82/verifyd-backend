from datetime import datetime, timedelta, timezone

import pytest

from trust_voice_safety_reviewer_security import (
    DEMO_SCHOOL_ID, ROLES, password_hash, verify_password,
    new_session, session_digest, permits,
)

def test_password():
    password = "synthetic-test-password-only"
    first = password_hash(password)
    second = password_hash(password)
    assert first != second
    assert verify_password(password, first)
    assert not verify_password("incorrect-test-password", first)
    assert not verify_password(password, "malformed")
    assert not verify_password(password, first.replace("600000", "1"))

def test_session():
    now = datetime.now(timezone.utc)
    token, digest, expiry = new_session(now)
    assert token.startswith("safetyreview_")
    assert digest == session_digest(token)
    assert digest != token
    assert expiry == now + timedelta(hours=8)
    with pytest.raises(ValueError):
        session_digest("ordinary.voice.token")

@pytest.mark.parametrize("email,role", list(ROLES.items()))
def test_scope(email, role):
    now = datetime.now(timezone.utc)
    valid = dict(revoked=False, expires_at=now + timedelta(hours=1), now=now)
    membership = [(DEMO_SCHOOL_ID, role)]
    assert permits(email, role, DEMO_SCHOOL_ID, membership, **valid)
    assert not permits(email, role, "other-school", membership, **valid)
    assert not permits(email, role, DEMO_SCHOOL_ID, membership + [("other-school",role)], **valid)
    assert not permits(email, "operator", DEMO_SCHOOL_ID, membership, **valid)
    assert not permits(email, role, DEMO_SCHOOL_ID, membership, **{**valid, "revoked":True})
    assert not permits(email, role, DEMO_SCHOOL_ID, membership, **{**valid, "expires_at":now})
    assert not permits("unrelated@example.invalid", role, DEMO_SCHOOL_ID, membership, **valid)

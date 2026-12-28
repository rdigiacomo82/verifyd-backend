"""Run the real Trust Voice router and DB migrations in disposable CI only.
Two fictional accounts sign in via the real OTP challenge/verification routes.
The email transport is replaced with a private in-process test sink.
No external service calls, no production credentials, no manual token minting.
"""
import os
import secrets
from urllib.parse import urlparse
from unittest.mock import patch

# Strict isolation checks before importing anything that can open a database.
assert os.environ.get("VERIFYD_VIDEO_SESSION_TEST_PG") == "1"
dsn = urlparse(os.environ["DATABASE_URL"])
assert (dsn.hostname, dsn.port, dsn.path, dsn.username) == (
    "127.0.0.1", 5432, "/video_binding_ci", "video_binding_ci"
)
assert dsn.scheme == "postgresql" and not dsn.query
assert dsn.password == os.environ["VIDEO_BINDING_CI_PASSWORD"]
os.environ["VERIFYD_TRUST_VOICE_SESSION_SECRET"] = secrets.token_hex(32)
os.environ["VERIFYD_TRUST_VOICE_SIGNALING_ENABLED"] = "1"
os.environ["VERIFYD_TRUST_VOICE_ENABLED"] = "1"
os.environ["VERIFYD_TRUST_VOICE_SHARED_STATE_ENABLED"] = "0"
os.environ["VERIFYD_WEB_PUSH_ENABLED"] = "0"

from fastapi import FastAPI
from fastapi.testclient import TestClient
from database import get_db, init_db
from trust_voice_identity import _ensure_identity_schema
import trust_voice_signaling as signaling

ORG = "video-org@example.invalid"
PERSONAL = "video-personal@example.invalid"

init_db()
_ensure_identity_schema()
signaling.ensure_persistent_session_schema()
now = signaling._now_iso()
with get_db() as conn:
    cur = conn.cursor()
    cur.execute("SELECT count(*) AS n FROM verifyd_identities")
    assert cur.fetchone()["n"] == 0, "Refusing nonempty fixture database"
    for ident, email, handle, organization in [
        ("video-ci-org", ORG, "video-ci-org", True),
        ("video-ci-personal", PERSONAL, "video-ci-personal", False),
    ]:
        cur.execute("""INSERT INTO verifyd_identities
            (id,email_lower,handle,handle_lower,display_name,status,email_verified,
             organization_verified,can_receive_calls,created_at,updated_at)
            VALUES (%s,%s,%s,%s,%s,'active',TRUE,%s,TRUE,%s,%s)""",
            (ident,email,handle,handle,handle,organization,now,now))

app = FastAPI()
# Mount the actual full router, not a test copy or AST extraction.
app.include_router(signaling.router)
mailbox = {}
def capture_only(address, code):
    assert address in {ORG, PERSONAL}
    mailbox[address] = code
    return True

def auth(token):
    return {"Authorization":"Bearer " + token}

with TestClient(app) as client, patch.object(signaling,"send_otp_email",capture_only):
    def signin(email):
        issued = client.post("/trust-voice/session/request-code",json={"email":email})
        assert issued.status_code == 200, "Fictional OTP request failed"
        code = mailbox.pop(email)
        wrong = "0"*len(code) if code != "0"*len(code) else "1"*len(code)
        failed = client.post("/trust-voice/session/verify",json={"email":email,"code":wrong})
        assert failed.status_code == 400, "Wrong OTP accepted"
        verified = client.post("/trust-voice/session/verify",json={"email":email,"code":code})
        assert verified.status_code == 200, "Fictional OTP verification failed"
        data = verified.json()
        assert data["ok"] and data["persistent"] and data["token"]
        again = client.post("/trust-voice/session/verify",json={"email":email,"code":code})
        assert again.status_code == 400, "Used OTP replay accepted"
        return data["token"], data["identity"]
    def binding(token,email):
        r=client.post("/trust-voice/session/verify-email",headers=auth(token),json={"email":email})
        assert r.status_code == 200, "Unexpected email-binding status"
        assert r.headers["cache-control"] == "private, no-store"
        assert ORG not in r.text and PERSONAL not in r.text, "Stored email disclosed"
        return r.json()
    org_token, org_identity=signin(ORG)
    person_token, person_identity=signin(PERSONAL)
    assert org_identity["verification"]["organization_verified"] is True
    assert person_identity["verification"]["organization_verified"] is False
    # Compare actual server-issued sessions, not fixture-signed tokens.
    assert binding(org_token, ORG)=={"ok":True,"email_matches":True,"identity":org_identity}
    assert binding(person_token, PERSONAL)=={"ok":True,"email_matches":True,"identity":person_identity}
    assert binding(org_token, PERSONAL)=={"ok":True,"email_matches":False}
    assert binding(person_token, ORG)=={"ok":True,"email_matches":False}
    for token,identity in [(org_token,org_identity),(person_token,person_identity)]:
        assert client.get("/trust-voice/session/me",headers=auth(token)).json()=={"ok":True,"identity":identity}
    result=client.post("/trust-voice/session/revoke",headers=auth(org_token))
    assert result.status_code==200 and result.json()["revoked"] is True
    assert client.post("/trust-voice/session/verify-email",headers=auth(org_token),json={"email":ORG}).status_code==401
    assert client.get("/trust-voice/session/me",headers=auth(org_token)).status_code==401
    assert binding(person_token,PERSONAL)["email_matches"] is True, "Other session disrupted"
    result=client.post("/trust-voice/session/revoke",headers=auth(person_token))
    assert result.status_code==200 and result.json()["revoked"] is True
    assert client.post("/trust-voice/session/verify-email",headers=auth(person_token),json={"email":PERSONAL}).status_code==401
    assert not mailbox
with get_db() as conn:
    cur=conn.cursor()
    cur.execute("SELECT count(*) AS n FROM verifyd_voice_sessions WHERE revoked_at IS NULL")
    assert cur.fetchone()["n"]==0
    cur.execute("SELECT count(*) AS n FROM email_otp")
    assert cur.fetchone()["n"]==0

print("PASS: full router, two fictional OTP sign-ins, wrong-code and replay rejection, same-account match, cross-account mismatch, ordinary GET compatibility, independent revocation, no active sessions or pending codes. Test email transport only.")

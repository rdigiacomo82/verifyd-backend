"""Offline integration of the passkey endpoints with synthetic WebAuthn responses.

Uses a disposable in-memory database and fake mail delivery. No network, user
account, persistent secret or database configuration required.
"""
import base64
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sqlite3
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

try:
    import cbor2
    import webauthn
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
except ImportError:
    webauthn = None


ORIGIN = "https://vfvid.com"
ROOT = Path(__file__).resolve().parents[1]


def b64(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


class _Cursor:
    """Translate PostgreSQL placeholders and time expressions for SQLite."""
    def __init__(self, conn):
        self.cur = conn.cursor()

    def execute(self, sql, args=()):
        if "pg_advisory_xact_lock" in sql:
            return
        for pg, local in [
            ("now()-interval '60 seconds'", "(unixepoch()-60)"),
            ("now()-interval '10 minutes'", "(unixepoch()-600)"),
            ("now()+interval '3 minutes'", "(unixepoch()+180)"),
            ("now()", "(unixepoch())"), ("FOR SHARE OF i,s", ""),
            ("FOR SHARE", ""), ("FOR UPDATE", ""), ("%s", "?"),
        ]:
            sql = sql.replace(pg, local)
        self.cur.execute(sql, args)

    def fetchone(self):
        row = self.cur.fetchone()
        return dict(row) if row else None

    def fetchall(self):
        return [dict(row) for row in self.cur.fetchall()]


class _Local:
    def __init__(self):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

    @contextmanager
    def get_db(self):
        with self.conn:
            yield self

    def cursor(self):
        return _Cursor(self.conn)

    def close(self):
        self.conn.close()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(webauthn, "requires the WebAuthn package")
class AccessTest(unittest.TestCase):
    def setUp(self):
        self.local = _Local()
        self.addCleanup(self.local.close)
        self.credential = secrets.token_bytes(24)
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.mails = []
        self.tokens = {"a": ("one", "first"), "b": ("two", "second"),
                       "another": ("one", "other")}
        self.sql("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,handle TEXT,
            handle_lower TEXT,status TEXT,email_lower TEXT,email_verified BOOLEAN)""")
        self.sql("""INSERT INTO verifyd_identities VALUES
            ('one','TestOne','testone','active','one@example.test',TRUE),
            ('two','TestTwo','testtwo','active','two@example.test',TRUE)""")
        self.sql("""CREATE TABLE verifyd_voice_sessions(session_id TEXT PRIMARY KEY,
            identity_id TEXT,created_at TEXT,last_seen_at TEXT,revoked_at TEXT,revoked_reason TEXT)""")
        for key, sid in self.tokens.values():
            self.sql("INSERT INTO verifyd_voice_sessions(session_id,identity_id) VALUES(%s,%s)", sid, key)

        def verify(raw):
            pair = self.tokens.get(raw)
            if pair is None:
                raise HTTPException(401)
            return {"purpose": "trust_voice_session", "identity_id": pair[0], "session_id": pair[1]}

        def send(address, code):
            self.mails.append((address, code))
            return True

        voice = SimpleNamespace(
            _require_enabled=lambda: None, _secret=lambda: b"fixture",
            _token_from_authorization=lambda v: (v or "").removeprefix("Bearer "),
            _verify_token=verify,
            _identity_by_id=lambda key: self.sql("SELECT * FROM verifyd_identities WHERE id=%s", key),
            _public_identity=lambda owner: {"identity_id": owner["id"]},
            ensure_persistent_session_schema=lambda: None,
            _now_iso=lambda: "now", _sign=lambda payload: payload["session_id"],
        )
        modules = {
            "database": SimpleNamespace(get_db=self.local.get_db, is_valid_email=lambda e: "@" in e),
            "emailer": SimpleNamespace(send_otp_email=send),
            "legacy_security": _load("legacy_security"),
            "trust_voice_signaling": voice,
        }
        with patch.dict(sys.modules, modules):
            self.api = _load("trust_voice_access")
        app = FastAPI()
        app.include_router(self.api.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def sql(self, query, *args):
        with self.local.get_db() as db:
            cur = db.cursor()
            cur.execute(query, args)
            if query.startswith("SELECT"):
                return cur.fetchone()

    def post(self, path, app="circle", token="a", status=200, origin=ORIGIN, **extra):
        headers = {"Origin": origin}
        if token:
            headers["Authorization"] = "Bearer " + token
        r = self.client.post("/trust-voice/access/" + path, json={"app": app, **extra}, headers=headers)
        self.assertEqual(r.status_code, status, path + ": " + str(r.status_code))
        if status == 200:
            self.assertIn("no-store", r.headers["cache-control"])
        return r.json()

    def make_response(self, options, create=False, flags=5, counter=1, origin=ORIGIN, cross=False):
        data = json.dumps({"type": "webauthn.create" if create else "webauthn.get",
                           "challenge": options["challenge"], "origin": origin, "crossOrigin": cross}).encode()
        auth = hashlib.sha256(b"vfvid.com").digest() + bytes([flags | (64 if create else 0)]) + counter.to_bytes(4, "big")
        result = {"clientDataJSON": b64(data)}
        if create:
            self.user_handle = options["user"]["id"]
            numbers = self.private.public_key().public_numbers()
            public_key = cbor2.dumps({1: 2, 3: -7, -1: 1, -2: numbers.x.to_bytes(32,"big"),
                                     -3: numbers.y.to_bytes(32,"big")})
            auth += bytes(16) + len(self.credential).to_bytes(2, "big") + self.credential + public_key
            result["attestationObject"] = b64(cbor2.dumps({"fmt":"none","attStmt":{},"authData":auth}))
        else:
            signature = self.private.sign(auth + hashlib.sha256(data).digest(), ec.ECDSA(hashes.SHA256()))
            result.update(userHandle=self.user_handle, authenticatorData=b64(auth), signature=b64(signature))
        return {"type":"public-key", "id":b64(self.credential), "rawId":b64(self.credential), "response":result}

    def setup_key(self):
        self.post("register/code")
        self.assertEqual(self.mails[0][0], "one@example.test")
        code = self.mails[0][1]
        opts = self.post("register/options", code=code)
        self.assertEqual(opts["options"]["authenticatorSelection"]["userVerification"], "required")
        self.assertEqual(opts["options"]["authenticatorSelection"]["residentKey"], "required")
        self.post("register/options", code=code, status=400)
        proof = {"challenge_id":opts["challenge_id"],"response":self.make_response(opts["options"],True,counter=0)}
        self.post("register/verify",token="another",status=409,**proof)
        self.post("register/verify",**proof)
        self.post("register/verify",status=409,**proof)

    def proof(self, app="circle", **kwargs):
        opts = self.post("login/options",app,token=None)
        self.assertEqual(opts["options"]["userVerification"],"required")
        return {"challenge_id":opts["challenge_id"],"response":self.make_response(opts["options"], **kwargs)}

    def test_both_apps_issue_normal_sessions_without_role_or_subscription_grants(self):
        self.setup_key()
        self.assertTrue(self.post("status","therapy")["registered"])
        self.assertFalse(self.post("status",token="b")["registered"])
        proof = self.proof()
        self.post("login/verify","therapy",None,409,**proof)
        self.post("login/verify",origin="https://www.vfvid.com",status=409,**proof)
        a = self.post("login/verify",token=None,**proof)
        self.post("login/verify",token=None,status=409,**proof)
        b = self.post("login/verify","therapy",None,**self.proof("therapy",counter=2))
        self.assertNotEqual(a["token"], b["token"])
        for result in [a,b]:
            self.assertTrue(result["persistent"])
            self.assertEqual(result["identity"], {"identity_id":"one"})
            self.assertEqual(self.sql("SELECT identity_id FROM verifyd_voice_sessions WHERE session_id=%s",
                                      result["token"])["identity_id"], "one")
        self.assertFalse(self.sql("SELECT revoked_at FROM verifyd_voice_sessions WHERE session_id='first'")["revoked_at"])

    def test_verified_owner_only_and_otp_attempts_commit(self):
        self.post("register/code",token=None,status=401)
        self.post("login/options",origin="https://outside.example",status=403)
        self.post("login/options",app="safety",status=422)
        self.post("register/code")
        self.post("register/code",status=429)
        code = self.mails[0][1]
        self.post("register/options",token="another",code=code,status=400)
        self.post("register/options",app="therapy",code=code,status=400)
        wrong = "111111" if code!="111111" else "222222"
        for _ in range(5):
            self.post("register/options",code=wrong,status=400)
        self.post("register/options",code=code,status=400)

    def test_invalid_proofs_replay_and_revocation(self):
        self.setup_key()
        for kwargs in [{"flags":1},{"origin":"https://outside.example"},{"cross":True}]:
            proof=self.proof(**kwargs)
            self.post("login/verify",token=None,status=401,**proof)
            self.post("login/verify",token=None,status=409,**proof)
        proof=self.proof()
        proof["response"]["response"]["userHandle"]=b64(b"other")
        self.post("login/verify",token=None,status=401,**proof)
        self.post("revoke",token="b",id=b64(self.credential),status=404)
        self.post("revoke",id=b64(self.credential))
        self.assertFalse(self.post("status")["registered"])
        self.post("login/verify",token=None,status=401,**self.proof())
        self.assertEqual(self.sql("SELECT COUNT(*) AS n FROM verifyd_voice_sessions")["n"],3)

    def test_status_and_email_changes_block_new_sessions(self):
        self.setup_key()
        self.sql("UPDATE verifyd_identities SET status='supervised_child' WHERE id='one'")
        self.post("login/verify",token=None,status=401,**self.proof())
        self.sql("UPDATE verifyd_identities SET status='active',email_lower='other@example.test' WHERE id='one'")
        self.post("login/verify",token=None,status=401,**self.proof())
        self.sql("UPDATE verifyd_identities SET email_lower='appreview@vfvid.com' WHERE id='one'")
        self.post("register/code",status=403)

    def test_registration_requires_live_session_and_verified_device(self):
        self.post("register/code")
        opts=self.post("register/options",code=self.mails[0][1])
        self.post("register/verify",challenge_id=opts["challenge_id"],
                  response=self.make_response(opts["options"],True,flags=1),status=401)
        self.assertFalse(self.post("status")["registered"])

    def test_expired_challenge_and_session_revocation(self):
        self.post("register/code")
        opts = self.post("register/options",code=self.mails[0][1])
        self.sql("UPDATE verifyd_voice_sessions SET revoked_at='now' WHERE session_id='first'")
        self.post("register/verify", challenge_id=opts["challenge_id"],
                  response=self.make_response(opts["options"],True),status=401)
        self.assertFalse(self.post("status", token="another")["registered"])
        proof = self.proof()
        self.sql("UPDATE verifyd_access_challenges SET expires_at=now()-interval '60 seconds'")
        self.post("login/verify", token=None, status=409, **proof)
        self.assertEqual(self.sql("SELECT COUNT(*) AS n FROM verifyd_voice_sessions")["n"],3)

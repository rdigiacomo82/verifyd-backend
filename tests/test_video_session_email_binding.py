"""Identity binding contract: execute actual route, signature and SQL lookup
functions in isolation using fictional rows and a fresh local signing secret.

Default: in-process SQLite fixture. CI can additionally exercise PostgreSQL
semantics against a dedicated loopback-only disposable database and TEMP tables.
No live app, OTP, alerts, external service, or production credentials.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import sys
import time
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import patch

from fastapi import APIRouter, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

SOURCE = Path(__file__).resolve().parents[1] / "trust_voice_signaling.py"
ROUTE = "/trust-voice/session/verify-email"
USE_POSTGRES = os.environ.get("VERIFYD_VIDEO_SESSION_TEST_PG") == "1"


class SqlFixture:
    def __init__(self):
        if USE_POSTGRES:
            import psycopg2 as pg
            from psycopg2.extras import RealDictCursor
            # Fixed loopback destination and dedicated CI-only database.
            self.conn = pg.connect(
                host="127.0.0.1", port=5432, dbname="video_binding_ci",
                user="video_binding_ci", password=os.environ["VIDEO_BINDING_CI_PASSWORD"],
                cursor_factory=RealDictCursor, connect_timeout=5,
            )
            self.conn.autocommit = True
            self.pg = pg
        else:
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.pg = types.SimpleNamespace(
                Error=sqlite3.Error, pool=types.SimpleNamespace(PoolError=sqlite3.Error)
            )
        self.queries = []
        self.outage = False
        with self.cursor() as c:
            c.execute("""CREATE TEMP TABLE verifyd_voice_sessions (
                session_id TEXT PRIMARY KEY, identity_id TEXT, revoked_at TEXT
            )""")
            c.execute("""CREATE TEMP TABLE verifyd_identities (
                id TEXT PRIMARY KEY, handle TEXT, email_lower TEXT,
                email_verified BOOLEAN, organization_verified BOOLEAN, status TEXT
            )""")
            for row in [
                ("org", "FictionalOrg", "org@example.invalid", True, True, "active"),
                ("personal", "FictionalPersonal", "personal@example.invalid", True, False, "active"),
                ("unverified", "FictionalUnverified", "unverified@example.invalid", False, True, "active"),
                ("inactive", "FictionalInactive", "inactive@example.invalid", True, True, "deleted"),
            ]:
                c.execute("INSERT INTO verifyd_identities VALUES (%s,%s,%s,%s,%s,%s)", row)
            for row in [
                ("org-session", "org", None),
                ("personal-session", "personal", None),
                ("unverified-session", "unverified", None),
                ("inactive-session", "inactive", None),
                ("revoked-session", "org", "revoked"),
                ("wrong-owner-session", "personal", None),
                ("missing-identity-session", "missing", None),
            ]:
                c.execute("INSERT INTO verifyd_voice_sessions VALUES (%s,%s,%s)", row)
        self.queries.clear()

    @contextmanager
    def cursor(self):
        inner = self.conn.cursor()
        fixture = self
        class Cursor:
            def execute(self, sql, params=()):
                fixture.queries.append((sql, tuple(params)))
                if fixture.outage:
                    raise fixture.pg.Error("synthetic database contention")
                return inner.execute(sql if USE_POSTGRES else sql.replace("%s", "?"), params)
            def fetchone(self):
                row = inner.fetchone()
                if row is None:
                    return None
                out = dict(row)
                # SQLite stores booleans as integers; PostgreSQL returns bool.
                for key in ("email_verified","organization_verified"):
                    if key in out and out[key] is not None:
                        out[key] = bool(out[key])
                return out
        try:
            yield Cursor()
        finally:
            inner.close()

    @contextmanager
    def db(self):
        fixture = self
        class Connection:
            def cursor(self):
                manager = fixture.cursor()
                cursor = manager.__enter__()
                opened.append(manager)
                return cursor
        opened = []
        try:
            yield Connection()
        finally:
            for manager in opened:
                manager.__exit__(None,None,None)

    def close(self):
        self.conn.close()


class SessionEmailBinding(unittest.TestCase):
    def setUp(self):
        self.db = SqlFixture()
        self.addCleanup(self.db.close)
        self.enabled = True
        key = secrets.token_bytes(32)
        names = {
            "_b64url_encode", "_b64url_decode", "_sign", "_token_from_authorization",
            "_verify_token", "_require_enabled", "_persistent_session_row",
            "_identity_by_id", "_public_identity", "get_session_identity",
            "VerifySessionEmailRequest", "verify_session_email",
        }
        source = ast.parse(SOURCE.read_text(encoding="utf8"))
        found = [node for node in source.body if getattr(node, "name", None) in names]
        self.assertEqual({node.name for node in found}, names)
        env = dict(globals())
        env.update(
            router=APIRouter(prefix="/trust-voice"),
            _enabled=lambda: self.enabled, _secret=lambda: key,
            ensure_persistent_session_schema=lambda: None,
            get_db=self.db.db, psycopg2=self.db.pg,
        )
        if USE_POSTGRES:
            import psycopg2.pool
        exec(compile(ast.Module(body=found, type_ignores=[]), str(SOURCE), "exec"), env)
        self.sign = env["_sign"]
        app = FastAPI()
        app.include_router(env["router"])
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def token(self, identity="org", session="org-session", **extra):
        return self.sign(dict(purpose="trust_voice_session", identity_id=identity,
                              session_id=session, **extra))

    def send(self, email, token=None):
        token = self.token() if token is None else token
        headers = {"Authorization": "Bearer " + token} if token else {}
        return self.client.post(ROUTE, headers=headers, json={"email": email})

    def get(self, token):
        return self.client.get("/trust-voice/session/me",
                               headers={"Authorization": "Bearer " + token})

    def test_matched_identity_and_legacy_get_contract(self):
        reply = self.send(" ORG@EXAMPLE.INVALID ")
        self.assertEqual(reply.status_code, 200)
        self.assertTrue(reply.json()["email_matches"])
        old = self.get(self.token())
        self.assertEqual(old.status_code, 200)
        self.assertEqual(old.json(), {"ok": True, "identity": reply.json()["identity"]})
        self.assertTrue(reply.json()["identity"]["verification"]["organization_verified"])
        self.assertNotIn("org@example.invalid", reply.text)
        self.assertNotIn("org@example.invalid", old.text)
        self.assertEqual(reply.headers["cache-control"], "private, no-store")

    def test_two_identity_isolation(self):
        personal = self.token("personal", "personal-session")
        for token, email, expected in [
            (self.token(), "personal@example.invalid", False),
            (personal, "org@example.invalid", False),
            (personal, "personal@example.invalid", True),
            (self.token(), "org@example.invalid", True),
        ]:
            with self.subTest(expected=expected):
                self.db.queries.clear()
                response = self.send(email, token)
                self.assertEqual(response.status_code, 200)
                self.assertIs(response.json()["email_matches"], expected)
                # The supplied email must never be a SQL lookup key.
                for _, params in self.db.queries:
                    self.assertNotIn(email, params)
                if not expected:
                    self.assertEqual(response.json(), {"ok": True, "email_matches": False})
                elif token == personal:
                    self.assertFalse(response.json()["identity"]["verification"]["organization_verified"])

    def test_unverified_and_inactive_accounts(self):
        response = self.send("unverified@example.invalid",
                             self.token("unverified", "unverified-session"))
        self.assertEqual(response.json(), {"ok": True, "email_matches": False})
        self.assertEqual(self.send("inactive@example.invalid",
                                   self.token("inactive", "inactive-session")).status_code, 401)
        self.assertEqual(self.send("missing@example.invalid",
                                   self.token("missing", "missing-identity-session")).status_code, 401)

    def test_revoked_wrong_owner_missing_bad_signature_and_no_token(self):
        for token in [self.token(session="revoked-session"), self.token(session="wrong-owner-session"),
                      self.token(session="missing-session"), self.token() + "bad", "",
                      self.token(session="", exp=int(time.time())-30)]:
            self.assertEqual(self.send("org@example.invalid", token).status_code, 401)

    def test_database_outage_retriable_and_no_identity(self):
        self.db.outage = True
        response = self.send("org@example.invalid")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["error"], "session_check_unavailable")
        self.assertNotIn("identity", response.json())

    def test_review_scope_denied_even_if_scope_validation_succeeds(self):
        review = types.ModuleType("trust_voice_safety_apple_review")
        review.verify_scope = lambda p: p
        token = self.sign({"purpose": "safety_apple_review_v1", "identity_id": "org"})
        with patch.dict(sys.modules, {review.__name__: review}):
            self.assertEqual(self.send("org@example.invalid", token).status_code, 403)

    def test_bad_input_and_disabled_feature(self):
        for invalid in ["", "a" * 255, None]:
            self.assertEqual(self.send(invalid).status_code, 422)
        for invalid in ["not-email", " "]:
            self.assertEqual(self.send(invalid).json(), {"ok": True, "email_matches": False})
        self.enabled = False
        self.assertEqual(self.send("org@example.invalid").status_code, 404)

    def test_revocation_and_email_change_take_effect_on_next_request(self):
        self.assertTrue(self.send("org@example.invalid").json()["email_matches"])
        with self.db.cursor() as c:
            c.execute("UPDATE verifyd_identities SET email_lower=%s WHERE id=%s",
                      ("changed@example.invalid", "org"))
        self.assertFalse(self.send("org@example.invalid").json()["email_matches"])
        self.assertTrue(self.send("changed@example.invalid").json()["email_matches"])
        with self.db.cursor() as c:
            c.execute("UPDATE verifyd_voice_sessions SET revoked_at=%s WHERE session_id=%s",
                      ("revoked", "org-session"))
        self.assertEqual(self.send("changed@example.invalid").status_code, 401)


if __name__ == "__main__":
    unittest.main()

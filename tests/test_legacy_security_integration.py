"""Actual PostgreSQL and Twilio SDK integration using synthetic local fixtures only."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

import database as db
import trust_message as tm


class LocalPostgresOTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        url = urlparse(db.DATABASE_URL)
        if url.hostname not in ("127.0.0.1", "localhost") or url.path != "/verifyd_legacy_ci":
            raise RuntimeError("Refusing to run OTP fixtures outside isolated CI database")
        with db.get_db() as conn:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS email_otp (
                id SERIAL PRIMARY KEY, email_lower TEXT NOT NULL, code TEXT NOT NULL,
                created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0
            )""")
            cur.execute("""CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY, email TEXT UNIQUE NOT NULL, email_lower TEXT UNIQUE NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free', total_uses INTEGER NOT NULL DEFAULT 0,
                period_uses INTEGER NOT NULL DEFAULT 0, period_start TEXT NOT NULL,
                created_at TEXT NOT NULL, last_seen TEXT NOT NULL,
                email_verified INTEGER NOT NULL DEFAULT 0
            )""")

    @classmethod
    def tearDownClass(cls):
        db.close_db_pool()

    def setUp(self):
        self.email = "synthetic-otp@example.invalid"
        with db.get_db() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM email_otp WHERE email_lower=%s", (self.email,))
            cur.execute("DELETE FROM users WHERE email_lower=%s", (self.email,))

    def test_hash_and_single_consumption_concurrently(self):
        code = db.create_otp(self.email)
        with db.get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT code FROM email_otp WHERE email_lower=%s", (self.email,))
            stored = cur.fetchone()["code"]
            self.assertNotEqual(stored, code)
            self.assertTrue(stored.startswith("pbkdf2-sha256-v1$"))
        with patch.object(db, "get_user_status", return_value={"over_limit":False}):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: db.verify_otp(self.email, code)[0], range(2)))
        self.assertEqual(sum(results), 1)
        with db.get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT email_verified FROM users WHERE email_lower=%s", (self.email,))
            self.assertEqual(cur.fetchone()["email_verified"], 1)
            cur.execute("SELECT count(*) AS n FROM email_otp WHERE email_lower=%s", (self.email,))
            self.assertEqual(cur.fetchone()["n"], 0)

    def test_attempt_limit_and_preupgrade_code(self):
        code = db.create_otp(self.email)
        wrong = "000000" if code != "000000" else "000001"
        for _ in range(db.MAX_OTP_ATTEMPTS):
            self.assertFalse(db.verify_otp(self.email, wrong)[0])
        self.assertFalse(db.verify_otp(self.email, code)[0])
        now = datetime.now(timezone.utc)
        with db.get_db() as conn:
            conn.cursor().execute(
                "INSERT INTO email_otp (email_lower,code,created_at,expires_at) VALUES (%s,%s,%s,%s)",
                (self.email,"123456",now.isoformat(),(now+timedelta(minutes=5)).isoformat()))
        with patch.object(db,"get_user_status",return_value={"over_limit":False}):
            self.assertTrue(db.verify_otp(self.email,"123456")[0])


class SignedCallback(unittest.TestCase):
    token = "synthetic-only-twilio-token"
    origin = "https://callback.example.invalid"

    def setUp(self):
        app = FastAPI()
        app.include_router(tm.router)
        self.client = TestClient(app)
        self.env = patch.dict(os.environ, {
            "TWILIO_AUTH_TOKEN": self.token,
            "VERIFYD_TWILIO_WEBHOOK_ORIGIN": self.origin,
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.client.close)

    def sign(self,path,params):
        return RequestValidator(self.token).compute_signature(self.origin+path,params)

    def test_status_rejects_missing_invalid_and_tampered_signature(self):
        path = "/twilio/status-callback/?source=synthetic"
        form = {"MessageSid":"SM_SYNTHETIC", "MessageStatus":"delivered"}
        with patch.object(tm,"update_twilio_message_status") as update:
            self.assertEqual(self.client.post(path,data=form).status_code,403)
            self.assertEqual(self.client.post(path,data=form,headers={"X-Twilio-Signature":"invalid"}).status_code,403)
            signed=self.sign(path,form)
            self.assertEqual(self.client.post(path,data={**form,"MessageStatus":"failed"},headers={"X-Twilio-Signature":signed}).status_code,403)
            update.assert_not_called()
            response=self.client.post(path,data=form,headers={"X-Twilio-Signature":signed,"X-Forwarded-Host":"untrusted.invalid"})
            self.assertEqual(response.status_code,200,response.text)
            update.assert_called_once()
            self.assertEqual(update.call_args.kwargs["message_status"],"delivered")

    def test_stop_requires_valid_signature(self):
        path="/twilio/sms-webhook/"
        form={"From":"+12025550123","Body":"STOP","MessageSid":"SM_SYNTHETIC"}
        with patch.object(tm,"record_phone_opt_out") as opt_out:
            self.assertEqual(self.client.post(path,data=form).status_code,403)
            opt_out.assert_not_called()
            response=self.client.post(path,data=form,headers={"X-Twilio-Signature":self.sign(path,form)})
            self.assertEqual(response.status_code,200,response.text)
            opt_out.assert_called_once()

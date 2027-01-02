"""Push checks are read-only. Run against the disposable broadcast CI database only."""
import base64
import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.testclient import TestClient

if __package__:
    from . import test_school_broadcast_postgres as pg
else:
    import test_school_broadcast_postgres as pg


def encoded(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


SAMPLE = {"endpoint": "https://fcm.googleapis.com/fcm/send/local-fixture",
          "keys": {"p256dh": encoded(b"\x04"+b"p"*64), "auth": encoded(b"q"*16)}}


def fake_token(header):
    if header not in ("adult", "second", "other", "temporary"):
        raise HTTPException(401)
    return {"identity_id":"other" if header == "other" else "adult",
            "session_id":header, "purpose":"short" if header == "temporary" else "trust_voice_session"}


def school_session(header):
    if header not in ("student", "school-b", "new-device"):
        raise HTTPException(401)
    return {"student_id":"student", "school_id":"b" if header == "school-b" else "a"}


class BrowserRegistrationTest(unittest.TestCase):
    def setUp(self):
        fixture = pg.Integration()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.rows = fixture.rows
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_SAFETY_STUDENT_WEB_PUSH_ENABLED":"true",
            "VERIFYD_SAFETY_STUDENT_WEB_PUSH_SCHOOL_IDS":"a,b",
        }))
        self.enterContext(patch.dict(sys.modules, {
            "database": NS(get_db=fixture.db),
            "trust_voice_safety_native_push": NS(router=APIRouter()),
            "trust_voice_school_student_device": NS(_session=school_session, _digest=lambda h:h),
            "trust_voice_preferences": NS(preferred_locale_for_identity=Mock()),
            "trust_voice_push_localization": NS(localize_notification=Mock()),
            "trust_voice_signaling": NS(_identity_by_id=lambda x:{"id":x}, _secret=Mock(),
                _token_from_authorization=lambda x:x, _verify_token=fake_token)
        }))
        spec = importlib.util.spec_from_file_location("push_browser_test", pg.ROOT/"trust_voice_push.py")
        mod = self.mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mod._enabled = mod._configured = lambda:True
        mod.webpush = Mock(side_effect=AssertionError("no push allowed"))
        self.rows("""
            CREATE TABLE verifyd_voice_sessions(identity_id TEXT, session_id TEXT, revoked_at TIMESTAMPTZ);
            INSERT INTO verifyd_voice_sessions VALUES('adult','adult',NULL),('adult','second',NULL),('other','other',NULL);
            CREATE TABLE verifyd_safety_student_device_sessions(student_id TEXT, school_id TEXT, session_hash TEXT,
                 revoked_at TIMESTAMPTZ, expires_at TIMESTAMPTZ);
            INSERT INTO verifyd_safety_student_device_sessions VALUES
                 ('student','a','student',NULL,NOW()+interval '1 day'),
                 ('student','a','new-device',NULL,NOW()+interval '1 day'),
                 ('student','b','school-b',NULL,NOW()+interval '1 day');
        """)
        mod.ensure_push_schema()
        app = FastAPI()
        app.include_router(mod.router)
        self.client = self.enterContext(TestClient(app))
        self.addCleanup(mod.webpush.assert_not_called)

    def post(self, who, check=True, data=SAMPLE, expected=200, student=False):
        url = "/trust-voice/push/" + ("student-" if student else "") + "subscriptions"
        header = "X-VeriFYD-Safety-Session" if student else "Authorization"
        rows = self.rows("SELECT * FROM verifyd_voice_push_subscriptions")
        response = self.client.post(url+("/check" if check else ""), json=data, headers={header:who})
        self.assertEqual(response.status_code, expected)
        if check:
            self.assertEqual(rows,self.rows("SELECT * FROM verifyd_voice_push_subscriptions"))
            if expected == 200:
                self.assertIn("no-store",response.headers["Cache-Control"])
                self.assertEqual(set(response.json()),{"ok","subscribed"})
                self.assertTrue(response.json()["ok"])
        return response.json().get("subscribed")

    def test_account_session_keys_and_disabled_state(self):
        self.assertFalse(self.post("adult"))
        self.assertTrue(self.post("adult",check=False))
        self.assertTrue(self.post("adult"))
        for who in ("second","other"):
            self.assertFalse(self.post(who))
        self.assertFalse(self.post("adult",data=dict(SAMPLE,endpoint=SAMPLE["endpoint"]+"2")))
        self.assertFalse(self.post("adult",data=dict(SAMPLE,keys=dict(SAMPLE["keys"],auth=encoded(b"z"*16)))))
        self.rows("UPDATE verifyd_voice_push_subscriptions SET disabled_at='disabled'")
        self.assertFalse(self.post("adult"))
        self.rows("UPDATE verifyd_voice_push_subscriptions SET disabled_at=NULL; UPDATE verifyd_voice_sessions SET revoked_at=NOW()")
        self.assertFalse(self.post("adult"))

    def test_shared_browser_changes_only_on_explicit_registration(self):
        self.assertTrue(self.post("adult",check=False))
        self.assertFalse(self.post("student",student=True))
        self.assertTrue(self.post("adult"))
        self.assertTrue(self.post("student",student=True,check=False))
        self.assertTrue(self.post("student",student=True))
        self.assertFalse(self.post("adult"))
        self.assertFalse(self.post("school-b",student=True))
        self.assertFalse(self.post("new-device",student=True))
        self.rows("UPDATE verifyd_safety_student_device_sessions SET expires_at=NOW()")
        self.assertFalse(self.post("student",student=True))
        self.rows("UPDATE verifyd_safety_student_device_sessions SET expires_at=NOW()+interval '1 day',revoked_at=NOW()")
        self.assertFalse(self.post("student",student=True))
        self.assertTrue(self.post("adult",check=False))
        self.assertTrue(self.post("adult"))
        self.assertEqual(len(self.rows("SELECT 1 FROM verifyd_voice_push_subscriptions")),1)

    def test_missing_session_and_disabled_channels(self):
        self.post("unknown",expected=401)
        self.post("temporary",expected=401)
        self.post("unknown",student=True,expected=401)
        self.post("student",student=True,data=dict(SAMPLE,endpoint="https://example.invalid/x"),expected=422)
        os.environ["VERIFYD_SAFETY_STUDENT_WEB_PUSH_SCHOOL_IDS"]="*"
        self.post("student",student=True,expected=503)
        self.mod._configured = lambda:False
        self.post("adult",expected=503)

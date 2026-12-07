"""Synthetic route tests; no credentials, production data or provider requests."""
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import trust_voice_android_calls as android
import trust_voice_push as push
import trust_voice_signaling as signaling

class DeviceReadinessTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(android.router)
        app.include_router(push.router)
        self.client = TestClient(app)
        self.env = {
            "VERIFYD_TRUST_VOICE_SIGNALING_ENABLED": "1",
            "VERIFYD_ANDROID_CALLS_ENABLED": "1",
            "VERIFYD_ANDROID_CALLS_ALL_OPTED_IN_ENABLED": "1",
            "VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED": "1",
            "VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED": "1",
        }
        self.token = "ac_" + "a" * 43
        self.row = {
            "identity_id": "synthetic-a", "session_id": "session-a",
            "installation_id": "install-a", "package_name": android.PACKAGE,
            "control_token_hash": android._digest(self.token),
            "fcm_token_invalidated_at": None,
        }
        self.url = "/trust-voice/android-call-devices/current/readiness"
    def test_missing_and_invalid_credential_denied(self):
        with patch.dict(os.environ, self.env, clear=True):
            self.assertEqual(self.client.get(self.url).status_code, 401)
            self.assertEqual(self.client.get(self.url, headers={"Authorization":"Bearer bad"}).status_code, 401)
    def test_disabled_route_does_not_read_registry(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(android,"_authorized_device") as lookup:
            self.assertIn(self.client.get(self.url).status_code, (404,503))
            lookup.assert_not_called()
    def test_device_scope_and_no_secret_response(self):
        db = MagicMock()
        cur = db.return_value.__enter__.return_value.cursor.return_value
        cur.fetchone.return_value = self.row
        with patch.dict(os.environ,self.env,clear=True), patch.object(android,"ensure_schema"), \
             patch.object(android,"get_db",db), patch.object(signaling,"_identity_by_id",return_value={"id":"synthetic-a","handle":"synthetic"}):
            result=self.client.get(self.url,headers={"Authorization":"Bearer "+self.token})
            ctx=android.device_resume_context("Bearer "+self.token,"server-generated")
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.headers["cache-control"],"no-store")
        self.assertEqual(result.json(), {"enrolled":True,"push_configured":False,
            "token_not_invalidated":True,"native_audio_enabled":True,
            "native_video_enabled":True,"physical_ringing_verified":False})
        self.assertNotIn(self.token,result.text)
        self.assertNotIn(self.row["control_token_hash"],result.text)
        self.assertNotIn(self.row["installation_id"],result.text)
        self.assertEqual(ctx["device_binding"],self.row["control_token_hash"])
        self.assertEqual(ctx["session_id"],"session-a")
        self.assertEqual(ctx["identity_id"],"synthetic-a")
        self.assertEqual(ctx["connection_id"],"server-generated")
        sql,args=cur.execute.call_args.args
        self.assertIn("s.revoked_at IS NULL",sql)
        self.assertIn("d.disabled_at IS NULL",sql)
        self.assertEqual(args,(self.row["control_token_hash"],))
    def test_revoked_or_unknown_device_denied(self):
        db=MagicMock()
        db.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value=None
        with patch.dict(os.environ,self.env,clear=True), patch.object(android,"ensure_schema"), patch.object(android,"get_db",db):
            self.assertEqual(self.client.get(self.url,headers={"Authorization":"Bearer "+self.token}).status_code,401)
    def test_invalidated_token_not_marked_ready(self):
        row=self.row | {"fcm_token_invalidated_at":123}
        with patch.dict(os.environ,self.env,clear=True), patch.object(android,"_authorized_device",return_value=row):
            result=self.client.get(self.url,headers={"Authorization":"Bearer "+self.token})
        self.assertEqual(result.status_code,200)
        self.assertFalse(result.json()["token_not_invalidated"])
    def test_account_readiness_requires_persistent_session(self):
        url="/trust-voice/push/call-readiness"
        identity={"id":"synthetic-a","handle":"synthetic"}
        with patch("trust_voice_call_readiness.for_identity") as read:
            self.assertEqual(self.client.get(url).status_code,401)
            for payload in [{"purpose":"trust_voice_session"},{"purpose":"safety_apple_review_v1","session_id":"fake"}]:
                with patch.object(push,"_auth_context",return_value=(identity,payload)):
                    self.assertEqual(self.client.get(url).status_code,401)
            read.assert_not_called()
            with patch.object(push,"_auth_context",return_value=(identity,{"purpose":"trust_voice_session","session_id":"session-a"})):
                read.return_value={"physical_ringing_verified":False}
                result=self.client.get(url+"?identity_id=other")
            self.assertEqual(result.status_code,200)
            self.assertEqual(result.headers["cache-control"],"no-store")
            read.assert_called_once_with(identity)

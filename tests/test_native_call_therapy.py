"""Exercise app-scoped Therapy delivery with synthetic identities and no provider credentials."""
import asyncio
import os
import time
import unittest
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient

import trust_voice_android_calls as android
import trust_voice_native_calls as ios
import trust_voice_signaling as voice

ENV = dict(VERIFYD_ANDROID_THERAPY_CALLS_ENABLED="1", VERIFYD_ANDROID_CALLS_ENABLED="1",
           VERIFYD_ANDROID_CALLS_ALL_OPTED_IN_ENABLED="1", VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED="1",
           VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED="1", VERIFYD_TRUST_VOICE_SIGNALING_ENABLED="1",
           VERIFYD_TRUST_VOICE_WEBRTC_ENABLED="1")
REG = "/trust-voice/therapy/android-call-devices/register"
BODY = dict(installation_id="00000000-0000-4000-8000-000000000001", package_name=android.THERAPY_PACKAGE,
            fcm_token="f"*120, opted_in=True)
SESSION = dict(identity_id="receiver", session_id="session-receiver", purpose="trust_voice_session")


class TherapyRegistrationTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(android.router)
        self.client = TestClient(app)
        self.enterContext(patch.dict(os.environ, ENV, clear=True))

    def test_independent_flag_and_cross_registration_rejection(self):
        with patch.dict(os.environ, {"VERIFYD_ANDROID_THERAPY_CALLS_ENABLED": "0"}), patch.object(android, "_auth") as auth:
            self.assertEqual(self.client.post(REG, json=BODY).status_code, 404)
            self.assertNotIn(android.THERAPY_PACKAGE, android.allowed_packages())
            auth.assert_not_called()
        with patch.dict(os.environ, {"VERIFYD_ANDROID_CALLS_AUTO_REGISTRATION_ENABLED": "1"}):
            for path in ["/trust-voice/android-call-devices/auto-register", "/trust-voice/android-call-pairings/redeem"]:
                self.assertEqual(self.client.post(path, json=BODY).status_code, 422)
        self.assertEqual(self.client.post(REG, json=dict(BODY, package_name=android.PACKAGE)).status_code, 422)

    def test_only_verified_opted_in_persistent_session_can_enroll(self):
        self.assertEqual(self.client.post(REG, json=dict(BODY, opted_in=False)).status_code, 422)
        with patch.object(android, "configured", return_value=True):
            self.assertEqual(self.client.post(REG, json=BODY).status_code, 401)
            with patch.object(android, "_auth", return_value=({"id":"receiver"}, dict(SESSION,purpose="review"))):
                self.assertEqual(self.client.post(REG, json=BODY).status_code, 401)
            db = MagicMock()
            cursor = db.return_value.__enter__.return_value.cursor.return_value
            with patch.object(android, "_auth", return_value=({"id":"receiver"},SESSION)), \
                 patch.object(android,"get_db",db), patch.object(android,"ensure_schema"), patch.object(android,"_write_device") as write:
                cursor.fetchone.return_value = None
                self.assertEqual(self.client.post(REG,json=BODY).status_code, 401)
                write.assert_not_called()
                cursor.fetchone.return_value = {"session_id":"session-receiver"}
                result = self.client.post(REG,json=BODY)
                self.assertEqual(result.status_code,200)
                self.assertEqual(result.headers["cache-control"],"no-store")
                self.assertEqual(result.json()["identity_id"],"receiver")
                self.assertEqual(write.call_args.args[2:4],("receiver","session-receiver"))
                self.assertEqual(write.call_args.args[4],android._digest(result.json()["device_token"]))

    def test_end_session_then_forget_exact_therapy_installation(self):
        db = MagicMock()
        cursor = db.return_value.__enter__.return_value.cursor.return_value
        cursor.fetchone.return_value = {"registry":"verifyd_android_call_devices"}
        cursor.rowcount = 1
        credential = "ac_" + "A"*43
        with patch.object(android,"get_db",db), patch.object(android,"_paired_device") as active_session:
            r = self.client.delete("/trust-voice/android-call-devices/current",headers={"Authorization":"Bearer "+credential})
            self.assertEqual(r.status_code,200)
            sql, args = cursor.execute.call_args.args
            self.assertIn("package_name=%s AND control_token_hash=%s",sql)
            self.assertEqual(args,(android.THERAPY_PACKAGE,android._digest(credential)))
            active_session.assert_not_called()

    def test_only_expected_package_gets_audio_or_video(self):
        devices = [{"package_name": n} for n in (android.THERAPY_PACKAGE, android.PACKAGE, android.DETECTOR_PILOT_PACKAGE)]
        with patch.object(android,"active_devices",return_value=devices):
            self.assertEqual(android._devices_for_call("receiver","audio","therapy"),devices[:1])
            self.assertEqual(android._devices_for_call("receiver","audio"),devices[1:])
            self.assertEqual(android._devices_for_call("receiver","video","therapy"),devices[:1])
            self.assertEqual(android._devices_for_call("receiver","video"),devices[1:2])
            with patch.dict(os.environ,{"VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED":"0"}):
                self.assertEqual(android._devices_for_call("receiver","video","therapy"),[])


class TherapyCallRoutingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,ENV,clear=True))
        app=FastAPI()
        app.include_router(voice.router)
        app.include_router(android.router)
        app.include_router(ios.router)
        self.client=self.enterContext(TestClient(app))
        for name,value in [("_active_calls",{}),("_last_invite_at",{}),("_connections",defaultdict(set)),
                           ("_connection_meta",{}),("_state_lock",asyncio.Lock())]:
            self.enterContext(patch.object(voice,name,value))
        self.enterContext(patch.object(voice,"_verify_token",side_effect=lambda token: dict(SESSION,identity_id=token)))
        self.enterContext(patch.object(voice,"_identity_by_id",side_effect=lambda i:{"id":i,"handle":i,"handle_lower":i}))
        self.enterContext(patch.object(voice,"_identity_by_handle",side_effect=lambda i:{"id":i,"handle":i}))
        self.permission=self.enterContext(patch.object(voice,"call_permission_decision",return_value=(True,"allowed")))
        for name in ["_create_call_history","_schedule_call_expiry","_record_call_answered","_record_call_terminal"]:
            self.enterContext(patch.object(voice,name))
        self.registered=self.enterContext(patch.object(android,"reachable",return_value=False))
        self.apple=self.enterContext(patch.object(ios,"reachable",return_value=False))

    def socket(self, identity, scope=None):
        query = f"?app_scope={scope}" if scope else ""
        return self.client.websocket_connect("/trust-voice/ws"+query, subprotocols=["verifyd-auth-v1","verifyd-session."+identity])

    def test_audio_and_video_isolate_foreground_invite_answer_media_and_end(self):
        for kind in ["audio","video"]:
            with self.subTest(kind=kind), ExitStack() as sockets:
                voice._last_invite_at.clear()
                sender=sockets.enter_context(self.socket("sender","therapy"))
                receiver=sockets.enter_context(self.socket("receiver","therapy"))
                circle=sockets.enter_context(self.socket("receiver"))
                for ws in (sender,receiver,circle):
                    self.assertEqual(ws.receive_json()["type"],"session_ready")
                sender.send_json(dict(type="call_invite",target_handle="receiver",call_type=kind,app_scope="therapy"))
                cid=sender.receive_json()["call_id"]
                event=receiver.receive_json()
                self.assertEqual((event["type"],event["call_id"],event["caller"]["handle"]),("incoming_call",cid,"@sender"))
                circle.send_json(dict(type="ping"))
                self.assertEqual(circle.receive_json()["type"],"pong")
                circle.send_json(dict(type="call_decline",call_id=cid))
                self.assertEqual(circle.receive_json()["error"],"call_not_found")
                receiver.send_json(dict(type="call_answer",call_id=cid))
                for ws in (sender,receiver):
                    self.assertEqual(ws.receive_json()["type"],"call_answered")
                sender.send_json(dict(type="webrtc_offer",sdp={"type":"offer","sdp":"v=0"},call_id=cid))
                self.assertEqual(receiver.receive_json()["type"],"webrtc_offer")
                receiver.send_json(dict(type="call_end",call_id=cid))
                for ws in (sender,receiver):
                    self.assertEqual(ws.receive_json()["type"],"call_ended")
                self.apple.assert_not_called()

    def test_offline_target_can_ring_only_through_therapy_push(self):
        self.registered.return_value=True
        with self.socket("sender","therapy") as ws, patch.object(android,"dispatch_invite",new_callable=AsyncMock,return_value=True) as push:
            ws.receive_json()
            ws.send_json(dict(type="call_invite",target_handle="receiver",call_type="video",app_scope="therapy"))
            self.assertEqual(ws.receive_json()["type"],"call_ringing")
            self.assertEqual(self.registered.call_args.args[1:],("video","therapy"))
            self.assertEqual(push.await_args.args[1]["app_scope"],"therapy")
            self.apple.assert_not_called()

    def test_native_controls_media_and_turn_require_matching_scope_and_recipient(self):
        cid="tvcall_"+"b"*32
        path=f"/trust-voice/android-calls/{cid}"
        call=dict(call_id=cid,app_scope="therapy",caller_id="sender",callee_id="receiver",
                  state="ringing",created_at=time.time(),call_type="video")
        voice._active_calls[cid]=call
        with patch("trust_voice_circle_turn.get_ice_servers",return_value=[{"urls":["turn:example.invalid"],"username":"test","credential":"test"}]) as mint:
            for app,who in [(android.PACKAGE,"receiver"),(android.THERAPY_PACKAGE,"outsider")]:
                with patch.object(android,"_authorized_device",return_value={"package_name":app,"identity_id":who}):
                    self.assertEqual(self.client.get(path).status_code,404)
                    self.assertEqual(self.client.post(path+"/decline").status_code,404)
                    self.assertEqual(self.client.post(path+"/ice").status_code,404)
                    with self.assertRaises(WebSocketDisconnect):
                        with self.client.websocket_connect(path+"/media"):
                            self.fail("wrong native device accepted")
            mint.assert_not_called()
            with patch.object(android,"_authorized_device",return_value={"package_name":android.THERAPY_PACKAGE,"identity_id":"receiver"}):
                self.assertEqual(self.client.get(path).json()["caller_handle"],"sender")
                self.assertEqual(self.client.post(path+"/ice").headers["cache-control"],"no-store")
                self.permission.return_value=(False,"privacy")
                self.assertEqual(self.client.get(path).status_code,403)
                self.assertEqual(self.client.post(path+"/ice").status_code,403)
                mint.assert_called_once()
                call.pop("app_scope")
                self.assertEqual(self.client.get(path).status_code,404)

    def test_circle_replay_and_scope_override_do_not_deliver_to_therapy(self):
        cid="tvcall_"+"c"*32
        voice._active_calls[cid]=dict(call_id=cid,caller_id="sender",callee_id="receiver",state="ringing",
            call_type="audio",created_at=time.time(),android_incoming_push=True)
        with self.socket("receiver","therapy") as ws:
            self.assertEqual(ws.receive_json()["type"],"session_ready")
            ws.send_json(dict(type="call_invite",target_handle="sender",app_scope="circle"))
            self.assertEqual(ws.receive_json()["error"],"invalid_app_scope")
        self.registered.assert_not_called()

    def test_therapy_web_turn_and_history_require_persistent_session(self):
        cid="tvcall_"+"d"*32
        path=f"/trust-voice/calls/{cid}/circle-ice?app_scope=therapy"
        voice._active_calls[cid]=dict(call_id=cid,app_scope="therapy",caller_id="sender",callee_id="receiver",
                                      state="answered",created_at=time.time(),call_type="audio")
        headers={"Authorization":"Bearer sender"}
        with patch.object(voice,"_verify_token",return_value=dict(SESSION,purpose="safety_apple_review_v1")):
            for url,method in [(path,"post"),("/trust-voice/calls/missed?app_scope=therapy","get"),
                               ("/trust-voice/calls/missed/read-all?app_scope=therapy","post")]:
                self.assertEqual(getattr(self.client,method)(url,headers=headers).status_code,401)
        self.permission.return_value=(False,"privacy")
        with patch("trust_voice_circle_turn.get_ice_servers") as mint:
            self.assertEqual(self.client.post(path,headers=headers).status_code,403)
            mint.assert_not_called()

    def test_ringing_and_answered_caller_uses_only_authorized_public_profile(self):
        cid="tvcall_"+"e"*32
        path=f"/trust-voice/android-calls/{cid}"
        for scope,package in [("circle", android.PACKAGE),("therapy", android.THERAPY_PACKAGE)]:
            for state in ["ringing","answered"]:
                call=dict(call_id=cid,app_scope=scope,caller_id="sender",callee_id="receiver",state=state,
                          created_at=time.time(),call_type="video")
                voice._active_calls[cid]=call
                with self.subTest(scope=scope,state=state), \
                     patch.object(android,"_authorized_device",return_value={"package_name":package,"identity_id":"receiver"}), \
                     patch.object(voice,"_identity_by_id",side_effect=lambda i: {
                         "id":i,"handle":"PublicHandle","display_name":"Renée Example",
                         "email_lower":"private@example.invalid","legal_name":"Private name"
                     }):
                    result=self.client.get(path)
                    self.assertEqual(result.status_code,200)
                    self.assertEqual(result.headers["cache-control"],"no-store")
                    self.assertEqual(result.json()["caller_display_name"],"Renée Example")
                    self.assertEqual(result.json()["caller_handle"],"PublicHandle")
                    self.assertNotIn("private",result.text.lower())
                    with patch.object(voice,"call_permission_decision",return_value=(False,"privacy")):
                        self.assertEqual(self.client.get(path).status_code,403)
                    with patch.object(voice,"_identity_by_id",side_effect=lambda i:{
                        "id":i,"handle":"PublicHandle","display_name":"private@example.invalid"
                    }):
                        self.assertIsNone(self.client.get(path).json()["caller_display_name"])

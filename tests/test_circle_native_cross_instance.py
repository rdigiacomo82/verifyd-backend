"""Regression: Circle native SDP routing must work across different Render workers."""
import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

import trust_voice_android_calls as android
import trust_voice_signaling as signaling


CALL_ID = "tvcall_" + "b" * 32


class CircleNativeMediaOwnershipTests(unittest.TestCase):
    def test_circle_answer_registers_scoped_owner_and_cleans_up(self):
        app = FastAPI()
        app.include_router(android.router)
        client = TestClient(app)
        owner_ids = []

        async def answer(call_id, identity_id, action, **kwargs):
            if action == "call_answer":
                assert call_id == CALL_ID
                assert identity_id == "callee"
                assert kwargs["android_owner"]
                owner_ids.append(kwargs["android_owner"])
                scoped = signaling._native_resume_sockets[kwargs["android_owner"]]
                assert scoped[0:2] == ("callee", CALL_ID)
            return {"ok": True}

        with patch.dict(os.environ, {
                "VERIFYD_ANDROID_CALLS_ENABLED": "1",
                "VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED": "1",
                "VERIFYD_TRUST_VOICE_SIGNALING_ENABLED": "1",
            }), patch.object(android, "_device_call_snapshot", new_callable=AsyncMock,
                return_value=({"identity_id": "callee", "package_name": android.PACKAGE},
                              {"is_callee": True, "state": "ringing", "call_type": "audio"})
            ), patch.object(android, "_paired_identity", return_value="callee"
            ), patch.object(signaling, "apply_call_action", side_effect=answer):
            with client.websocket_connect(f"/trust-voice/android-calls/{CALL_ID}/media") as socket:
                socket.send_json({"type": "call_answer"})
                socket.send_json({"type": "invalid_test_message"})
                with self.assertRaises(WebSocketDisconnect):
                    socket.receive_json()
        self.assertEqual(len(owner_ids), 1)
        self.assertNotIn(owner_ids[0], signaling._native_resume_sockets)


class CircleCrossWorkerOfferTests(unittest.IsolatedAsyncioTestCase):
    async def test_offer_is_relayed_by_shared_owner_without_browser_presence(self):
        call = {
            "call_id": CALL_ID, "state": "answered",
            "caller_id": "caller", "callee_id": "callee",
            "app_scope": "circle", "android_media_owner": "worker-owned-native-socket",
        }
        offer = {"type": "webrtc_offer", "sdp": {"type": "offer", "sdp": "v=0"}}
        with patch.object(signaling, "_webrtc_enabled", return_value=True), \
             patch.object(signaling, "_shared_state_enabled", return_value=True), \
             patch.object(signaling, "_get_call_state", new_callable=AsyncMock, return_value=call), \
             patch.object(signaling, "_send_call_event", new_callable=AsyncMock, return_value=0) as fanout, \
             patch.object(signaling, "_presence", new_callable=AsyncMock, return_value=False) as presence:
            await signaling.relay_call_media(CALL_ID, "caller", offer)
        fanout.assert_awaited_once()
        event = fanout.await_args.args[2]
        self.assertEqual(event["_resume_target_connection"], "worker-owned-native-socket")
        presence.assert_not_awaited()

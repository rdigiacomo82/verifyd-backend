"""Synthetic protocol tests. No credentials, devices or network needed."""
import json
import os
import sys
import unittest
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import trust_voice_practice_media as media

CALL = "0179131a-c463-4d99-b883-98cbeda71125"
SCHOOL = "demo-school"
TOKEN = "ab" * 32


class PracticeTransportTests(unittest.TestCase):
    def setUp(self):
        self.native, self.android, self.video, self.api = (MagicMock() for _ in range(4))
        self.native.configured.return_value = True
        self.native._provider_token.return_value = "apple"
        self.android._access_token.return_value = "google"
        self.video._configured.return_value = True
        self.video._livekit_url.return_value = "wss://media.invalid"
        self.video._livekit_api_url.return_value = "https://media.invalid"
        self.grant = self.api.AccessToken.return_value
        for operation in ("with_identity", "with_grants", "with_ttl"):
            getattr(self.grant, operation).return_value = self.grant
        self.grant.to_jwt.return_value = "synthetic"
        fake_livekit = MagicMock()
        fake_livekit.api = self.api
        self.enterContext(patch.dict(sys.modules, {
            "trust_voice_android_calls": self.android,
            "trust_voice_native_calls": self.native,
            "trust_voice_group_video": self.video, "livekit": fake_livekit}))
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_SAFETY_FCM_PROJECT_ID": "test-project",
            "VERIFYD_APNS_PRIVATE_KEY_FILE": __file__,
            "GOOGLE_APPLICATION_CREDENTIALS": __file__}))
        self.clock = self.enterContext(patch.object(media, "time"))
        self.clock.time.return_value = 1000
        mock_transport = self.enterContext(patch.object(httpx, "HTTPTransport"))
        self.send = mock_transport.return_value.__enter__.return_value.handle_request
        self.send.return_value = httpx.Response(200)

    def test_practice_rooms_are_school_specific(self):
        rooms = {media._room(school, CALL) for school in ("demo-school", "ccs-school", "ptg-school", "schoolfront-school", "novus-school", "clg-school", "pstech-school",
            "vivacity-school", "edana-school", "ondatasuite-school", "mcci-school", "captech-school",
            "cpsi-school", "docunav-school", "resultant-school", "veracity-school", "learn-school",
            "otop-school", "midtown-school", "upd-school", "leveldata-school", "vizor-school")}
        self.assertEqual(len(rooms), 22)
        with self.assertRaises(ValueError):
            media._room("ordinary-school", CALL)

    def test_android_push(self):
        self.assertTrue(media.ready("fcm"))
        self.assertTrue(media.push("fcm", TOKEN, SCHOOL, CALL, "audio", 1030))
        req = self.send.call_args.args[0]
        self.assertEqual(str(req.url), "https://fcm.googleapis.com/v1/projects/test-project/messages:send")
        self.assertEqual(req.headers["authorization"], "Bearer google")
        message = json.loads(req.content)["message"]
        self.assertEqual(message["android"], {"priority": "HIGH", "ttl": "30s",
                                               "restricted_package_name": "com.verifyd.safety"})
        self.assertEqual(message["data"], {"type": "school_call", "school": SCHOOL,
                                           "call_id": CALL, "media": "audio", "expires_at": "1030"})
        self.assertEqual(message["token"], TOKEN)
        self.assertTrue(self.send.return_value.is_closed)

    def test_ios_environments(self):
        for mode, host in [("voip-production", "api.push.apple.com"),
                           ("voip-sandbox", "api.sandbox.push.apple.com")]:
            with self.subTest(transport=mode):
                self.assertTrue(media.ready(mode))
                self.assertTrue(media.push(mode, TOKEN, "ccs-school", CALL, "video", 1015))
                req = self.send.call_args.args[0]
                self.assertEqual(str(req.url), f"https://{host}/3/device/{TOKEN}")
                self.assertEqual(req.headers["apns-topic"], "com.verifyd.safety.voip")
                self.assertEqual(req.headers["apns-push-type"], "voip")
                self.assertEqual(req.headers["apns-expiration"], "0")
                self.assertEqual(req.headers["authorization"], "bearer apple")
                self.assertEqual(json.loads(req.content), {"aps": {}, "school": "ccs-school",
                    "type": "school_call", "call_id": CALL, "media": "video", "expires_at": "1015"})

    def test_invalid_pushes_are_never_sent(self):
        valid = ["fcm", TOKEN, SCHOOL, CALL, "audio", 1020]
        for index, replacement in [(0, "apns-production"), (1, "abc"), (2, "real-school"),
                                   (3, "malformed"), (4, "announcement"), (5, 1000),
                                   (5, 1031), (5, 1020.5)]:
            args = valid.copy()
            args[index] = replacement
            self.assertFalse(media.push(*args))
        self.assertFalse(media.push("voip-sandbox", TOKEN + "/a", SCHOOL, CALL, "audio", 1020))
        self.clock.time.side_effect = [1000, 1021]  # request timed out during authorization
        self.assertFalse(media.push(*valid))
        self.send.assert_not_called()

    def test_no_false_success_on_provider_failure(self):
        for status in [301, 403, 410, 500]:
            self.send.return_value = httpx.Response(status)
            self.assertFalse(media.push("fcm", TOKEN, SCHOOL, CALL, "audio", 1020))
        self.send.side_effect = httpx.RequestError("provider unavailable")
        with self.assertNoLogs(level="INFO"):
            self.assertFalse(media.push("voip-sandbox", TOKEN, SCHOOL, CALL, "video", 1015))

    def test_missing_configuration(self):
        with patch.dict(os.environ, {"GOOGLE_APPLICATION_CREDENTIALS": "",
                                     "VERIFYD_APNS_PRIVATE_KEY_FILE": ""}):
            self.assertFalse(media.ready("fcm"))
            self.assertFalse(media.ready("voip-production"))
        self.video._livekit_url.return_value = "ws://insecure.invalid"
        self.assertFalse(media.ready("voip-sandbox"))
        self.assertFalse(media.ready("fcm"))
        with self.assertRaisesRegex(RuntimeError, "practice media unavailable"):
            media.connection(SCHOOL, CALL, "principal", "audio")
        self.api.AccessToken.assert_not_called()

    def test_scoped_grants(self):
        self.assertEqual(media.connection(SCHOOL, CALL, "guardian", "audio"), {
            "server_url": "wss://media.invalid", "participant_token": "synthetic"})
        self.grant.with_ttl.assert_called_once_with(timedelta(seconds=30))
        room = self.api.VideoGrants.call_args.kwargs["room"]
        self.assertRegex(room, r"^safety-practice-[a-f0-9]{64}$")
        self.assertEqual(self.api.VideoGrants.call_args.kwargs, {
            "room_join": True, "room": room, "can_subscribe": True, "can_publish": True,
            "can_publish_data": False, "can_publish_sources": ["microphone"]})
        first_identity = self.grant.with_identity.call_args.args[0]
        self.assertRegex(first_identity, r"^[a-f0-9]{64}$")
        result = media.connection(SCHOOL, CALL, "student", "audio", True)
        self.assertEqual(result["permissions"]["can_publish_sources"], ["microphone"])
        self.assertEqual(self.api.VideoGrants.call_args.kwargs["room"], room)
        self.assertNotEqual(self.grant.with_identity.call_args.args[0], first_identity)
        media.connection("ccs-school", CALL, "principal", "video")
        self.assertNotEqual(self.api.VideoGrants.call_args.kwargs["room"], room)
        self.assertEqual(self.api.VideoGrants.call_args.kwargs["can_publish_sources"],
                         ["microphone", "camera"])
        result = media.connection("ccs-school", CALL, "admin", "video", True)
        self.assertEqual(result["permissions"]["can_publish_sources"],
                         ["microphone", "camera", "screen_share"])

    def test_invalid_grants(self):
        for school, role, kind in [("district", "admin", "audio"), (SCHOOL, "teacher", "video"),
                                   (SCHOOL, "student", "radio")]:
            with self.assertRaises(ValueError):
                media.connection(school, CALL, role, kind)
        self.api.AccessToken.assert_not_called()

    def test_cleanup_isolated_and_best_effort(self):
        delete = AsyncMock()
        self.api.LiveKitAPI.return_value.__aenter__.return_value.room.delete_room = delete
        media.close_room(SCHOOL, CALL)
        self.api.DeleteRoomRequest.assert_called_once_with(room=media._room(SCHOOL, CALL))
        delete.assert_awaited_once()
        delete.side_effect = RuntimeError("temporary provider error")
        media.close_room("ccs-school", CALL)
        with self.assertRaises(ValueError):
            media.close_room("district", CALL)
        self.assertEqual(delete.await_count, 2)


if __name__ == "__main__":
    unittest.main()

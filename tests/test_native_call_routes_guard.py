"""Exercise the production router assembly without starting database-backed workers."""
import ast
import importlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient


# Resolve unconditional imports and mounts in main.py, not a second, hand-wired app.
# Import Safety's outer router before importing delivery: the outer router must
# register the device endpoints itself, even when no other test imports them.
def mounted_native_app():
    targets = {
        "trust_voice_signaling", "trust_voice_native_calls",
        "trust_voice_android_calls", "trust_voice_school_live_comms",
    }
    main = Path(__file__).resolve().parents[1] / "main.py"
    aliases = {}
    mounted = set()
    app = FastAPI()
    for node in ast.parse(main.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and node.module in targets:
            for name in node.names:
                if name.name == "router":
                    aliases[name.asname or name.name] = node.module
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if ast.unparse(call.func) != "app.include_router" or not call.args:
            continue
        module = aliases.get(ast.unparse(call.args[0]))
        if module:
            if call.keywords or len(call.args) != 1 or module in mounted:
                raise AssertionError(f"Review changed native router mounting for {module}")
            app.include_router(importlib.import_module(module).router)
            mounted.add(module)
    if mounted != targets:
        raise AssertionError(f"Missing native routers on app: {sorted(targets - mounted)}")
    return app


class NativeCallRoutes(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = mounted_native_app()
        cls.client = TestClient(cls.app)
        cls.addClassCleanup(cls.client.close)

    def test_device_registration_status_actions_and_media(self):
        paths = self.app.openapi()["paths"]
        school = "/school-safety/schools/{school}"
        required = [
            ("post", "/native-call-devices"),
            ("post", "/android-call-devices/auto-register"),
            ("put", "/android-call-devices/current/token"),
            ("post", "/native-bridge/android/intents/redeem"),
            ("get", "/native-calls/{call_id}"),
            ("get", "/android-calls/{call_id}"),
            ("post", "/native-calls/{call_id}/{action}"),
            ("post", "/android-calls/{call_id}/{action}"),
            ("put", school + "/call-devices/{installation}"),
            ("put", school + "/call-devices/{installation}/fcm-refresh"),
            ("post", school + "/calls"),
            ("get", school + "/calls/incoming"),
            ("get", school + "/calls/{call_id}"),
            ("post", school + "/calls/{call_id}/{action}"),
            ("post", school + "/calls/{call_id}/media/connection"),
        ]
        for method, path in required:
            with self.subTest(method=method, path=path):
                self.assertIn(method, paths.get("/trust-voice" + path, {}))
        for handler, path in (
            ("signaling_ws", "/ws"),
            ("android_call_media", "/android-calls/x/media"),
            ("android_resume_media", "/android-calls/x/resume-media"),
            ("ios_resume_media", "/native-calls/x/resume-media"),
        ):
            with self.subTest(socket=handler):
                params = {} if handler == "signaling_ws" else {"call_id": "x"}
                url = self.app.url_path_for(handler, **params)
                self.assertEqual(url.protocol, "websocket")
                self.assertEqual(str(url), "/trust-voice" + path)

    def test_circle_ios_actions_reach_authenticated_signaling(self):
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_NATIVE_CALLS_ENABLED": "1", "VERIFYD_TRUST_VOICE_SIGNALING_ENABLED": "1",
        }, clear=True))
        auth = self.enterContext(patch("trust_voice_native_calls._auth", return_value=({"id": "callee"}, {})))
        apply = self.enterContext(patch("trust_voice_signaling.apply_call_action", new_callable=AsyncMock))
        apply.return_value = {"ok": True}
        call_id = "tvcall_" + "a" * 32
        for action in ("answer", "decline", "end"):
            with self.subTest(action=action):
                auth.reset_mock()
                apply.reset_mock()
                result = self.client.post(f"/trust-voice/native-calls/{call_id}/{action}",
                                          headers={"Authorization": "Bearer fixture"})
                self.assertEqual(result.status_code, 200)
                auth.assert_called_once_with("Bearer fixture")
                apply.assert_awaited_once_with(call_id, "callee", "call_" + action, app_scope="circle")

    def test_safety_invite_dispatch_and_native_answer(self):
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_SAFETY_NATIVE_CALLS_ENABLED": "1", "VERIFYD_SAFETY_FCM_PROJECT_ID": "offline",
        }, clear=True))
        delivery = "trust_voice_school_call_delivery."
        db = self.enterContext(patch("database.get_db"))
        cur = db.return_value.__enter__.return_value.cursor.return_value
        cur.rowcount = 1
        cur.fetchall.return_value = [
            dict(transport=t, ciphertext="fixture", student=False) for t in ("fcm", "voip-production")
        ]
        device = self.enterContext(patch(delivery + "device_identity"))
        self.enterContext(patch("trust_voice_school_broadcasts.role", return_value=("admin", False)))
        self.enterContext(patch("trust_voice_blocking.identities_blocked", return_value=False))
        self.enterContext(patch("trust_voice_android_calls._access_token", return_value="fixture"))
        self.enterContext(patch("trust_voice_native_calls._provider_token", return_value="fixture"))
        cipher = self.enterContext(patch("trust_voice_native_calls._token_cipher"))
        cipher.return_value.decrypt.return_value = b"fixture"
        http = self.enterContext(patch(delivery + "httpx"))
        post = http.Client.return_value.__enter__.return_value.post
        url = "/trust-voice/school-safety/schools/fixture/calls"
        for media in ("audio", "video"):
            with self.subTest(media=media):
                post.reset_mock()
                device.reset_mock()
                device.side_effect = ["caller", "callee"]
                cid = str(uuid4())
                row = dict(id=cid, caller="caller", recipient="callee", media=media,
                           state="ringing", fresh=True, response_room_id=None,
                           expires_at=datetime.now(timezone.utc) + timedelta(seconds=30))
                # Activation is rechecked at invite, dispatch and answer.
                active = {"active": True}
                cur.fetchone.side_effect = [active, {"n": 0}, row, row, active, row, active,
                                            dict(row, state="accepted")]
                result = self.client.post(url, headers={"X-VeriFYD-Call-Device": "origin"},
                                          json={"request_id": str(uuid4()), "recipient_id": "callee",
                                                "media": media})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["state"], "ringing")
                self.assertEqual(post.call_count, 2)
                fcm, apns = [c.kwargs for c in post.call_args_list]
                message = fcm["json"]["message"]
                self.assertEqual(message["android"]["restricted_package_name"], "com.verifyd.safety")
                self.assertEqual(message["android"]["priority"], "HIGH")
                self.assertEqual(apns["headers"]["apns-topic"], "com.verifyd.safety.voip")
                self.assertEqual(apns["headers"]["apns-push-type"], "voip")
                for data in (message["data"], apns["json"]):
                    self.assertEqual((data["call_id"], data["media"], data["type"]),
                                     (cid, media, "school_call"))
                result = self.client.post(f"{url}/{cid}/accept",
                                          headers={"X-VeriFYD-Call-Device": "recipient"})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["state"], "accepted")
                self.assertEqual([c.args for c in device.call_args_list],
                                 [("fixture", "origin"), ("fixture", "recipient")])

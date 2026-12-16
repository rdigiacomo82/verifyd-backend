import ast
import asyncio
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
from typing import Optional
from fastapi import HTTPException, Header
from fastapi.concurrency import run_in_threadpool
import trust_voice_circle_turn as turn

class TestTurn(unittest.TestCase):
    def setUp(self):
        turn._cache.clear()
    @patch.dict(os.environ, {"VERIFYD_CIRCLE_TURN_KEY_ID": "example", "VERIFYD_CIRCLE_TURN_SECRET": "fake-test-token"})
    @patch.object(turn, "urlopen")
    def test_provider_filter_cache_and_no_long_term_key(self, open_mock):
        response = open_mock.return_value.__enter__.return_value
        response.read.return_value = json.dumps({"iceServers": [{"urls": ["stun:stun.cloudflare.com:3478"]}, {"urls": ["turn:turn.cloudflare.com:3478?transport=udp", "turns:turn.cloudflare.com:443?transport=tcp", "turn:invalid.example:3478", "turn:turn.cloudflare.com:53?transport=udp"], "username": "short-user", "credential": "short-secret"}]}).encode()
        servers = turn.get_ice_servers("call", "alice")
        self.assertEqual(len(servers), 2)
        self.assertEqual(len(servers[1]["urls"]), 2)
        self.assertNotIn("fake-test-token", json.dumps(servers))
        self.assertEqual(turn.get_ice_servers("call", "alice"), servers)
        self.assertEqual(open_mock.call_count, 1)
        self.assertEqual(turn.get_ice_servers("call", "bob"), servers)
        self.assertEqual(open_mock.call_count, 2)
    @patch.dict(os.environ, {"VERIFYD_CIRCLE_TURN_KEY_ID": "", "VERIFYD_CIRCLE_TURN_SECRET": ""})
    @patch.object(turn, "urlopen")
    def test_missing_config(self, open_mock):
        self.assertIsNone(turn.get_ice_servers("call", "alice"))
        open_mock.assert_not_called()
    @patch.dict(os.environ, {"VERIFYD_CIRCLE_TURN_KEY_ID": "example", "VERIFYD_CIRCLE_TURN_SECRET": "fake-test-token"})
    @patch.object(turn, "urlopen", side_effect=TimeoutError)
    def test_timeout_backoff(self, open_mock):
        self.assertIsNone(turn.get_ice_servers("call", "alice"))
        self.assertIsNone(turn.get_ice_servers("call", "alice"))
        self.assertEqual(open_mock.call_count, 1)

class TestRoute(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        source = (Path(__file__).resolve().parents[1] / "trust_voice_signaling.py").read_text()
        function = next(n for n in ast.parse(source).body if isinstance(n, ast.AsyncFunctionDef) and n.name == "circle_call_ice")
        function.decorator_list = []
        self.namespace = {"Optional": Optional, "Header": Header, "HTTPException": HTTPException,
            "run_in_threadpool": run_in_threadpool, "_require_enabled": MagicMock(),
            "_webrtc_enabled": lambda: True, "_identity_from_http_authorization": lambda token: {"id": "alice"},
            "_get_call_state": AsyncMock(return_value={"caller_id": "alice", "callee_id": "bob", "state": "answered"}),
            "log": MagicMock()}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<isolated route>", "exec"), self.namespace)
        self.route = self.namespace["circle_call_ice"]

    @patch.object(turn, "get_ice_servers", return_value=[{"urls": ["turns:turn.cloudflare.com:443?transport=tcp"], "username": "mock", "credential": "mock"}])
    async def test_authorized_answered_call(self, getter):
        response = await self.route("call", "Bearer mock")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        getter.assert_called_once_with("call", "alice")

    @patch.object(turn, "get_ice_servers")
    async def test_nonparticipant_and_unanswered_call_rejected(self, getter):
        self.namespace["_get_call_state"].return_value = {"caller_id": "charlie", "callee_id": "bob", "state": "answered"}
        with self.assertRaises(HTTPException) as exc:
            await self.route("call", "Bearer mock")
        self.assertEqual(exc.exception.status_code, 404)
        self.namespace["_get_call_state"].return_value = {"caller_id": "alice", "callee_id": "bob", "state": "ringing"}
        with self.assertRaises(HTTPException) as exc:
            await self.route("call", "Bearer mock")
        self.assertEqual(exc.exception.status_code, 409)
        getter.assert_not_called()

    @patch.object(turn, "get_ice_servers")
    async def test_invalid_session_rejected(self, getter):
        self.namespace["_identity_from_http_authorization"] = MagicMock(side_effect=HTTPException(401))
        with self.assertRaises(HTTPException) as exc:
            await self.route("call", "Bearer invalid")
        self.assertEqual(exc.exception.status_code, 401)
        getter.assert_not_called()

if __name__ == "__main__":
    unittest.main()

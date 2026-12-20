"""Synthetic greeting delivery route tests; no database, live accounts or network."""
import ast
import asyncio
import os
from pathlib import Path
from typing import Optional
from unittest import TestCase
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import Header, HTTPException
from fastapi.responses import Response, StreamingResponse

ROOT=Path(__file__).resolve().parents[1]

class GreetingDelivery(TestCase):
    def setUp(self):
        self.row=dict(mode="audio",storage_key="synthetic",content_type="audio/wav",updated_at="fixture")
        self.client=MagicMock()
        self.body=MagicMock()
        self.body.read.return_value=b"test"
        self.client.get_object.return_value={"Body":self.body,"ContentLength":4}
        self.scan=AsyncMock(return_value=True)
        self.auth=MagicMock(return_value=({"id":"caller"},{"id":"owner"}))
        self.read=MagicMock(return_value=self.row)
        env=dict(globals(), MAX_AUDIO_BYTES=3*1024*1024, TRUST_VOICE_BUCKET="fixture",
                 _get_attachment_client=lambda:self.client,_storage_configured=lambda:True,
                 _caller_and_target=self.auth,_owner=lambda a:{"id":"owner"},
                 _read=self.read,require_bytes_scan=self.scan)
        tree=ast.parse((ROOT/"trust_voice_voicemail_greetings.py").read_text())
        names={"play_caller_greeting_audio","play_my_greeting_audio","_verified_greeting","_stream_audio"}
        nodes=[n for n in tree.body if getattr(n,"name",None) in names]
        assert len(nodes)==4
        for n in nodes:n.decorator_list=[]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"greetings","exec"),env)
        self.caller=lambda:env["play_caller_greeting_audio"]("owner","fixture")
        self.owner=lambda:env["play_my_greeting_audio"]("fixture")
        p=patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_DELIVERY_SCAN":"1"})
        p.start();self.addCleanup(p.stop)

    def test_exact_bytes_owner_and_caller(self):
        for route in (self.owner,self.caller):
            self.scan.reset_mock()
            result=route()
            self.assertEqual(result.body,b"test")
            self.assertEqual(result.headers["cache-control"],"private, no-store")
            self.scan.assert_awaited_once_with("VOICEMAIL_GREETING",b"test")
        self.assertEqual(self.auth.call_count,2)
        self.assertEqual(self.body.close.call_count,2)

    def test_denied_before_storage(self):
        self.auth.side_effect=HTTPException(403)
        with self.assertRaises(HTTPException) as err:self.caller()
        self.assertEqual(err.exception.status_code,403)
        self.client.get_object.assert_not_called()
        self.scan.assert_not_awaited()

    def test_blocked_or_unavailable_never_returns_audio(self):
        for code in (422,503):
            self.scan.side_effect=HTTPException(code)
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,code)
        self.scan.side_effect=None
        self.scan.return_value=False
        with self.assertRaises(HTTPException) as err:self.owner()
        self.assertEqual(err.exception.status_code,503)

    def test_revoked_or_replaced_during_scan(self):
        self.auth.side_effect=[({"id":"caller"},{"id":"owner"}),HTTPException(403)]
        with self.assertRaises(HTTPException) as err:self.caller()
        self.assertEqual(err.exception.status_code,403)
        self.auth.side_effect=None
        self.read.side_effect=[self.row,dict(self.row,storage_key="changed")]
        with self.assertRaises(HTTPException) as err:self.caller()
        self.assertEqual(err.exception.status_code,409)

    def test_bad_sizes_never_scan(self):
        for size in (None,0,4*1024*1024,5):
            self.client.get_object.return_value["ContentLength"]=size
            with self.assertRaises(HTTPException) as err:self.owner()
            self.assertEqual(err.exception.status_code,503)
        self.scan.assert_not_awaited()
        self.assertEqual(self.body.close.call_count,4)

    def test_disabled_preserves_stream(self):
        self.body.iter_chunks.return_value=[b"test"]
        with patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_DELIVERY_SCAN":"0"}):
            result=self.caller()
        async def collect():
            return b"".join([p async for p in result.body_iterator])
        self.assertEqual(asyncio.run(collect()),b"test")
        self.scan.assert_not_awaited()
        self.body.close.assert_called_once()

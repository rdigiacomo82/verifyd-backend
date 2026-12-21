"""Synthetic greeting delivery route tests; no database, live accounts or network."""
import ast
import asyncio
import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional
from unittest import TestCase, skipUnless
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
        self.clock=MagicMock(return_value=100.0)
        self.enabled=MagicMock(return_value=True)
        self.ledger=MagicMock(return_value=False)
        self.cache=OrderedDict()
        env=dict(globals(), MAX_AUDIO_BYTES=3*1024*1024, TRUST_VOICE_BUCKET="fixture",
                 monotonic=self.clock, enabled=self.enabled,
                 _GREETING_VERDICTS=self.cache, _GREETING_VERDICTS_LOCK=threading.Lock(),
                 _GREETING_VERDICT_TTL=60, _GREETING_VERDICT_MAX=2,
                 _get_attachment_client=lambda:self.client,_storage_configured=lambda:True,
                 _caller_and_target=self.auth,_owner=lambda a:{"id":"owner"},
                 _read=self.read,require_bytes_scan=self.scan,exact_greeting_verdict=self.ledger)
        tree=ast.parse((ROOT/"trust_voice_voicemail_greetings.py").read_text())
        names={"play_caller_greeting_audio","play_my_greeting_audio","_verified_greeting","_stream_audio"}
        nodes=[n for n in tree.body if getattr(n,"name",None) in names]
        assert len(nodes)==4
        for n in nodes:n.decorator_list=[]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"greetings","exec"),env)
        self.caller=lambda:env["play_caller_greeting_audio"]("owner","fixture")
        self.owner=lambda:env["play_my_greeting_audio"]("fixture")
        p=patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_DELIVERY_SCAN":"1",
                                "VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE":"0",
                                "VERIFYD_VOICEMAIL_GREETING_LEDGER_PRECHECK":"0",
                                "VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_production"})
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

    def test_cache_is_exact_fixed_expiry_and_reauthorizes(self):
        with patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE":"1"}):
            self.assertEqual(self.caller().body,b"test")
            self.clock.return_value=159.0
            self.assertEqual(self.caller().body,b"test")
            self.scan.assert_awaited_once()
            self.assertEqual(self.auth.call_count,4)
            self.clock.return_value=160.0
            self.assertEqual(self.caller().body,b"test")
            self.assertEqual(self.scan.await_count,2)
            self.body.read.return_value=b"evil"
            self.scan.side_effect=HTTPException(422)
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,422)
            self.assertEqual(self.scan.await_count,3)
            self.assertEqual(len(self.cache),1)

    def test_cache_hit_never_bypasses_revocation_or_disabled_gate(self):
        with patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE":"1"}):
            self.caller()
            self.auth.side_effect=[({"id":"caller"},{"id":"owner"}),HTTPException(403)]
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,403)
            self.auth.side_effect=None
            self.enabled.return_value=False
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,503)
            self.scan.assert_awaited_once()

    @skipUnless(os.getenv("VERIFYD_TEST_REAL_MAILBOX_ENGINE") == "1",
                                     "disposable real engine only")
    def test_real_signed_engine_route_cold_warm_and_blocked(self):
        # Exercise actual route function bodies and the real byte gate; the only
        # substitutes are synthetic identities/object storage and a disk mailbox.
        # Do not use production storage, credentials or live accounts.
        import io
        import wave
        from time import perf_counter
        import upload_scan_gate as gate
        from upload_scanner.quarantine_production_candidate import scan_for_flow
        from upload_scanner.staging_runtime import EICAR
        from upload_scanner.service import scan_file
        from upload_scanner.quarantine_gate_transport import _scan_fixed_payload
        from test_quarantine_gate_transport import TransportTests
        fixture = TransportTests("test_real_engine_through_existing_gate")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.poller.scanner_limit = MAX_BYTES = 3 * 1024 * 1024
        flags = patch.dict(os.environ, {
            "VERIFYD_UPLOAD_SCANNER_TRANSPORT": "r2_production",
            "VERIFYD_UPLOAD_SCAN_VOICEMAIL_GREETING": "1",
            "VERIFYD_VOICEMAIL_GREETING_DELIVERY_SCAN": "1",
            "VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE": "1",
        })
        flags.start()
        self.addCleanup(flags.stop)
        self.enabled.side_effect = gate.enabled
        self.scan.side_effect = gate.require_bytes_scan
        # Preserve the production flow/size checks, but route the signed
        # request and verdict through the disposable local mailbox.
        def local_scan(flow, payload):
            def disk_transport(data, *, mailbox_factory, on_completed):
                # The staging adapter only accepts three tiny fixed fixtures.
                # Use the same underlying signed transport, still in a local
                # temporary DiskStore, with an exact fixture allowlist below.
                def wait(seconds):
                    fixture.elapsed += seconds
                    fixture.poller.tick()
                return _scan_fixed_payload(data, mailbox_factory=mailbox_factory,
                    clock=lambda: fixture.elapsed, sleep=wait)
            return scan_for_flow(flow, payload,
                mailbox_factory=lambda role: fixture.producer,
                transport=disk_transport)
        # Standard PCM WAV exactly at the route's 3 MiB ceiling.
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00" * (MAX_BYTES - 44))
        clean = buffer.getvalue()
        self.assertEqual(len(clean), MAX_BYTES)
        # Only the exact generated WAV and standard harmless test signature
        # may reach the real scanner in this test. No staging/runtime policy
        # is relaxed, and no production mailbox or credentials are used.
        def exact_fixture_scan(path):
            if path.stat().st_size not in (len(clean), len(EICAR)):
                return "inconclusive"
            if path.read_bytes() not in (clean, EICAR):
                return "inconclusive"
            return scan_file(path)
        fixture.poller.scan = exact_fixture_scan
        self.body.read.return_value = clean
        self.client.get_object.return_value["ContentLength"] = len(clean)
        with patch("upload_scanner.quarantine_production_candidate.scan_for_flow",
                   side_effect=local_scan) as scanner:
            start = perf_counter()
            self.assertEqual(self.caller().body, clean)
            cold = perf_counter() - start
            start = perf_counter()
            self.assertEqual(self.caller().body, clean)
            warm = perf_counter() - start
            scanner.assert_called_once()
            self.assertEqual(self.auth.call_count, 4)
            self.body.read.return_value = EICAR
            self.client.get_object.return_value["ContentLength"] = len(EICAR)
            start = perf_counter()
            with self.assertRaises(HTTPException) as err:
                self.caller()
            self.assertEqual(err.exception.status_code, 422)
            blocked = perf_counter() - start
            self.assertEqual(scanner.call_count, 2)
            self.assertEqual(len(self.cache), 1)
        print(f"VERIFYD_GREETING_ISOLATED_REAL_ENGINE cold={cold:.3f}s warm={warm:.3f}s blocked={blocked:.3f}s", flush=True)

    def test_cache_bounded_and_changed_version_rescanned(self):
        with patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE":"1"}):
            for index in range(3):
                self.row["updated_at"]=str(index)
                self.caller()
            self.assertEqual(self.scan.await_count,3)
            self.assertEqual(len(self.cache),2)
            self.row["updated_at"]="0"
            self.caller()
            self.assertEqual(self.scan.await_count,4)

    def test_ledger_preverification_still_reauthorizes_and_hold_wins(self):
        with patch.dict(os.environ,{"VERIFYD_VOICEMAIL_GREETING_LEDGER_PRECHECK":"1",
                                    "VERIFYD_VOICEMAIL_GREETING_VERDICT_CACHE":"1"}):
            self.client.get_object.return_value["ETag"]="fixture-version"
            self.ledger.return_value=True
            self.assertEqual(self.caller().body,b"test")
            self.assertEqual(self.auth.call_count,2)
            self.ledger.assert_called_once_with("fixture","synthetic","fixture-version",b"test")
            self.scan.assert_not_awaited()
            self.ledger.return_value=False
            self.assertEqual(self.caller().body,b"test")
            self.scan.assert_awaited_once()
            self.ledger.side_effect=HTTPException(422)
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,422)
            self.ledger.side_effect=HTTPException(503)
            with self.assertRaises(HTTPException) as err:self.caller()
            self.assertEqual(err.exception.status_code,503)
            self.scan.assert_awaited_once()

class GreetingLedger(TestCase):
    def test_exact_fresh_digest_only_and_fail_closed(self):
        from upload_scanner.greeting_ledger import exact_greeting_verdict
        from upload_scanner.legacy_r2_audit import key_hash
        bucket="verifyd-trust-voice-private"
        key="trust-voice/voicemail-greetings/synthetic/greeting.wav"
        payload=b"synthetic"
        digest=hashlib.sha256(payload).hexdigest()
        connect=MagicMock()
        cursor=connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        def check(row):
            cursor.fetchone.return_value=row
            return exact_greeting_verdict(bucket,key,"version",payload,connect=connect)
        self.assertTrue(check(dict(scan_verdict="no_detection",content_sha256=digest,fresh=True)))
        self.assertEqual(cursor.execute.call_args.args[1],(24,bucket,key_hash(key),key_hash("version"),len(payload)))
        self.assertFalse(check(None))
        self.assertFalse(check(dict(scan_verdict="no_detection",content_sha256="other",fresh=True)))
        self.assertFalse(check(dict(scan_verdict="no_detection",content_sha256=digest,fresh=False)))
        with self.assertRaises(HTTPException) as err:
            check(dict(scan_verdict="blocked_by_policy",content_sha256="other",fresh=False))
        self.assertEqual(err.exception.status_code,422)
        connect.side_effect=RuntimeError("fixture database unavailable")
        with self.assertRaises(HTTPException) as err:
            exact_greeting_verdict(bucket,key,"version",payload,connect=connect)
        self.assertEqual(err.exception.status_code,503)
        self.assertFalse(exact_greeting_verdict(bucket,"unrelated", "version",payload,connect=connect))

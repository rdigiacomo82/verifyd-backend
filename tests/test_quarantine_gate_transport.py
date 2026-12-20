"""Exercise the existing gate -> mailbox -> poller -> authenticated verdict.

Synthetic storage and fake engine outcomes here, no production files or
credentials. The engine's real ClamAV fixture tests run separately in CI.
"""
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException

import upload_scan_gate as gate
from upload_scanner.quarantine_gate_transport import scan_payload, validation_mailbox, _scan_fixed_payload
from upload_scanner.quarantine_mailbox import Mailbox, Rejected, object_key
from upload_scanner.quarantine_worker_candidate import ValidationPoller
from upload_scanner.staging_runtime import BENIGN, EICAR
from test_quarantine_mailbox import DiskStore

class TransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env=patch.dict(os.environ, {
            "VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_validation",
            "VERIFYD_RUN_R2_VALIDATION_TRANSPORT":"1",
            "RENDER_SERVICE_NAME":"verifyd-upload-producer-staging",
        },clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=DiskStore(self.temp.name)
        self.now=1800000000
        self.elapsed=0
        self.engine_calls=0
        self.producer=Mailbox(self.store,b"r"*32,b"s"*32,lambda:self.now)
        self.scanner=Mailbox(self.store,b"r"*32,b"s"*32,lambda:self.now)
        def page(cursor,limit):
            root=self.store.root/"mailbox-v1"/"request"
            keys=["mailbox-v1/request/"+x.name for x in sorted(root.iterdir())] if root.exists() else []
            remaining=[x for x in keys if not cursor or x>cursor]
            return remaining[:limit], remaining[limit-1] if len(remaining)>limit else None
        def engine(path):
            self.engine_calls+=1
            if path.read_bytes()==BENIGN:return "no_detection"
            if path.read_bytes()==EICAR:return "blocked"
            return "inconclusive"
        self.poller=ValidationPoller(self.scanner,page,
            lambda k:self.store.path(k).exists(),engine,scanner_limit=1024)

    def bridge(self,payload):
        def wait(seconds):
            self.elapsed+=seconds
            self.poller.tick()
        return scan_payload(payload,mailbox_factory=lambda role:self.producer,
                            clock=lambda:self.elapsed,sleep=wait)

    async def test_all_existing_gate_flags_accept_benign_reject_antivirus_fixture(self):
        with patch("upload_scanner.quarantine_gate_transport.scan_payload",side_effect=self.bridge):
            for flow in sorted(gate.FLOWS):
                flag="VERIFYD_UPLOAD_SCAN_"+flow
                with patch.dict(os.environ,{flag:"1"}):
                    self.assertTrue(await gate.require_bytes_scan(flow,BENIGN))
                    with self.assertRaises(HTTPException) as ctx:
                        await gate.require_bytes_scan(flow,EICAR)
                    self.assertEqual(ctx.exception.status_code,422)
        self.assertEqual(self.engine_calls,2*len(gate.FLOWS))

    @unittest.skipUnless(os.getenv("VERIFYD_TEST_REAL_MAILBOX_ENGINE") == "1",
                         "real ClamAV only in disposable scanner container")
    async def test_real_engine_through_existing_gate(self):
        from upload_scanner.staging_runtime import synthetic_scan
        self.poller.scan=synthetic_scan
        with patch.dict(os.environ,{"VERIFYD_UPLOAD_SCAN_CIRCLE_ATTACHMENT":"1"}),\
             patch("upload_scanner.quarantine_gate_transport.scan_payload",side_effect=self.bridge):
            self.assertTrue(await gate.require_bytes_scan("CIRCLE_ATTACHMENT",BENIGN))
            with self.assertRaises(HTTPException) as ctx:
                await gate.require_bytes_scan("CIRCLE_ATTACHMENT",EICAR)
            self.assertEqual(ctx.exception.status_code,422)

    async def test_existing_path_gate_uses_exact_inspected_bytes(self):
        target=Path(self.temp.name)/"input"
        target.write_bytes(BENIGN);target.chmod(0o600)
        with patch.dict(os.environ,{"VERIFYD_UPLOAD_SCAN_CIRCLE_ATTACHMENT":"1"}),\
             patch("upload_scanner.quarantine_gate_transport.scan_payload",side_effect=self.bridge):
            self.assertTrue(await gate.require_path_scan("CIRCLE_ATTACHMENT",target))
            target.write_bytes(EICAR)
            with self.assertRaises(HTTPException):
                await gate.require_path_scan("CIRCLE_ATTACHMENT",target,discard_on_error=True)
        self.assertFalse(target.exists())

    async def test_pending_and_arbitrary_content_do_not_pass(self):
        self.elapsed=0
        def pending(payload):
            def wait(seconds):self.elapsed+=seconds
            return scan_payload(payload,mailbox_factory=lambda role:self.producer,
                                clock=lambda:self.elapsed,sleep=wait)
        with patch.dict(os.environ,{"VERIFYD_UPLOAD_SCAN_CIRCLE_ATTACHMENT":"1"}),\
             patch("upload_scanner.quarantine_gate_transport.scan_payload",side_effect=pending):
            for payload in (BENIGN,b"arbitrary user content"):
                with self.assertRaises(HTTPException) as ctx:
                    await gate.require_bytes_scan("CIRCLE_ATTACHMENT",payload)
                self.assertEqual(ctx.exception.status_code,503)
        self.assertEqual(self.engine_calls,0)

    async def test_disabled_flow_does_not_activate_transport(self):
        with patch("upload_scanner.quarantine_gate_transport.scan_payload") as probe:
            self.assertFalse(await gate.require_bytes_scan("CIRCLE_ATTACHMENT",b"original unchanged"))
            probe.assert_not_called()

    def test_completed_cleanup_only_after_signed_verdict(self):
        from unittest.mock import Mock
        callback = Mock()
        def wait(seconds):
            self.elapsed += seconds
            self.poller.tick()
        result = _scan_fixed_payload(BENIGN, mailbox_factory=lambda role:self.producer,
            clock=lambda:self.elapsed, sleep=wait, on_completed=callback)
        self.assertEqual(result["status"], "no_detection")
        callback.assert_called_once()
        mailbox, job = callback.call_args.args
        self.assertIs(mailbox, self.producer)
        self.assertEqual(mailbox.verdict(job), "no_detection")

    def test_pending_never_cleans_inflight_request(self):
        from unittest.mock import Mock
        callback = Mock()
        def wait(seconds):
            self.elapsed += seconds
        with self.assertRaises(Rejected):
            _scan_fixed_payload(BENIGN, mailbox_factory=lambda role:self.producer,
                clock=lambda:self.elapsed, sleep=wait,on_completed=callback)
        callback.assert_not_called()

    def test_cleanup_failure_does_not_undo_verified_result(self):
        from unittest.mock import Mock
        callback = Mock(side_effect=OSError)
        def wait(seconds):
            self.elapsed += seconds
            self.poller.tick()
        with self.assertLogs("upload_scanner.quarantine_gate_transport",level="WARNING") as logs:
            result = _scan_fixed_payload(EICAR, mailbox_factory=lambda role:self.producer,
                clock=lambda:self.elapsed, sleep=wait,on_completed=callback)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(len(logs.records),1)
        self.assertEqual(logs.records[0].getMessage(),"Upload security temporary copy cleanup deferred")

    def test_validation_config_refuses_production(self):
        with patch.dict(os.environ,{"RENDER_SERVICE_NAME":"verifyd-backend"}):
            with self.assertRaises(Rejected): validation_mailbox("producer")
        with self.assertRaises(Rejected): validation_mailbox("scanner")

if __name__=="__main__":
    unittest.main()

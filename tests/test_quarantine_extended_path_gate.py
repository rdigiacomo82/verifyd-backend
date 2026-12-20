import asyncio
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from upload_scanner import extended_path_gate as gate

class PathGate(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path=Path(self.folder.name)/"sample";self.path.write_bytes(b"safe");self.path.chmod(0o600)
        env={"VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS":"1","VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_production"}
        self.env=patch.dict(os.environ,env);self.env.start();self.addCleanup(self.env.stop)

    def test_exact_and_changed(self):
        blob=self.path.read_bytes()
        job=SimpleNamespace(size=len(blob),sha256=hashlib.sha256(blob).hexdigest(),job_id="synthetic")
        cleanup=[]
        mb=SimpleNamespace(submit=lambda *_,**__:job,
            verdict=lambda _: "no_detection",
            store=SimpleNamespace(cleanup_completed_job=cleanup.append))
        self.assertEqual(gate.inspect(self.path,mailbox_factory=lambda:mb),"no_detection")
        self.assertEqual(cleanup,["synthetic"])
        self.path.write_bytes(b"evil")
        with self.assertRaises(ValueError):
            gate.inspect(self.path,mailbox_factory=lambda:mb)

    def test_blocked_unavailable_and_safe(self):
        for verdict, code in [("blocked",422),("inconclusive",503),("no_detection",None)]:
            with patch.object(gate,"inspect",return_value=verdict):
                if code is None:self.assertTrue(gate.require("PHOTO",self.path))
                else:
                    with self.assertRaises(HTTPException) as error:gate.require("PHOTO",self.path)
                    self.assertEqual(error.exception.status_code,code)
    def test_no_reduced_limit_and_no_false_clean(self):
        with patch.object(gate,"limit",return_value=3),patch.object(gate,"inspect") as inspect:
            self.assertFalse(gate.require("VIDEO",self.path))
            inspect.assert_not_called()
    def test_disabled_flow_unchanged(self):
        with patch.object(gate,"inspect") as inspect:
            self.assertFalse(gate.require("PROFILE_MEDIA",self.path))
            inspect.assert_not_called()
    def test_reject_symlink(self):
        link=self.path.with_name("link");link.symlink_to(self.path)
        with self.assertRaises(HTTPException):gate.require("PHOTO",link)
    def test_existing_route_hook_fail_closed_cleanup(self):
        from upload_scan_gate import require_path_scan
        with patch.object(gate,"inspect",return_value="blocked"):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(require_path_scan("PHOTO",self.path,discard_on_error=True))
            self.assertEqual(error.exception.status_code,422)
            self.assertFalse(self.path.exists())
    def test_large_flag(self):
        with patch.dict(os.environ,{"VERIFYD_UPLOAD_SCAN_EXTENDED_LARGE":"1"}):self.assertEqual(gate.limit(),500*1024**2)

if __name__=="__main__":unittest.main()

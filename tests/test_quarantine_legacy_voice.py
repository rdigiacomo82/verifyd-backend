import hashlib
import unittest
from unittest.mock import AsyncMock,Mock
from upload_scanner.legacy_voice_audit import inspect,BUCKET
from fastapi import HTTPException

class LegacyVoiceTests(unittest.TestCase):
    def setUp(self):
        self.raw=b"synthetic"
        aid="tvatt_"+"a"*32
        self.row=(aid,"trust-voice/attachments/conversation/"+aid+".txt",len(self.raw),hashlib.sha256(self.raw).hexdigest())
        self.client=Mock()
        self.head={"ContentLength":len(self.raw),"ETag":'"123"'}
        self.client.head_object.return_value=self.head
        self.body=Mock()
        self.body.read.return_value=self.raw
        self.client.get_object.return_value={**self.head,"Body":self.body}
        self.scan=AsyncMock(return_value=True)
    def test_version_and_digest_verified(self):
        self.assertEqual(inspect(self.row,self.client,self.scan),"no_detection")
        self.scan.assert_awaited_once_with("CIRCLE_ATTACHMENT",self.raw)
        self.client.get_object.assert_called_once_with(Bucket=BUCKET,Key=self.row[1],IfMatch='"123"')
        self.body.close.assert_called_once()
    def test_no_scan_if_wrong_digest(self):
        self.body.read.return_value=b"x"*len(self.raw)
        self.assertEqual(inspect(self.row,self.client,self.scan),"digest_mismatch")
        self.scan.assert_not_awaited()
    def test_no_scan_if_alternate_bucket(self):
        self.assertEqual(inspect(self.row,self.client,self.scan,"other"),"invalid_metadata")
        self.client.head_object.assert_not_called()
    def test_version_changes_are_not_clean(self):
        self.client.head_object.side_effect=[self.head,{**self.head,"ETag":'"234"'}]
        self.assertEqual(inspect(self.row,self.client,self.scan),"changed_during_scan")
    def test_blocked_and_unavailable_are_not_clean(self):
        for status,verdict in [(422,"blocked"),(503,"scanner_unavailable")]:
            self.scan.side_effect=HTTPException(status)
            self.assertEqual(inspect(self.row,self.client,self.scan),verdict)

class ExistingVoiceGuardTests(unittest.TestCase):
    def test_download_denies_blocked_only_after_membership(self):
        import ast
        from pathlib import Path
        from typing import Optional
        from fastapi import Header
        from fastapi.responses import StreamingResponse
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/"trust_voice_attachments.py").read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="download_attachment")
        fn.decorator_list=[]; tree.body=[fn]
        membership=Mock(); storage=Mock()
        storage.return_value.get_object.return_value={"Body":Mock()}
        ns={"Optional":Optional,"Header":Header,"HTTPException":HTTPException,
            "_require_enabled":lambda:None,"_identity_from_bearer":lambda a:{"id":"synthetic"},
            "_require_attachment_member":membership,"_storage_configured":lambda:True,
            "_get_attachment_client":storage,"TRUST_VOICE_BUCKET":BUCKET,"StreamingResponse":StreamingResponse}
        exec(compile(tree,"<actual Voice download>","exec"),ns)
        route=ns["download_attachment"]
        membership.side_effect=HTTPException(404)
        with self.assertRaises(HTTPException) as ctx:route("synthetic","token")
        self.assertEqual(ctx.exception.status_code,404)
        storage.assert_not_called()
        membership.side_effect=None
        membership.return_value={"malware_status":"blocked"}
        with self.assertRaises(HTTPException) as ctx:route("synthetic","token")
        self.assertEqual(ctx.exception.status_code,422)
        storage.assert_not_called()
        for status in ("not_scanned","clean"):
            storage.reset_mock()
            membership.return_value={"malware_status":status,"storage_key":"synthetic","filename":"synthetic.txt"}
            self.assertIsInstance(route("synthetic","token"),StreamingResponse)
            storage.assert_called_once()

    def test_upload_retains_original_status_until_explicit_true_and_guard_precedes_parsing(self):
        import ast
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        def function(file,name):
            tree=ast.parse((root/file).read_text())
            return ast.unparse(next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name))
        upload=function("trust_voice_attachments.py","send_attachment")
        self.assertLess(upload.index("scan_verified = await require_path_scan"),upload.index("validate_attachment_content("))
        self.assertIn("if scan_verified is True:",upload)
        self.assertIn("SET malware_status='clean'",upload)
        for file,name in [("trust_voice_attachment_analysis.py","process_trust_voice_attachment_analysis"),
                          ("trust_voice_voicemail_intelligence.py","process_voicemail_review")]:
            worker=function(file,name)
            self.assertLess(worker.index("attachment_security_blocked"),worker.index("download_file("))
            self.assertLess(worker.index("download_file("),worker.index("validate_attachment_content("))

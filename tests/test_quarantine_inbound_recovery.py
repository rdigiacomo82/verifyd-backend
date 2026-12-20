"""AST-isolated tests of actual provider recovery transport; no external mail/DB."""
import ast
from contextlib import contextmanager
import sys
from types import SimpleNamespace
import asyncio
import hashlib
import os
import re
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, Mock, patch
import uuid
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]

class RecoveryTransportTests(unittest.TestCase):
    def setUp(self):
        self.body=b"synthetic attachment"
        self.provider="provider-123456789012"
        self.record={"filename":"synthetic.txt","size":len(self.body),"id":"attachment-123456789012",
                     "download_url":"https://example.invalid/fixture","content_type":"text/plain"}
        self.valid=Mock(return_value="text/plain")
        self.client=Mock()
        self.db=Mock()
        self.ns={"asyncio":asyncio,"hashlib":hashlib,"os":os,"re":re,"uuid":uuid,
            "HTTPException":HTTPException,"MAX_FILES":3,"MAX_TOTAL_BYTES":16*1024*1024,
            "MAX_FILE_BYTES":8*1024*1024,"ALLOWED_EXTENSIONS":{".txt"},
            "_RESEND_ID":re.compile(r"^[A-Za-z0-9-]{15,90}$"),
            "_received_list":Mock(return_value=[self.record]),
            "_download_received_file":Mock(return_value=self.body),"_valid_bytes":self.valid,
            "_get_attachment_client":Mock(return_value=self.client),
            "TRUST_VOICE_BUCKET":"synthetic-only","log":Mock()}
        tree=ast.parse((ROOT/"trust_voice_circle_email_transport.py").read_text())
        names={"_safe_name","fetch_inbound_attachment_files","persist_inbound_attachments"}
        tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        exec(compile(tree,"<actual transport functions>","exec"),self.ns)
        self.fetch=self.ns["fetch_inbound_attachment_files"]
        self.persist=self.ns["persist_inbound_attachments"]

    def test_unscanned_provider_paths_remain_unchanged_when_off(self):
        with patch("upload_scan_gate.require_bytes_scan",new_callable=AsyncMock) as scan:
            files,omitted=self.fetch(self.provider,[{"recover":True}])
            scan.assert_not_called()
        self.assertEqual(omitted,0)
        self.assertNotIn("_verified_scan_sha256",files[0])

    def test_scan_precedes_parser_and_marks_exact_bytes(self):
        async def scan(flow,data):
            self.valid.assert_not_called()
            self.assertEqual((flow,data),("CIRCLE_EMAIL",self.body))
            return True
        with patch("upload_scan_gate.require_bytes_scan",side_effect=scan):
            files,omitted=self.fetch(self.provider,[{"recover":True}],scan_recovery=True)
        self.assertEqual((omitted,files[0]["_verified_scan_sha256"]),(0,hashlib.sha256(self.body).hexdigest()))
        self.persist(self.db,files=files,owner_id="owner-a",mail_id="mail-a",stamp="synthetic",require_scanned=True)
        self.assertEqual(self.client.put_object.call_args.kwargs["Body"],self.body)
        self.assertIn("'external','clean'",self.db.cursor.return_value.execute.call_args.args[0])

    def test_detected_attachment_omitted_and_never_parsed(self):
        with patch("upload_scan_gate.require_bytes_scan",side_effect=HTTPException(422)):
            files,omitted=self.fetch(self.provider,[{"recover":True}],scan_recovery=True)
        self.assertEqual((files,omitted),([],1))
        self.valid.assert_not_called()
        self.client.put_object.assert_not_called()

    def test_scanner_unavailable_or_disabled_fails_closed(self):
        for args in ({"side_effect":HTTPException(503)},{"return_value":False}):
            with patch("upload_scan_gate.require_bytes_scan",new_callable=AsyncMock,**args):
                with self.assertRaises(HTTPException) as ctx:
                    self.fetch(self.provider,[{"recover":True}],scan_recovery=True)
                self.assertEqual(ctx.exception.status_code,503)
        self.valid.assert_not_called()

    def test_missing_or_changed_verified_bytes_cannot_persist(self):
        for marker in ("invalid",None):
            file={"filename":"synthetic.txt","bytes":self.body,"content_type":"text/plain",
                  "_verified_scan_sha256":marker}
            with self.assertRaises(HTTPException):
                self.persist(self.db,files=[file],owner_id="owner-a",mail_id="mail-a",
                             stamp="synthetic",require_scanned=True)
        self.client.put_object.assert_not_called()

class RecoveryRouteBoundaryTests(unittest.TestCase):
    def test_recovery_checks_owner_before_scan_and_rechecks_before_write(self):
        tree=ast.parse((ROOT/"trust_voice_circle_email.py").read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="recover_inbound_attachments")
        fn.decorator_list=[]
        tree.body=[fn]
        opened=[0]; reads=[0]; events=[]; authorized=[True]
        db=Mock(); cursor=db.cursor.return_value
        def fetchone():
            reads[0]+=1
            return {"provider_email_id":"provider-123456789012"} if authorized[0] else None
        cursor.fetchone.side_effect=fetchone
        @contextmanager
        def get_db():
            opened[0]+=1
            try:yield db
            finally:opened[0]-=1
        def fail(code,message,status):
            raise HTTPException(status, detail=code)
        def fetch(pid,advertised,**kwargs):
            self.assertEqual(opened[0],0)
            self.assertEqual(kwargs,{"scan_recovery":True})
            events.append("scan")
            return [{"query":"synthetic"}],0
        def persist(db,**kwargs):
            self.assertEqual(opened[0],1)
            self.assertGreaterEqual(reads[0],2)
            self.assertTrue(kwargs["require_scanned"])
            self.assertEqual(kwargs["owner_id"],"owner-a")
            events.append("persist")
            return []
        transport=SimpleNamespace(_RESEND_ID=re.compile(r"^[A-Za-z0-9-]{15,90}$"),
            fetch_inbound_attachment_files=Mock(side_effect=fetch),
            persist_inbound_attachments=Mock(side_effect=persist))
        inbound=SimpleNamespace(ensure_inbound_schema=lambda:None)
        from typing import Optional
        from fastapi import Header
        ns={"feature":lambda:None,"enabled":lambda name:True,"_storage_configured":lambda:True,
            "Header":Header,"Optional":Optional,"MailRecoverAttachments":object,
            "fail":fail,"re":re,"os":os,"_identity_from_bearer":lambda a:{"id":"owner-a"},
            "schema":lambda:None,"get_db":get_db,"files_for":lambda db,ids:{},
            "utc":lambda:"synthetic"}
        exec(compile(tree,"<actual recovery route>","exec"),ns)
        route=ns["recover_inbound_attachments"]
        with patch.dict(sys.modules,{"trust_voice_circle_email_inbound":inbound,
                  "trust_voice_circle_email_transport":transport}), \
             patch.dict(os.environ,{"VERIFYD_CIRCLE_EMAIL_RECOVERY_SCAN_ENFORCED":"1"}):
            args=("tvcmail_"+"a"*32,SimpleNamespace(acknowledge_unscanned=True),"synthetic-token")
            authorized[0]=False
            with self.assertRaises(HTTPException) as ctx:route(*args)
            self.assertEqual(ctx.exception.status_code,404)
            transport.fetch_inbound_attachment_files.assert_not_called()
            authorized[0]=True; reads[0]=0
            self.assertEqual(route(*args)["status"],"recovered")
            self.assertEqual(events,["scan","persist"])

if __name__=="__main__":
    unittest.main()

class ExistingEmailScanMetadataTests(unittest.TestCase):
    def test_download_blocks_only_after_owner_check_and_before_storage(self):
        tree=ast.parse((ROOT/"trust_voice_circle_email.py").read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="download_file")
        fn.decorator_list=[]; tree.body=[fn]
        from typing import Optional
        from fastapi import Header, Query
        from fastapi.responses import StreamingResponse
        db=Mock()
        @contextmanager
        def get_db():
            yield db
        client=Mock()
        def fail(code,message,status):
            raise HTTPException(status, detail=code)
        ns={"Optional":Optional,"Header":Header,"Query":Query,"feature":lambda:None,
            "_identity_from_bearer":lambda a:{"id":"owner-a"},"schema":lambda:None,
            "get_db":get_db,"fail":fail,"re":re,
            "_get_attachment_client":client,"TRUST_VOICE_BUCKET":"test-only",
            "StreamingResponse":StreamingResponse}
        exec(compile(tree,"<actual download route>","exec"),ns)
        route=ns["download_file"]
        db.cursor.return_value.fetchone.return_value=None
        with self.assertRaises(HTTPException) as ctx:route("file-a","token",True)
        self.assertEqual(ctx.exception.status_code,404)
        client.assert_not_called()
        for source in ("external","internal"):
            db.cursor.return_value.fetchone.return_value={"owner_id":"owner-a","mail_id":"mail-a",
                  "scan_status":"blocked","source":source}
            with self.assertRaises(HTTPException) as ctx:route("file-a","token",True)
            self.assertEqual(ctx.exception.status_code,422)
            client.assert_not_called()

    def test_direct_upload_marks_only_real_scanner_success(self):
        tree=ast.parse((ROOT/"trust_voice_circle_email.py").read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=="upload_file")
        fn.decorator_list=[]; tree.body=[fn]
        from typing import Optional
        from fastapi import Header, File, UploadFile
        import tempfile
        db=Mock(); client=Mock()
        @contextmanager
        def get_db():yield db
        def fail(code,message,status):raise HTTPException(status,detail=code)
        gate=AsyncMock()
        ns={"Optional":Optional,"Header":Header,"File":File,"UploadFile":UploadFile,
            "feature":lambda:None,"_identity_from_bearer":lambda a:{"id":"owner-a"},
            "schema":lambda:None,"_storage_configured":lambda:True,"get_db":get_db,"fail":fail,
            "os":os,"hashlib":hashlib,"uuid":uuid,"tempfile":tempfile,
            "ALLOWED_FILES":{".txt"},"MAX_FILE_BYTES":1024,
            "require_bytes_scan":gate,"validate_attachment_content":lambda *a,**k:{"content_type":"text/plain"},
            "_get_attachment_client":lambda:client,"TRUST_VOICE_BUCKET":"test-only","utc":lambda:"synthetic"}
        exec(compile(tree,"<actual upload route>","exec"),ns)
        file=SimpleNamespace(filename="synthetic.txt",content_type="text/plain",read=AsyncMock(return_value=b"synthetic"))
        for result,want in ((False,False),(True,True)):
            db.reset_mock(); gate.return_value=result
            asyncio.run(ns["upload_file"](file,"token"))
            statements=[x.args[0] for x in db.cursor.return_value.execute.call_args_list]
            self.assertEqual(any("SET scan_status='clean'" in x for x in statements),want)
        gate.side_effect=HTTPException(422)
        client.reset_mock()
        with self.assertRaises(HTTPException):asyncio.run(ns["upload_file"](file,"token"))
        client.put_object.assert_not_called()
import hashlib
import unittest
from unittest.mock import AsyncMock, Mock
from upload_scanner.legacy_email_audit import inspect, run, BUCKET

class TestLegacyScan(unittest.TestCase):
    def setUp(self):
        self.raw=b"synthetic fixture"
        fid="tvcfile_"+"a"*32
        self.row=(fid,"circle-email/owner/"+fid+".txt",len(self.raw),hashlib.sha256(self.raw).hexdigest())
        self.client=Mock()
        self.meta={"ETag":'"abc"', "ContentLength":len(self.raw)}
        self.client.head_object.return_value=self.meta
        self.body=Mock()
        self.body.read.return_value=self.raw
        self.client.get_object.return_value={**self.meta,"Body":self.body}
        self.scan=AsyncMock(return_value=True)

    def test_exact_object(self):
        self.assertEqual(inspect(self.row,self.client,self.scan),"no_detection")
        self.scan.assert_awaited_once_with("CIRCLE_EMAIL",self.raw)
        self.client.get_object.assert_called_once_with(Bucket=BUCKET,Key=self.row[1],IfMatch='"abc"')
        self.body.close.assert_called_once()

    def test_wrong_hash_never_scans(self):
        self.body.read.return_value=b"x"*len(self.raw)
        self.assertEqual(inspect(self.row,self.client,self.scan),"digest_mismatch")
        self.scan.assert_not_awaited()

    def test_wrong_bucket_never_reads(self):
        self.assertEqual(inspect(self.row,self.client,self.scan,"unrelated-bucket"),"invalid_metadata")
        self.client.head_object.assert_not_called()

    def test_changed_version_never_accepted(self):
        self.client.head_object.side_effect=[self.meta,{**self.meta,"ETag":'"def"'}]
        self.assertEqual(inspect(self.row,self.client,self.scan),"changed_during_scan")

    def test_blocked_or_outage_does_not_pass(self):
        from fastapi import HTTPException
        for status,label in [(422,"blocked"),(503,"scanner_unavailable")]:
            self.scan.side_effect=HTTPException(status)
            self.assertEqual(inspect(self.row,self.client,self.scan),label)


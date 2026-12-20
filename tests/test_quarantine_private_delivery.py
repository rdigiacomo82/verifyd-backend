import ast
import asyncio
import hashlib
import os
from pathlib import Path
import re
import unittest
from typing import Optional
from unittest.mock import MagicMock, patch
from fastapi import Header, Query, HTTPException
from fastapi.responses import StreamingResponse
from upload_scan_gate import enabled as scan_enabled
from upload_scanner.private_delivery import verified_payload

ROOT = Path(__file__).resolve().parents[1]


class PrivateDelivery(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"VERIFYD_UPLOAD_SCAN_CIRCLE_EMAIL":"1",
                                        "VERIFYD_UPLOAD_SCAN_CIRCLE_ATTACHMENT":"1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.row=dict(owner_id="alice",mail_id="mail",storage_key="synthetic",filename="sample",
                      byte_size=4,size_bytes=4,sha256=hashlib.sha256(b"test").hexdigest(),
                      scan_status="not_scanned",source="external",malware_status="not_scanned")
        self.client=MagicMock()
        self.body=MagicMock()
        self.body.iter_chunks.return_value=[b"test"]
        self.client.get_object.return_value={"Body":self.body,"ContentLength":4}

    def route(self,mail):
        file,name=(("trust_voice_circle_email.py","download_file") if mail else
                   ("trust_voice_attachments.py","download_attachment"))
        fn=next(n for n in ast.parse((ROOT/file).read_text()).body if getattr(n,"name",None)==name)
        fn.decorator_list=[]
        def fail(code,msg,status):
            raise HTTPException(status,detail=code)
        def member(fid,uid):
            if uid!="alice":raise HTTPException(403)
            return self.row
        db=MagicMock()
        cur=db.return_value.__enter__.return_value.cursor.return_value
        cur.fetchone.side_effect=lambda:self.row if cur.execute.call_args.args[1]==("file","alice","alice") else None
        env=dict(globals(),feature=lambda:None,schema=lambda:None,get_db=db,fail=fail,
                 _identity_from_bearer=lambda token:{"id":token},_require_enabled=lambda:None,
                 _require_attachment_member=member,_storage_configured=lambda:True,
                 TRUST_VOICE_BUCKET="fixture",_get_attachment_client=lambda:self.client)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),file,"exec"),env)
        return lambda uid:env[name]("file",uid,True) if mail else env[name]("file",uid)

    def test_both_routes(self):
        async def collect(resp):
            return b"".join([part async for part in resp.body_iterator])
        for mail in (True,False):
            route=self.route(mail)
            self.client.reset_mock()
            with patch("upload_scanner.private_delivery.require_bytes_scan") as scan:
                with self.assertRaises(HTTPException) as ctx:route("bob")
                self.assertIn(ctx.exception.status_code,(403,404))
                self.client.get_object.assert_not_called()
                scan.assert_not_called()
                scan.return_value=True
                self.assertEqual(asyncio.run(collect(route("alice"))),b"test")
                scan.assert_awaited_once()
                for status in (422,503):
                    scan.side_effect=HTTPException(status)
                    with self.assertRaises(HTTPException) as ctx:route("alice")
                    self.assertEqual(ctx.exception.status_code,status)
                scan.side_effect=None
                scan.return_value=False
                with self.assertRaises(HTTPException) as ctx:route("alice")
                self.assertEqual(ctx.exception.status_code,503)

    def test_digest_and_revocation(self):
        for mail in (True,False):
            route=self.route(mail)
            with patch("upload_scanner.private_delivery.require_bytes_scan") as scan:
                self.body.iter_chunks.return_value=[b"edit"]
                with self.assertRaises(HTTPException) as ctx:route("alice")
                self.assertEqual(ctx.exception.status_code,503)
                scan.assert_not_called()
                self.body.iter_chunks.return_value=[b"test"]
                original=self.row
                def revoke(*args):
                    self.row=dict(original,storage_key="replaced")
                    return True
                scan.side_effect=revoke
                with self.assertRaises(HTTPException) as ctx:route("alice")
                self.assertEqual(ctx.exception.status_code,409)
                self.row=original

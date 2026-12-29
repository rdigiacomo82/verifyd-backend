"""No-network verification of conditional uploads and the actual SDK request."""
import hashlib
import os
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from video_put import configure_video_put

ACCOUNT = "1"*32
HOST = "https://" + ACCOUNT + ".r2.cloudflarestorage.com"
BUCKET = "verifyd-videos"
SCAN = "verifyd-upload-quarantine-production"
PAYLOAD = "mailbox-v1/payload/" + "b"*32
REQUEST = PAYLOAD.replace("/payload/", "/request/")
JOB = "f3cd8eb8-6989-42a3-ab0e-1e25dd011f1e"


class ImmediateTransfer(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_DIRECT_PUT="1",
                                     VERIFYD_VIDEO_TRANSFER_FAST="1"))

    def apply(self, key=PAYLOAD, bucket=SCAN, method="PUT", host=HOST,
              size="29256398", condition="*", quarantine=True, manifest=False):
        client = Mock()
        client.meta.endpoint_url = HOST
        configure_video_put(client, ACCOUNT, bucket, quarantine=quarantine, request_manifest=manifest)
        headers = {"Content-Length": size, "Expect":"100-continue", "If-None-Match":condition}
        if client.meta.events.register.called:
            callback = client.meta.events.register.call_args.args[1]
            callback(request=SimpleNamespace(method=method, headers=headers,
                     url=host+"/"+bucket+"/"+key,
                     context={"input_params":{"Bucket":bucket,"Key":key}}))
        self.assertEqual(headers.get("If-None-Match"), condition)
        return "Expect" not in headers

    def test_scope_and_opt_out(self):
        self.assertTrue(self.apply())
        self.assertTrue(self.apply(key="uploads/"+JOB+".MP4", bucket=BUCKET, quarantine=False))
        self.assertTrue(self.apply(key="certified/free/"+JOB+".mp4", bucket=BUCKET, quarantine=False))
        for bad in (dict(key=PAYLOAD.replace("/payload/","/request/")),
                    dict(key="uploads/docs-"+JOB+".mp4",bucket=BUCKET,quarantine=False),
                    dict(key=PAYLOAD+"/other"), dict(condition=""), dict(method="GET"),
                    dict(host=HOST+".invalid"),dict(bucket="other"),dict(size="0"),
                    dict(size="33554433"), dict(size="bad"), dict(size=None)):
            self.assertFalse(self.apply(**bad))
        with patch.dict(os.environ,VERIFYD_VIDEO_DIRECT_PUT="0"):
            self.assertFalse(self.apply())

    def test_small_manifest_scope(self):
        options = dict(key=REQUEST, size="4096", manifest=True)
        self.assertTrue(self.apply(**options))
        for bad in (dict(size="4097"),dict(condition=""),dict(method="GET"),
                    dict(key=REQUEST.replace("/request/", "/result/")),
                    dict(key=REQUEST+"/other"),dict(bucket="other"),dict(manifest=False)):
            self.assertFalse(self.apply(**{**options, **bad}))
        with patch.dict(os.environ,VERIFYD_VIDEO_MANIFEST_PUT="0"):
            self.assertFalse(self.apply(**options))
            self.assertTrue(self.apply())

    def test_signed_requests_only_expect_changes_and_final_error_propagates(self):
        try:
            from botocore.awsrequest import AWSResponse
            from botocore.exceptions import ClientError
            import storage
            from upload_scanner.quarantine_production_candidate import _video_producer_store
        except ImportError:
            self.skipTest("requires worker storage SDK")
        for cached in (storage._video_client, _video_producer_store):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.enterContext(patch.multiple(storage,ACCOUNT_ID=ACCOUNT,BUCKET=BUCKET,
                            ACCESS_KEY="synthetic", SECRET_KEY="synthetic", R2_ENDPOINT=HOST))
        self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError))
        scan = _video_producer_store(os.getpid(),ACCOUNT,"synthetic","test-only")
        media, _ = storage._transfer_target(JOB, True)
        records = []
        status = 200
        def intercept(request, **kwargs):
            headers = {k.lower():v for k,v in request.headers.items()}
            self.assertTrue(headers["authorization"].startswith(b"AWS4-HMAC-SHA256 "))
            self.assertIn("x-amz-content-sha256", headers)
            data = request.body.read()
            selected = {k:v for k,v in headers.items()
                        if k.startswith("x-amz-") and k != "x-amz-date" or
                        k in ("content-length","if-none-match","content-type","content-encoding")}
            records.append(("expect" in headers, selected, hashlib.sha256(data).digest()))
            return AWSResponse(request.url,status,{},SimpleNamespace(stream=lambda: iter(())))
        for client in (scan.client, media):
            client.meta.events.register("before-send.s3.PutObject", intercept)
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"bounded video fixture"*4096)
            length = f.tell()
            f.flush()
            for flag in ("0","1"):
                with patch.dict(os.environ, VERIFYD_VIDEO_DIRECT_PUT=flag):
                    f.seek(0)
                    scan.create_once(PAYLOAD, f, length)
                    storage.upload_video(JOB,f.name,"clip.mp4",video_transfer=True)
                    storage.upload_certified(JOB,f.name,"pro")
            self.assertEqual([r[0] for r in records],[True]*3+[False]*3)
            self.assertEqual([r[1:] for r in records[:3]], [r[1:] for r in records[3:]])
            self.assertEqual(records[3][1]["if-none-match"], b"*")
            self.assertEqual(records[5][1]["x-amz-meta-plan"], b"pro")
            f.seek(0)
            status = 403
            with self.assertRaises(ClientError):
                scan.create_once(PAYLOAD, f, length)
            self.assertEqual(len(records),7)

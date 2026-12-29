"""Cold API setup and bounded transfers. All network I/O is disabled."""
import hashlib
import os
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import queue_helper
from upload_scanner import quarantine_production_candidate as producer


class VideoStorageStartup(unittest.TestCase):
    def setUp(self):
        try:
            import storage
            import rq, redis
        except ImportError:
            self.skipTest("requires worker SDKs")
        self.storage = storage
        self.enterContext(patch.dict(os.environ, {
            "VERIFYD_VIDEO_TRANSFER_FAST":"1", "VERIFYD_VIDEO_INTAKE_WARM":"1",
            "VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS":"1", "VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_production",
            "VERIFYD_PRODUCTION_MAILBOX_ENABLED":"1", "VERIFYD_VIDEO_STORAGE_WARM":"1",
            "VERIFYD_VIDEO_INLINE_PUT":"1", "VERIFYD_UPLOAD_SCAN_VIDEO":"0",
        }))
        self.enterContext(patch.multiple(storage, ACCOUNT_ID="c"*32, BUCKET="verifyd-videos",
                         ACCESS_KEY="dummy", SECRET_KEY="dummy",
                         R2_ENDPOINT="https://" + "c"*32 + ".r2.cloudflarestorage.com"))
        self.connect = self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.dns = self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError))
        storage._video_client.cache_clear()
        self.addCleanup(storage._video_client.cache_clear)

    def test_prepares_same_pid_client_without_issuing_requests(self):
        s = self.storage
        with patch.object(producer, "_mailbox") as mailbox, \
                patch.object(s, "_get_client", wraps=s._get_client) as factory, \
                self.assertLogs("uvicorn.error", "INFO") as logs:
            queue_helper.warm_video_intake()
            mailbox.assert_called_once_with("producer", reuse_store=True)
            self.assertIn("preload ready=True", str(logs.output))
            factory.assert_called_once()
            live, _ = s._transfer_target("test", True)
            factory.assert_called_once()
            with patch.object(os, "getpid", return_value=-1):
                self.assertIsNot(s._transfer_target("test", True)[0], live)
            self.assertEqual(factory.call_count, 2)
        self.connect.assert_not_called()
        self.dns.assert_not_called()

    def test_opt_out_scope_and_missing_setup(self):
        s = self.storage
        with patch.object(s, "_get_client") as factory:
            for flag in ("VERIFYD_VIDEO_TRANSFER_FAST", "VERIFYD_VIDEO_STORAGE_WARM"):
                with patch.dict(os.environ, {flag:"0"}):
                    self.assertFalse(s.warm_video_storage())
            with patch.object(s, "SECRET_KEY", ""):
                self.assertFalse(s.warm_video_storage())
            with patch.object(producer, "_mailbox", side_effect=RuntimeError("sensitive")), \
                    self.assertLogs(queue_helper.log, "WARNING") as logs:
                queue_helper.warm_video_intake()
            self.assertNotIn("sensitive", str(logs.output))
            factory.assert_not_called()

    def test_identical_signed_single_put_and_failure(self):
        from botocore.awsrequest import AWSResponse
        from boto3.exceptions import S3UploadFailedError
        s = self.storage
        job = "f3cd8eb8-6989-42a3-ab0e-1e25dd011f1e"
        client = s._transfer_target(job, True)[0]
        records = []
        status = 200

        def capture(request, **kwargs):
            headers = {k.lower():v for k,v in request.headers.items()}
            self.assertTrue(headers["authorization"].startswith(b"AWS4-HMAC-SHA256 "))
            self.assertIn("x-amz-content-sha256", headers)
            records.append((request.url, hashlib.sha256(request.body.read()).digest(),
                            {k:v for k,v in headers.items() if
                             (k.startswith("x-amz-") and k != "x-amz-date") or
                             k in ("content-type","content-length","content-encoding")}))
            return AWSResponse(request.url,status,{},SimpleNamespace(stream=lambda:iter(())))

        client.meta.events.register("before-send.s3.PutObject", capture)
        with tempfile.NamedTemporaryFile() as f:
            f.truncate(29_256_398)
            for flag in ("0", "1"):
                with patch.dict(os.environ, VERIFYD_VIDEO_INLINE_PUT=flag):
                    config = s._upload_config(job, f.name, True)["Config"]
                    self.assertEqual(config.use_threads, flag == "0")
                    with self.assertLogs(s.log, "INFO") as logs:
                        s.upload_video(job, f.name, "private.mp4", video_transfer=True)
                    self.assertIn("sdk_ms=", str(logs.output))
                    self.assertNotIn("private.mp4", str(logs.output))
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0], records[1])
            status = 403
            with self.assertRaises(S3UploadFailedError):
                s.upload_video(job, f.name, "private.mp4", video_transfer=True)
            self.assertEqual(len(records), 3)
        self.connect.assert_not_called()
        self.dns.assert_not_called()

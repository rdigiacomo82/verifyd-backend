"""Exercise actual SDK signing, multipart download and RQ metadata without network I/O."""
import io
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from video_put import _queued_receipt, upload_receipt

_JOB = "0fcd8eb8-6989-42a3-ab0e-1e25dd011dee"
_BUCKET = "verifyd-videos"
_KEY = "uploads/" + _JOB + ".mp4"
_TAG = '"' + "a"*32 + '"'
_SIZE = 29_256_398


class VideoReceipt(unittest.TestCase):
    def setUp(self):
        try:
            import storage
            import queue_helper
            import rq
        except ImportError:
            self.skipTest("video worker dependencies required")
        self.storage = storage
        self.queue = queue_helper
        self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError))
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_PUT_RECEIPT="1",
            VERIFYD_VIDEO_INLINE_PUT="1", VERIFYD_VIDEO_TRANSFER_FAST="1",
            VERIFYD_VIDEO_DIRECT_PUT="1"))
        account = "1"*32
        self.enterContext(patch.multiple(storage, ACCOUNT_ID=account, BUCKET=_BUCKET,
            R2_ENDPOINT="https://"+account+".r2.cloudflarestorage.com",
            ACCESS_KEY="synthetic", SECRET_KEY="synthetic"))
        storage._video_client.cache_clear()
        self.addCleanup(storage._video_client.cache_clear)
        self.client = storage._transfer_target(_JOB, True)[0]
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.job = SimpleNamespace(id=_JOB, func_name="worker.process_upload_job",
                                    meta={"video_put_v1":(_BUCKET, _KEY, _SIZE, _TAG)})
        self.enterContext(patch.object(rq, "get_current_job", return_value=self.job))

    def test_scope_and_fallback(self):
        self.assertEqual(_queued_receipt(_BUCKET, _KEY), (_SIZE, _TAG))
        for descriptor in (None, (), ("other", _KEY, _SIZE, _TAG), (_BUCKET, _KEY, _SIZE, "bad"),
                           (_BUCKET, _KEY, 33*1024**2, _TAG), (_BUCKET, _KEY, 10, _TAG)):
            with patch.dict(self.job.meta, video_put_v1=descriptor):
                self.assertIsNone(_queued_receipt(_BUCKET, _KEY))
        for option in (patch.object(self.job, "id", "other"),
                       patch.object(self.job, "func_name", "worker.process_link_job"),
                       patch.object(self.job, "meta", {}),
                       patch.dict(os.environ, VERIFYD_VIDEO_PUT_RECEIPT="0")):
            with option, patch.object(self.client, "download_file") as original:
                self.storage.download_video(_KEY, "path", video_transfer=True)
                original.assert_called_once_with(_BUCKET, _KEY, "path")

    def test_signed_upload_download_and_changed_object(self):
        from botocore.awsrequest import AWSResponse
        from s3transfer.futures import TransferMeta
        if (not hasattr(TransferMeta, "provide_object_etag")
                or getattr(self.client.meta.config, "response_checksum_validation", None) != "when_supported"):
            self.skipTest("SDK lacks conditional range support")
        data = (bytes(range(251))*(_SIZE//251+1))[:_SIZE]
        source, dest = self.folder/"source", self.folder/"output"
        source.write_bytes(data)
        calls = []
        fail = False
        def capture(request, **kw):
            calls.append(request.method)
            self.assertTrue(request.headers["Authorization"].startswith(b"AWS4-HMAC-SHA256 "))
            if request.method == "PUT":
                return AWSResponse(request.url, 200, {"ETag":_TAG},
                                   SimpleNamespace(stream=lambda:iter(())))
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.headers["If-Match"], _TAG.encode())
            self.assertEqual(request.headers["x-amz-checksum-mode"], b"ENABLED")
            if fail:
                return AWSResponse(request.url, 412, {}, SimpleNamespace(stream=lambda:iter(())))
            left, right = request.headers["Range"].decode()[6:].split("-")
            block = data[int(left):int(right)+1 if right else _SIZE]
            return AWSResponse(request.url, 206,
                               {"ETag":_TAG, "Content-Length":str(len(block))}, io.BytesIO(block))

        self.client.meta.events.register("before-send.s3", capture)
        q = Mock()
        with patch.object(self.queue, "_get_redis"), patch.object(self.queue, "_get_queue", return_value=q), \
                patch("upload_scanner.quarantine_queue_candidate.selected", return_value=None):
            self.queue._enqueue_file_job(job_id=_JOB, raw_path=str(source), filename="fixture.mp4",
                email="fixture@example.invalid", worker_func=Mock(__name__="process_upload_job"))
        self.assertEqual(q.enqueue.call_args.kwargs["meta"], self.job.meta)
        with upload_receipt() as fresh:
            self.assertEqual(fresh, {})
        self.storage.download_video(_KEY, str(dest), video_transfer=True)
        self.assertEqual(calls, ["PUT"] + ["GET"]*4)
        self.assertEqual(dest.read_bytes(), data)
        dest.unlink()
        fail = True
        with patch.object(self.client, "download_file") as fallback:
            with self.assertRaisesRegex(Exception, "412|Precondition"):
                self.storage.download_video(_KEY, str(dest), video_transfer=True)
            fallback.assert_not_called()
        self.assertFalse(dest.exists())
        self.assertNotIn("HEAD", calls)


class VideoSnapshot(unittest.TestCase):
    def test_exact_snapshot_one_buffer_and_fail_closed(self):
        import hashlib
        from upload_scanner import quarantine_mailbox as m
        data = b"0123456789" * 900_001
        buffers = []
        class Source(io.BytesIO):
            def readinto(self, view):
                buffers.append(id(view.obj))
                return super().readinto(view)

        with patch.dict(os.environ, VERIFYD_VIDEO_SCAN_BUFFER="1"), \
                patch.object(m, "copy_checked", side_effect=AssertionError("unexpected retry")):
            dest = io.BytesIO()
            self.assertEqual(m._snapshot(Source(data), dest, len(data), video=True),
                             hashlib.sha256(data).hexdigest())
            self.assertEqual(dest.getvalue(), data)
            self.assertGreater(len(buffers), 8)
            self.assertEqual(len(set(buffers)), 1)
            for size in (len(data)-1, len(data)+1):
                with self.assertRaises(m.Rejected):
                    m._snapshot(Source(data), io.BytesIO(), size, video=True)
            with self.assertRaises(m.Rejected):
                m._snapshot(Source(data), Mock(write=Mock(return_value=1)), len(data), video=True)

    def test_original_copy_for_other_sizes_roles_and_disabled_paths(self):
        from upload_scanner import quarantine_mailbox as m
        with patch.object(m, "copy_checked", return_value="existing") as original:
            for size, video in ((m.CHUNK, True), (33*m.CHUNK, True), (_SIZE, False)):
                self.assertEqual(m._snapshot(io.BytesIO(), io.BytesIO(), size, video=video), "existing")
            with patch.dict(os.environ, VERIFYD_VIDEO_SCAN_BUFFER="0"):
                self.assertEqual(m._snapshot(io.BytesIO(), io.BytesIO(), _SIZE, video=True), "existing")
            self.assertEqual(original.call_count, 4)

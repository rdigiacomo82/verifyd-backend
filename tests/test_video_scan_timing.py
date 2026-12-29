"""Synthetic video mailbox timings and conditional write checks. No live I/O."""
import hashlib
import os
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from upload_scanner import extended_path_gate as gate
from upload_scanner.quarantine_mailbox import Mailbox, Pending
from upload_scanner.quarantine_production_candidate import _video_producer_store


class VideoScanTiming(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def test_replay_upper_band_response_times(self):
        # Synthetic publication and GET latency in seconds, modeling
        # three recent 29 MB wait durations (6.787, 6.226 and 7.388s).
        source = self.enterContext(tempfile.NamedTemporaryFile())
        source.truncate(29_256_398)
        job = SimpleNamespace(size=29_256_398, job_id="test",
                              sha256=hashlib.file_digest(source, "sha256").hexdigest())

        def trial(enabled, published, latency, status):
            now = 0.
            reads = []
            box = Mock()
            box.submit.return_value = job

            def wait(t):
                nonlocal now
                now += t

            def verdict(actual):
                self.assertIs(actual, job)
                reads.append(now)
                wait(latency)
                if reads[-1] < published:
                    raise Pending()
                return status

            box.verdict.side_effect = verdict
            with patch.dict(os.environ, VERIFYD_VIDEO_SCAN_QUIET_START=enabled):
                self.assertEqual(gate.inspect(source.name, video=True, mailbox_factory=lambda:box,
                                              clock=lambda:now, sleep=wait), status)
            box.store.cleanup_completed_job.assert_called_once_with(job.job_id)
            self.assertTrue(all(b-a >= latency+.5-1e-9 for a,b in zip(reads, reads[1:])))
            return now, len(reads)

        for published, latency, expected in ((6.63, .096, 6.788),
                                              (5.91, .113, 6.226),
                                              (6.89, .097, 7.388)):
            for status in ("no_detection", "blocked"):
                old, reads = trial("0", published, latency, status)
                new, adjusted = trial("1", published, latency, status)
                self.assertAlmostEqual(old, expected)
                self.assertEqual(reads-adjusted, 2)
                self.assertLess(new, old)

    def test_only_manifest_expect_changes_and_failed_write_stops(self):
        try:
            from botocore.awsrequest import AWSResponse
            from botocore.exceptions import ClientError
            import boto3
        except ImportError:
            self.skipTest("requires storage SDK")
        _video_producer_store.cache_clear()
        self.addCleanup(_video_producer_store.cache_clear)
        self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError))
        store = _video_producer_store(os.getpid(), "a"*32, "synthetic", "synthetic")
        box = Mailbox(store, b"a"*32, b"b"*32, clock=lambda:1234)
        records = []
        failed = None

        def capture(request, **kwargs):
            headers = {k.lower():v for k,v in request.headers.items()}
            self.assertTrue(headers["authorization"].startswith(b"AWS4-HMAC-SHA256 "))
            self.assertEqual(headers["if-none-match"], b"*")
            self.assertIn("x-amz-content-sha256", headers)
            kind = request.url.split("/")[-2]
            headers.pop("x-amz-date", None)
            headers.pop("authorization")
            headers.pop("amz-sdk-invocation-id", None)
            records.append((kind, headers.pop("expect", None), headers, request.body.read()))
            code = 412 if kind == failed else 200
            return AWSResponse(request.url,code,{},SimpleNamespace(stream=lambda:iter(())))

        store.client.meta.events.register("before-send.s3.PutObject", capture)
        with tempfile.NamedTemporaryFile() as src, patch(
            "upload_scanner.quarantine_mailbox.secrets.token_hex", return_value="b"*32
        ):
            src.write(b"synthetic")
            src.flush()
            for value in ("0", "1"):
                with patch.dict(os.environ, VERIFYD_VIDEO_MANIFEST_PUT=value):
                    box.submit(src.name, authorized_limit=gate.SMALL)
            self.assertEqual([r[:2] for r in records],
                             [("payload",None), ("request",b"100-continue"),
                              ("payload",None), ("request",None)])
            self.assertEqual(records[0], records[2])
            self.assertEqual(records[1][2:], records[3][2:])
            for failed, expected in (("payload", ["payload"]), ("request", ["payload", "request"])):
                records.clear()
                with self.assertRaises(ClientError):
                    box.submit(src.name, authorized_limit=gate.SMALL)
                self.assertEqual([r[0] for r in records], expected)

"""Offline regression tests for Video storage and scanner communication."""
import hashlib
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from upload_scanner import extended_path_gate as gate
from upload_scanner import quarantine_production_candidate as prod
from upload_scanner.quarantine_mailbox import Pending, Rejected

SIZE = 23_015_113


class ScanCommunication(unittest.TestCase):
    def inspect(self, ready, *, status="no_detection", size=SIZE, delay=0, changed=False):
        now = 0
        self.reads = []
        self.box = Mock()
        with tempfile.NamedTemporaryFile() as source:
            source.truncate(size)
            source.seek(0)
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            self.box.submit.return_value = SimpleNamespace(size=size, job_id="id", sha256=digest)

            def advance(seconds):
                nonlocal now
                now += seconds

            def verdict(job):
                self.reads.append(now)
                advance(delay)
                if now < ready:
                    raise Pending()
                if changed:
                    source.seek(0)
                    source.write(b"x")
                    source.flush()
                return status

            self.box.verdict.side_effect = verdict
            return gate.inspect(source.name, video=True, mailbox_factory=lambda: self.box,
                                clock=lambda: now, sleep=advance)

    @patch.dict(os.environ, VERIFYD_VIDEO_FAST_POLL="1", VERIFYD_VIDEO_LATER_POLL="1")
    def test_reschedule_existing_reads(self):
        self.assertEqual(self.inspect(3.2), "no_detection")
        self.assertEqual(self.reads, [3.3])
        self.assertEqual(self.inspect(4.6, status="blocked"), "blocked")
        self.assertEqual(self.reads, [3.3, 4.7])
        self.box.store.cleanup_completed_job.assert_called_once_with("id")
        for status in ("blocked", "no_detection"):
            self.assertEqual(self.inspect(5.124, status=status), status)
            self.assertEqual(self.reads, [3.3, 4.7, 5.35])
        self.inspect(5.8)
        self.assertEqual(self.reads, [3.3, 4.7, 5.35, 6.0])
        for size in (8*gate.MIB, 16*gate.MIB-1):
            self.inspect(4.6, size=size)
            self.assertEqual(self.reads, [2, 3.3, 4.7])
        with patch.dict(os.environ, VERIFYD_VIDEO_LATER_POLL="0"):
            self.inspect(5.124)
            self.assertEqual(self.reads, [2, 3.3, 4.7, 6.0])
        for size in (1024, gate.SMALL + 1):
            self.inspect(3.2, size=size)
            self.assertEqual(self.reads, [0, 2, 4])
        with patch.dict(os.environ, VERIFYD_VIDEO_FAST_POLL="0"):
            self.inspect(4.6)
            self.assertEqual(self.reads, [0, 2, 4, 6])

    @patch.dict(os.environ, VERIFYD_VIDEO_FAST_POLL="1")
    def test_late_missing_changed_and_uncertain_are_never_released(self):
        for options in (dict(delay=289), dict(changed=True), dict(status="inconclusive")):
            with self.assertRaises(ValueError):
                self.inspect(2, **options)
            self.box.store.cleanup_completed_job.assert_called_once_with("id")
        with self.assertRaises(ValueError):
            self.inspect(300)
        self.assertLessEqual(len(self.reads), 145)
        self.assertLess(self.reads[-1], 290)
        self.box.store.cleanup_completed_job.assert_not_called()

    def test_reuse_only_restricted_connections_after_fresh_role_checks(self):
        env = {
            "RENDER_SERVICE_NAME": "verifyd-backend",
            "RENDER_SERVICE_ID": prod.IDENTITIES["producer"][0],
            "VERIFYD_PRODUCTION_MAILBOX_ENABLED": "1",
            "VERIFYD_PRODUCTION_R2_ACCOUNT_ID": "c"*32,
            "VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX": "a"*64,
            "VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX": "b"*64,
            "VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY": "synthetic",
            "VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY": "synthetic",
        }
        prod._video_producer_store.cache_clear()
        self.addCleanup(prod._video_producer_store.cache_clear)
        with patch.dict(os.environ, env, clear=True), patch.object(prod, "R2ProductionStore",
                side_effect=lambda *args: Mock()) as factory:
            def video():
                return prod._mailbox("producer", reuse_store=True)
            first = video()
            os.environ["VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX"] = "d"*64
            second = video()
            self.assertIsNot(first, second)
            self.assertIs(first.store, second.store)
            self.assertNotEqual(first.result_key, second.result_key)
            self.assertIsNot(first.store, prod._mailbox("producer").store)
            for name, value in (("RENDER_SERVICE_ID", "untrusted"),
                                ("VERIFYD_PRODUCTION_SCANNER_ACCESS_KEY", "wrong-role"),
                                ("VERIFYD_PRODUCTION_MAILBOX_ENABLED", "0"),
                                ("VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX", "d"*64)):
                with patch.dict(os.environ, {name:value}), self.assertRaises(Rejected):
                    video()
            os.environ["VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY"] = "rotated"
            third = video()
            self.assertIsNot(first.store, third.store)
            with patch.object(os, "getpid", return_value=-1):
                self.assertIsNot(third.store, video().store)
            self.assertEqual(factory.call_count, 4)


class VideoTransfer(unittest.TestCase):
    def setUp(self):
        try:
            import storage
        except ModuleNotFoundError as error:
            if error.name == "boto3":
                self.skipTest("storage SDK required")
            raise
        self.storage = storage
        storage._video_client.cache_clear()
        self.addCleanup(storage._video_client.cache_clear)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_TRANSFER_FAST="1"))
        self.enterContext(patch.object(storage, "_is_configured", return_value=True))
        self.file = self.enterContext(tempfile.NamedTemporaryFile())
        self.file.truncate(SIZE)
        self.factory = self.enterContext(patch.object(storage, "_get_client", side_effect=lambda: Mock()))

    def test_single_put_metadata_and_worker_connection_reuse(self):
        s = self.storage
        key = s.upload_video("job", self.file.name, "test.MOV", video_transfer=True)
        self.assertEqual(key, "uploads/job.MOV")
        client, bucket = s._transfer_target("job", True)
        args = client.upload_file.call_args.kwargs
        self.assertGreater(args["Config"].multipart_threshold, SIZE)
        self.assertEqual(args["ExtraArgs"], {"ContentType": "video/quicktime"})
        with patch.object(os, "getpid", return_value=-1):
            worker, _ = s._transfer_target("job", True)
            self.assertIsNot(worker, client)
            s.download_video(key, "path", video_transfer=True)
            s.delete_video(key, video_transfer=True)
            out = s.upload_certified("job", self.file.name, "pro")
            worker.download_file.assert_called_once_with(bucket, key, "path")
            worker.delete_object.assert_called_once_with(Bucket=bucket, Key=key)
            self.assertEqual(out, "certified/pro/job.mp4")
            self.assertEqual(worker.upload_file.call_args.kwargs["ExtraArgs"],
                             {"ContentType":"video/mp4", "Metadata":{"plan":"pro", "job_id":"job"}})
        self.assertEqual(self.factory.call_count, 2)

    def test_private_docs_never_use_ordinary_video_client(self):
        s = self.storage
        with patch.dict(os.environ, R2_DOCS_PRIVATE_BUCKET=""):
            for job in ("docs-private", "docschild-private"):
                with self.assertRaises(RuntimeError):
                    s.upload_video(job, self.file.name, "test.mp4", video_transfer=True)
                with self.assertRaises(RuntimeError):
                    s.download_video("uploads/"+job+".mp4", "path", video_transfer=True)
        self.factory.assert_not_called()

    def test_other_flows_and_larger_transfers_keep_defaults(self):
        options = self.storage._upload_config
        self.assertFalse(options("job", self.file.name, False))
        self.assertFalse(options("docs-private", self.file.name, True))
        with patch.dict(os.environ, VERIFYD_VIDEO_TRANSFER_FAST="0"):
            self.assertFalse(options("job", self.file.name, True))
        self.file.truncate(gate.SMALL)
        self.assertEqual(options("job", self.file.name, True)["Config"].multipart_threshold,
                         gate.SMALL + 1)
        self.file.truncate(gate.SMALL+1)
        self.assertFalse(options("job", self.file.name, True))

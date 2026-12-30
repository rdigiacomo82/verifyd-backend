"""Offline checks for API preparation and large-video scan scheduling."""
import hashlib
import os
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException

import queue_helper
from upload_scanner import extended_path_gate as gate
from upload_scanner import quarantine_production_candidate as producer
from upload_scanner.quarantine_mailbox import Pending, Rejected


class VideoColdStart(unittest.TestCase):
    def setUp(self):
        self.flags = {
            "VERIFYD_PRODUCTION_MAILBOX_ENABLED": "1",
            "VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS": "1",
            "VERIFYD_UPLOAD_SCANNER_TRANSPORT": "r2_production",
            "RENDER_SERVICE_NAME": "verifyd-backend",
            "RENDER_SERVICE_ID": producer.IDENTITIES["producer"][0],
            "VERIFYD_PRODUCTION_R2_ACCOUNT_ID": "c"*32,
            "VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX": "a"*64,
            "VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX": "b"*64,
            "VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY": "synthetic",
            "VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY": "synthetic",
        }
        self.enterContext(patch.dict(os.environ, self.flags, clear=True))
        producer._video_producer_store.cache_clear()
        self.addCleanup(producer._video_producer_store.cache_clear)

    def test_preparation_is_scoped_to_the_production_path(self):
        with patch.object(producer, "_mailbox") as factory:
            for key, value in [
                    ("VERIFYD_UPLOAD_SCAN_VIDEO","1"),
                    ("VERIFYD_VIDEO_INTAKE_WARM","0"),
                    ("VERIFYD_PRODUCTION_MAILBOX_ENABLED","0"),
                    ("VERIFYD_VIDEO_TRANSFER_FAST","0"),
                    ("VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS","0"),
                    ("VERIFYD_UPLOAD_SCANNER_TRANSPORT","other")]:
                with patch.dict(os.environ, {key:value}):
                    queue_helper.warm_video_intake()
            factory.assert_not_called()

    def test_local_preparation_no_storage_operations_or_queue_and_fresh_role_checks(self):
        try:
            import boto3.s3.transfer, rq, redis
        except ImportError:
            self.skipTest("requires worker SDKs")
        with patch.object(socket.socket, "connect", side_effect=AssertionError) as connect, \
                patch.object(socket,"getaddrinfo",side_effect=AssertionError) as dns, \
                patch.object(redis, "from_url") as connection, \
                patch.object(rq, "Queue") as queue, \
                patch.object(producer, "R2ProductionStore", return_value=Mock()) as factory:
            with self.assertLogs(queue_helper.log, level="INFO") as captured:
                queue_helper.warm_video_intake()
            self.assertIn("Video intake ready", captured.output[0])
            factory.assert_called_once()
            self.assertFalse(factory.return_value.mock_calls)
            queue.assert_not_called()
            connection.assert_not_called()
            connect.assert_not_called()
            dns.assert_not_called()
            current = producer._mailbox("producer", reuse_store=True)
            self.assertIs(current.store, factory.return_value)
            with patch.dict(os.environ, {"VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX":"d"*64}):
                next_box = producer._mailbox("producer", reuse_store=True)
                self.assertNotEqual(next_box.result_key, current.result_key)
            for key in ("RENDER_SERVICE_NAME", "RENDER_SERVICE_ID",
                        "VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX"):
                with patch.dict(os.environ, {key:"wrong"}), self.assertRaises(Rejected):
                    producer._mailbox("producer", reuse_store=True)
            self.assertEqual(factory.call_count, 1)

    def test_failed_preload_cannot_authorize_an_upload(self):
        with tempfile.NamedTemporaryFile() as f, \
                patch.object(producer,"_mailbox",side_effect=Rejected("private-test-data")) as mailbox:
            f.write(b"data")
            f.flush()
            with self.assertLogs(level="WARNING") as captured:
                queue_helper.warm_video_intake()
                with self.assertRaises(HTTPException) as err:
                    gate.require("VIDEO", f.name)
            self.assertNotIn("private-test-data", str(captured.output))
            self.assertEqual(err.exception.status_code, 503)
            self.assertEqual(mailbox.call_count, 2)

    def test_enqueue_preserves_job_function_timeout_and_arguments(self):
        worker = SimpleNamespace(process_upload_job=Mock())
        with patch.dict(sys.modules,worker=worker), \
                patch.object(queue_helper,"_enqueue_file_job") as dispatch:
            self.assertIs(queue_helper.enqueue_upload("id","path","input.mp4","owner",True),
                          dispatch.return_value)
            dispatch.assert_called_once_with(job_id="id", raw_path="path",
                filename="input.mp4", email="owner", worker_func=worker.process_upload_job,
                job_timeout=1200, suppress_email=True)


class UpperVideoTiming(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,{},clear=True))

    def inspect(self, verdict="no_detection", *, seconds=5.454, length=29_256_398, changed=False):
        self.reads=[]
        now=0.0
        def wait(t):
            nonlocal now
            now += t
        with tempfile.NamedTemporaryFile() as f:
            f.truncate(length)
            job=SimpleNamespace(job_id="id", size=length,
                sha256=hashlib.file_digest(f,"sha256").hexdigest())
            self.store=Mock()
            self.store.submit.return_value=job
            def check(actual):
                self.assertIs(actual, job)
                self.reads.append(now)
                if now < seconds:
                    raise Pending()
                if changed:
                    f.seek(0)
                    f.write(b"x")
                    f.flush()
                return verdict
            self.store.verdict.side_effect=check
            return gate.inspect(f.name, mailbox_factory=lambda:self.store,
                                clock=lambda:now, sleep=wait, video=True)

    def test_shift_one_read_with_same_budget_and_opt_out(self):
        for status in ("no_detection", "blocked"):
            self.assertEqual(self.inspect(status),status)
            self.assertEqual(self.reads,[5.46])
            self.store.store.cleanup_completed_job.assert_called_once_with("id")
        with patch.dict(os.environ,VERIFYD_VIDEO_SCAN_QUIET_START="0"):
            self.inspect()
            self.assertEqual(self.reads,[3.3,4.7,5.5])
        self.inspect(length=24*gate.MIB-1)
        self.assertEqual(self.reads,[3.3,4.7,5.35,6])
        with patch.dict(os.environ,VERIFYD_VIDEO_UPPER_POLL="0"):
            self.inspect()
            self.assertEqual(self.reads,[3.3,4.7,5.35,6])
        self.inspect(seconds=6.394)
        self.assertEqual(self.reads,[5.46,6,6.5])

    def test_no_late_unknown_or_mismatched_release(self):
        with self.assertRaises(ValueError):
            self.inspect(changed=True)
        with self.assertRaises(ValueError):
            self.inspect("unknown")
        with self.assertRaises(ValueError):
            self.inspect(seconds=301)
        self.assertLessEqual(len(self.reads),145)
        self.assertLess(self.reads[-1],290)
        self.store.store.cleanup_completed_job.assert_not_called()

"""Offline checks for joining video cleanup with the final file hash."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from upload_scanner import extended_path_gate as gate
from upload_scanner.quarantine_mailbox import Rejected


class VideoCleanup(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_SCAN_OVERLAP="1"))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "source"
        with self.path.open("xb") as f:
            f.truncate(8 * gate.MIB)
        self.path.chmod(0o600)
        self.box = Mock()
        self.job = SimpleNamespace(job_id="e"*32, size=self.path.stat().st_size,
                                   sha256=gate.digest_file(self.path, self.path.stat().st_size))
        self.box.submit.return_value = self.job
        self.box.verdict.return_value = "no_detection"
        self.cleanup = self.box.store.cleanup_completed_job

    def inspect(self, video=True):
        return gate.inspect(self.path, mailbox_factory=lambda: self.box,
                            sleep=lambda _: None, video=video)

    def test_cleanup_overlaps_hash_and_joins_inside_gate(self):
        started, hashed, finished = (threading.Event() for _ in range(3))
        digest = gate.digest_file
        def check(*args):
            self.assertTrue(started.wait(3))
            result = digest(*args)
            hashed.set()
            return result
        def cleanup(_):
            started.set()
            if hashed.wait(3):
                finished.set()
        self.cleanup.side_effect = cleanup
        with patch.object(gate, "digest_file", side_effect=check):
            self.assertEqual(self.inspect(), "no_detection")
        self.assertTrue(finished.is_set())
        self.cleanup.assert_called_once_with(self.job.job_id)

    def test_replacement_even_after_digest_prevents_release(self):
        hashed = threading.Event()
        digest = gate.digest_file
        def check(*args):
            value = digest(*args)
            hashed.set()
            return value
        def replace(_):
            if hashed.wait(3):
                new = self.path.with_suffix(".tmp")
                with new.open("xb") as f:
                    f.truncate(self.job.size)
                new.chmod(0o600)
                os.replace(new, self.path)
        self.cleanup.side_effect = replace
        with patch.object(gate, "digest_file", side_effect=check), self.assertRaises(ValueError):
            self.inspect()
        self.cleanup.assert_called_once_with(self.job.job_id)

    def test_no_cleanup_before_authentication_or_during_wait(self):
        self.box.verdict.side_effect = [gate.Pending(), Rejected("invalid control object")]
        with patch.object(gate.threading, "Thread") as spawn, self.assertRaises(Rejected):
            self.inspect()
        self.cleanup.assert_not_called()
        spawn.assert_not_called()

    def test_cleanup_failure_cannot_change_block_or_digest_mismatch(self):
        self.cleanup.side_effect = OSError("offline")
        self.box.verdict.return_value = "blocked"
        self.assertEqual(self.inspect(), "blocked")
        self.box.verdict.return_value = "no_detection"
        self.job.sha256 = hashlib.sha256(b"changed").hexdigest()
        with self.assertRaises(ValueError):
            self.inspect()
        self.assertEqual(self.cleanup.call_count, 2)

    def test_disabled_other_flows_and_thread_start_failure_use_original_order(self):
        threads = []
        self.cleanup.side_effect = lambda _: threads.append(threading.current_thread())
        with patch.dict(os.environ, VERIFYD_VIDEO_SCAN_OVERLAP="0"):
            self.assertEqual(self.inspect(), "no_detection")
        self.assertEqual(self.inspect(video=False), "no_detection")
        with patch.object(gate.threading.Thread, "start", side_effect=RuntimeError):
            self.assertEqual(self.inspect(), "no_detection")
        self.assertEqual(threads, [threading.current_thread()] * 3)

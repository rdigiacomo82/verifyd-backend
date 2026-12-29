"""No customer data or network I/O. Keep the real single-use scan contract."""
from contextlib import redirect_stdout
import io
import subprocess
import unittest
from unittest.mock import Mock, patch

from upload_scanner.preload_recovery import PreloadRecovery
from upload_scanner.scan_timing import measured_scan


class TimingTests(unittest.TestCase):
    def run_case(self, status, data):
        child = Mock(started=1)
        log = io.StringIO()
        with patch("upload_scanner.scan_timing.Path.open", side_effect=data), \
                patch("upload_scanner.scan_timing.time.monotonic", side_effect=[11, 17.25]), \
                redirect_stdout(log):
            child.scan.return_value = status
            self.assertEqual(measured_scan(child, "private-name"), status)
        child.scan.assert_called_once_with("private-name")
        self.assertNotIn("private-name", log.getvalue())
        self.assertNotIn(status, log.getvalue())
        self.assertIn("VERIFYD_ISOLATED_SCAN_MS 6250", log.getvalue())
        self.assertIn("age_ms=10000", log.getvalue())
        return log.getvalue()

    def test_counter_deltas_and_unsupported_platforms(self):
        for status in ("no_detection", "blocked", "inconclusive"):
            lines = [io.BytesIO(b"usage_usec 1000\nthrottled_usec 2000\nnr_throttled 3\n"),
                     io.BytesIO(b"usage_usec 5001000\nthrottled_usec 202000\nnr_throttled 9\n")]
            self.assertIn("group_cpu_ms=5000 throttled_ms=200 throttled_periods=6",
                          self.run_case(status, lines))
            for bad in (OSError, [io.BytesIO(b"invalid"), io.BytesIO(b"")],
                        [io.BytesIO(b"usage_usec 2"), io.BytesIO(b"nr_throttled 5")]):
                self.assertIn("group_cpu_ms=-1", self.run_case(status, bad))

    def test_timeout_still_raises_without_retry(self):
        child = Mock(started=1)
        child.scan.side_effect = subprocess.TimeoutExpired("scanner", 60)
        with redirect_stdout(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
            measured_scan(child, "private-name")
        child.scan.assert_called_once()

    @patch("upload_scanner.preload_recovery.generation", return_value=("db",))
    def test_only_verified_idle_child_slot_can_start_early(self, db):
        child = Mock(proc=None)
        manager = PreloadRecovery(child, enabled=True)
        manager.after_scan()
        child.prepare.assert_not_called()
        manager.attempt = manager.verified = ("db",)
        manager.enabled = False
        manager.after_scan()
        child.prepare.assert_not_called()
        manager.enabled = True
        def prepare():
            child.proc = Mock()
            child.started = manager.clock()
        child.prepare.side_effect = prepare
        manager.after_scan()
        manager.after_scan()
        child.prepare.assert_called_once()
        child.scan.assert_not_called()
        child.proc = None
        db.return_value = ("changed",)
        manager.after_scan()
        self.assertIsNone(manager.verified)
        self.assertFalse(manager.available())
        self.assertEqual(manager.failures, 0)
        self.assertEqual(manager.index, 0)
        child.scan.assert_not_called()

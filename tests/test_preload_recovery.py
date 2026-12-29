"""Recovery state transitions using synthetic scanner children and a fake clock."""
import unittest
from unittest.mock import Mock, patch

from upload_scanner.preload_recovery import PreloadRecovery, BENIGN, EICAR


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.db = ("one",)
        self.enterContext(patch("upload_scanner.preload_recovery.generation",
                                side_effect=lambda: self.db))
        self.t = 0
        self.child = Mock(proc=None)
        self.child.prepare.side_effect = self.prepare
        self.child.close.side_effect = self.close
        self.child.scan.side_effect = self.scan
        self.checked = []
        self.manager = PreloadRecovery(self.child, enabled=True, clock=lambda: self.t)

    def prepare(self):
        if self.child.proc is not None:
            if self.child.proc.poll() is not None:
                raise RuntimeError("exit")
            return
        self.child.db = self.db
        self.child.proc = Mock()
        self.child.proc.poll.return_value = None
        self.child.started = self.t

    def close(self):
        self.child.proc = None

    def scan(self, path, *, idle_fixture):
        self.assertEqual(idle_fixture, self.t > 0)
        self.assertEqual(path.name, "fixture")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.checked.append(path.read_bytes())
        self.close()
        return "blocked" if self.checked[-1] == EICAR else "no_detection"

    def tick(self, dt=0):
        self.t += dt
        self.manager.replenish()
        return self.manager.available()

    def test_idle_exit_backoff_and_revalidated_recovery(self):
        self.manager.startup()
        self.assertTrue(self.tick())
        self.child.proc.poll.return_value = 2
        self.assertFalse(self.tick())
        self.assertIsNone(self.child.proc)
        self.assertFalse(self.tick(299))
        self.assertIsNone(self.child.proc)
        self.assertFalse(self.tick(1))
        self.assertFalse(self.tick(20))
        self.assertFalse(self.tick())
        self.assertFalse(self.tick(20))
        self.assertTrue(self.tick())
        self.assertEqual(self.checked, [BENIGN, EICAR, BENIGN, EICAR])

    def test_refresh_wakes_retry_and_never_mixes_test_results(self):
        self.manager.startup()
        self.assertTrue(self.tick())
        self.child.proc.poll.return_value = 2
        self.assertFalse(self.tick())
        self.db = ("two",)
        self.assertFalse(self.tick(31))
        self.assertFalse(self.tick(20))
        self.db = ("three",)
        self.assertFalse(self.tick())
        self.assertFalse(self.tick(20))
        self.assertFalse(self.tick())
        self.assertFalse(self.tick(20))
        self.assertTrue(self.tick())
        self.assertEqual(self.checked, [BENIGN, EICAR, BENIGN, BENIGN, EICAR])
        self.db = ("four",)
        self.assertFalse(self.manager.available())

    def test_false_negative_or_missing_database_never_arms(self):
        self.child.scan.side_effect = lambda _, **kwargs: "no_detection"
        self.manager.startup()
        self.assertFalse(self.manager.available())
        self.assertIsNone(self.child.proc)
        self.db = ()
        self.assertFalse(self.tick(3601))
        self.assertIsNone(self.child.proc)

    def test_real_job_preempts_recovery_without_using_fixture_child(self):
        self.assertFalse(self.tick())
        self.manager.discard()
        self.assertIsNone(self.child.proc)
        self.assertFalse(self.tick(50))
        self.assertFalse(self.checked)
        self.assertFalse(self.tick(20))
        self.assertEqual(self.checked, [BENIGN])

    def test_no_automatic_override_of_opt_out(self):
        self.manager.enabled = False
        self.manager.startup()
        self.assertFalse(self.tick(86400))
        self.child.prepare.assert_not_called()

"""Offline checks for request-first, bounded video quarantine cleanup."""
import os
import threading
import unittest
from unittest.mock import Mock, call, patch

from upload_scanner.quarantine_mailbox import PRODUCTION_BUCKET, R2ProductionStore, Rejected


JOB = "a" * 32
REQUEST, PAYLOAD, RESULT = KEYS = tuple(
    f"mailbox-v1/{kind}/{JOB}" for kind in ("request", "payload", "result"))
DELETES = [call.delete_object(Bucket=PRODUCTION_BUCKET, Key=key) for key in KEYS]


class VideoCleanup(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.store = object.__new__(R2ProductionStore)
        self.store._video_producer = True
        self.client = self.store._cleanup_client = Mock(spec=["delete_object"])

    def assert_exact_deletes(self):
        self.assertEqual(self.client.mock_calls[0], DELETES[0])
        self.assertCountEqual(self.client.mock_calls, DELETES)

    def test_invalid_job_and_failed_request_never_dispatch_remaining_deletes(self):
        with patch.object(threading.Thread, "start") as start:
            with self.assertRaises(Rejected):
                self.store.cleanup_completed_job("../invalid")
            self.assertEqual(self.client.mock_calls, [])
            self.client.delete_object.side_effect = OSError("offline")
            with self.assertRaises(OSError):
                self.store.cleanup_completed_job(JOB)
            self.assertEqual(self.client.mock_calls, DELETES[:1])
            start.assert_not_called()

    def test_only_final_pair_overlap_and_both_finish_even_on_failure(self):
        for failure in (None, PAYLOAD, RESULT):
            with self.subTest(failure=failure):
                self.client.reset_mock()
                removed = threading.Event()
                overlap = threading.Barrier(2, timeout=2)
                finished = []

                def delete(*, Bucket, Key):
                    if Key == REQUEST:
                        removed.set()
                        return
                    self.assertTrue(removed.is_set())
                    overlap.wait()  # Two simultaneous calls, no wall-clock benchmark.
                    finished.append(Key)
                    if Key == failure:
                        raise OSError("offline")

                self.client.delete_object.side_effect = delete
                if failure:
                    with self.assertRaises(OSError):
                        self.store.cleanup_completed_job(JOB)
                else:
                    self.store.cleanup_completed_job(JOB)
                self.assertCountEqual(finished, [PAYLOAD, RESULT])
                self.assert_exact_deletes()

    def test_result_failure_still_joins_outstanding_payload(self):
        release = threading.Event()
        finished = threading.Event()
        real_join = threading.Thread.join

        def delete(*, Bucket, Key):
            if Key == PAYLOAD:
                self.assertTrue(release.wait(2))
                finished.set()
            elif Key == RESULT:
                raise OSError("offline")

        def join(worker):
            release.set()
            real_join(worker)

        self.client.delete_object.side_effect = delete
        with patch.object(threading.Thread, "join", join), self.assertRaises(OSError):
            self.store.cleanup_completed_job(JOB)
        self.assertTrue(finished.is_set())
        self.assert_exact_deletes()

    def test_non_video_and_rollback_preserve_sequential_order(self):
        for marker, flag in ((False, "1"), (1, "1"), (True, "0"), (True, "invalid")):
            self.client.reset_mock()
            self.store._video_producer = marker
            with patch.dict(os.environ, VERIFYD_VIDEO_CLEANUP_PARALLEL=flag), \
                    patch.object(threading.Thread, "start") as start:
                self.store.cleanup_completed_job(JOB)
                start.assert_not_called()
            self.assertEqual(self.client.mock_calls, DELETES)

    def test_start_failure_falls_back_only_before_dispatch(self):
        with patch.object(threading.Thread, "start", side_effect=RuntimeError):
            self.store.cleanup_completed_job(JOB)
        self.assertEqual(self.client.mock_calls, DELETES)
        self.client.reset_mock()
        real_start = threading.Thread.start

        def start_then_raise(worker):
            real_start(worker)
            raise RuntimeError()

        with patch.object(threading.Thread, "start", start_then_raise):
            self.store.cleanup_completed_job(JOB)
        self.assert_exact_deletes()

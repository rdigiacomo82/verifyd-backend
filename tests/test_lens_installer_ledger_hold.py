"""Synthetic-only tests for the separate opt-in Lens installer policy hold."""
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from upload_scanner import legacy_delivery_guard as guard
import storage


class LensInstallerHold(unittest.TestCase):
    def setUp(self):
        self.flags = patch.dict(os.environ, {guard.LENS_FLAG: "1"})
        self.flags.start()
        self.addCleanup(self.flags.stop)
        self.bucket = "verifyd-videos"
        self.key = storage.LENS_INSTALLER_KEY
        self.connect = MagicMock()
        self.cursor = self.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        self.cursor.fetchone.return_value = None
        self.client = MagicMock()
        self.client.generate_presigned_url.return_value = "synthetic-link"

    def check(self):
        return guard.check_lens_installer_delivery(self.bucket, self.key, connect=self.connect)

    def download(self):
        with patch.object(storage, "LENS_BUCKET", self.bucket), \
             patch.object(storage, "lens_installer_exists", return_value=True), \
             patch.object(storage, "_get_client", return_value=self.client), \
             patch.object(guard, "check_lens_installer_delivery", side_effect=lambda b,k: guard_check(b,k,connect=self.connect)):
            return storage.get_lens_installer_download_url(99999)

    def test_held_key_no_presigning(self):
        self.cursor.fetchone.return_value = (1,)
        with self.assertRaises(HTTPException) as exc:
            self.download()
        self.assertEqual(exc.exception.status_code, 422)
        self.client.generate_presigned_url.assert_not_called()
        self.assertEqual(self.cursor.execute.call_args.args[1], (self.bucket, guard.key_hash(self.key)))

    def test_unblocked_retains_bounded_expiry(self):
        self.assertEqual(self.download(), "synthetic-link")
        self.assertEqual(self.client.generate_presigned_url.call_args.kwargs["ExpiresIn"], 900)

    def test_lookup_failure_denies_before_presigning(self):
        self.cursor.execute.side_effect = RuntimeError("synthetic unavailable")
        with self.assertRaises(HTTPException) as exc:
            self.download()
        self.assertEqual(exc.exception.status_code, 503)
        self.client.generate_presigned_url.assert_not_called()

    def test_default_off_does_not_access_db(self):
        with patch.dict(os.environ, {guard.LENS_FLAG: "0"}):
            self.assertEqual(self.download(), "synthetic-link")
            self.connect.assert_not_called()

    def test_unknown_bucket_and_key_fail_closed_when_enabled(self):
        for bucket, key in [("synthetic-other", self.key), (self.bucket, "lens/other.exe")]:
            with self.assertRaises(HTTPException) as exc:
                guard_check(bucket, key, connect=self.connect)
            self.assertEqual(exc.exception.status_code, 503)
        self.connect.assert_not_called()


guard_check = guard.check_lens_installer_delivery

if __name__ == "__main__":
    unittest.main()

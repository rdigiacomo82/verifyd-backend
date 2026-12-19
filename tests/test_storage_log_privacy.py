"""Regression tests for privacy of user-controlled R2 upload diagnostics."""
import importlib.util
import logging
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch, Mock


def load_storage():
    # No production SDK, credentials, network, or remote storage required.
    boto3 = types.ModuleType("boto3")
    boto3.client = Mock()
    botocore = types.ModuleType("botocore")
    config = types.ModuleType("botocore.config")
    config.Config = Mock()
    spec = importlib.util.spec_from_file_location(
        "storage_log_test", Path(__file__).resolve().parents[1] / "storage.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"boto3": boto3, "botocore": botocore, "botocore.config": config}):
        spec.loader.exec_module(module)
    return module


class StorageLogPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.storage = load_storage()
        self.client = Mock()
        self.job = "docschild-synthetic-private-id"
        self.filename = "synthetic private client name.pdf"
        self.path = "/tmp/synthetic-private-staging-path.pdf"
        self.bucket = "synthetic-private-bucket"

    def test_raw_routing_unchanged_no_private_metadata_in_logs(self):
        with patch.object(self.storage, "_is_configured", return_value=True), \
             patch.object(self.storage, "docs_storage_target", return_value=(self.client, self.bucket)), \
             patch.object(self.storage, "docs_storage_key_target", return_value=(self.client, self.bucket)), \
             self.assertLogs("verifyd.storage", level="INFO") as logs:
            key = self.storage.upload_video(self.job, self.path, self.filename)
            self.storage.download_video(key, self.path)
            self.storage.delete_video(key)
        self.assertEqual(f"uploads/{self.job}.pdf", key)
        self.client.upload_file.assert_called_once_with(self.path, self.bucket, key,
                                                       ExtraArgs={"ContentType": "application/pdf"})
        self.client.download_file.assert_called_once_with(self.bucket, key, self.path)
        self.client.delete_object.assert_called_once_with(Bucket=self.bucket, Key=key)
        output = "\n".join(logs.output)
        for marker in (self.filename, self.path, self.bucket, key, self.job):
            self.assertNotIn(marker, output)

    def test_cleanup_error_is_not_logged_even_if_provider_contains_sensitive_data(self):
        self.client.delete_object.side_effect = RuntimeError("synthetic secret URL: " + self.path)
        with patch.object(self.storage, "docs_storage_key_target", return_value=(self.client, self.bucket)), \
             self.assertLogs("verifyd.storage", level="WARNING") as logs:
            self.storage.delete_video("uploads/" + self.job + ".pdf")
        output = "\n".join(logs.output)
        self.assertIn("cleanup failed", output)
        for marker in (self.path, self.job, "synthetic secret URL"):
            self.assertNotIn(marker, output)

    def test_certified_document_routing_unchanged_log_is_generic(self):
        with patch.object(self.storage, "docs_storage_target", return_value=(self.client, self.bucket)), \
             self.assertLogs("verifyd.storage", level="INFO") as logs:
            key = self.storage.upload_certified_document(self.job, self.path, "professional")
        self.assertEqual(f"certified-documents/professional/{self.job}.pdf", key)
        self.client.upload_file.assert_called_once()
        self.assertEqual(self.client.upload_file.call_args.args[:3], (self.path, self.bucket, key))
        self.assertNotIn(self.job, "\n".join(logs.output))
        self.assertNotIn(self.bucket, "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()

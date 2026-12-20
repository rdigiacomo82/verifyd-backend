import os
import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from upload_scanner import legacy_delivery_guard as guard

class LegacyDeliveryGuard(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{guard.FLAG:"1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client=MagicMock()
        self.body=MagicMock()
        self.obj={"ETag":'"version"', "ContentLength":10, "Body":self.body}
        self.client.get_object.return_value=self.obj
        self.connect=MagicMock()
        self.cursor=self.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        self.cursor.fetchone.return_value=None
        self.bucket="verifyd-docs-private"
        self.key="trust-desk/free/docs-fixture.zip"

    def get(self):
        return guard.guarded_get_object(self.client,self.bucket,self.key,connect=self.connect)

    def test_blocked_exact_version_closes_without_reading(self):
        self.cursor.fetchone.return_value=(1,)
        with self.assertRaises(HTTPException) as exc:
            self.get()
        self.assertEqual(exc.exception.status_code,422)
        self.body.close.assert_called_once()
        self.body.read.assert_not_called()
        self.assertEqual(self.cursor.execute.call_args.args[1],
                         (self.bucket,guard.key_hash(self.key),guard.key_hash('"version"'),10))
        self.client.head_object.assert_not_called()

    def test_unknown_not_claimed_clean_or_blocked(self):
        self.assertIs(self.get(),self.obj)
        self.body.close.assert_not_called()
        self.cursor.fetchone.assert_called_once()

    def test_lookup_failure_never_delivers(self):
        self.cursor.execute.side_effect=RuntimeError("database unavailable")
        with self.assertRaises(HTTPException) as exc:
            self.get()
        self.assertEqual(exc.exception.status_code,503)
        self.body.close.assert_called_once()

    def test_missing_version_never_delivers(self):
        del self.obj["ETag"]
        with self.assertRaises(HTTPException) as exc:
            self.get()
        self.assertEqual(exc.exception.status_code,503)
        self.body.close.assert_called_once()
        self.connect.assert_not_called()

    def test_disabled_no_db(self):
        with patch.dict(os.environ,{guard.FLAG:"0"}):
            self.assertIs(self.get(),self.obj)
        self.connect.assert_not_called()

    def test_other_bucket_untouched(self):
        self.bucket="synthetic-unreviewed"
        self.assertIs(self.get(),self.obj)
        self.connect.assert_not_called()

    def test_stream_closed_on_completion(self):
        self.body.iter_chunks.return_value=iter([b"fixture"])
        self.assertEqual(list(guard.stream_body(self.body)),[b"fixture"])
        self.body.close.assert_called_once()

if __name__=="__main__":
    unittest.main()

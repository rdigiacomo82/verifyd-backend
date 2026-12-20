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

    def test_range_checks_full_recorded_size(self):
        self.bucket="verifyd-trust-voice-private"
        self.key="trust-voice/group-video-recordings/synthetic.mp4"
        self.obj.update(ContentRange="bytes 0-9/100", ContentLength=10)
        self.cursor.fetchone.return_value=(1,)
        with self.assertRaises(HTTPException) as exc:
            guard.guarded_get_object(self.client,self.bucket,self.key,
                connect=self.connect,requested_range="bytes=0-9")
        self.assertEqual(exc.exception.status_code,422)
        self.assertEqual(self.cursor.execute.call_args.args[1][-1],100)
        self.client.get_object.assert_called_once_with(Bucket=self.bucket,Key=self.key,Range="bytes=0-9")
        self.body.close.assert_called_once()

    def test_invalid_range_metadata_never_delivers(self):
        self.obj["ContentRange"]="bytes 0-5/100"
        with self.assertRaises(HTTPException) as exc:
            guard.guarded_get_object(self.client,self.bucket,self.key,
                connect=self.connect,requested_range="bytes=0-9")
        self.assertEqual(exc.exception.status_code,503)
        self.connect.assert_not_called()
        self.body.close.assert_called_once()

    def test_missing_range_metadata_never_delivers(self):
        with self.assertRaises(HTTPException) as exc:
            guard.guarded_get_object(self.client,self.bucket,self.key,
                connect=self.connect,requested_range="bytes=0-9")
        self.assertEqual(exc.exception.status_code,503)
        self.body.close.assert_called_once()

    def test_recording_route_membership_precedes_open(self):
        import ast
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/"trust_voice_group_video_recording.py").read_text())
        for name in ("stream_recording","download_recording"):
            func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            body=ast.unparse(func)
            self.assertLess(body.index("_require_recording_member("),body.index("_stream_private_recording("))

    def test_stream_closed_on_completion(self):
        self.body.iter_chunks.return_value=iter([b"fixture"])
        self.assertEqual(list(guard.stream_body(self.body)),[b"fixture"])
        self.body.close.assert_called_once()

if __name__=="__main__":
    unittest.main()

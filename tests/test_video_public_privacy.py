"""Exercise public handlers without starting workers or connecting to production."""
import ast
import io
import json
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import File, Form, Header, UploadFile
from fastapi.responses import JSONResponse

from upload_isolation import open_upload_exclusive, safe_upload_name, upload_staging_path


def handlers(**dependencies):
    names = {"_public_certificate_email", "certificate_lookup", "verify_certificate_by_id", "upload",
             "job_status", "_withhold_video"}
    source = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name in names]
    for node in tree.body:
        node.decorator_list = []
    scope = dict(globals(), **dependencies)
    exec(compile(tree, str(source), "exec"), scope)
    return scope


class PublicVideoTests(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_sync_and_polled_results_do_not_expose_certificates(self):
        from video_review import withheld_video_result
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / "draft.mp4"
            clip.touch()
            insert = Mock()
            enqueue = Mock(side_effect=ConnectionError())
            scan = AsyncMock()
            held = withheld_video_result()
            api = handlers(UPLOAD_DIR=directory, is_valid_email=lambda _: True,
                           _email_typo_json=lambda _: None, _verify_email_deliverable=lambda _: (True, ""),
                           is_email_verified=lambda _: True, _cleanup_old_files=Mock(),
                           get_user_status=lambda _: {"allowed": True, "plan": "free"},
                           require_path_scan=scan, enqueue_upload=enqueue, log=Mock(),
                           increment_user_uses=Mock(), _sha256=Mock(), insert_certificate=insert,
                           _run_analysis=lambda path:(None, "UNDETERMINED", held, held["status"],
                                                       "blue", False, str(clip)),
                           get_job_result=lambda job_id: held)
            upload = UploadFile(io.BytesIO(b"fixture"), filename="sample.mp4", size=7)
            response = await api["upload"](upload, "test@example.invalid")
            scan.assert_awaited_once()
            enqueue.assert_called_once()
            insert.assert_not_called()
            self.assertFalse(clip.exists())
            self.assertEqual(json.loads(response.body), held)
            with patch.dict(sys.modules, docs_bulk_auth=Mock(is_docs_job=Mock(return_value=False))):
                public = json.loads(api["job_status"]("example").body)
            self.assertEqual(public["status"], "complete")
            self.assertEqual(public["display_status"], "VIDEO UNDETERMINED")
            self.assertIsNone(public["authenticity_score"])
            self.assertFalse(public["video_ready"])
            for k in ("download_url","certificate_id","share_url"):
                self.assertNotIn(k, public)

    def test_public_certificate_responses(self):
        email = "tester@example.invalid"
        record = dict(cert_id="test", email=email, label="TEST", original_file="clip.mp4",
                      authenticity=70, ai_score=30, upload_time="test", download_count=0)
        api = handlers(log=Mock(), get_certificate=lambda cid: record, BASE_URL="https://example.invalid")
        with patch.dict(sys.modules, {"storage": None, "redis": Mock(from_url=Mock(side_effect=ConnectionError))}):
            for name, changes in [
                ("certificate_lookup", {}),
                ("verify_certificate_by_id", {}),
                ("verify_certificate_by_id", {"label": "TRUST_MAIL"}),
                ("verify_certificate_by_id", dict(label="TEST", original_file="https://example.invalid",
                                                  certified_document_sha256="a", certified_file_package_sha256="b")),
            ]:
                with self.subTest(name=name, changes=changes):
                    record.update(changes)
                    result = api[name]("test")
                    data = result if isinstance(result, dict) else json.loads(result.body)
                    self.assertEqual(data["certificate_id"], "test")
                    self.assertNotIn(email, json.dumps(data))
                    self.assertEqual(data["certified_to"], "***@***")
                    if name == "certificate_lookup":
                        self.assertEqual(data["email"], "***@***")
                    self.assertEqual(record["email"], email)
        self.assertEqual(api["_public_certificate_email"](None), "")

    async def test_empty_stream_stops_before_scan_and_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            scan, enqueue = AsyncMock(), Mock()
            api = handlers(UPLOAD_DIR=directory, is_valid_email=lambda _: True,
                           _email_typo_json=lambda _: None, _verify_email_deliverable=lambda _: (True, ""),
                           is_email_verified=lambda _: True, _cleanup_old_files=Mock(),
                           get_user_status=lambda _: {"allowed": True, "plan": "free"},
                           require_path_scan=scan, enqueue_upload=enqueue, log=Mock())
            for size in (None, 0, 100):
                file = UploadFile(io.BytesIO(), filename="empty.mp4", size=size)
                response = await api["upload"](file, "test@example.invalid")
                self.assertEqual(response.status_code, 400)
                self.assertEqual(json.loads(response.body)["error"], "empty_file")
                self.assertEqual(os.listdir(directory), [])
            scan.assert_not_awaited()
            enqueue.assert_not_called()

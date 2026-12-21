"""Offline tests of the actual link endpoint, without loading application services."""
import ast
import asyncio
import logging
import os
import pathlib
import sys
import tempfile
import types
import unittest
import uuid
from unittest.mock import Mock, patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES = {"_public_analyze_link_error", "_error_html", "analyze_link", "analyze_link_json"}


class Response:
    def __init__(self, content, status_code=200):
        self.content = content
        self.status_code = status_code


class PublicMediaError(ValueError):
    pass


class AnalyzeLinkErrorTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NAMES]
        self.assertEqual(set(node.name for node in functions), NAMES)
        for node in functions:
            node.decorator_list = []
        test_tree = ast.Module(body=functions, type_ignores=[])
        self.media = types.ModuleType("public_media_download")
        self.media.resolve_public_target = Mock(return_value=types.SimpleNamespace(host="example.invalid"))
        self.media.matches_platform = Mock(return_value=False)
        self.media.download_public_media = Mock(side_effect=self.download)
        self.namespace = dict(Request=object, HTMLResponse=Response, JSONResponse=Response,
            is_valid_email=lambda e: bool(e and "@" in e), _session_store={},
            log=logging.getLogger("test-analyze-link"), tempfile=tempfile, os=os, uuid=uuid,
            YTDLP_DOMAINS=(), _run_analysis=Mock(return_value=(90,"Likely authentic",{"ai_score":10},"Complete","green",False,None)),
            insert_certificate=Mock(), increment_user_uses=Mock(), get_user_status=Mock(return_value={"allowed":True,"plan":"free"}),
            download_video_ytdlp=Mock(side_effect=RuntimeError("unexpected downloader text")))
        self.paths = []
        def tracked_temp(**kw):
            f = tempfile.NamedTemporaryFile(**kw)
            self.paths.append(f.name)
            return f
        self.namespace["tempfile"] = types.SimpleNamespace(NamedTemporaryFile=tracked_temp, gettempdir=tempfile.gettempdir)
        exec(compile(test_tree, "main.py", "exec"), self.namespace)
        self.endpoint = self.namespace["analyze_link"]
        self.module_patch = patch.dict(sys.modules, {"public_media_download":self.media})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.addCleanup(self.cleanup_files)

    def cleanup_files(self):
        for path in self.paths:
            if os.path.exists(path):
                os.unlink(path)

    @staticmethod
    def download(target, output_path, **kwargs):
        pathlib.Path(output_path).write_bytes(b"fixture-media" * 150)

    def call(self, accept):
        response = self.endpoint(types.SimpleNamespace(headers={"accept":accept}, cookies={}), "https://example.invalid/video.mp4")
        self.assertTrue(all(not os.path.exists(p) for p in self.paths), "temporary source cleaned")
        return response

    def test_raw_exception_is_not_returned(self):
        for typ in (RuntimeError, ValueError, PublicMediaError):
            for accept in ("application/json", "text/html", ""):
                with self.subTest(typ=typ, accept=accept):
                    marker = "synthetic-secret https://example.invalid/?token=private /internal/path <script>"
                    self.media.resolve_public_target.side_effect = typ(marker)
                    response = self.call(accept)
                    self.assertEqual(response.status_code,400)
                    self.assertNotIn("synthetic-secret",str(response.content))
                    self.assertNotIn("internal/path",str(response.content))
                    self.assertIn("Check that the link is public",str(response.content))
                    self.namespace["insert_certificate"].assert_not_called()

    def test_known_user_guidance_preserved_for_html_and_json(self):
        messages = ("The video exceeds your file size limit.",
                    "This video requires a login and cannot be accessed.",
                    "Enter a valid public HTTP or HTTPS video URL.",
                    "The video URL redirected too many times.")
        for msg in messages:
            self.media.resolve_public_target.side_effect = ValueError(msg)
            for accept in ("application/json","text/html"):
                with self.subTest(msg=msg,accept=accept):
                    response = self.call(accept)
                    self.assertEqual(response.status_code,400)
                    self.assertIn(msg,str(response.content))

    def test_generic_unexpected_failure_keeps_existing_500(self):
        self.media.resolve_public_target.side_effect = Exception("synthetic-private-detail")
        for accept in ("application/json","text/html"):
            response = self.call(accept)
            self.assertEqual(response.status_code,500)
            self.assertNotIn("synthetic-private-detail",str(response.content))
            self.assertIn("Could not process this video. Please try again.",str(response.content))

    def test_downstream_runtime_failure_does_not_expose_details(self):
        self.namespace["_run_analysis"].side_effect = RuntimeError("private-ffmpeg-output")
        for accept in ("application/json", "text/html"):
            response = self.call(accept)
            self.assertEqual(response.status_code,400)
            self.assertNotIn("private-ffmpeg-output",str(response.content))
            self.namespace["insert_certificate"].assert_not_called()

    def test_success_contract_unchanged(self):
        response = self.call("application/json")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.content["authenticity_score"],90)
        self.assertEqual(response.content["status"],"Complete")
        self.assertEqual(response.content["label"],"Likely authentic")
        self.namespace["insert_certificate"].assert_called_once()
        html = self.call("text/html")
        self.assertEqual(html.status_code,200)
        self.assertIn("Authenticity Score: 90/100",html.content)

    def test_json_queue_fallback_redacts_unknown_runtime_errors(self):
        redis = types.ModuleType("redis")
        redis.from_url = Mock(side_effect=RuntimeError("synthetic cache unavailable"))
        self.namespace["enqueue_link"] = Mock(side_effect=RuntimeError("synthetic queue unavailable"))
        endpoint = self.namespace["analyze_link_json"]
        req = types.SimpleNamespace(cookies={})
        with patch.dict(sys.modules, {"redis": redis}):
            for message, expected in (
                ("synthetic-private-downloader-detail", "Check that the link is public"),
                ("The video exceeds your file size limit.", "The video exceeds your file size limit."),
            ):
                self.namespace["download_video_ytdlp"].side_effect = RuntimeError(message)
                response = asyncio.run(endpoint(req, "https://example.invalid/video.mp4"))
                self.assertEqual(response.status_code, 400)
                self.assertIn(expected, response.content["error"])
                self.assertNotIn("synthetic-private-downloader-detail", response.content["error"])
                self.namespace["insert_certificate"].assert_not_called()

if __name__ == '__main__':
    unittest.main()

"""Offline checks for the video worker; never contact users or real storage."""
import ast
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'tests':
    ROOT = ROOT.parent


class UploadTiming(TestCase):
    def simulate(self, label, fail=False):
        events = []
        def put(key, ttl, data):
            if key.startswith("result:"):
                result = json.loads(data)
                self.assertEqual(result["label"], label)
                self.assertEqual(result["job_status"], "complete")
                events.append(result.get("certification_status", "verdict"))
            else:
                events.append("stored")
        def stamp(source, dest, job):
            events.append("stamp")
            if not fail:
                Path(dest).write_bytes(b"test")
        stub = lambda *args, **kwargs: None
        modules = dict(
            rq=SimpleNamespace(get_current_job=lambda: None),
            config=SimpleNamespace(BASE_URL="https://fixture.invalid"),
            database=SimpleNamespace(insert_certificate=stub, increment_user_uses=stub,
                                     update_certificate_hashes=stub, get_user_status=lambda _: {}),
            video=SimpleNamespace(stamp_preview=stamp),
            detection=SimpleNamespace(run_detection_multiclip=lambda *a, **kw: (85, label, {"ai_score":15})),
            emailer=SimpleNamespace(send_certification_email=lambda *args: events.append("mail")),
            storage=SimpleNamespace(r2_available=lambda: False, upload_certified=stub))
        db = SimpleNamespace(setex=put, get=lambda _: b"fixture", delete=stub)
        tree = ast.parse((ROOT / 'worker.py').read_text())
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("_store_result","process_upload_job")]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules):
            ns = dict(globals(), tempfile=SimpleNamespace(gettempdir=lambda: tmp),
                      log=logging.getLogger('test'), _get_redis=lambda:db, RESULT_TTL=60,
                      _content_credentials_report_for_path=stub,
                      _apply_content_credentials_ai_override=lambda *args: args[:4])
            exec(compile(tree,'worker.py','exec'),ns)
            ns["process_upload_job"]("file:test", "fixture.mp4","fixture@example.invalid")
        return events

    def test_ready_before_mail(self):
        self.assertEqual(self.simulate("REAL"), ["processing","stamp","stored","ready","mail"])

    def test_no_certificate(self):
        for label in ["AI", "UNDETERMINED"]:
            self.assertEqual(self.simulate(label), ["verdict"])

    def test_missing_output_never_ready(self):
        with self.assertLogs("test", level="ERROR"):
            self.assertEqual(self.simulate("REAL",True), ["processing","stamp","failed"])


class OverlapTests(TestCase):
    def test_only_overlap_after_preparation(self):
        import concurrent.futures
        import textwrap
        import threading
        source = (ROOT / "detection.py").read_text()
        start = source.index("    def _read_audio_once")
        stop = source.index("    signal_scores = [score", start)
        block = textwrap.dedent(source[start:stop])
        for scenario in ("silent", "failed", "review"):
            with self.subTest(scenario=scenario), mock.patch.dict(os.environ, {"VERIFYD_OVERLAP_AUDIO":"0"}):
                events = []
                vision = threading.Event()
                def audio(path, on_review):
                    events.append("prepared")
                    if scenario == "failed":
                        raise ValueError("injected failure")
                    if scenario == "review":
                        on_review()
                        self.assertTrue(vision.wait(3))
                    return scenario
                def heavy(valid):
                    events.append("vision")
                    vision.set()
                    return valid
                ns = dict(os=os, concurrent=concurrent, valid=[1], video_path="fixture",
                          overlap_review=True, _get_audio_analyzer=lambda: (audio, True),
                          _apply_heavy_models_once=heavy)
                exec(block, ns)
                self.assertEqual(events, ["prepared", "vision"])
                if scenario == "failed":
                    with self.assertRaises(ValueError):
                        ns["audio_future"].result()
                else:
                    self.assertEqual(ns["audio_future"].result()[0], scenario)

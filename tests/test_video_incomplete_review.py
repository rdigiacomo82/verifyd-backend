"""Incomplete visual evidence must never turn into a verifiable video."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import video_review as vr


class VisualReview(unittest.TestCase):
    def setUp(self):
        try:
            import detection as d
            import gpt_vision as g
        except ImportError as exc:
            self.skipTest(str(exc))
        self.d, self.g = d, g
        self.enterContext(patch.multiple(g, OPENAI_API_KEY="fixture", GPT_MINI_ENABLED=False))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError))
        self.transport = self.enterContext(patch.object(vr, "read_review"))
        self.numeric = dict.fromkeys(g.DIMENSIONS, 2)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.folder / "input.mp4"
        self.frames = Mock(side_effect=lambda path, n_frames=8, **kw: ["fixture"] * n_frames)
        self.enterContext(patch.multiple(d,
            _check_metadata_override=lambda p: (False, 0, "", ""),
            _vfyd_load_sidecar=lambda p: {"source":"upload", "original_filename":"sample.mp4"},
            _vfyd_probe_video_summary=lambda p: {"duration":16,"width":1920,"height":1080},
            _get_audio_analyzer=lambda: (None, None),
            _get_npr_analyzer=lambda: (None, None),
            _get_dino_analyzer=lambda: (None, None),
            _get_deepfake_analyzer=lambda: (None, None),
            detect_ai=lambda *a, **kw: (22, {"content_type":"action","signal_score":22}),
            extract_key_frames=self.frames,
        ))

    def reply(self, *, finish="stop", content=None, refusal=None):
        self.transport.return_value = json.dumps({"choices":[{
            "finish_reason":finish, "message":{"content":content, "refusal":refusal}
        }]}).encode()

    def answer(self, scores, finish="stop"):
        self.reply(finish=finish, content=json.dumps({
            "scores":scores,"generator_guess":"Real","top_flags":[],"reasoning":"example"
        }))

    def analyze(self, multi=False):
        if not multi:
            return self.d.run_detection(str(self.source))
        clips = []
        for i in range(2):
            path = self.folder / f"sample{i}.mp4"
            path.touch()
            clips.append((str(path), .2 + .45*i))
        v = SimpleNamespace(extract_clips_for_detection=lambda p: clips)
        with patch.dict(sys.modules, video=v), patch("video_cpu.tune_upload", return_value=False):
            verdict = self.d.run_detection_multiclip(str(self.source), review=vr.UploadReview(False))
        self.assertTrue(all(not Path(path).exists() for path, _ in clips))
        return verdict

    def held(self, multi=False):
        self.transport.reset_mock()
        score, label, detail = self.analyze(multi)
        self.assertIsNone(score)
        self.assertEqual(label,"UNDETERMINED")
        self.assertIs(detail["visual_review_complete"],False)
        self.assertIn("No authenticity score", detail["gpt_reasoning"])
        self.assertIsNone(detail["gpt_ai_score"])
        self.transport.assert_called_once()
        return score, label, detail

    def test_refusal_and_failure_never_certify(self):
        for multi in (False, True):
            self.reply(refusal="policy")
            self.held(multi)
            self.reply(content="I cannot assist.")
            self.held(multi)
            self.reply(finish="content_filter")
            self.held(multi)
            self.reply(content="invalid")
            self.held(multi)
            self.transport.side_effect = TimeoutError()
            self.held(multi)
            self.transport.side_effect = None

    def test_incomplete_scores_and_missing_coverage(self):
        missing = self.numeric.copy()
        missing.pop("eye_quality")
        self.answer(missing)
        self.held()
        for bad in (False, "2", -1, 11, None):
            self.answer(dict(self.numeric, eye_quality=bad))
            self.held()
        self.reply(content=json.dumps({"scores":self.numeric}).replace(
            '"eye_quality": 2', '"eye_quality": 7, "eye_quality": 2'))
        self.held()
        for finish in ("length", None):
            self.answer(self.numeric, finish)
            self.held()
        self.answer(self.numeric)
        self.frames.side_effect = lambda *a, **k: ["fixture"]*5
        self.held(True)
        self.held()

    def test_full_assessment_and_provenance(self):
        self.answer(dict(self.numeric, crowd_behavior=5, text_objects=5))
        for multi in (True, False):
            score, label, detail = self.analyze(multi)
            self.assertEqual((score,label), (83,"REAL"))
        self.transport.reset_mock()
        with patch.object(self.d, "_check_metadata_override", return_value=(True,97,"AI","example")):
            self.assertEqual(self.analyze()[:2], (3,"AI"))
        self.transport.assert_not_called()

    def test_worker_suppresses_database_certificates_downloads_and_email(self):
        import worker
        self.reply(refusal="test")
        held = self.held(True)
        db, emailer, r, storage = Mock(), Mock(), Mock(), Mock()
        r.get.return_value = b"synthetic"
        rq = SimpleNamespace(get_current_job=lambda:SimpleNamespace(id="fixture"))
        reports = [{}, {"manifest_found":True, "claim_generator":"AI generated"}]
        with patch.dict(sys.modules, database=db, emailer=emailer, storage=storage,
                        video=Mock(), config=Mock(), rq=rq), \
                patch.object(tempfile, "tempdir", str(self.folder)), \
                patch.object(worker,"_get_redis",return_value=r), \
                patch.object(worker,"_content_credentials_report_for_path",side_effect=reports), \
                patch.object(self.d,"run_detection_multiclip",return_value=held), \
                patch("video_pending.PendingPreview") as preview:
            out = worker.process_upload_job("file:fixture","fixture.mp4","test@example.invalid")
            self.assertEqual(out, vr.withheld_video_result())
            self.assertEqual(out["job_status"], "complete")
            self.assertNotIn("certificate_id",out)
            self.assertNotIn("download_url",out)
            self.assertFalse(out["video_ready"])
            db.insert_certificate.assert_not_called()
            db.update_certificate_hashes.assert_not_called()
            self.assertEqual(r.setex.call_count,1)
            self.assertEqual(json.loads(r.setex.call_args.args[-1]),out)
            self.assertTrue(preview.return_value.close.called)
            override = worker.process_upload_job("file:fixture","fixture.mp4","test@example.invalid")
            self.assertEqual(override["label"],"AI")
            self.assertEqual(override["authenticity_score"],5)
            preview.return_value.finish.assert_not_called()
            emailer.send_certification_email.assert_not_called()
            storage.upload_certified.assert_not_called()

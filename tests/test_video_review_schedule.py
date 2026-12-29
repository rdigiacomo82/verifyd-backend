"""Offline checks for one-clip review ordering, evidence and failure handling."""
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class VideoReviewSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detection
            import gpt_vision
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "cv2"}:
                raise
            raise unittest.SkipTest("Video dependencies unavailable") from exc
        cls.d, cls.g = detection, gpt_vision

    def run_clip(self, enabled, *, count=1, source="upload", face=82, score=62,
                 limited=False, delayed=False, failed=False, expect_overlap=False):
        d, g = self.d, self.g
        events, requests, contributions = [], [], []
        started, allow_audio, finish_dino = (threading.Event() for _ in range(3))
        review = SimpleNamespace(pending=None)
        main = threading.get_ident()

        def audio(path, on_review, **opts):
            events.append("audio")
            if delayed:
                on_review()
                allow_audio.wait(3)
            events.append("audio_done")
            return {"audio_ai_score": 77, "confidence": "high", "stereo_corr": 0.98,
                    "duration_mismatch": 0.1, "evidence": ["example"]}

        def analyze_face(*args, **kwargs):
            events.append(("face", threading.get_ident() == main))
            return face, {"available": True}

        def dino(*args, **kwargs):
            events.append(("dino", threading.get_ident() == main))
            allow_audio.set()
            if expect_overlap and started.wait(3):
                events.append("overlap")
            finish_dino.set()
            return 84, {"available": True}

        def vision(frames, ctx, **opts):
            events.append("vision")
            started.set()
            if expect_overlap:
                finish_dino.wait(3)
            requests.append((frames, g._build_physics_summary(ctx), g._vfyd_mini_easy_case(ctx),
                             ctx.get("audio_stereo_corr"), ctx.get("portrait"),
                             ctx.get("deepfake_score"), ctx.get("viral_ai_reel_candidate"),
                             opts.get("review") is review))
            if failed:
                raise RuntimeError("unavailable")
            return {"ai_probability": 78, "available": True, "reasoning": "fixture",
                    "scores": {}, "flags": []}

        def local(*args, **kwargs):
            return score, {"signal_score": score, "clip_width": 320, "clip_height": 568,
                           "skin_ratio": .11, "content_type": "portrait", "noise": 170}

        def face_delta(df, current, category):
            contributions.append((df, current, category))
            return 5

        with tempfile.TemporaryDirectory() as tmp:
            video = SimpleNamespace(extract_clips_for_detection=lambda p: [
                (f"{tmp}/clip-{i}.mp4", .2 + .45*i) for i in range(count)])
            with patch.dict(sys.modules, video=video), patch(
                "video_cpu.tune_upload", side_effect=lambda key: enabled or key != "DINO_OVERLAP"
            ), patch.multiple(d,
                _check_metadata_override=lambda p: (False, 0, "", ""),
                _vfyd_load_sidecar=lambda p: {"source": source, "original_filename": "fixture.mp4"},
                _vfyd_probe_video_summary=lambda p: {"duration": 8, "width": 320, "height": 568},
                _get_audio_analyzer=lambda: (audio, lambda s, c, ctx: 8),
                _get_npr_analyzer=lambda: (None, None),
                _get_dino_analyzer=lambda: (dino, lambda s, current: 7),
                _get_deepfake_analyzer=lambda: (analyze_face, face_delta),
                extract_key_frames=lambda *args, **kwargs: ["frame"] * (4 if limited else 6),
                detect_ai=local, gpt_vision_score_with_context=vision,
            ):
                if failed:
                    with self.assertRaisesRegex(RuntimeError, "unavailable"):
                        d.run_detection_multiclip(tmp+"/input.mp4", overlap_review=True, review=review)
                    result = None
                else:
                    result = d.run_detection_multiclip(tmp+"/input.mp4", overlap_review=True, review=review)
        self.assertEqual(len(requests), 1)
        self.assertEqual(events.count("audio"), 1)
        self.assertLess(events.index("audio_done"), events.index("vision"))
        self.assertEqual(events.count(("face", True)), 1)
        if 35 <= score <= 72:
            self.assertEqual(events.count(("dino", True)), 1)
            self.assertEqual(contributions, [(face, score + 7, "portrait")] if face else [])
            self.assertEqual("overlap" in events, expect_overlap)
            if not expect_overlap:
                self.assertLess(events.index(("dino", True)), events.index("vision"))
        else:
            self.assertNotIn(("dino", True), events)
        return requests, result

    def test_same_frames_prompt_route_contributions_verdict_and_details(self):
        for face in (0, 39, 40, 74, 75, 82):
            with self.subTest(face=face):
                old = self.run_clip(False, face=face)
                new = self.run_clip(True, face=face, expect_overlap=True)
                self.assertEqual(old, new)
                self.assertEqual(new[0][0][3:], (0.98, True, face, True if face >= 75 else None, True))

    def test_safe_sequential_paths(self):
        for options in (dict(count=2), dict(source="youtube"), dict(limited=True),
                        dict(score=22), dict(delayed=True)):
            with self.subTest(options=options):
                self.assertEqual(self.run_clip(False, **options), self.run_clip(True, **options))

    def test_failed_review_is_not_replayed(self):
        self.run_clip(True, failed=True, expect_overlap=True)


class TransferOverlap(unittest.TestCase):
    def test_join_digest_and_cleanup_exactly_once(self):
        import hashlib
        import os
        import worker
        from unittest.mock import Mock
        with tempfile.NamedTemporaryFile() as temp:
            temp.truncate(8 * 1024 * 1024)
            temp.seek(0)
            expected = hashlib.file_digest(temp, "sha256").hexdigest()
            original = worker._sha256_file
            for enabled in ("1", "0"):
                ready, removed = threading.Event(), threading.Event()

                def digest(path):
                    ready.set()
                    if enabled == "1":
                        self.assertTrue(removed.wait(3))
                    else:
                        self.assertTrue(removed.is_set())
                    return original(path)

                def cleanup(key, video_transfer):
                    if enabled == "1":
                        self.assertTrue(ready.wait(3))
                    removed.set()

                delete = Mock(side_effect=cleanup)
                with patch.dict(os.environ, VERIFYD_VIDEO_HASH_OVERLAP=enabled), \
                        patch.object(worker, "_sha256_file", side_effect=digest) as read:
                    self.assertEqual(worker._finish_video_download(temp.name, "raw", delete), expected)
                    delete.assert_called_once_with("raw", video_transfer=True)
                    read.assert_called_once_with(temp.name)

            delete = Mock()
            with patch.object(worker, "_sha256_file", side_effect=OSError("failed")):
                with self.assertRaises(OSError):
                    worker._finish_video_download(temp.name, "raw", delete)
            delete.assert_called_once_with("raw", video_transfer=True)

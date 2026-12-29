"""Offline Video worker CPU controls, no uploads, models or external services."""
import ast
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from video_cpu import tune_upload

ROOT = Path(__file__).resolve().parents[1]


class UploadScope(unittest.TestCase):
    def test_only_video_upload_job_and_each_stage_can_be_disabled(self):
        rq = Mock()
        with patch.dict(sys.modules, rq=rq), patch.dict(os.environ, {}, clear=True):
            for name in ("worker.process_link_job", "worker.process_document_upload_job", None):
                rq.get_current_job.return_value = SimpleNamespace(func_name=name) if name else None
                self.assertFalse(tune_upload("CLIP"))
            rq.get_current_job.return_value = SimpleNamespace(func_name="worker.process_upload_job")
            for stage in ("CLIP", "PREVIEW", "DEEPFAKE"):
                self.assertTrue(tune_upload(stage))
                with patch.dict(os.environ, {"VERIFYD_VIDEO_CPU_" + stage: "0"}):
                    self.assertFalse(tune_upload(stage))


class EncoderControls(unittest.TestCase):
    def setUp(self):
        # Exercise the real command runner without importing yt-dlp in CI.
        tree = ast.parse((ROOT / "video.py").read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", "") == "_encode_upload"]
        ns = dict(os=os, subprocess=subprocess, log=logging.getLogger("tests"))
        exec(compile(tree, "video.py", "exec"), ns)
        self.encode = ns["_encode_upload"]
        f = self.enterContext(tempfile.NamedTemporaryFile())
        f.write(b"output")
        f.flush()
        self.cmd = ["ffmpeg", "-y", "-ss", "0", "-i", "input", "-c:v", "libx264",
                    "-crf", "24", "-c:a", "aac", "-movflags", "+faststart", f.name]
        self.run = self.enterContext(patch.object(subprocess, "run"))
        self.run.return_value = SimpleNamespace(returncode=0)

    def test_only_decoder_and_filter_thread_counts_change(self):
        for stage, count, complex_filter in [("clip","1",False), ("preview","2",True),
                                             ("preview","2",False)]:
            self.encode(self.cmd, stage, tuned=True, complex_filter=complex_filter)
            actual = self.run.call_args.args[0]
            self.assertEqual(actual[1:5], ["-threads:v:0", count,
                "-filter_complex_threads" if complex_filter else "-filter_threads", "1"])
            self.assertEqual(actual[5:], self.cmd[1:])
        self.encode(self.cmd, "preview", tuned=False)
        self.assertEqual(self.run.call_args.args[0], self.cmd)

    def test_failed_encode_retries_original_once(self):
        self.run.side_effect = [SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)]
        self.assertEqual(self.encode(self.cmd, "clip", tuned=True).returncode, 0)
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(self.run.call_args.args[0], self.cmd)

    def test_empty_output_retries_and_preserves_original_error(self):
        os.truncate(self.cmd[-1], 0)
        self.run.side_effect = [SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)]
        self.assertEqual(self.encode(self.cmd, "preview", tuned=True).returncode, 1)
        self.assertEqual(self.run.call_args.args[0], self.cmd)


class InferenceControls(unittest.TestCase):
    def setUp(self):
        try:
            import deepfake_detector as d
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            self.skipTest("requires numpy")
        self.d = d
        self.threads = []
        self.frames = list(range(6))
        self.torch = Mock(float32="fp32")
        self.torch.get_num_threads.return_value = 4
        self.torch.set_num_threads.side_effect = self.threads.append
        self.model = SimpleNamespace(training=False, device=SimpleNamespace(type="cpu"), dtype="fp32")
        self.enterContext(patch.dict(sys.modules, torch=self.torch))
        self.enterContext(patch.object(d, "_df_model", self.model))
        self.enterContext(patch.object(d, "tune_upload", return_value=True))

    def test_all_six_in_order_restore_threads_and_clear_cache(self):
        with patch.object(self.d, "_score_frame", return_value=0.107) as score:
            result = self.d._classify_samples(self.frames)
        self.assertEqual(result, ([0.107]*6, 0))
        self.assertEqual([c.args[0] for c in score.call_args_list], self.frames)
        self.assertEqual(self.threads, [1, 4])
        self.assertIsNone(self.d._face_local.cascade)

    def test_original_thread_count_restored_before_borderline_or_partial_rescore(self):
        for case in ([0.105]*6, [0.1]*5, [float("nan")]*6):
            self.threads.clear()
            calls = []
            def score(frames):
                self.assertEqual(frames, self.frames)
                calls.append(self.threads[-1])
                return (case if len(calls) == 1 else [0.11]*6), 0
            with patch.object(self.d, "_score_samples", side_effect=score):
                self.assertEqual(self.d._classify_samples(self.frames), ([0.11]*6, 0))
            self.assertEqual(calls, [1, 4])

    def test_thread_setting_failure_uses_original_scoring(self):
        self.torch.set_num_threads.side_effect = RuntimeError()
        with patch.object(self.d, "_score_samples", return_value=([0.2]*6, 0)) as score:
            self.assertEqual(self.d._classify_samples(self.frames), ([0.2]*6, 0))
            score.assert_called_once_with(self.frames)

    def test_threads_restored_on_exception(self):
        with patch.object(self.d, "_score_samples", side_effect=[RuntimeError(), ([0.2]*6, 0)]):
            self.assertEqual(self.d._classify_samples(self.frames), ([0.2]*6, 0))
        self.assertEqual(self.threads, [1, 4])

    def test_already_single_threaded_or_non_cpu_unchanged(self):
        with patch.object(self.d, "_score_samples", return_value=([0.2]*6, 0)) as score:
            self.model.device.type = "cuda"
            self.d._classify_samples(self.frames)
            self.model.device.type = "cpu"
            self.torch.get_num_threads.return_value = 1
            self.d._classify_samples(self.frames)
            self.assertEqual(score.call_count, 2)
        self.assertFalse(self.threads)

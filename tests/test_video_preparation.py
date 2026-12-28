"""Offline regression checks for the video worker and upload path."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
import logging
import time

ROOT = Path(__file__).resolve().parents[1]


def function(path, name, **bindings):
    node = next(n for n in ast.parse((ROOT / path).read_text()).body
                if getattr(n, "name", None) == name)
    ns = dict(os=os, log=logging.getLogger("test"), time=time, **bindings)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns[name]


class Preparation(unittest.TestCase):
    def test_audio_startup_optional(self):
        preload = function("verifyd_worker.py", "_preload_audio_imports")
        with patch.dict(os.environ, VERIFYD_PRELOAD_AUDIO_IMPORTS="0"):
            self.assertFalse(preload())
        with patch.dict(os.environ, VERIFYD_PRELOAD_AUDIO_IMPORTS="1"):
            with patch.dict("sys.modules", {"librosa": None}):
                self.assertFalse(preload())
            stub = types.SimpleNamespace(load=None, stft=None, power_to_db=None,
                feature=types.SimpleNamespace(rms=None, spectral_bandwidth=None,
                zero_crossing_rate=None, melspectrogram=None))
            with patch.dict("sys.modules", {"librosa": stub}):
                self.assertTrue(preload())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
    def test_same_clips_and_invalid_input(self):
        import uuid
        with tempfile.TemporaryDirectory() as folder:
            deps = dict(subprocess=subprocess, FFPROBE_BIN="ffprobe")
            valid = function("video.py", "is_valid_video", **deps)
            extract = function("video.py", "extract_clips_for_detection", **deps,
                               FFMPEG_BIN="ffmpeg", TMP_DIR=folder, uuid=uuid, is_valid_video=valid)
            path = str(Path(folder) / "sample.mp4")
            Path(path).write_bytes(b"invalid")
            with patch.dict(os.environ, VERIFYD_FAST_CLIP_PROBE="1"):
                with self.assertRaises(ValueError):
                    extract(path)
            for rate in ("24", "60000/1001"):
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc2=s=352x198:r={rate}:d=2", "-c:v", "libx264",
                                "-threads", "1", path], check=True)
                def sample(flag):
                    with patch.dict(os.environ, VERIFYD_FAST_CLIP_PROBE=flag):
                        return [(pct, Path(c).read_bytes()) for c, pct in extract(path)]
                old = sample("0")
                self.assertEqual(len(old), 1)
                self.assertTrue(old == sample("1"), rate)

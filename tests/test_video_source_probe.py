"""An upload can share its complete stream report only until the job exits."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import video_probe as source


class SourceProbe(unittest.TestCase):
    def setUp(self):
        self.job = SimpleNamespace(func_name="worker.process_upload_job", id="upload")
        self.enterContext(patch.dict(sys.modules, rq=SimpleNamespace(get_current_job=lambda: self.job)))
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_CPU_SOURCE_PROBE="1"))
        self.enterContext(patch.object(source.shutil, "which", return_value=sys.executable))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"source.mp4"
        self.path.write_bytes(b"fixture")
        self.result = SimpleNamespace(returncode=0, stdout="{}", stderr="")
        self.video = dict(codec_name="hevc", codec_type="video", disposition={"attached_pic":0})
        self.data = dict(format=dict(size="7", format_name="mov,mp4", duration="15.938"),
                         streams=[self.video, {"codec_type":"audio"}])

    def save(self):
        source.remember(self.path, self.result, self.data)
        return source.report(self.path)

    def test_job_and_file_scoped_and_cleared_after_error(self):
        with self.assertRaises(RuntimeError), source.upload_probe(self.path):
            self.assertIs(self.save(), self.data)
            self.job.id = "other"
            self.assertIsNone(source.report(self.path))
            self.job.id = "upload"
            with patch.object(source.shutil, "which", side_effect=[sys.executable, __file__]):
                self.assertIsNone(source.report(self.path))
            raise RuntimeError("test")
        self.assertIsNone(source.report(self.path))
        with source.upload_probe(self.path):
            self.assertIsNone(source.report(self.path))

    def test_replacement_before_or_after_capture(self):
        for early in (True, False):
            with source.upload_probe(self.path):
                if not early:
                    self.assertIs(self.save(), self.data)
                replacement = self.path.with_suffix(".new")
                replacement.write_bytes(b"changed")
                os.replace(replacement, self.path)
                self.assertIsNone(self.save())

    def test_invalid_or_ambiguous_report_keeps_original_probe(self):
        for patcher in [
            patch.object(self.result, "returncode", 1),
            patch.object(self.result, "stderr", "warning"),
            patch.object(self.result, "stdout", "x"*131073),
            patch.dict(self.data["format"], size="6"),
            patch.dict(self.data["format"], duration="nan"),
            patch.dict(self.data, streams=[self.video, self.video]),
            patch.dict(self.video, disposition={"attached_pic":1}),
            patch.dict(self.video, codec_name="other"),
            patch.dict(os.environ, VERIFYD_VIDEO_CPU_SOURCE_PROBE="0"),
            patch.object(self.job, "func_name", "worker.process_link_job"),
        ]:
            with patcher, source.upload_probe(self.path):
                self.assertIsNone(self.save())

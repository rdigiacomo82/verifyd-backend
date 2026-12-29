"""Guarded phone preview scheduling and encoder equivalence."""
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

import video_cert as cert


class PhoneEncode(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.tmp / "source.mp4"
        self.source.write_bytes(b"source")
        self.dest = self.tmp / "preview.mp4"
        self.stream = dict(codec_name="hevc", codec_tag_string="hvc1", pix_fmt="yuv420p",
                           width=1920, height=1080, start_pts=0,
                           side_data_list=[dict(side_data_type="Display Matrix", rotation=-90,
                                               displaymatrix="0: 0 65536 0\n1: -65536 0 0\n2: 0 0 1073741824")])
        self.job = SimpleNamespace(id="one", func_name="worker.process_upload_job")
        self.enterContext(patch.dict(sys.modules, rq=SimpleNamespace(get_current_job=lambda:self.job)))
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_CPU_CERT_PHONE="1"))
        token = cert._offset.set(None)
        self.addCleanup(cert._offset.reset, token)

    def save(self):
        cert.remember_offset(self.source, cert.probe_key(self.source), 15.938, stream=self.stream)

    def test_unsupported_streams_keep_original_graph(self):
        for change in (dict(codec_name="h264"), dict(codec_tag_string="hev1"),
                       dict(pix_fmt="yuv420p10le"), dict(width=512), dict(height=2160),
                       dict(start_pts=250), dict(field_order="tt"), dict(side_data_list=[]),
                       dict(side_data_list=[dict(side_data_type="Display Matrix", rotation=180)])):
            with patch.dict(self.stream, change):
                self.save()
                self.assertEqual(cert.take_preview_plan(self.source), (3, False))

    def test_mirrored_missing_and_malformed_matrices_keep_original_graph(self):
        for matrix in ("0: 0 65536 0\n1: 65536 0 0\n2: 0 0 1073741824", None, "0: invalid"):
            with patch.dict(self.stream["side_data_list"][0], displaymatrix=matrix):
                self.save()
                self.assertEqual(cert.take_preview_plan(self.source), (3, False))

    def test_single_job_unmodified_file_only_and_opt_out(self):
        self.save()
        self.assertEqual(cert.take_preview_plan(self.source), (3, True))
        self.assertEqual(cert.take_preview_plan(self.source), (None, False))
        self.save()
        with patch.dict(os.environ, VERIFYD_VIDEO_CPU_CERT_PHONE="0"):
            self.assertEqual(cert.take_preview_plan(self.source), (3, False))
        self.save()
        self.job.id = "two"
        self.assertEqual(cert.take_preview_plan(self.source), (None, False))
        self.save()
        self.source.write_bytes(b"changed")
        self.assertEqual(cert.take_preview_plan(self.source), (None, False))

    def test_original_encoder_seeking_mapping_and_retry(self):
        tree = ast.parse((Path(__file__).resolve().parents[1]/"video.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", "") in
                     ("stamp_video", "_encode_upload")]
        ns = dict(os=os, subprocess=subprocess, FFMPEG_BIN="ffmpeg", _PREVIEW_FILTER="old",
                  log=logging.getLogger("test"), tune_upload=lambda _: True,
                  __file__=str(self.tmp/"video.py"))
        exec(compile(tree, "video.py", "exec"), ns)
        (self.tmp/"assets").mkdir()
        (self.tmp/"assets"/"VeriFYD_Logo.png").write_bytes(b"fixture")
        self.save()
        self.dest.write_bytes(b"output")
        with patch.object(cert, "preview_logo", return_value=(b"png", (280,186), True)), \
                patch.object(subprocess, "run", side_effect=[Mock(returncode=1), Mock(returncode=0)]) as run:
            ns["stamp_video"](str(self.source), str(self.dest), "id", preview=True)
        phone, fallback = [c.args[0] for c in run.call_args_list]
        self.assertEqual(phone[1:5], fallback[1:5])
        self.assertNotIn("colorchannelmixer", phone[phone.index("-filter_complex")+1])
        self.assertIn("colorchannelmixer", fallback[fallback.index("-filter_complex")+1])
        self.assertEqual(fallback[1:3], ["-threads:v:0", "2"])
        for cmd in phone, fallback:
            self.assertIn("overlay=W-w-10:H-h-10", cmd[cmd.index("-filter_complex")+1])
            self.assertEqual(cmd[cmd.index("-ss")+1], "3")
            self.assertEqual(cmd.count("-t"), 2)
            self.assertEqual(cmd[cmd.index("-crf")+1], "24")
            self.assertIn("0:a:0?",cmd)
        self.assertEqual(phone[phone.index("-ss"):phone.index("-filter_complex")],
                         fallback[fallback.index("-ss"):fallback.index("-filter_complex")])
        self.assertEqual(phone[phone.index("-map"):], fallback[fallback.index("-map"):])

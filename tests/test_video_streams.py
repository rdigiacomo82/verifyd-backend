"""Offline checks for phone video eligibility and diagnostic privacy."""
import ast
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import uuid


class PhoneStreams(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(self.tmp, "private-name.mp4")
        tree = ast.parse((Path(__file__).resolve().parents[1] / "video.py").read_text())
        names = {"_shared_clip_plan", "_independent_avc", "_shared_upload_clips",
                 "_encode_upload", "extract_clips_for_detection"}
        tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
        self.ns = dict(os=os, subprocess=subprocess, TMP_DIR=self.tmp, uuid=uuid,
                       log=logging.getLogger("video.streams"), tune_upload=lambda _: True,
                       FFPROBE_BIN="ffprobe", FFMPEG_BIN="ffmpeg")
        exec(compile(tree, "video.py", "exec"), self.ns)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_SHARED_CLIPS="1",
                                     VERIFYD_VIDEO_PHONE_STREAMS="1", VERIFYD_FAST_CLIP_PROBE="1",
                                     VERIFYD_VIDEO_EXTENDED_CLIPS="1"))
        self.stream = dict(codec_type="video", codec_name="hevc", codec_tag_string="hvc1",
                           pix_fmt="yuv420p", field_order="progressive", start_pts=0,
                           width=1920, height=1080, time_base="1/90000", nb_frames="478",
                           avg_frame_rate="30/1", r_frame_rate="30/1", duration_ts=478 * 3000)
        self.info = dict(streams=[self.stream], format=dict(format_name="mov,mp4",
                         start_time="0.0", duration="15.938"))
        self.packets = [dict(pts=i*3000, dts=i*3000, duration=3000, pos=i*7, size=7,
                             flags="K__" if i%60 == 0 else "___") for i in range(478)]
        self.data = b"".join(b"\0\0\0\x03" + (b"\x28" if "K" in p["flags"] else b"\x02")
                             + b"\x01\x80" for p in self.packets)
        self.source.write_bytes(self.data)

    def plan(self):
        reply = Mock(stdout=json.dumps({"packets": self.packets}), stderr="")
        with patch.object(subprocess, "run", return_value=reply):
            return self.ns["_shared_clip_plan"](str(self.source), self.info, "6.360")

    def test_hevc_requires_closed_idr_and_complete_base_layer_slice(self):
        self.assertEqual(self.plan(), (572400, 240))
        i = self.packets[60]["pos"] + 4
        for bad in (b"\x2a\x01\x80", b"\x28\x00\x80", b"\x28\x01\x00",
                    b"\x29\x01\x80", b"\x40\x01\x80", b"\x02\x01\x80"):
            self.source.write_bytes(self.data[:i] + bad + self.data[i+3:])
            self.assertIsNone(self.plan())
        self.source.write_bytes(self.data)
        with patch.dict(os.environ, VERIFYD_VIDEO_PHONE_STREAMS="0"):
            self.assertIsNone(self.plan())

    def test_small_audio_lead_preserves_phase_and_rejects_ambiguous_starts(self):
        self.stream["start_pts"] = 4050
        self.assertIsNone(self.plan())
        for packet in self.packets:
            packet["pts"] += 4050
            packet["dts"] += 4050
        self.assertEqual(self.plan(), (572400, 239))
        for start in (-1, 1500, 4500, None):
            with patch.dict(self.stream, start_pts=start):
                self.assertIsNone(self.plan())

    def test_diagnostics_only_report_bounded_stream_facts(self):
        self.stream.update(codec_tag_string="private-tag", pix_fmt="untrusted-text",
                           side_data_list=[dict(rotation="malicious")])
        self.ns["_encode_upload"] = Mock(return_value=Mock(returncode=0))
        with self.assertLogs("video.streams", level="INFO") as logs, patch.object(
                subprocess, "run", return_value=Mock(stdout=json.dumps(self.info), stderr="")):
            self.ns["extract_clips_for_detection"](str(self.source))
        report = next(line for line in logs.output if "Video stream" in line)
        self.assertIn("codec=hevc tag=other pixel=other dimensions=1920x1080", report)
        self.assertIn("rotation=other", report)
        self.assertNotRegex(report, "private|untrusted|malicious")
        self.assertTrue(any("reason=hevc_tag" in line for line in logs.output))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_hevc_windows_are_byte_identical(self):
        if "libx265" not in subprocess.check_output(
                ["ffmpeg", "-v", "error", "-encoders"], text=True, timeout=10):
            self.skipTest("requires synthetic HEVC encoder")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=640x360:rate=30:duration=12", "-c:v", "libx265",
                        "-threads:v", "1", "-g", "60", "-preset", "ultrafast", "-tag:v", "hvc1",
                        "-x265-params", "pools=none:frame-threads=1:open-gop=0:scenecut=0:log-level=error",
                        str(self.source)], timeout=60, check=True)

        def clips():
            return [(offset, Path(path).read_bytes()) for path, offset in
                    self.ns["extract_clips_for_detection"](str(self.source))]
        with patch.dict(os.environ, VERIFYD_VIDEO_PHONE_STREAMS="0"):
            original = clips()
        self.assertEqual(len(original), 2)
        with self.assertLogs("video.streams", level="INFO") as logs:
            self.assertEqual(clips(), original)
        self.assertTrue(any("shared=True" in line for line in logs.output))

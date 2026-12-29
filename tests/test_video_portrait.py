"""Offline parity and failover checks for overlapping upload clips."""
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

ROOT = Path(__file__).resolve().parents[1]


class PortraitClips(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(self.tmp, "test.mp4")
        self.source.write_bytes(b"synthetic")
        tree = ast.parse((ROOT / "video.py").read_text())
        names = {"_shared_clip_plan", "_shared_upload_clips", "_encode_upload",
                 "extract_clips_for_detection"}
        tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
        self.ns = dict(os=os, log=logging.getLogger("video.test"), subprocess=subprocess,
                       tune_upload=Mock(return_value=True), TMP_DIR=self.tmp, uuid=uuid,
                       FFPROBE_BIN="ffprobe", FFMPEG_BIN="ffmpeg")
        exec(compile(tree, "video.py", "exec"), self.ns)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_SHARED_CLIPS="1",
                                     VERIFYD_FAST_CLIP_PROBE="1"))
        self.stream = dict(codec_type="video", codec_name="h264", codec_tag_string="avc1",
                           pix_fmt="yuv420p", field_order="progressive", start_pts=0,
                           width=1080, height=1920, time_base="1/15360", nb_frames="478",
                           avg_frame_rate="30/1", r_frame_rate="30/1", duration_ts=478 * 512)
        self.info = dict(streams=[self.stream], format=dict(format_name="mov,mp4",
                         start_time="0.0", duration="15.938"))
        self.packets = [dict(pts=i*512, dts=i*512, duration=512, flags="___") for i in range(478)]
        self.packets[0]["flags"] = "K__"

    def test_exact_ticks_first_gop_only(self):
        def shift():
            reply = Mock(stdout=json.dumps({"packets": self.packets}), stderr="")
            with patch.object(subprocess, "run", return_value=reply):
                return self.ns["_shared_clip_plan"](str(self.source), self.info, "6.360")
        self.assertEqual(shift(), (97690, 240))
        for prop in ({"flags": "K__"}, {"flags": "D__"}, {"pts": 0},
                     {"dts": 99}, {"duration": 510}):
            with patch.dict(self.packets[100], prop):
                self.assertIsNone(shift())
        for prop in ({"side_data_list":[{"rotation": 90}]}, {"start_pts": 12},
                     {"codec_name": "hevc"}, {"nb_frames": "561"}, {"r_frame_rate":"60/1"}):
            with patch.dict(self.stream, prop):
                self.assertIsNone(shift())

    def test_fallback_cleans_both_outputs_and_repeats_original_offsets(self):
        def mock_run(cmd, **kwargs):
            if "-filter_complex" in cmd:
                for p in cmd:
                    if p.endswith(".mp4") and p != str(self.source):
                        Path(p).write_bytes(b"partial")
                raise subprocess.TimeoutExpired(cmd, 60)
            return Mock(stdout=json.dumps(self.info), stderr="")
        def original(cmd, *args, **kwargs):
            Path(cmd[-1]).write_bytes(b"complete")
            return Mock(returncode=0)
        self.ns["_encode_upload"] = Mock(side_effect=original)
        self.ns["_shared_clip_plan"] = Mock(return_value=(97690, 240))
        with patch.object(subprocess, "run", side_effect=mock_run):
            clips = self.ns["extract_clips_for_detection"](str(self.source))
        self.assertEqual([offset for _, offset in clips], [0.20, 0.65])
        self.assertEqual(sorted(call.args[0][3] for call in self.ns["_encode_upload"].call_args_list),
                         ["0.000", "6.360"])
        self.assertEqual(len(list(Path(self.tmp).glob("*.mp4"))), 3)
        self.assertTrue(all(Path(path).read_bytes() == b"complete" for path, _ in clips))

    def test_unexpected_frame_count_discards_pair(self):
        self.ns["_shared_clip_plan"] = Mock(return_value=(97690, 240))
        replies = [Mock(stderr=b""), Mock(stdout="240", stderr=""),
                   Mock(stdout="239", stderr="")]
        with patch.object(subprocess, "run", side_effect=replies), patch.object(os, "remove") as rm:
            self.assertIsNone(self.ns["_shared_upload_clips"](
                str(self.source), self.info, "6.360", [0.2, 0.65], []))
            self.assertEqual(rm.call_count, 2)
            self.assertNotIn(str(self.source), [c.args[0] for c in rm.call_args_list])

    def test_link_single_long_and_disabled_skip_packet_probe(self):
        shared = self.ns["_shared_upload_clips"] = Mock()
        self.ns["_encode_upload"] = Mock(return_value=Mock(returncode=0))
        for enabled, scoped, duration in (("1", False, "16"), ("1", True, "8.1"),
                                          ("1", True, "19"), ("0", True, "15.9")):
            self.info["format"]["duration"] = duration
            self.ns["tune_upload"].return_value = scoped
            with patch.dict(os.environ, VERIFYD_VIDEO_SHARED_CLIPS=enabled), patch.object(
                    subprocess, "run", return_value=Mock(stdout=json.dumps(self.info))):
                self.ns["extract_clips_for_detection"](str(self.source))
            shared.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "requires local FFmpeg tools")
    def test_two_portrait_outputs_identical_to_independent_seeks(self):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=640x960:rate=30:duration=12", "-c:v", "libx264",
                        "-threads:v", "1", "-g", "300", "-sc_threshold", "0",
                        "-preset", "ultrafast", str(self.source)], timeout=60, check=True)
        def clips():
            return [(offset, Path(path).read_bytes()) for path, offset in
                    self.ns["extract_clips_for_detection"](str(self.source))]
        with patch.dict(os.environ, VERIFYD_VIDEO_SHARED_CLIPS="0"):
            original = clips()
        with self.assertLogs("video.test", level="INFO") as logs:
            self.assertEqual(clips(), original)
        self.assertTrue(any("shared=True" in line for line in logs.output))

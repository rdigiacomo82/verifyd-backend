"""Upload-only shared extraction across phone orientation and verified IDR boundaries."""
import ast
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import uuid

ROOT = Path(__file__).resolve().parents[1]


class ClipCoverage(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(self.tmp) / "sample.mp4"
        tree = ast.parse((ROOT / "video.py").read_text())
        names = {"_shared_clip_plan", "_independent_avc", "_shared_upload_clips",
                 "_encode_upload", "extract_clips_for_detection"}
        tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
        self.ns = dict(os=os, subprocess=subprocess, TMP_DIR=self.tmp, uuid=uuid,
                       log=logging.getLogger("video.coverage"), tune_upload=lambda _: True,
                       FFPROBE_BIN="ffprobe", FFMPEG_BIN="ffmpeg")
        exec(compile(tree, "video.py", "exec"), self.ns)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_SHARED_CLIPS="1",
                                     VERIFYD_VIDEO_EXTENDED_CLIPS="1", VERIFYD_FAST_CLIP_PROBE="1"))
        self.stream = dict(codec_type="video", codec_name="h264", codec_tag_string="avc1",
                           pix_fmt="yuv420p", field_order="progressive", start_pts=0,
                           width=1920, height=1080, time_base="1/90000", nb_frames="478",
                           avg_frame_rate="30/1", r_frame_rate="30/1", duration_ts=478 * 3000,
                           is_avc="true", nal_length_size="4", tags={"language":"eng"})
        self.info = dict(streams=[self.stream], format=dict(format_name="mov,mp4",
                         start_time="0.0", duration="15.938"))
        self.packets = [dict(pts=i*3000, dts=i*3000, duration=3000, pos=i*6, size=6,
                             flags="K__" if i%60 == 0 else "___") for i in range(478)]
        self.data = b"".join(b"\0\0\0\x02" + (b"\x65" if "K" in p["flags"] else b"\x41")
                             + b"\x80" for p in self.packets)
        self.source.write_bytes(self.data)

    def plan(self):
        reply = Mock(stdout=json.dumps({"packets": self.packets}), stderr="")
        with patch.object(subprocess, "run", return_value=reply):
            return self.ns["_shared_clip_plan"](str(self.source), self.info, "6.360")

    def test_closed_idr_and_malformed_or_open_gop(self):
        self.assertEqual(self.plan(), (572400, 240))
        for replacement in (b"\x41", b"\x67", b"\xe5", b"\x05"):
            i = self.packets[60]["pos"] + 4
            self.source.write_bytes(self.data[:i] + replacement + self.data[i+1:])
            self.assertIsNone(self.plan())
        self.source.write_bytes(self.data)
        for bad in (dict(size=1), dict(pos=2**30), dict(pos=-1), dict(flags="D__"),
                    dict(side_data_list=[{"side_data_type":"New Extradata"}])):
            with patch.dict(self.packets[70], bad):
                self.assertIsNone(self.plan())
        with patch.dict(os.environ, VERIFYD_VIDEO_EXTENDED_CLIPS="0"):
            self.assertIsNone(self.plan())

    def test_rotation_excludes_mirror_or_unverified_transform(self):
        matrix = "00000000: 0 -65536 0\n00000001: 65536 0 0\n00000002: 0 0 1073741824"
        side = dict(side_data_type="Display Matrix", rotation=90, displaymatrix=matrix)
        self.stream["side_data_list"] = [side]
        self.assertEqual(self.plan(), (572400, 240))
        for bad in (dict(displaymatrix=matrix.replace("-65536","65536")), dict(rotation=-90),
                    dict(side_data_type="Unknown")):
            with patch.dict(side, bad):
                self.assertIsNone(self.plan())

    def test_irregular_timing_requires_complete_contiguous_integer_ticks(self):
        self.stream["r_frame_rate"] = "359/12"
        for i,p in enumerate(self.packets):
            p.update(pts=i*3000 - 10*(i%2), dts=i*3000 - 10*(i%2),
                     duration=3010 if i%2 else 2990)
        self.assertEqual(self.plan(), (572400, 240))
        for bad in (dict(duration=0), dict(duration=2100), dict(pts=0), dict(dts=0)):
            with patch.dict(self.packets[221], bad):
                self.assertIsNone(self.plan())
        self.packets[-1].pop("duration")
        self.assertIsNone(self.plan())

    def test_output_packet_validation_rejects_incomplete_and_extra_data(self):
        self.ns["_shared_clip_plan"] = Mock(return_value=(572400, 240))
        def encode(command, **kwargs):
            for arg in command:
                if arg.endswith(".mp4") and arg != str(self.source):
                    Path(arg).write_bytes(b"test")
            return Mock(stderr=b"")
        cv = Mock(CAP_PROP_FORMAT=1, CAP_PROP_FRAME_COUNT=2, CAP_PROP_FPS=3)
        cap = cv.VideoCapture.return_value
        cap.get.side_effect = {1:-1, 2:240, 3:30}.__getitem__
        for count in (239, 240, 241):
            cap.grab.side_effect = ([True]*count + [False])*2
            with patch.dict(sys.modules, cv2=cv), patch.object(
                    subprocess, "run", side_effect=encode) as run:
                clips = self.ns["_shared_upload_clips"](
                    str(self.source), self.info, "6.360", [0.2, 0.65], [])
            self.assertEqual(bool(clips), count == 240)
            self.assertEqual(run.call_count, 1)
            for path, _ in clips or []:
                os.remove(path)
            self.assertEqual(list(Path(self.tmp).iterdir()), [self.source])
        self.assertEqual(cap.release.call_count, 4)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "requires local FFmpeg tools")
    def test_multiple_closed_gops_produce_byte_identical_windows(self):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=640x960:rate=30:duration=12", "-c:v", "libx264",
                        "-threads:v", "1", "-g", "60", "-sc_threshold", "0",
                        "-metadata:s:v:0", "language=eng", "-preset", "ultrafast", str(self.source)],
                       timeout=60, check=True)
        def clips():
            return [(offset, Path(path).read_bytes()) for path, offset in
                    self.ns["extract_clips_for_detection"](str(self.source))]
        with patch.dict(os.environ, VERIFYD_VIDEO_EXTENDED_CLIPS="0"):
            original = clips()
        self.assertEqual(len(original), 2)
        with self.assertLogs("video.coverage", level="INFO") as logs:
            self.assertEqual(clips(), original)
        self.assertTrue(any("shared=True" in line for line in logs.output))

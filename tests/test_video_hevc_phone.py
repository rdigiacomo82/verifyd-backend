"""Guarded progressive-frame proof for phone HEVC without field order."""
import ast
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import uuid


class MissingFieldOrder(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src = self.temp / "input.mp4"
        tree = ast.parse((Path(__file__).resolve().parents[1]/"video.py").read_text())
        names = {"_shared_clip_plan", "_independent_avc", "_shared_upload_clips"}
        tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
        self.ns = dict(os=os, subprocess=subprocess, TMP_DIR=str(self.temp), uuid=uuid,
                       log=logging.getLogger("video.hevc"), FFPROBE_BIN="ffprobe", FFMPEG_BIN="ffmpeg")
        exec(compile(tree, "video.py", "exec"), self.ns)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_PHONE_STREAMS="1",
                                     VERIFYD_VIDEO_EXTENDED_CLIPS="1", VERIFYD_VIDEO_HEVC_FIELDS="1"))
        matrix = "00000000: 0 65536 0\n00000001: -65536 0 0\n00000002: 0 0 1073741824"
        self.stream = dict(codec_type="video", codec_name="hevc", codec_tag_string="hvc1",
                           pix_fmt="yuv420p", start_pts=0, width=1920, height=1080,
                           time_base="1/90000", nb_frames="478", avg_frame_rate="21510000/717259",
                           r_frame_rate="30/1", duration_ts=1434518,
                           side_data_list=[dict(side_data_type="Display Matrix", rotation=-90,
                                                displaymatrix=matrix)])
        self.info = dict(streams=[self.stream], format=dict(format_name="mov,mp4", start_time="0"))
        self.pts = [i*3000 + 518*i//478 for i in range(479)]
        self.packets = []
        body = bytearray()
        for i, pts in enumerate(self.pts[:-1]):
            header = b"\x28" if i%30 == 0 else b"\x02"
            nal = b"\0\0\0\x03" + header + b"\x01"
            packet = b"\0\0\0\x03\x46\x01\x30" + nal + b"\x80" + nal + b"\x01"
            self.packets.append(dict(pts=pts, dts=pts, duration=self.pts[i+1]-pts,
                                     pos=len(body), size=len(packet), flags="K__" if not i%30 else "___"))
            body.extend(packet)
        self.src.write_bytes(body)

    def plan(self):
        reply = Mock(stderr="", stdout=json.dumps({"packets":self.packets}))
        with patch.object(subprocess, "run", return_value=reply):
            return self.ns["_shared_clip_plan"](str(self.src), self.info, "6.360")

    def test_preflight_requires_decoded_proof_for_every_selected_frame(self):
        plan = self.plan()
        self.assertEqual(plan[:3], (572400, 240, 1301400))
        self.assertEqual(plan[3], tuple(self.pts[:434]))
        with patch.dict(self.stream, field_order="unknown"):
            self.assertEqual(self.plan(), plan)
        with patch.dict(os.environ, VERIFYD_VIDEO_HEVC_FIELDS="0"):
            self.assertIsNone(self.plan())
        for fields in (dict(field_order="tt"), dict(field_order="bb"), dict(width=640, height=360),
                       dict(codec_tag_string="hev1"), dict(codec_name="h264", codec_tag_string="avc1")):
            with patch.dict(self.stream, fields):
                self.assertIsNone(self.plan())

    def test_multiple_pictures_parameter_changes_and_discontinuities_decline(self):
        raw = self.src.read_bytes()
        for replacement in (b"\x28\x01\x80", b"\x40\x01\x01", b"\x02\x01\x01", b"\x28\x02\x01"):
            self.src.write_bytes(raw[:18]+replacement+raw[21:])
            self.assertIsNone(self.plan())
        self.src.write_bytes(raw)
        for bad in (dict(duration=0), dict(dts=42), dict(pts=0), dict(flags="D__")):
            with patch.dict(self.packets[20], bad):
                self.assertIsNone(self.plan())

    def test_reordered_pictures_must_match_the_same_presentation_timeline(self):
        expected = self.plan()
        self.stream["has_b_frames"] = 2
        for p in self.packets:
            p["dts"] -= 6000
        self.packets[1]["pts"], self.packets[2]["pts"] = self.pts[2], self.pts[1]
        self.assertEqual(self.plan(), expected)
        with patch.dict(self.packets[1], pts=self.pts[1]):
            self.assertIsNone(self.plan())

    def test_missing_extra_replaced_or_interlaced_frame_discards_both_files(self):
        plan = self.plan()
        self.ns["_shared_clip_plan"] = Mock(return_value=plan)
        def encode(cmd, **kwargs):
            graph = cmd[cmd.index("-filter_complex")+1]
            self.assertIn("select='eq(interlace_type,PROGRESSIVE)'", graph)
            self.assertIn("-stats_mux_pre", cmd)
            for item in cmd:
                if item.endswith(".mp4") and item != str(self.src):
                    Path(item).write_bytes(b"temporary")
            return Mock(stderr=b"", stdout=out)
        good = b"".join(b"%d\n" % t for t in plan[3])
        for out in (b"", good[2:], good+b"0\n", b"1"+good[1:]):
            with patch.object(subprocess, "run", side_effect=encode):
                result = self.ns["_shared_upload_clips"](str(self.src), self.info, "6.360",
                                                         [0.2, 0.65], [])
            self.assertIsNone(result)
            self.assertEqual(list(self.temp.iterdir()), [self.src])

    def test_combined_report_keeps_packet_idr_and_timeline_checks(self):
        expected = self.plan()
        def combined():
            return self.ns["_shared_clip_plan"](str(self.src), self.info, "6.360",
                                                packets=self.packets)
        with patch.object(subprocess, "run", side_effect=AssertionError("duplicate probe")):
            self.assertEqual(combined(), expected)
            for field in (dict(dts=1), dict(pts=1), dict(flags="K_D"), dict(pos=-1)):
                with patch.dict(self.packets[30], field):
                    self.assertIsNone(combined())
            self.src.write_bytes(b"not the original NAL units")
            self.assertIsNone(combined())

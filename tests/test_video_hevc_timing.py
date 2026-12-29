"""MP4 edit-list endings, exact packet timing and HEVC fallback guards."""
import ast
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch


class HevcEditList(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder, "private-name.mp4")
        tree = ast.parse((Path(__file__).resolve().parents[1] / "video.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", None) in
                     ("_shared_clip_plan", "_independent_avc")]
        self.log = logging.getLogger("video.edit")
        ns = dict(os=os, subprocess=subprocess, log=self.log, FFPROBE_BIN="ffprobe")
        exec(compile(tree, "video.py", "exec"), ns)
        self.make_plan = ns["_shared_clip_plan"]
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_PHONE_STREAMS="1",
                                     VERIFYD_VIDEO_EXTENDED_CLIPS="1", VERIFYD_VIDEO_HEVC_FIELDS="1",
                                     VERIFYD_VIDEO_HEVC_ONE_TICK="1",
                                     VERIFYD_VIDEO_HEVC_TAIL="1"))
        # 478 samples. The nominal 1,434,518 ticks are clipped to 15,938 ms
        # in the edit list. Only the final sample's duration changes.
        self.stream = dict(codec_name="hevc", codec_tag_string="hvc1", pix_fmt="yuv420p",
                           width=1920, height=1080, start_pts=0, has_b_frames=0,
                           avg_frame_rate="21510000/717259", r_frame_rate="30/1",
                           time_base="1/90000", nb_frames="478", duration_ts=1434420)
        self.info = dict(streams=[self.stream], format=dict(format_name="mov,mp4",
                         start_time="0", duration="15.938005"))
        pts = [3000*i + 518*i//478 for i in range(478)] + [1434420]
        self.packets = [dict(pts=t, dts=t, duration=pts[i+1]-t, flags="K__" if i%30 == 0 else "___",
                             pos=i*7, size=7) for i, t in enumerate(pts[:-1])]
        self.path.write_bytes(b"".join(b"\0\0\0\x03" + (b"\x28" if "K" in p["flags"] else b"\x02")
                                       + b"\x01\x80" for p in self.packets))

    def plan(self, seek="6.360"):
        reply = Mock(stderr="", stdout=json.dumps(dict(packets=self.packets)))
        with patch.object(subprocess, "run", return_value=reply):
            return self.make_plan(str(self.path), self.info, seek)

    def test_unchanged_sampling_and_mandatory_decoded_proof(self):
        with self.assertLogs(self.log) as logs:
            plan = self.plan()
        self.assertEqual(plan[:3], (572400, 240, 1301400))
        self.assertEqual(plan[3], tuple(p["pts"] for p in self.packets[:434]))
        self.assertIn("duration_ticks=1434420 nominal_ticks=1434518", " ".join(logs.output))
        self.assertNotIn("private", " ".join(logs.output))
        with patch.dict(self.stream, duration_ts=1434518), patch.dict(self.packets[-1], duration=3002):
            self.assertEqual(self.plan(), plan)
        with patch.dict(os.environ, VERIFYD_VIDEO_HEVC_TAIL="0"):
            self.assertIsNone(self.plan())

    def test_exact_integer_interval_boundaries(self):
        # Preserve contiguity and the end of the third sample, varying
        # only the first interval across the inclusive 20 and 50 ms limits.
        first, second, third = self.packets[:3]
        for duration in (1799, 1800, 4500, 4501):
            later = 6000 if duration < 3000 else 6600
            with self.subTest(duration=duration), patch.dict(first, duration=duration), \
                    patch.dict(second, pts=duration, dts=duration, duration=later-duration), \
                    patch.dict(third, pts=later, dts=later, duration=self.packets[3]["pts"]-later):
                self.assertEqual(self.plan() is not None, 1800 <= duration <= 4500)

    def test_half_frame_ties_on_either_side_of_seek(self):
        # At 90 kHz the seek is 572400 and each 30 fps frame is 3000 ticks.
        for index, tie in ((1, 3900), (210, 630900)):
            before, sample, after = self.packets[index-1:index+2]
            for t in (tie-1, tie, tie+1):
                with self.subTest(t=t), patch.dict(before, duration=t-before["pts"]), \
                        patch.dict(sample, pts=t, dts=t, duration=after["pts"]-t):
                    self.assertEqual(self.plan() is not None, t != tie)

    def test_noninteger_packet_timing_always_declines(self):
        packet = self.packets[30]
        for key in ("pts", "dts", "duration"):
            with self.subTest(key=key), patch.dict(packet, {key: float(packet[key])}):
                self.assertIsNone(self.plan())

    def test_reorder_delay_bound_is_exact_even_for_fractional_steps(self):
        # Ten average sample intervals are 30010.836... ticks. Approach
        # the limit gradually so every individual DTS gap remains valid.
        expected = self.plan()
        self.stream["has_b_frames"] = 2
        for i, packet in enumerate(self.packets):
            packet["dts"] = packet["pts"] - min(6000 + i * 1000, 30010)
        self.assertEqual(self.plan(), expected)
        self.packets[-1]["dts"] -= 1
        self.assertIsNone(self.plan())

    def test_no_admission_for_truncated_ambiguous_or_unsupported_inputs(self):
        for field in (dict(duration_ts=1431516), dict(duration_ts=1436000),
                      dict(duration_ts=1433300), dict(field_order="tt"),
                      dict(field_order="progressive"), dict(has_b_frames=6),
                      dict(duration_ts="untrusted")):
            with patch.dict(self.stream, field):
                self.assertIsNone(self.plan())
        for i, change in ((-1, dict(duration=3002)), (200, dict(dts=0)), (200, dict(pts=0)),
                          (301, dict(flags="_D_")), (230, dict(duration=3000))):
            with patch.dict(self.packets[i], change):
                self.assertIsNone(self.plan())
        self.assertIsNone(self.plan("6.36005"))
        self.assertIsNone(self.plan("7.8"))

    def test_complete_reordered_timeline_still_requires_closed_picture_boundaries(self):
        expected = self.plan()
        self.stream["has_b_frames"] = 2
        for p in self.packets:
            p["dts"] -= 6000
        a, b = self.packets[1:3]
        a["pts"], b["pts"] = b["pts"], a["pts"]
        self.assertEqual(self.plan(), expected)
        with patch.dict(a, pts=b["pts"]):
            self.assertIsNone(self.plan())
        raw = bytearray(self.path.read_bytes())
        raw[30*7 + 4] = 0x2a
        self.path.write_bytes(raw)
        self.assertIsNone(self.plan())

    def test_terminal_packet_is_one_tick_longer_than_the_track(self):
        # Full sample table vs. a 90 kHz track ending one tick earlier.
        expected = self.plan()
        self.stream["duration_ts"] = 1434517
        self.packets[-1]["duration"] = 3002
        self.assertEqual(self.packets[-1]["pts"] + self.packets[-1]["duration"], 1434518)
        with self.assertLogs(self.log) as logs:
            plan = self.plan()
        self.assertEqual(plan, expected)
        self.assertEqual(plan[:3], (572400, 240, 1301400))
        self.assertEqual(len(plan[3]), 434)
        self.assertIn("correction_ticks=1", " ".join(logs.output))
        for flag in ("VERIFYD_VIDEO_HEVC_FIELDS", "VERIFYD_VIDEO_HEVC_TAIL",
                     "VERIFYD_VIDEO_HEVC_ONE_TICK"):
            with patch.dict(os.environ, {flag: "0"}):
                self.assertIsNone(self.plan())
        with patch.dict(self.packets[-1], duration=3001):
            # Other demuxers already trim the last packet for us.
            self.assertEqual(self.plan(), expected)

    def test_tail_never_repairs_in_window_gaps_unknown_packet_ends_or_open_gops(self):
        self.stream["duration_ts"] = 1434517
        self.packets[-1]["duration"] = 3002
        with patch.dict(self.stream, duration_ts=1434516):
            self.assertIsNone(self.plan())
        for index, field in ((-1, dict(duration=3000)), (-1, dict(duration=3003)),
                             (191, dict(duration=self.packets[191]["duration"]+1)),
                             (191, dict(dts=self.packets[191]["dts"]+1)),
                             (191, dict(pts=self.packets[191]["pts"]+1)),
                             (0, dict(side_data_list=[dict(side_data_type="New Extradata")]))):
            with patch.dict(self.packets[index], field):
                self.assertIsNone(self.plan())
        original = self.path.read_bytes()
        key = self.packets[180]["pos"] + 4
        for nal, reason in ((0x2a, "random_access"), (0x40, "parameter_set"),
                            (0x42, "parameter_set"), (0x44, "parameter_set"),
                            (0x4e, "metadata"), (0x02, "picture_layout")):
            self.path.write_bytes(original[:key] + bytes([nal]) + original[key+1:])
            with self.assertLogs(self.log) as logs:
                self.assertIsNone(self.plan())
            self.assertIn("reason=" + reason, " ".join(logs.output))
            self.assertNotIn("private", " ".join(logs.output))

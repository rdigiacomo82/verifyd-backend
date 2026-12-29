"""Do not lose the audio proof when separate ffprobe binaries are installed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import video_cert as cert
import video_probe as vp


class ConfiguredPhoneTracks(unittest.TestCase):
    def setUp(self):
        self.job = SimpleNamespace(func_name="worker.process_upload_job", id="phone")
        self.enterContext(patch.dict(sys.modules, rq=SimpleNamespace(get_current_job=lambda: self.job)))
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_CPU_PHONE_TRACKS="1"))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "input.mp4"
        self.path.write_bytes(b"fixture")
        self.key = cert.probe_key(self.path)
        token = cert._offset.set(None)
        self.addCleanup(cert._offset.reset, token)
        self.stream = dict(index=0, codec_type="video", codec_name="hevc", codec_tag_string="hvc1",
                           width=1920, height=1080, start_pts=0, pix_fmt="yuv420p", time_base="1/90000",
                           has_b_frames=0, nb_frames="478", duration_ts=1434517,
                           avg_frame_rate="21510000/717259", disposition={"attached_pic":0},
                           side_data_list=[dict(side_data_type="Display Matrix", rotation=-90,
                               displaymatrix="0: 0 65536 0\n1: -65536 0 0\n2: 0 0 1073741824")])
        self.audio = dict(index=1, codec_name="aac", codec_type="audio")
        self.data = dict(format=dict(size="7", duration="15.939", format_name="mov,mp4"),
                         streams=[self.stream, self.audio])
        self.enterContext(patch.object(vp.shutil, "which",
                          side_effect=lambda exe: sys.executable if exe == "ffprobe" else __file__))
        self.enterContext(vp.upload_probe(self.path))
        vp.remember(self.path, SimpleNamespace(returncode=0, stderr="", stdout="{}"), self.data)
        self.assertIsNone(vp.report(self.path, "configured"))
        self.run_probe = self.enterContext(patch.object(subprocess, "run"))
        self.run_probe.side_effect = lambda *a, **kw: SimpleNamespace(stderr="", stdout=json.dumps(self.fresh))
        self.fresh = json.loads(json.dumps(self.data))

    def read(self):
        return vp.phone_preflight(self.path, "configured", "stream=codec_type,codec_name")

    def timing_case(self):
        self.data["format"]["start_time"] = self.fresh["format"]["start_time"] = "0.000000"
        self.fresh["format"]["duration"] = "15.939078"
        self.stream["avg_frame_rate"] = "43020000/1434517"
        ticks = [i * 1434518 // 478 for i in range(479)]
        rows = [dict(pts=a, dts=a, duration=b-a, pos=str(16+i*50), size="50",
                     flags="K___" if i % 30 == 0 else "____")
                for i, (a, b) in enumerate(zip(ticks, ticks[1:]))]
        self.packets = {"configured": rows, "ffprobe": [dict(p, flags=p["flags"][:-1]) for p in rows]}
        self.packets["ffprobe"][-1]["duration"] -= 1

        def run(args, **kw):
            if "-read_intervals" not in args:
                return SimpleNamespace(stderr="", stdout=json.dumps(self.fresh))
            self.assertEqual(args[args.index("-select_streams")+1], "v:0")
            self.assertEqual(args[args.index("-read_intervals")+1], "%+#561")
            self.assertEqual(kw["timeout"], 5)
            self.assertTrue(kw["check"])
            return SimpleNamespace(stderr="", stdout=json.dumps({"packets": self.packets[args[0]]}))
        self.run_probe.side_effect = run

    def test_reconcile_only_matching_samples_and_keep_configured_timestamps(self):
        self.timing_case()
        with self.assertLogs(vp.log, level="INFO") as logs:
            info, packets = self.read()
        self.assertEqual(info, self.fresh)
        self.assertEqual(packets, self.packets["configured"])
        self.assertEqual(self.stream["avg_frame_rate"], "43020000/1434517")
        self.assertEqual([c.args[0][0] for c in self.run_probe.call_args_list],
                         ["configured", "ffprobe", "configured"])
        self.assertIn("fields=avg_frame_rate,duration", logs.output[0])
        self.assertIn("reconciled packets=478", logs.output[-1])
        self.assertNotIn(str(self.path), " ".join(logs.output))
        with patch.dict(self.stream, duration_ts=1434518, avg_frame_rate="21510000/717259"):
            self.assertIsNotNone(self.read())

    def test_decline_changed_window_unsupported_rate_or_disabled_proof(self):
        self.timing_case()
        for change in (patch.dict(self.fresh["format"], duration="15.940"),
                       patch.dict(self.fresh["format"], start_time="0.001"),
                       patch.dict(self.stream, avg_frame_rate="30/1"),
                       patch.dict(self.stream, avg_frame_rate="1/0"),
                       patch.dict(self.stream, duration_ts=1434515),
                       patch.dict(self.stream, nb_frames="477"),
                       patch.dict(os.environ, VERIFYD_VIDEO_CPU_PHONE_TIMELINE="0"),
                       patch.dict(os.environ, VERIFYD_VIDEO_HEVC_ONE_TICK="0")):
            self.run_probe.reset_mock()
            with change:
                self.assertIsNone(self.read())
                self.assertEqual(self.run_probe.call_count, 1)

    def test_decline_mismatched_or_incomplete_packet_proofs(self):
        self.timing_case()
        for rows in self.packets.values():
            for change in (dict(pts=1), dict(dts=1), dict(size="49"), dict(pos="17"),
                           dict(flags="K__"), dict(flags="D_"), dict(flags="_K_"), dict(side_data_list=[{}]),
                           dict(duration=3000)):
                with patch.dict(rows[17], change):
                    self.assertIsNone(self.read())
            with patch.dict(rows[-1], duration=rows[-1]["duration"]+2):
                self.assertIsNone(self.read())
            final = rows.pop()
            self.assertIsNone(self.read())
            rows.append(final)
        run = self.run_probe.side_effect

        def replace_on_last_probe(args, **kw):
            if "-read_intervals" in args and args[0] == "configured":
                self.path.write_bytes(b"another")
            return run(args, **kw)
        self.run_probe.side_effect = replace_on_last_probe
        self.assertIsNone(self.read())

    def test_both_descriptions_from_configured_binary_packet_probe_still_required(self):
        self.fresh["streams"][1]["language"] = "fixture"
        info, packets = self.read()
        self.assertEqual(info, self.fresh)
        self.assertIsNone(packets)
        args = self.run_probe.call_args.args[0]
        self.assertEqual(args[0], "configured")
        self.assertNotIn("-select_streams", args)
        self.assertNotIn("-read_intervals", args)
        self.assertNotIn("language", self.audio)
        cert.remember_offset(self.path, self.key, 15.939, stream=info["streams"][0])
        pts = tuple(i*3000 + 518*i//478 for i in range(434))
        cert.remember_preview_idr(self.path, info, pts, {0, pts[60]})
        self.assertIsNone(cert.preview_idr(self.key))
        cert.remember_preview_idr(self.path, info, pts, {0, pts[60], pts[90]})
        self.assertEqual(cert.preview_idr(self.key)[2], tuple(t-270000 for t in pts[90:270]))

    def test_invalid_track_order_stale_file_and_rollback_decline(self):
        for index, change in [(0, dict(has_b_frames=1)), (0, dict(index=2)),
                              (0, dict(duration_ts=1434518)), (0, dict(nb_frames="477")),
                              (0, dict(avg_frame_rate="30/1")), (0, dict(width=1080)),
                              (0, dict(side_data_list=[dict(side_data_type="Display Matrix", rotation=90,
                                       displaymatrix="0: 0 -65536 0\n1: 65536 0 0\n2: 0 0 1073741824")])),
                              (0, dict(time_base="1/1000")), (1, dict(codec_name="opus")),
                              (1, dict(index=0)), (1, dict(codec_type="data"))]:
            with patch.dict(self.fresh["streams"][index], change):
                self.assertIsNone(self.read())
        with patch.dict(self.fresh["format"], duration="15.940"):
            self.assertIsNone(self.read())
        with patch.dict(os.environ, VERIFYD_VIDEO_CPU_PHONE_TRACKS="0"):
            self.assertIsNone(self.read())
            self.assertIn("-select_streams", self.run_probe.call_args.args[0])
        def replace(*a, **kw):
            self.path.write_bytes(b"other-file")
            return SimpleNamespace(stderr="", stdout=json.dumps(self.fresh))
        self.run_probe.side_effect = replace
        self.assertIsNone(self.read())

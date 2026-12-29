"""High-resolution preview must preserve all frame times and audio samples."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import video_cert as cert
import video_pending
import video_probe


class Phone(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp, "phone.mp4")
        self.path.write_bytes(b"fixture")
        self.job = SimpleNamespace(func_name="worker.process_upload_job", id="one")
        self.enterContext(patch.dict(sys.modules, rq=SimpleNamespace(get_current_job=lambda: self.job)))
        self.key = cert.probe_key(self.path)
        token = cert._offset.set(None)
        self.addCleanup(cert._offset.reset, token)
        self.video = dict(codec_type="video", codec_name="hevc", codec_tag_string="hvc1",
                          width=1920, height=1080, start_pts=0, pix_fmt="yuv420p",
                          disposition={"attached_pic": 0},
                          side_data_list=[dict(side_data_type="Display Matrix", rotation=-90,
                            displaymatrix="0: 0 65536 0\n1: -65536 0 0\n2: 0 0 1073741824")])
        self.info = dict(format=dict(size="7", duration="15.939", format_name="mov,mp4"),
                         streams=[self.video, dict(codec_type="audio", codec_name="aac")])
        self.pts = tuple(97+i*3001 for i in range(435))
        self.first = self.pts[90]
        self.keys = {0, self.pts[60], self.first}

    def plan(self, pts=None, keys=None):
        cert.remember_offset(self.path, self.key, 15.939, stream=self.video)
        cert.remember_preview_idr(self.path, self.info, pts or self.pts, keys or self.keys)
        return cert.preview_idr(self.key)

    def test_only_verified_first_picture_and_exact_job(self):
        offset, micros, stamps = self.plan()
        self.assertEqual(offset, 3)
        self.assertEqual(round(micros*90000/1000000), self.first-270000)
        self.assertEqual(stamps, tuple(t-270000 for t in self.pts[90:270]))
        self.assertIsNone(self.plan(keys={0, self.pts[91]}))
        self.assertIsNone(self.plan(pts=self.pts[:231]))
        self.assertIsNone(self.plan(keys=self.keys | {269000}))
        with patch.dict(os.environ, VERIFYD_VIDEO_CPU_PREVIEW_IDR="0"):
            self.assertIsNone(self.plan())
        self.job.id = "second"
        self.assertIsNone(self.plan())
        self.job.id = "one"
        self.path.write_bytes(b"replacement")
        self.assertIsNone(self.plan())

    def test_changed_timeline_never_publishes(self):
        p = video_pending.PendingPreview(str(self.path), "one")
        self.addCleanup(p.close)
        p.idr = self.plan()
        p.key = self.key
        cmd = ["ffmpeg", "-ss", "3", "-t", "6", "-i", str(self.path), "-i", "logo",
               "-filter_complex", "[0:v:0]scale=720:1280[out]", "-map", "[out]",
               "-map", "0:a:0?", "file.mp4"]
        self.assertTrue(p._seek_to_first_frame(cmd))
        self.assertEqual(cmd[cmd.index("-vn")-4:cmd.index("-vn")], ["-ss","3","-t","6"])
        self.assertIn("2:a:0", cmd)
        self.assertIn("-xerror", cmd)
        p.scratch = tempfile.TemporaryFile()
        p.scratch.write(b"some bytes")
        p.timestamps = tempfile.TemporaryFile()
        stamps = p.idr[2]
        for t in (stamps[0]+1, *stamps[1:]):
            p.timestamps.write(b"%d\n" % t)
        files = p.scratch, p.timestamps
        p.proc = SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)
        target = self.path.with_name("stamped.mp4")
        with patch.object(cert,"preview_packet_status",return_value=True):
            self.assertFalse(p.finish(target,label="REAL",certify=True))
        self.assertFalse(target.exists())
        self.assertTrue(all(f.closed for f in files))

    def test_audio_report_scoped_to_validated_source(self):
        reply = SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(self.info))
        with patch.object(video_probe.shutil, "which", return_value=sys.executable):
            with video_probe.upload_probe(self.path):
                video_probe.remember(self.path, reply, self.info)
                hint = video_probe.audio_hint(self.path)
                self.assertEqual(video_probe.audio_report(self.path,hint,"ffprobe"), self.info)
                self.job.id = "other"
                self.assertIsNone(video_probe.audio_hint(self.path))
                self.job.id = "one"
                with patch.dict(self.info["streams"][1], codec_name="not_aac"):
                    self.assertIsNone(video_probe.audio_hint(self.path))
                with patch.object(video_probe.shutil, "which", side_effect=[sys.executable,__file__]):
                    self.assertIsNone(video_probe.audio_report(self.path,hint,"other"))
                self.path.write_bytes(b"changed")
                self.assertIsNone(video_probe.audio_report(self.path,hint,"ffprobe"))
            self.assertEqual(hint, {})


class PairedAudio(unittest.TestCase):
    def setUp(self):
        try:
            import audio_detector
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            raise unittest.SkipTest("Audio worker dependencies unavailable") from exc
        self.audio = audio_detector

    def test_discard_both_outputs_on_error_or_short_read(self):
        for code, stderr, size in ((1,b"",400),(0,b"warning",400),(0,b"",256)):
            files = []
            def run(args, **options):
                for arg in args:
                    if arg.endswith(".wav"):
                        files.append(Path(arg))
                        files[-1].write_bytes(b"x"*size)
                return SimpleNamespace(returncode=code, stderr=stderr)
            with patch.object(subprocess,"run",side_effect=run):
                self.assertIsNone(self.audio._extract_audio_pair("source.mp4"))
            self.assertEqual(len(files),2)
            self.assertFalse(any(f.exists() for f in files))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed for sample comparison")
    def test_identical_wavs_and_failure_cleanup(self):
        audio = self.audio
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(tempfile,"tempdir",tmp))
        src = str(Path(tmp, "sample.mp4"))
        subprocess.run(["ffmpeg", "-v","error","-f","lavfi","-i",
                        "aevalsrc=0.1*sin(440*t)|0.2*sin(220*t):s=48000:d=2.1",
                        "-c:a","aac",src], check=True, timeout=20)
        files = audio._extract_audio_pair(src)
        self.assertEqual(len(files),2)
        for ch,seconds in ((1,audio.ANALYSIS_SECONDS),(2,min(audio.ANALYSIS_SECONDS,20))):
            one = audio._extract_audio_wav(src,channels=ch,seconds=seconds)
            self.assertEqual(Path(files[ch-1]).read_bytes(),Path(one).read_bytes())
            os.remove(one)
            os.remove(files[ch-1])
        report = {"streams":[{"codec_type":"audio","duration":"2.1"},
                             {"codec_type":"video","duration":"2.1"}]}
        with patch.object(video_probe,"audio_report",return_value=report), \
                patch.object(audio,"_analyze_wav",side_effect=RuntimeError("fixture")):
            with self.assertRaisesRegex(RuntimeError,"fixture"):
                audio.analyze_audio(src,source_hint=True)
        self.assertEqual(list(Path(tmp).glob("*.wav")), [])


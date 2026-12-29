"""Validate only FFmpeg-generated preview packets, without changing encoding."""
import ast
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import video_cert


class PreviewPackets(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "preview.mp4"
        self.path.write_bytes(b"fixture")
        self.enabled = self.enterContext(patch.object(video_cert, "tune_upload", return_value=True))

    def test_unsupported_source_and_disabled_paths(self):
        with patch.dict(sys.modules, cv2=Mock()) as modules:
            self.enabled.side_effect = lambda name: name != "CERT_PACKETS"
            self.assertIsNone(video_cert.preview_packet_status(self.path))
            self.enabled.side_effect = lambda name: name != "PREVIEW"
            self.assertIsNone(video_cert.preview_packet_status(self.path))
            self.enabled.side_effect = None
            symlink = self.path.with_suffix(".link")
            symlink.symlink_to(self.path)
            self.assertIsNone(video_cert.preview_packet_status(symlink))
            self.path.write_bytes(b"")
            self.assertIsNone(video_cert.preview_packet_status(self.path))
            modules["cv2"].VideoCapture.assert_not_called()

    def test_every_packet_and_file_identity_checked(self):
        cv = Mock()
        cv.VideoWriter_fourcc.side_effect = lambda *code: "".join(code)
        cap = cv.VideoCapture.return_value
        props = {cv.CAP_PROP_FRAME_COUNT: 180, cv.CAP_PROP_FRAME_WIDTH: 720,
                 cv.CAP_PROP_FRAME_HEIGHT: 1280, cv.CAP_PROP_FORMAT: -1,
                 cv.CAP_PROP_FOURCC: "h264", cv.CAP_PROP_CODEC_PIXEL_FORMAT: "I420"}
        cap.get.side_effect = props.__getitem__
        with patch.dict(sys.modules, cv2=cv):
            for packets in (179, 180, 181):
                cap.grab.side_effect = [True] * packets + [False]
                self.assertIs(video_cert.preview_packet_status(self.path), packets == 180)
            for prop, value in [(cv.CAP_PROP_FORMAT, 0), (cv.CAP_PROP_FOURCC, "other"),
                                (cv.CAP_PROP_FRAME_COUNT, 361), (cv.CAP_PROP_FRAME_WIDTH, 721)]:
                with patch.dict(props, {prop: value}):
                    self.assertIsNone(video_cert.preview_packet_status(self.path))
            cap.grab.side_effect = [True] * 180 + [False]
            with patch.object(video_cert, "_identity", side_effect=[(1,), (2,)]):
                self.assertFalse(video_cert.preview_packet_status(self.path))
            cap.grab.side_effect = RuntimeError()
            self.assertIsNone(video_cert.preview_packet_status(self.path))
            self.assertEqual(cap.release.call_count, 9)

    def test_generated_output_only_and_fallback(self):
        node = next(n for n in ast.parse((Path(__file__).resolve().parents[1]/"video.py").read_text()).body
                    if getattr(n, "name", None) == "stamp_preview")
        probe, clip = Mock(return_value=True), Mock(return_value=str(self.path.with_suffix(".tmp")))
        stamp = Mock()
        ns = dict(os=os, subprocess=subprocess, is_valid_video=probe, stamp_video=stamp,
                  clip_first_6_seconds=clip, log=logging.getLogger("test"))
        exec(compile(ast.Module(body=[node], type_ignores=[]), "video.py", "exec"), ns)
        with patch.dict(os.environ, VERIFYD_FAST_PREVIEW="1"), \
                patch.object(video_cert, "preview_packet_status") as packets:
            for result in (True, None, False):
                packets.return_value = result
                ns["stamp_preview"]("source", str(self.path), "id")
                packets.assert_called_with(str(self.path))
            probe.assert_called_once_with(str(self.path))
            clip.assert_called_once_with("source")
            self.assertEqual(stamp.call_count, 4)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_synthetic_h264_preview_with_audio(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("requires OpenCV")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=320x240:rate=30:duration=1", "-f", "lavfi", "-i",
                        "sine=duration=1", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                        "-pix_fmt", "yuv420p", "-threads:v:0", "1", "-c:a", "aac", "-ar", "44100",
                        "-ac", "2", "-movflags", "+faststart", str(self.path)], timeout=30, check=True)
        contents = self.path.read_bytes()
        status = video_cert.preview_packet_status(self.path)
        if status is None:
            self.skipTest("requires FFmpeg raw packet support in OpenCV")
        self.assertTrue(status)
        self.assertEqual(contents, self.path.read_bytes())

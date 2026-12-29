"""Upload preview input isolation and packaged watermark equivalence."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import video_cert as cert


class PreviewPreparation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "test.mp4"
        self.path.write_bytes(b"fixture")
        self.job = SimpleNamespace(func_name="worker.process_upload_job", id="test")
        # Restore only the RQ stub. Restoring the whole import table would
        # unload native modules first imported by the watermark test.
        if "rq" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "rq", sys.modules["rq"])
        else:
            self.addCleanup(sys.modules.pop, "rq", None)
        sys.modules["rq"] = SimpleNamespace(get_current_job=lambda: self.job)
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_CPU_CERT_PREP="1",
                                     VERIFYD_VIDEO_PREVIEW_PROBE="1"))
        self.enterContext(patch.object(cert, "_watermark", None))
        token = cert._offset.set(None)
        self.addCleanup(cert._offset.reset, token)

    def remember(self, duration=15.938):
        cert.remember_offset(self.path, cert.probe_key(self.path), duration)

    def test_original_offset_once_for_same_unchanged_video(self):
        for duration, offset in [(0, 0), (12.0, 0), (12.1, 2), (15.938, 3),
                                 (60, 12), (-1, None), (float("inf"), None)]:
            self.remember(duration)
            self.assertEqual(cert.take_offset(self.path), offset)
            self.assertIsNone(cert.take_offset(self.path))

    def test_reject_source_replacement_during_probe_or_analysis(self):
        key = cert.probe_key(self.path)
        self.path.write_bytes(b"changed")
        cert.remember_offset(self.path, key, 15.938)
        self.assertIsNone(cert.take_offset(self.path))
        self.remember()
        replacement = self.path.with_suffix(".tmp")
        replacement.write_bytes(b"changed")
        os.replace(replacement, self.path)
        self.assertIsNone(cert.take_offset(self.path))

    def test_no_handoff_between_jobs_or_when_disabled(self):
        self.remember()
        self.job.id = "other"
        self.assertIsNone(cert.take_offset(self.path))
        for variable in ("VERIFYD_VIDEO_CPU_CERT_PREP", "VERIFYD_VIDEO_PREVIEW_PROBE"):
            self.remember()
            with patch.dict(os.environ, {variable: "0"}):
                self.assertIsNone(cert.take_offset(self.path))
                self.assertIsNone(cert.probe_key(self.path))
        self.job.func_name = "worker.process_link_job"
        self.assertIsNone(cert.probe_key(self.path))

    def test_watermark_matches_reference_and_refreshes_on_change(self):
        try:
            import numpy
            from PIL import Image
        except ImportError:
            self.skipTest("requires video worker dependencies")
        asset = str(self.root / "logo.png")
        self.enterContext(patch.object(cert, "_ASSET", asset))
        self.assertFalse(cert.preload_watermark())
        image = Image.new("RGBA", (420, 280), (255, 160, 30, 255))
        image.paste((0, 0, 0, 255), (0, 0, 150, 200))
        image.save(asset)
        original, dims, hit = cert.preview_logo(asset, upload=True)
        self.assertEqual((dims, hit), ((280, 186), False))
        self.assertTrue(cert.preload_watermark())
        self.assertEqual(cert.preview_logo(asset, upload=True), (original, dims, True))
        self.assertEqual(cert.preview_logo(asset, upload=False), (original, dims, False))
        image.paste((40, 40, 40, 255), (0, 0, 150, 200))
        image.save(asset)
        current, _, hit = cert.preview_logo(asset, upload=True)
        self.assertFalse(hit)
        self.assertNotEqual(current, original)

    def test_missing_symlink_and_oversize_never_preload(self):
        path = self.root / "logo.png"
        self.enterContext(patch.object(cert, "_ASSET", str(path)))
        render = self.enterContext(patch.object(cert, "_render_logo"))
        path.symlink_to(self.path)
        self.assertFalse(cert.preload_watermark())
        path.unlink()
        with path.open("wb") as file:
            file.truncate(8 * 1024 * 1024 + 1)
        self.assertFalse(cert.preload_watermark())
        render.assert_not_called()

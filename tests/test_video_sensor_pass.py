"""Compare generated upload clips with the original independent detector reads."""
import os
import unittest
from unittest.mock import patch


class SensorPass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector, deepfake_detector
        except ModuleNotFoundError as error:
            if error.name not in {"numpy", "cv2"}:
                raise
            raise unittest.SkipTest("video worker dependencies required") from error
        cls.d, cls.face = detector, deepfake_detector
        cls.np, cls.cv = detector.np, detector.cv2

    def setUp(self):
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_LOCAL_REUSE="1",
                                     VERIFYD_VIDEO_SENSOR_PASS="1", VERIFYD_VIDEO_FACE_SAMPLING="1"))
        self.enterContext(patch.object(self.d, "_silent_clip_streams", return_value=[
            {"codec_type":"video", "codec_name":"h264", "duration":"8"}]))
        self.frames = self.np.random.default_rng(951).integers(0, 256, (240, 48, 320, 3),
                                                               dtype=self.np.uint8)

    def captures(self, *, bad=None):
        cv, frames = self.cv, self.frames
        opened = []

        class Capture:
            def __init__(self, path):
                self.pos, self.reads, self.closed = 0, [], False
                self.bad = bad if not opened else None
                opened.append(self)

            def isOpened(self):
                return True

            def get(self, field):
                return {cv.CAP_PROP_FRAME_WIDTH:320, cv.CAP_PROP_FRAME_HEIGHT:48,
                        cv.CAP_PROP_FRAME_COUNT:len(frames), cv.CAP_PROP_FPS:30,
                        cv.CAP_PROP_POS_FRAMES:self.pos + int(self.bad=="position" and self.pos>=40)}[field]

            def set(self, field, pos):
                self.pos = pos

            def read(self):
                if self.pos >= len(frames):
                    return False, None
                self.reads.append(self.pos)
                self.pos += 1
                return True, frames[self.pos-1]

            def grab(self):
                if self.bad=="grab" and self.pos>=20:
                    return False
                self.pos += 1
                return True

            def release(self):
                self.closed = True

        return Capture, opened

    def test_unmodified_primary_hf_and_sensor_samples(self):
        def run(enabled, bad=None):
            cap, opened = self.captures(bad=bad)
            with patch.dict(os.environ, VERIFYD_VIDEO_SENSOR_PASS=enabled), \
                    patch.object(self.cv, "VideoCapture", side_effect=cap):
                result = self.d.detect_ai("clip", optimize_visual=True)
            self.assertTrue(all(c.closed for c in opened))
            return result, opened
        old, independent = run("0")
        new, merged = run("1")
        self.assertEqual(new, old)
        self.assertEqual(len(independent), len(merged)+2)
        needed = set(range(20)) | set(range(4, 240, 5)) | set(range(0, 240, 16))
        self.assertEqual(merged[0].reads, sorted(needed))
        for failure in ("grab", "position"):
            self.assertEqual(run("1", failure)[0], old)

    def test_face_sampling_preserves_order_retries_every_index_and_respects_opt_out(self):
        def run(flag, bad=None):
            cap, opened = self.captures(bad=bad)
            with patch.dict(os.environ, VERIFYD_VIDEO_FACE_SAMPLING=flag), \
                    patch.object(self.cv, "VideoCapture", side_effect=cap):
                rows = self.face._extract_frames("clip", 6, canonical_clip=True)
            self.np.testing.assert_array_equal(rows, self.frames[::40])
            self.assertTrue(all(c.closed for c in opened))
            return opened
        self.assertEqual(len(run("1")), 1)
        self.assertEqual(len(run("0", "grab")), 1)
        for failure in ("grab", "position"):
            self.assertEqual(len(run("1", failure)), 2)

    def test_joint_upper_triangle_matches_all_three_pairs(self):
        rng = self.np.random.default_rng(91027)
        for shape in ((48, 320, 3), (512, 288, 3), (568, 320, 3)):
            frame = rng.integers(0, 256, shape, dtype=self.np.uint8)
            self.assertEqual(self.d._color_channel_noise_correlation(frame),
                             self.d._color_channel_noise_correlation(frame, joint=True))
            channels = self.cv.split(frame.astype(self.np.float32))
            r, g, b = [(ch - ch.mean()).ravel() for ch in reversed(channels)]
            expected = sum(abs(float(self.np.corrcoef(a, b)[0, 1]))
                           for a, b in ((r,g), (r,b), (g,b))) / 3
            self.assertEqual(self.d._three_correlations(r, g, b), expected)

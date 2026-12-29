"""Local upload optimization must keep every frame, feature and model input."""
import os
import unittest
from unittest.mock import patch


class SharedSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector, deepfake_detector, npr_detector
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "cv2"}:
                raise
            raise unittest.SkipTest("requires worker video dependencies") from exc
        cls.d, cls.face, cls.npr = detector, deepfake_detector, npr_detector
        cls.cv, cls.np = detector.cv2, detector.np

    def test_full_bytes_including_trailing_zero_and_previous_sample_only(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(294)
        first = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        first[7, 7] = 0
        second = first.copy()
        second[7, 7] ^= 1
        other = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        frames = (first, second, second, other, first)
        refs = [d._dct_grid_artifact(g) for g in frames]
        previous = {}
        with patch.object(self.cv, "dct", wraps=self.cv.dct) as transform:
            for g, ref, expected in zip(frames, refs, (64, 1, 0, 64, 64)):
                transform.reset_mock()
                self.assertEqual(ref, d._dct_grid_artifact(
                    g, optimize_visual=True, previous_blocks=previous))
                self.assertEqual(transform.call_count, expected)
                self.assertEqual(len(previous["raw"]), 64)
                # A distinct busy frame has no full hash table.
                self.assertEqual(previous["seen"] is None, expected == 64)

    def test_complete_bgr_samples_before_resize_and_independent_retry(self):
        d, cv, np = self.d, self.cv, self.np
        # Non-divisible length makes the six-frame and twelve-frame strides differ.
        rng = np.random.default_rng(663)
        frames = rng.integers(0, 256, (31, 514, 320, 3), dtype=np.uint8)
        opened = []

        class Capture:
            def __init__(self, path):
                self.pos = 0
                self.fault = path == "bad" and not opened
                opened.append(self)

            def isOpened(self):
                return True

            def get(self, key):
                return {cv.CAP_PROP_FRAME_WIDTH: 320, cv.CAP_PROP_FRAME_HEIGHT: 514,
                        cv.CAP_PROP_FPS: 30, cv.CAP_PROP_FRAME_COUNT: len(frames),
                        cv.CAP_PROP_POS_FRAMES: self.pos + int(self.fault and self.pos == 23)}[key]

            def grab(self):
                self.pos += 1
                return True

            def read(self):
                if self.pos >= len(frames):
                    return False, None
                self.pos += 1
                return True, frames[self.pos-1]

            def set(self, key, value):
                self.pos = value

            def release(self):
                pass

        env = dict(VERIFYD_VIDEO_LOCAL_REUSE="1", VERIFYD_VIDEO_SENSOR_PASS="1",
                   VERIFYD_VIDEO_FACE_SAMPLING="1")
        streams = [{"codec_type": "video", "codec_name": "h264", "duration": "1.033"}]
        with patch.dict(os.environ, **env), patch.object(cv, "VideoCapture", Capture), \
                patch.object(d, "_silent_clip_streams", return_value=streams):
            samples = {}
            result = d.detect_ai("clip", optimize_visual=True, clip_samples=samples,
                                 sample_dino=True, review_count=6)
            self.assertIsInstance(result, tuple)
            # The independent portrait skin check may open its own capture.
            opened.clear()
            for count in (6, 8, 12):
                indices = [i * (len(frames)//count) for i in range(count)]
                np.testing.assert_array_equal(samples[count], frames[indices])
            npr_fast = self.npr.analyze_npr("clip", canonical_clip=True, sampled_bgr=samples[12])
            self.assertEqual(len(opened), 0)
            self.assertEqual(npr_fast, self.npr.analyze_npr("clip", canonical_clip=True))
            self.assertEqual(len(opened), 1)
            with patch.object(self.face, "_load_model", return_value=True), \
                    patch.object(self.face, "_classify_samples", return_value=([0.6]*6, 0)) as score:
                for batch, expected in ((samples[6], 1), (samples[6][:-1], 2)):
                    value, signals = self.face.analyze_deepfake(
                        "clip", "portrait", canonical_clip=True, sampled_bgr=batch)
                    self.assertEqual((value, signals["face_frames"]), (60, 6))
                    self.assertEqual(len(opened), expected)
                    np.testing.assert_array_equal(score.call_args.args[0], samples[6])
            import gpt_vision, dinov2_detector
            self.assertEqual([gpt_vision.encode_review_frame(f) for f in samples["vision"]],
                             gpt_vision.extract_key_frames("clip", 6, canonical_clip=True))
            np.testing.assert_array_equal(samples[8],
                dinov2_detector._extract_frames("clip", 8, canonical_clip=True))
            opened.clear()
            retry = d.detect_ai("bad", optimize_visual=True, clip_samples=samples,
                                sample_dino=True, review_count=6)
            self.assertEqual(retry, result)
            self.assertEqual(samples, {})
            self.assertGreater(len(opened), 1)

"""Offline equivalence checks for clip sampling and noise pattern analysis."""
import unittest
from unittest.mock import Mock, patch


class NoisePatternAnalysis(unittest.TestCase):
    def setUp(self):
        try:
            import npr_detector
        except ModuleNotFoundError as exc:
            if exc.name not in ("numpy", "cv2"):
                raise
            self.skipTest("requires video worker dependencies")
        self.npr = npr_detector
        self.np = npr_detector.np

    def test_radial_average_preserves_mask_order_and_precision(self):
        np = self.np
        rng = np.random.default_rng(427)
        for h, w in [(256, 256), (61, 59)]:
            power = rng.random((h, w), dtype=np.float32)
            y, x = np.ogrid[:h, :w]
            radius = np.sqrt((x - w // 2)**2 + (y - h // 2)**2).astype(int)
            bins = self.npr._radial_bins(h, w)
            self.assertEqual(len(bins), min(h, w) // 2)
            for i, indices in enumerate(bins):
                self.assertFalse(indices.flags.writeable)
                expected = power[radius == i]
                actual = power.ravel()[indices]
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.mean(), expected.mean())

    def test_one_transform_per_frame_preserves_all_five_signals(self):
        npr, np = self.npr, self.np
        rng = np.random.default_rng(212)
        frames = [rng.integers(0, 256, (256, 256)).astype(np.float32) for _ in range(4)]
        checks = [
            ("spectral_slope", npr._analyze_spectral_slope, 4),
            ("grid_artifact_strength", npr._analyze_grid_artifacts, 4),
            ("azimuthal_uniformity", npr._analyze_azimuthal_uniformity, 4),
            ("residual_kurtosis", npr._analyze_residual_kurtosis, 2),
            ("temporal_residual_consistency", npr._analyze_temporal_residual_consistency, 4),
        ]
        expected = {}
        score = 0
        for name, fn, places in checks:
            signal, contribution = fn(frames)
            expected[name] = round(signal, places)
            score += contribution
        expected["npr_score"] = max(0, min(100, score))
        with patch.object(npr, "_extract_gray_frames", return_value=frames), \
                patch.object(np.fft, "fft2", wraps=np.fft.fft2) as fft, \
                patch.object(npr, "_read_canonical_frames") as fast:
            result = npr.analyze_npr("fixture")
            fast.assert_not_called()
            self.assertEqual(fft.call_count, len(frames))
            self.assertEqual(result, (expected["npr_score"], expected))

    def capture(self, count, fps=30):
        cv2, np = self.npr.cv2, self.np
        cap = Mock()
        cap.position = 0

        def read():
            frame = np.full((180, 320, 3), cap.position, dtype=np.uint8)
            cap.position += 1
            return True, frame

        def grab():
            cap.position += 1
            return True

        cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: count,
            cv2.CAP_PROP_FRAME_WIDTH: 320,
            cv2.CAP_PROP_FRAME_HEIGHT: 180,
            cv2.CAP_PROP_FPS: fps,
            cv2.CAP_PROP_POS_FRAMES: cap.position,
        }[prop]
        cap.read.side_effect = read
        cap.grab.side_effect = grab
        return cap

    def test_same_indices_on_full_and_short_clips(self):
        for count in (12, 93, 239, 240):
            cap = self.capture(count)
            with patch.object(self.npr.cv2, "VideoCapture", return_value=cap):
                frames = self.npr._read_canonical_frames("fixture")
            self.assertEqual([int(f[0, 0]) for f in frames],
                             [i * (count // 12) for i in range(12)])
            cap.release.assert_called_once()

    def test_wrong_rate_size_or_incomplete_decode_restarts_by_seeking(self):
        broken = self.capture(240)
        broken.grab.side_effect = [True, False]
        for cap in (broken, self.capture(240, 25), self.capture(241), self.capture(11)):
            with patch.object(self.npr.cv2, "VideoCapture", return_value=cap), \
                    patch.object(self.npr, "_extract_gray_frames", return_value=[]) as seek:
                self.npr.analyze_npr("fixture", canonical_clip=True)
            cap.release.assert_called_once()
            seek.assert_called_once_with("fixture", 12)

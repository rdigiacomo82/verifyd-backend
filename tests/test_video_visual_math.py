"""Exact feature parity on synthetic frames, without network access."""
import unittest
from unittest.mock import Mock, patch


class VisualMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector
        except ModuleNotFoundError as exc:
            if exc.name not in {"numpy", "cv2"}:
                raise
            raise unittest.SkipTest("requires worker video dependencies") from exc
        cls.d = detector
        cls.np = detector.np

    def test_dct_reuses_only_exact_repeats_within_one_frame(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(190)
        tiled = np.tile(rng.integers(0, 256, (8, 8), dtype=np.uint8), (12, 9))
        tiled[2, 1] ^= 1
        expected = d._dct_grid_artifact(tiled)
        with patch.object(d.cv2, "dct", wraps=d.cv2.dct) as transform:
            for n in (1, 2):
                self.assertEqual(d._dct_grid_artifact(tiled, optimize_visual=True), expected)
                self.assertEqual(transform.call_count, 2 * n)
        for shape in ((15, 19), (35, 48), (96, 71), (512, 288)):
            frame = rng.integers(0, 256, shape, dtype=np.uint8)
            self.assertEqual(d._dct_grid_artifact(frame),
                             d._dct_grid_artifact(frame, optimize_visual=True))

    def test_flat_patches_keep_original_edges_brightness_guards_and_ties(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(197)
        for shape in ((16, 41), (17, 17), (48, 64), (147, 92), (320, 568)):
            frame = rng.integers(0, 256, shape, dtype=np.uint8)
            # Equal variance, different spatial arrangements and brightnesses.
            tiles = np.repeat([39, 40, 220, 221, 40, 220], 16)
            checker = np.tile(tiles, (65, 1)).astype(np.uint8)
            checker[:, ::2] -= 1
            checker[:, 1::2] += 1
            checker[:, 64:80] = checker[:, 64:80].reshape(65, 8, 2).transpose(0, 2, 1).reshape(65, 16)
            for frames in ([frame], [checker], [frame, checker, frame.T]):
                self.assertEqual(d._flat_region_noise_floor(frames),
                                 d._flat_region_noise_floor(frames, optimize_visual=True))
            if min(shape) > 16:
                expected = [frame[y:y+16, x:x+16].ravel()
                            for y in range(0, shape[0]-16, 16)
                            for x in range(0, shape[1]-16, 16)]
                np.testing.assert_array_equal(d._luma_blocks(frame), expected)

    def test_sensor_noise_preserves_all_samples(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(499)
        frames = [rng.integers(0, 256, (height, 88, 3), dtype=np.uint8)
                  for height in (16, 32, 45, 68, 176, 568)]
        def measure(fast):
            cap = Mock()
            cap.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
            with patch.object(d.cv2, "VideoCapture", return_value=cap):
                result = d._flat_region_sensor_noise("synthetic", optimize_visual=fast)
            self.assertEqual(cap.read.call_count, len(frames) + 1)
            cap.release.assert_called_once()
            return result
        expected = measure(False)
        self.assertGreater(expected, 0)
        self.assertEqual(measure(True), expected)

    def test_motion_histogram_preserves_magnitude_count_and_angle_boundaries(self):
        d, np = self.d, self.np
        edges = np.linspace(0, 2*np.pi, 17, dtype=np.float32)
        angles = np.concatenate([edges, np.nextafter(edges, np.float32(0)),
                                 np.nextafter(edges, np.float32(7))])
        frames = [np.zeros((8, 8), np.uint8)] * 4
        for count in (0, 49, 50, 153):
            mag = np.ones((3, angles.size), dtype=np.float32)
            mag.ravel()[:count] = np.nextafter(np.float32(1), np.float32(2))
            signals = [(m, angles) for m in mag]
            with patch.object(d.cv2, "calcOpticalFlowFarneback",
                              return_value=np.zeros((8, 8, 2), np.float32)), \
                    patch.object(d.cv2, "cartToPolar", side_effect=signals*2):
                expected = d._omni_flow_entropy(frames)
                self.assertEqual(d._omni_flow_entropy(frames, optimize_visual=True), expected)
                self.assertEqual(expected == 2.0, count < 50)

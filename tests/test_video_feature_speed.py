"""Exhaustive orientation lookup checks for high-resolution uploads."""
import unittest
from unittest.mock import patch


class GradientBins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector
        except ModuleNotFoundError as exc:
            if exc.name not in ("numpy", "cv2"):
                raise
            raise unittest.SkipTest("Requires video dependencies") from exc
        cls.d, cls.np = detector, detector.np

    def test_every_integer_gradient_pair_including_axes(self):
        np = self.np
        bins = self.d._sobel_bins()
        self.assertFalse(bins.flags.writeable)
        self.assertEqual(bins.shape, (2041, 2041))
        values = np.arange(-1020, 1021, dtype=np.float64)
        edges = np.histogram_bin_edges(values, bins=36, range=(-np.pi, np.pi))
        for offset in range(0, values.size, 32):
            angles = np.arctan2(values[offset:offset+32, None], values)
            reference = np.searchsorted(edges[1:-1], angles, side="right")
            np.testing.assert_array_equal(bins[offset:offset+32], reference)

    def test_entropy_on_portrait_noise_saturated_edges_and_flat_frames(self):
        np, d = self.np, self.d
        rng = np.random.default_rng(414)
        gray = rng.integers(0, 256, size=(512, 288), dtype=np.uint8)
        step = np.zeros_like(gray)
        step[:, 32:123] = 255
        for frame in (gray, gray.T, gray[::-1], step, step.T, np.zeros_like(gray),
                      np.full_like(gray, 255), gray.astype(np.float32)):
            self.assertEqual(d._gradient_orientation_entropy(frame),
                             d._gradient_orientation_entropy(frame, compact=True))

    def test_lookup_failure_and_missing_histogram_counts_use_original_path(self):
        np, d = self.np, self.d
        gray = np.random.default_rng(123).integers(0, 256, (512, 288), np.uint8)
        reference = d._gradient_orientation_entropy(gray)
        with patch.object(d, "_sobel_bins", side_effect=MemoryError) as lookup:
            self.assertEqual(d._gradient_orientation_entropy(gray, compact=True), reference)
            lookup.assert_called_once_with()
        with patch.object(d.cv2, "calcHist", return_value=np.zeros((36, 1), np.float32)):
            self.assertEqual(d._gradient_orientation_entropy(gray, compact=True), reference)

    def test_flow_edges_and_adjacent_floats_use_the_same_bins(self):
        np, d = self.np, self.d
        edges = np.linspace(0, 2*np.pi, 9, dtype=np.float32)
        rng = np.random.default_rng(544)
        directions = rng.uniform(0, 2*np.pi, (512, 288)).astype(np.float32)
        directions[:3, :9] = (edges, np.nextafter(edges, np.float32(-1)),
                              np.nextafter(edges, np.float32(7)))
        directions[3, :4] = (np.nan, np.inf, -np.inf, -0.0)
        for angles in (directions, directions.T, directions.astype(np.float64)):
            expected = np.histogram(angles.ravel(), bins=8, range=(0, 2*np.pi))[0]
            np.testing.assert_array_equal(d._flow_angle_counts(angles, compact=True), expected)

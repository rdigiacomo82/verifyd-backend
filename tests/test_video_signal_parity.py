"""Parity against the original scalar patch formulas on synthetic frames."""
import unittest
import cv2
import numpy as np
import detector


class SignalParity(unittest.TestCase):
    def test_patch_statistics(self):
        rng = np.random.default_rng(42)
        for h, w in [(8, 8), (16, 16), (32, 48), (83, 67), (288, 512)]:
            gray = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
            borders, centers = [], []
            for y in range(0, h-7, 8):
                for x in range(0, w-7, 8):
                    a = np.abs(cv2.dct(gray[y:y+8, x:x+8].astype(np.float32)))
                    borders.append(np.concatenate((a[0], a[-1], a[:, 0], a[:, -1])).mean())
                    centers.append(a[1:-1, 1:-1].mean() + 1e-10)
            expected = 1.0 if min(h, w) < 16 else np.mean(borders) / (np.mean(centers) + 1e-10)
            self.assertEqual(float(expected), detector._dct_grid_artifact(gray))
            vals = [float(cv2.Laplacian(gray[y:y+16, x:x+16].copy(), cv2.CV_64F).var())
                    for y in range(0, h-16, 16) for x in range(0, w-16, 16)]
            self.assertEqual(float(np.std(vals)) if vals else 0.0,
                             detector._local_texture_entropy(gray))

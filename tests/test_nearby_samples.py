"""Regression checks for video sampling. No network or user media required."""
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import detector


class FakeCapture:
    def __init__(self, total, fail=False):
        self.total = total
        self.pos = 0
        self.fail = fail
        self.reads = []
        self.seeks = []
        self.closed = False

    def get(self, key):
        return self.total

    def set(self, key, value):
        self.seeks.append(value)
        self.pos = value
        return True

    def grab(self):
        if self.fail and self.pos == 2:
            self.fail = False
            return False
        self.pos += 1
        return True

    def read(self):
        self.reads.append(self.pos)
        frame = np.random.default_rng(self.pos).integers(0, 256, (32, 32, 3), np.uint8)
        self.pos += 1
        return True, frame

    def release(self):
        self.closed = True


class TestNearbySamples(unittest.TestCase):
    def measure(self, total, fail=False):
        cap = FakeCapture(total, fail)
        with patch.object(cv2, "VideoCapture", return_value=cap):
            result = detector._hf_laplacian_kurtosis("synthetic.mp4")
        self.assertTrue(cap.closed)
        step = max(1, total // 15)
        self.assertEqual(cap.reads, list(range(0, min(total, 15*step), step)))
        self.assertGreater(result, 0)
        return cap, result

    def test_positions(self):
        for total in [5, 15, 30, 66, 240, 254, 255, 6000]:
            with self.subTest(total=total):
                cap, _ = self.measure(total)
                self.assertEqual(cap.seeks, [] if total < 255 else cap.reads[1:])

    def test_failed_grab_recovers(self):
        cap, result = self.measure(75, True)
        self.assertEqual(cap.seeks, [5])
        self.assertEqual(result, self.measure(75)[1])

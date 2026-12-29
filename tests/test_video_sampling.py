"""Equivalence, isolation and failure checks for the upload visual path."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import video_cpu


class VideoScheduling(unittest.TestCase):
    def test_restore_threads_on_error_and_no_change_when_already_bounded(self):
        setter = Mock()
        with self.assertRaisesRegex(ValueError, 'test'):
            with video_cpu.one_thread(lambda: 8, setter):
                setter.assert_called_once_with(1)
                raise ValueError("test")
        with video_cpu.one_thread(lambda: 1, setter):
            pass
        self.assertEqual(setter.call_args_list, [call(1), call(8)])

    def test_only_cpu_shadow_uses_one_thread_and_retries_incomplete_result(self):
        try:
            import dinov2_detector as d
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                self.skipTest("requires numpy")
            raise
        frames = list(range(24))
        model = SimpleNamespace(training=False, device=SimpleNamespace(type="cpu"), dtype="fp32")
        torch = Mock(float32="fp32")
        torch.get_num_threads.return_value = 8
        events = []
        torch.set_num_threads.side_effect = events.append
        def infer(sample):
            self.assertEqual(sample, frames)
            events.append('forward')
            return {"n_frames": 22 if len(events) == 2 else 24}
        with patch.dict(sys.modules, torch=torch), patch.object(d, "_dino_model", model), \
                patch.object(d, "_extract_restrav_geometry", side_effect=infer), \
                patch.object(video_cpu, "tune_upload", return_value=True):
            self.assertEqual(d._shadow_geometry(frames, True)["n_frames"], 24)
            self.assertEqual(events, [1, 'forward', 8, 'forward'])
            events.clear()
            d._shadow_geometry(frames, False)
            model.training = True
            d._shadow_geometry(frames, True)
            self.assertEqual(events, ['forward','forward'])

    def test_reject_invalid_or_incomplete_sequential_samples(self):
        cv = SimpleNamespace(CAP_PROP_FRAME_COUNT=0, CAP_PROP_FRAME_WIDTH=1,
                             CAP_PROP_FRAME_HEIGHT=2, CAP_PROP_FPS=3, CAP_PROP_POS_FRAMES=4)
        def capture(count=240, width=320, height=568, fps=30, advance=True):
            cap = Mock()
            props = [count, width, height, fps, 0]
            cap.get.side_effect = props.__getitem__
            def grab():
                props[4] += int(advance)
                return True
            def read():
                return grab(), SimpleNamespace(shape=(height, width, 3), index=props[4]-1)
            cap.grab.side_effect = grab
            cap.read.side_effect = read
            return cap
        with patch.dict(sys.modules, cv2=cv):
            targets = [0, 1, 120, 239]
            self.assertEqual([f.index for f in video_cpu.read_clip_frames(capture(), targets)], targets)
            for cap in (capture(count=241), capture(width=640), capture(height=1280),
                        capture(fps=29.97), capture(advance=False)):
                self.assertIsNone(video_cpu.read_clip_frames(cap, targets))
            for indices in ([0, 0], [5, 2], [3, 240], [-1], [], range(25)):
                self.assertIsNone(video_cpu.read_clip_frames(capture(), indices))
            cap = capture()
            cap.grab.side_effect = [True, False]
            self.assertIsNone(video_cpu.read_clip_frames(cap, [0, 3]))


class FeatureSamples(unittest.TestCase):
    def test_same_review_images_and_dino_samples_even_on_retry(self):
        try:
            import cv2
            import numpy as np
            import gpt_vision as vision
            import dinov2_detector as dino
        except ModuleNotFoundError as exc:
            if exc.name in ("cv2", "numpy"):
                self.skipTest("requires video worker dependencies")
            raise
        class Video:
            pos = 0
            def isOpened(self):
                return True
            def get(self, key):
                return {cv2.CAP_PROP_FRAME_COUNT: 240, cv2.CAP_PROP_FPS: 30,
                        cv2.CAP_PROP_POS_FRAMES: self.pos, cv2.CAP_PROP_FRAME_WIDTH: 320,
                        cv2.CAP_PROP_FRAME_HEIGHT: 568}[key]
            def set(self, key, value):
                self.pos = value
            def read(self):
                self.pos += 1
                return True, np.full((568, 320, 3), self.pos - 1, dtype=np.uint8)
            def grab(self):
                self.pos += 1
                return True
            def release(self):
                pass
        def collect(fast):
            result = []
            for count in (4, 6):
                images = vision.extract_key_frames('clip.mp4', count, canonical_clip=fast)
                self.assertEqual(len(images), count)
                result.extend(images)
            for fn, args, count in ((dino._extract_frames, [8], 8),
                                    (dino._extract_restrav_frames, [], 24)):
                frames = fn('clip.mp4', *args, canonical_clip=fast)
                self.assertEqual(len(frames), count)
                result.extend(int(frame[0, 0, 0]) for frame in frames)
            return result
        with patch.object(cv2, 'VideoCapture', side_effect=lambda path: Video()):
            original = collect(False)
            self.assertEqual(collect(True), original)
            with patch.object(Video, 'grab', return_value=False):
                self.assertEqual(collect(True), original)

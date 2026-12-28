"""Exercise upload ordering without model downloads or API calls."""
import concurrent.futures
import logging
import os
from pathlib import Path
import textwrap
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ShortReview(unittest.TestCase):
    def run_pair(self, clips, mode, legacy='0'):
        src = (ROOT/'detection.py').read_text()
        start = src.index('    def _read_audio_once(')
        block = src[start:src.index('    signal_scores = [', start)]
        visual = threading.Event()
        calls = []

        def read(path, on_review=None):
            calls.append(path)
            if mode == 'error':
                calls.append('error')
                raise RuntimeError('unavailable')
            if mode == 'silent':
                calls.append('silent')
                return 58
            self.assertIsNotNone(on_review)
            calls.append('features ready')
            on_review()
            self.assertTrue(visual.wait(3))
            calls.append('review finished')
            return 53

        def detect(valid):
            calls.append('vision')
            visual.set()
            return valid

        ns = dict(os=os, concurrent=concurrent, log=logging.getLogger('test'),
                  clips=list(range(clips)), video_path='original', overlap_review=True,
                  _get_audio_analyzer=lambda: (read, int), _apply_heavy_models_once=detect,
                  valid=[(30, {}, .2)])
        with patch.dict(os.environ, VERIFYD_SHORT_AUDIO_PARALLEL='1', VERIFYD_OVERLAP_AUDIO=legacy):
            exec(textwrap.dedent(block), ns)
        order = ['features ready', 'vision', 'review finished'] if mode == 'ok' else [mode, 'vision']
        self.assertEqual(calls, ['original', *order])
        self.assertEqual(ns['valid'], [(30, {}, .2)])
        return ns['audio_future'].result()

    def test_local_features_before_vision_and_single_request(self):
        for count in (1, 2, 3):
            for legacy in ('0', '1'):
                self.assertEqual(self.run_pair(count, 'ok', legacy), (53, int))

    def test_silent_or_failed_audio_unblocks_vision_without_retry(self):
        self.assertEqual(self.run_pair(1, 'silent'), (58, int))
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            self.run_pair(1, 'error')

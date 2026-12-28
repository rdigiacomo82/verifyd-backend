"""Exercise the production scheduling block without model downloads or API calls."""
import concurrent.futures
import logging
import os
from pathlib import Path
import textwrap
import threading
import unittest
from unittest.mock import patch


class ShortReview(unittest.TestCase):
    def run_pair(self, clips, enabled, error=False):
        src = (Path(__file__).resolve().parents[1] / 'detection.py').read_text()
        block = src[src.index('    def _read_audio_once('):src.index('    signal_scores = [', src.index('    def _read_audio_once('))]
        audio = threading.Event()
        visual = threading.Event()
        calls = []
        def read(path, on_review=None):
            calls.append(path)
            audio.set()
            if error:
                raise RuntimeError('unavailable')
            if on_review:
                on_review()
            self.assertTrue(visual.wait(3))
            return 53
        def detect(valid):
            self.assertTrue(audio.wait(3))
            visual.set()
            return valid
        ns = dict(os=os, concurrent=concurrent, log=logging.getLogger('test'),
                  clips=list(range(clips)), video_path='original', overlap_review=True,
                  _get_audio_analyzer=lambda: (read, int), _apply_heavy_models_once=detect,
                  valid=[(30, {}, .2)])
        with patch.dict(os.environ, VERIFYD_SHORT_AUDIO_PARALLEL=enabled, VERIFYD_OVERLAP_AUDIO='0'):
            exec(textwrap.dedent(block), ns)
        self.assertEqual(calls, ['original'])
        self.assertEqual(ns['parallel_short'], enabled == '1' and clips == 1)
        self.assertEqual(ns['valid'], [(30, {}, .2)])
        return ns['audio_future'].result()

    def test_schedule(self):
        for count, flag in [(1,'1'), (1,'0'), (2,'1')]:
            self.assertEqual(self.run_pair(count, flag), (53, int))
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            self.run_pair(1,'1',True)

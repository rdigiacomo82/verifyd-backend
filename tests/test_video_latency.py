"""Offline checks for video scan timing, detector reuse and preview offsets."""
import ast
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class VideoLatency(unittest.TestCase):
    def scan(self, status, *, ready=10.1, video=True, changed=False):
        from upload_scanner.extended_path_gate import inspect, Pending
        with tempfile.NamedTemporaryFile() as temp:
            temp.write(b'AB')
            temp.flush()
            self.now = 0
            self.box = Mock()
            self.box.submit.return_value = SimpleNamespace(
                size=2, sha256=hashlib.sha256(b'AC' if changed else b'AB').hexdigest(), job_id='test')
            def verdict(job):
                if self.now < ready:
                    raise Pending()
                return status
            def advance(delay):
                self.now += delay
            self.box.verdict.side_effect = verdict
            return inspect(temp.name, mailbox_factory=lambda: self.box,
                           clock=lambda: self.now, sleep=advance, video=video)

    @patch.dict(os.environ, VERIFYD_VIDEO_FAST_POLL='1')
    def test_polling(self):
        self.assertEqual(self.scan('no_detection', video=False), 'no_detection')
        self.assertEqual(self.now, 12)
        self.assertEqual(self.scan('no_detection'), 'no_detection')
        self.assertEqual(self.now, 10.5)
        self.box.store.cleanup_completed_job.assert_called_once_with('test')
        self.assertEqual(self.scan('blocked'), 'blocked')
        with self.assertRaises(ValueError):
            self.scan('inconclusive')
        with self.assertRaises(ValueError):
            self.scan('no_detection', changed=True)
        with self.assertRaises(ValueError):
            self.scan('no_detection', ready=300)
        self.assertEqual(self.now, 290)
        self.assertLessEqual(self.box.verdict.call_count, 145)
        self.box.store.cleanup_completed_job.assert_not_called()

    def test_preview(self):
        node = next(n for n in ast.parse((ROOT/'video.py').read_text()).body
                    if getattr(n, 'name', '') == '_preview_offset')
        run = Mock()
        ns = dict(os=os, subprocess=subprocess, FFPROBE_BIN='ffprobe',
                  log=logging.getLogger('tests'), is_valid_video=Mock(return_value=False))
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'video.py', 'exec'), ns)
        with patch.dict(os.environ, VERIFYD_VIDEO_PREVIEW_PROBE='1'), patch.object(subprocess, 'run', run):
            for duration, start in [(12, 0), (12.1, 2), (55, 11)]:
                run.return_value.stdout = ('{"streams":[{"codec_type":"video"}],'
                                           '"format":{"duration":%s}}' % duration)
                self.assertEqual(ns['_preview_offset']('input'), start)
            self.assertEqual(run.call_count, 3)
            for invalid in ['{}', 'bad', '{"streams":[],"format":{"duration":30}}']:
                run.return_value.stdout = invalid
                with self.assertRaises(ValueError):
                    ns['_preview_offset']('input')

    def test_classifier_reuse(self):
        try:
            import numpy as np
            import deepfake_detector as d
            import PIL.Image
        except ImportError:
            self.skipTest('requires video worker dependencies')
        cv = Mock()
        cv.data.haarcascades = '/'
        cv.CascadeClassifier.return_value.detectMultiScale.return_value = [(10,10,65,65)]
        cv.cvtColor.side_effect = lambda frame, *args: frame
        model = Mock()
        model.config.id2label = {0:'real', 1:'fake'}
        torch = unittest.mock.MagicMock()
        torch.nn.functional.softmax.return_value.squeeze.return_value = np.array([0.6, 0.4])
        frames = [np.zeros((100,100,3), dtype=np.uint8) for _ in range(6)]
        with patch.dict(sys.modules, cv2=cv, torch=torch), patch.multiple(
                d, _load_model=lambda: True, _extract_frames=lambda *_: frames,
                _df_model=model, _df_processor=Mock(return_value={})):
            for mode, calls in [('0',6),('1',1)]:
                cv.reset_mock()
                model.reset_mock()
                with patch.dict(os.environ, VERIFYD_VIDEO_REUSE_CASCADE=mode,
                                VERIFYD_VIDEO_INFERENCE_MODE=mode):
                    result = d.analyze_deepfake('input', 'portrait')
                self.assertEqual(result[1]['face_frames'], 6)
                self.assertEqual(cv.CascadeClassifier.call_count, calls)
                self.assertEqual(model.call_count, 6)
                self.assertIsNone(d._face_local.cascade)
                if mode == '0':
                    baseline = result
                else:
                    self.assertEqual(result, baseline)

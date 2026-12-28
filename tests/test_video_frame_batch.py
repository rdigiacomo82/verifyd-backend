"""The six-frame path must keep all probabilities or fall back for the full clip."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch


class FrameBatch(unittest.TestCase):
    def setUp(self):
        try:
            import deepfake_detector as d
            import numpy as np
        except ImportError:
            self.skipTest('requires video worker dependencies')
        self.detector = d
        self.np = np

    def evaluate(self, scores, *, shape=(6, 2), error=False, enabled='1'):
        d = self.detector
        frames = list(range(6))
        torch = MagicMock()
        features = [SimpleNamespace(dtype=torch.float32, device=SimpleNamespace(type='cpu'),
                                    shape=(1,3,224,224), index=i) for i in frames]
        def prepare(frame):
            return {'pixel_values': features[frame]}
        model = Mock(training=False)
        model.config.id2label = {0:'Real', 1:'Fake'}
        model.return_value.logits = SimpleNamespace(dtype=torch.float32, shape=shape)
        if error:
            model.side_effect = RuntimeError('test')
        torch.nn.functional.softmax.return_value = self.np.array([[1-x,x] for x in scores])
        scalar = Mock(return_value=0.23)
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ,
                VERIFYD_VIDEO_BATCH_FRAMES=enabled, VERIFYD_VIDEO_INFERENCE_MODE='1'), patch.multiple(
                d, _load_model=lambda: True, _extract_frames=lambda *_: frames,
                _prepare_frame=prepare, _df_model=model, _score_frame=scalar):
            result = d.analyze_deepfake('test', 'portrait')
        if enabled == '1':
            torch.cat.assert_called_once_with(features, dim=0)
            model.assert_called_once_with(pixel_values=torch.cat.return_value)
        else:
            model.assert_not_called()
        self.assertFalse(hasattr(d._face_local, 'forward_seconds'))
        return result, [c.args[0] for c in scalar.call_args_list]

    def test_all_frames_in_order(self):
        scores = [0.02,0.03,0.11,0.81,0.23,0.18]
        (score, signals), calls = self.evaluate(scores)
        self.assertEqual(calls, [])
        self.assertEqual(signals['frame_scores'],scores)
        self.assertEqual(signals['face_frames'],6)
        self.assertEqual(score,23)

    def test_no_partial_scores(self):
        for opts in ({'error':True}, {'shape':(5,2)}, {'enabled':'0'},
                     {'scores':[float('nan')]*6}, {'scores':[0.225]*6},
                     {'scores':[0.2249999]*6}):
            with self.subTest(opts=opts):
                (score, signals), calls = self.evaluate(**{'scores':[0.9]*6, **opts})
                self.assertEqual(calls, list(range(6)))
                self.assertEqual(signals['frame_scores'], [0.23]*6)
                self.assertEqual(score, 23)

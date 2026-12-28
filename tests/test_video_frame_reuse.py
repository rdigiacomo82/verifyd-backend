"""Check exact-input reuse without downloading model weights."""
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


class FrameReuse(unittest.TestCase):
    def test_preserves_order_and_scope(self):
        try:
            import deepfake_detector as d
            import numpy as np
            import PIL.Image
        except ImportError:
            self.skipTest('requires video worker dependencies')
        cv, torch = Mock(), MagicMock()
        cv.cvtColor.side_effect = lambda frame, code: frame
        model = Mock(training=False)
        model.config.id2label = {0:'Real', 1:'Fake'}
        # Use a single mutable backing array. The two inputs differ by one FP32 step.
        buf = np.zeros((1,3,224,224), dtype=np.float32)
        tensor = Mock(dtype=torch.float32, shape=buf.shape, device=SimpleNamespace(type='cpu'))
        tensor.detach.return_value.numpy.return_value = buf
        def prepare(images, **kw):
            buf.flat[0] = np.float32(1.0) + images.getpixel((0,0))[0] * np.finfo(np.float32).eps
            return {'pixel_values': tensor}
        proc = Mock(side_effect=prepare)
        def probabilities(*args, **kw):
            p = 0.75 if buf.flat[0] > 1 else 0.0
            return np.array([1-p,p])
        torch.nn.functional.softmax.side_effect = probabilities
        frames = [np.full((8,8,3), i, dtype=np.uint8) for i in (0,1,0,0,1,0)]
        with patch.dict(sys.modules, cv2=cv, torch=torch), patch.multiple(
                d, _load_model=lambda: True, _extract_frames=lambda *_: frames,
                _detect_face_crop=lambda frame: frame, _df_model=model, _df_processor=proc):
            for enabled, training, expected in [('0',False,6),('1',False,2),
                                                 ('1',False,2),('1',True,6)]:
                model.reset_mock()
                proc.reset_mock()
                model.training = training
                with patch.dict(os.environ, VERIFYD_VIDEO_EXACT_REUSE=enabled):
                    score, detail = d.analyze_deepfake('test', 'portrait')
                self.assertEqual(proc.call_count,6)
                self.assertEqual(model.call_count,expected)
                self.assertEqual(detail['face_frames'],6)
                self.assertEqual(detail['frame_scores'], [0,.75,0,0,.75,0])
                self.assertEqual(score,25)

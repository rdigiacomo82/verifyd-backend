"""Offline parity checks for local processing of generated upload clips."""
import json
import os
import unittest
from unittest.mock import Mock, patch


class LocalAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector as d
        except ModuleNotFoundError as exc:
            if exc.name not in ("numpy", "cv2"):
                raise
            raise unittest.SkipTest("requires worker video dependencies") from exc
        cls.d, cls.np = d, d.np

    def test_texture_exact_including_laplacian_extremes(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(911)
        for shape in [(16, 17), (37, 55), (512, 288), (180, 320)]:
            frame = rng.integers(0, 256, shape, dtype=np.uint8)
            frame[:16, :16] = (np.indices((16, 16)).sum(axis=0) % 2) * 255
            for n in (8, 16):
                self.assertEqual(d._local_texture_entropy(frame, n),
                                 d._local_texture_entropy(frame, n, compact=True))

    def test_confirm_single_silent_video_or_repeat_original_probes(self):
        d = self.d
        video = {"codec_type":"video", "codec_name":"h264", "duration":"8"}
        audio = {"codec_type":"audio", "codec_name":"aac"}
        with patch.object(d.subprocess, "run") as run:
            run.return_value.stderr = ""
            run.return_value.stdout = json.dumps({"streams":[video]})
            streams = d._silent_clip_streams("clip")
            self.assertEqual(streams, [video])
            self.assertNotIn("-select_streams", run.call_args.args[0])
            self.assertEqual(d._audio_ai_signals("clip", streams=streams)["reason"], "no audio track")
            self.assertEqual(run.call_count, 1)
            run.return_value.stderr = "warning"
            self.assertIsNone(d._silent_clip_streams("clip"))
            run.return_value.stderr = ""
            for streams in ([video, audio], [], [audio], [{}], [dict(video, codec_name="hevc")]):
                run.return_value.stdout = json.dumps({"streams": streams})
                self.assertIsNone(d._silent_clip_streams("clip"))
            run.side_effect = OSError
            self.assertIsNone(d._silent_clip_streams("clip"))

    def test_same_frames_edges_and_score_with_independent_fallback(self):
        d, np = self.d, self.np
        rng = np.random.default_rng(701)
        frames = [rng.integers(0, 256, (48, 320, 3), dtype=np.uint8) for _ in range(61)]
        cv = d.cv2
        class Capture:
            def __init__(self, path):
                self.pos = 0
            def isOpened(self):
                return True
            def release(self):
                pass
            def get(self, field):
                return {cv.CAP_PROP_FRAME_WIDTH:320, cv.CAP_PROP_FRAME_HEIGHT:48,
                        cv.CAP_PROP_FPS:30, cv.CAP_PROP_FRAME_COUNT:len(frames),
                        cv.CAP_PROP_POS_FRAMES:self.pos}[field]
            def read(self):
                if self.pos >= len(frames):
                    return False, None
                self.pos += 1
                return True, frames[self.pos-1]
            def grab(self):
                self.pos += 1
                return True
        def run(enabled, bad_position=False):
            metadata = Mock(stderr="", stdout=json.dumps({"streams":[
                {"codec_type":"video", "codec_name":"h264", "duration":"2.033"}]}))
            def probe(command, **kwargs):
                return Mock(stdout="h264") if "-select_streams" in command else metadata
            def capture(path):
                result = Capture(path)
                get = result.get
                if bad_position:
                    result.get = lambda field: -1 if field == cv.CAP_PROP_POS_FRAMES else get(field)
                return result
            with patch.dict(os.environ, VERIFYD_VIDEO_LOCAL_REUSE=enabled), \
                    patch.object(cv, "VideoCapture", side_effect=capture), \
                    patch.object(d.subprocess, "run", side_effect=probe) as probes, \
                    patch.object(d, "_hf_measurement", wraps=d._hf_measurement) as hf, \
                    patch.object(cv, "Canny", wraps=cv.Canny) as canny:
                result = d.detect_ai("clip", optimize_visual=True)
            self.assertEqual(probes.call_count, 1 if enabled == "1" else 2)
            self.assertEqual(canny.call_count, 12 if enabled == "1" else 16)
            self.assertEqual([id(call.args[0]) for call in hf.call_args_list],
                             [id(frames[i]) for i in range(0, 60, 4)])
            return result
        baseline = run("0")
        self.assertEqual(run("1"), baseline)
        self.assertEqual(run("1", bad_position=True), baseline)

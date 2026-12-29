"""Portrait checks must use the original full-color sample, never a nearby frame."""
import os
import unittest
from unittest.mock import Mock, patch


class PortraitDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import detector as d
        except ModuleNotFoundError as error:
            if error.name not in {"numpy", "cv2"}:
                raise
            raise unittest.SkipTest("video worker dependencies required") from error
        cls.d = d

    def test_only_use_supported_single_thread_decoder_with_valid_metadata(self):
        d, cv = self.d, self.d.cv2
        props = {cv.CAP_PROP_N_THREADS: 1, cv.CAP_PROP_FRAME_WIDTH: 320,
                 cv.CAP_PROP_FRAME_HEIGHT: 568, cv.CAP_PROP_FRAME_COUNT: 240,
                 cv.CAP_PROP_FPS: 30, cv.CAP_PROP_POS_FRAMES: 0}
        with patch.object(cv, "getNumberOfCPUs", return_value=8) as cpus, \
                patch.object(cv, "VideoCapture") as create:
            cap = create.return_value
            cap.get.side_effect = props.get
            self.assertIs(d._local_h264_capture("clip"), cap)
            create.assert_called_once_with("clip", cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
            cap.release.assert_not_called()
            for key, bad in ((cv.CAP_PROP_N_THREADS, 8), (cv.CAP_PROP_FRAME_COUNT, 241),
                             (cv.CAP_PROP_FPS, 24), (cv.CAP_PROP_POS_FRAMES, 1)):
                cap.release.reset_mock()
                with patch.dict(props, {key: bad}):
                    self.assertIsNone(d._local_h264_capture("clip"))
                cap.release.assert_called_once()
            create.side_effect = cv.error("unsupported parameter")
            self.assertIsNone(d._local_h264_capture("clip"))
            create.reset_mock()
            cpus.return_value = 1
            self.assertIsNone(d._local_h264_capture("clip"))
            create.assert_not_called()

    def test_exact_active_portrait_frame_and_independent_seek(self):
        d = self.d
        cv, np = d.cv2, d.np
        frames = np.random.default_rng(426).integers(0, 256, (40, 568, 320, 3), dtype=np.uint8)
        convert = cv.cvtColor

        def run(count, share):
            opened, skin_frames = [], []

            def capture(_path, *params):
                cap = Mock(pos=0)
                opened.append(cap)
                cap.get.side_effect = lambda key: {
                    cv.CAP_PROP_N_THREADS: 1,
                    cv.CAP_PROP_FRAME_WIDTH: 320, cv.CAP_PROP_FRAME_HEIGHT: 568,
                    cv.CAP_PROP_FPS: 30, cv.CAP_PROP_FRAME_COUNT: count,
                    cv.CAP_PROP_POS_FRAMES: cap.pos}[key]
                cap.set.side_effect = lambda key, pos: setattr(cap, "pos", pos)

                def grab():
                    cap.pos += 1
                    return cap.pos <= count

                cap.grab.side_effect = grab
                cap.read.side_effect = lambda: (True, frames[cap.pos - 1]) if grab() else (False, None)
                return cap

            def observe(frame, code):
                if code == cv.COLOR_BGR2HSV and frame.shape == frames.shape[1:]:
                    skin_frames.append(frame)
                return convert(frame, code)

            streams = [{"codec_type": "video", "codec_name": "h264", "duration": str(count/30)}]
            with patch.dict(os.environ, VERIFYD_VIDEO_LOCAL_REUSE="1", VERIFYD_VIDEO_SENSOR_PASS="1"), \
                    patch.object(d, "_silent_clip_streams", return_value=streams) as probe, \
                    patch.object(cv, "VideoCapture", side_effect=capture), \
                    patch.object(cv, "cvtColor", side_effect=observe):
                result = d.detect_ai("clip", optimize_visual=True, clip_samples={} if share else None)
            probe.assert_called_once_with("clip")
            for cap in opened:
                cap.release.assert_called_once()
            self.assertEqual(len(skin_frames), 1)
            np.testing.assert_array_equal(skin_frames[0], frames[count // 2])
            return result, opened

        # Frame 10 is kept by the 12-frame sampler. Frame 20 of a 40-frame
        # clip is absent from both the 12- and 6-frame samplers.
        old, direct = run(20, False)
        new, shared = run(20, True)
        self.assertEqual(new, old)
        self.assertEqual((len(direct), len(shared)), (2, 1))
        _, fallback = run(40, True)
        self.assertEqual(len(fallback), 2)
        fallback[1].set.assert_called_once_with(cv.CAP_PROP_POS_FRAMES, 20)

"""Offline checks for audio, sequential review and upload connection isolation."""
import io
import json
import ssl
import sys
import unittest
import urllib.error
import urllib.request
from unittest.mock import Mock, call, patch

import video_review as vr


def request(url=vr._ENDPOINT):
    return urllib.request.Request(url, b'{"model":"test"}', method="POST",
                                  headers={"Authorization":"Bearer fixture"})


class ReviewConnection(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(vr, "tune_upload", return_value=True))
        self.enterContext(patch.object(urllib.request, "getproxies", return_value={}))
        self.http = Mock()
        self.enterContext(patch.dict(sys.modules, httpx=self.http))

    def test_scope_and_certificate_validation(self):
        first, second = Mock(), Mock()
        self.http.Client.side_effect = [first, second]
        first.post.return_value = Mock(status_code=200, content=b"{}")
        with vr.upload_review() as session:
            self.assertTrue(session.fast_audio)
            for stage, timeout in (("audio", 45), ("mini", 60), ("full", 60)):
                self.assertEqual(vr.read_review(request(), timeout=timeout, review=session,
                                               stage=stage), b"{}")
            self.assertEqual(first.post.call_count, 3)
            self.assertEqual(first.cookies.clear.call_count, 3)
            settings = self.http.Client.call_args.kwargs
            self.assertTrue(settings["verify"].check_hostname)
            self.assertEqual(settings["verify"].verify_mode, ssl.CERT_REQUIRED)
            self.assertFalse(settings["follow_redirects"])
            self.assertFalse(settings["trust_env"])
            for sent in first.post.call_args_list:
                self.assertEqual(sent.args, (vr._ENDPOINT,))
                self.assertEqual(sent.kwargs["content"], request().data)
            self.assertEqual([x.kwargs["timeout"] for x in first.post.call_args_list], [45,60,60])
        first.close.assert_called_once()
        with vr.upload_review() as session:
            self.assertIs(session.client, second)
        second.close.assert_called_once()

    def test_every_http_error_is_reported_once_and_no_transport_replay(self):
        client = Mock()
        with patch.object(urllib.request, "urlopen") as legacy:
            for code in (307, 429, 503):
                client.post.return_value = Mock(status_code=code)
                with self.assertRaises(urllib.error.HTTPError) as error:
                    vr.read_review(request(), timeout=60, review=vr.UploadReview(True, client), stage="mini")
                self.assertEqual(error.exception.code, code)
            client.post.side_effect = ConnectionError()
            with self.assertRaises(ConnectionError):
                vr.read_review(request(), timeout=60, review=vr.UploadReview(True, client), stage="full")
            with self.assertRaises(ValueError):
                vr.read_review(request("https://example.invalid/"), timeout=45,
                               review=vr.UploadReview(True, client), stage="audio")
            self.assertEqual(client.post.call_count, 4)
            legacy.assert_not_called()

    def test_setup_failure_or_proxy_preserves_legacy_transport(self):
        self.http.Client.side_effect = RuntimeError()
        for proxies in ({}, {"https":"synthetic"}):
            with patch.object(urllib.request, "getproxies", return_value=proxies), vr.upload_review() as opts:
                self.assertIsNone(opts.client)
                req = request()
                with patch.object(urllib.request, "urlopen", return_value=io.BytesIO(b'{}')) as legacy:
                    self.assertEqual(vr.read_review(req, timeout=45, review=opts, stage="audio"), b'{}')
                    legacy.assert_called_once_with(req, timeout=45)
        self.http.Client.assert_called_once()


class AudioEquivalence(unittest.TestCase):
    def test_crossings_match_reference_on_every_frame(self):
        try:
            import numpy as np
            import librosa
        except ImportError:
            self.skipTest("requires worker audio dependencies")
        import audio_detector as audio
        rng = np.random.default_rng(712)
        for dtype in (np.float32, np.float64):
            for length in (511, 512, 2047, 2048, 2049, 262395):
                for samples in (rng.standard_normal(length).astype(dtype),
                                np.zeros(length, dtype=dtype),
                                rng.choice(np.array([-1e-10, -1.0001e-10, -0., 0., 1., -1.],
                                                    dtype=dtype), length)):
                    expected = librosa.feature.zero_crossing_rate(
                        samples, frame_length=2048, hop_length=512)[0]
                    np.testing.assert_array_equal(audio._mono_crossing_rates(samples), expected)


class ModelRouting(unittest.TestCase):
    def setUp(self):
        try:
            import gpt_vision as vision
        except ImportError:
            self.skipTest("requires worker vision dependencies")
        self.vision = vision
        self.enterContext(patch.object(vision, "OPENAI_API_KEY", "synthetic"))
        self.enterContext(patch.object(vision, "GPT_MINI_ENABLED", True))
        self.enterContext(patch.object(urllib.request, "urlopen", side_effect=AssertionError))
        self.client = Mock()
        self.sleep = self.enterContext(patch("time.sleep"))

    def response(self, value):
        v = self.vision
        content = json.dumps({"scores":dict.fromkeys(v.DIMENSIONS, value),
                              "generator_guess":"Real","top_flags":[]})
        return Mock(status_code=200, content=json.dumps(
            {"choices":[{"finish_reason":"stop","message":{"content":content}}]}).encode())

    def route(self, responses, ctx):
        self.client.reset_mock()
        self.client.post.side_effect = responses
        out = self.vision.gpt_vision_score_with_context(
            ["Zml4dHVyZQ=="] * 6, ctx, review=vr.UploadReview(True, self.client))
        payloads = [json.loads(x.kwargs["content"]) for x in self.client.post.call_args_list]
        self.assertTrue(out["available"])
        for body in payloads:
            self.assertEqual(body["messages"], payloads[0]["messages"])
            self.assertEqual(len(body["messages"][0]["content"]), 7)
            self.assertEqual((body["temperature"], body["max_tokens"]), (0, 500))
        return [body["model"] for body in payloads]

    def test_confident_ambiguous_risky_and_unavailable(self):
        mini, full = self.vision.GPT_MINI_MODEL, self.vision.GPT_MODEL
        easy = {"content_type":"single_subject", "deepfake_score":10}
        self.assertEqual(self.route([self.response(1)], easy), [mini])
        self.assertEqual(self.route([self.response(5), self.response(3)], easy), [mini, full])
        self.assertEqual(self.route([Mock(status_code=503), self.response(3)], easy), [mini, full])
        self.assertEqual(self.route([self.response(3)], dict(easy, deepfake_score=40)), [full])
        self.sleep.assert_not_called()

    def test_unchanged_rate_limit_backoff(self):
        mini = self.vision.GPT_MINI_MODEL
        calls = self.route([Mock(status_code=429)]*3 + [self.response(1)],
                           {"content_type":"single_subject"})
        self.assertEqual(calls, [mini]*4)
        self.assertEqual(self.sleep.call_args_list, [call(15), call(30), call(45)])

    def test_exact_repeat_request_and_safe_trace(self):
        import re
        v = self.vision
        frames = ["fixture-%d" % i for i in range(12)]
        review = vr.UploadReview(True, self.client)
        reply = json.loads(self.response(2).content)
        reply.update(model="gpt-4o-2024-11-20", system_fingerprint="fp_fixture")
        reply["choices"][0]["message"]["content"] = json.dumps({
            "scores":dict.fromkeys(v.DIMENSIONS, 2), "reasoning":"private-remark",
            "generator_guess":"untrusted-generator", "top_flags":[]})
        self.client.post.return_value = Mock(status_code=200, content=json.dumps(reply).encode())
        with self.assertLogs(level="INFO") as logs:
            results = [v.analyze_frames_with_gpt(f, "private-prompt", "action", review=review)
                       for f in (frames, frames, frames[::-1])]
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(results[0]["scores"]), 14)
        calls = self.client.post.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0].kwargs["content"], calls[1].kwargs["content"])
        body = json.loads(calls[0].kwargs["content"])
        content = body["messages"][0]["content"]
        self.assertEqual([c["image_url"]["url"].split(",")[1] for c in content[1:]], frames)
        self.assertTrue(all(c["image_url"]["detail"] == "high" for c in content[1:]))
        prompt = content[0]["text"].lower()
        self.assertEqual(prompt.count("14 dimensions"), 3)
        self.assertNotIn("12 dimensions", prompt)
        self.assertEqual(re.findall(r'"([a-z_]+)": <0-10>', prompt), v.DIMENSIONS)
        self.assertEqual((body["temperature"], body["max_tokens"]), (0, 500))
        lines = " ".join(logs.output)
        tags = re.findall(r"input=([a-f0-9]{24})", lines)
        self.assertEqual(len(tags), 3)
        self.assertEqual(tags[0], tags[1])
        self.assertNotEqual(tags[0], tags[2])
        self.assertIn("model=gpt-4o-2024-11-20 provider=fp_fixture numeric=14", lines)
        for value in ["private-prompt","private-remark","untrusted-generator",*frames,"synthetic"]:
            self.assertNotIn(value, lines)

    def test_refusals_and_changed_evidence_are_not_cached(self):
        v = self.vision
        review = vr.UploadReview(True, self.client)
        for choice in ({"message":{"content":None,"refusal":"restricted"}},
                       {"finish_reason":"content_filter","message":{"content":None}},
                       {"message":{"content":"I cannot assist."}}):
            self.client.post.return_value = Mock(status_code=200, content=json.dumps(
                {"choices":[choice]}).encode())
            out = v.analyze_frames_with_gpt(["fixture"], review=review)
            self.assertTrue(out["available"] and out["gpt_refused"])
            self.assertEqual(out["ai_probability"], 50)
        self.client.post.side_effect = [self.response(2), self.response(8)]
        self.assertEqual([v.analyze_frames_with_gpt(["fixture"], review=review)
                          ["scores"]["skin_texture"] for _ in range(2)], [2, 8])
        self.assertEqual(self.client.post.call_count, 5)

    def test_legacy_rollback_and_unknown_models(self):
        review = vr.UploadReview(True, self.client)
        self.assertTrue(vr.stable_upload(review, "gpt-4o-mini-2024-07-18"))
        self.assertFalse(vr.stable_upload(None, "gpt-4o"))
        self.assertFalse(vr.stable_upload(review, "gpt-4o-other"))
        with patch.dict("os.environ", VERIFYD_VIDEO_STABLE_REVIEW="0"):
            self.client.post.return_value = self.response(4)
            self.vision.analyze_frames_with_gpt(["fixture"], review=review)
            body = json.loads(self.client.post.call_args.kwargs["content"])
            self.assertEqual(body["temperature"], 0.1)
            self.assertEqual(body["messages"][0]["content"][0]["text"], self.vision._DIMENSION_GUIDE)

    def test_audio_stable_sampling_and_same_budget(self):
        import audio_detector as a
        import tempfile
        from pathlib import Path
        review = vr.UploadReview(True, self.client)
        self.client.post.return_value = Mock(status_code=200, content=json.dumps(
            {"choices":[{"message":{"content":json.dumps({"gpt_audio_score":52})}}]}).encode())
        with tempfile.TemporaryDirectory() as folder, patch.object(a, "OPENAI_API_KEY", "fixture"):
            path = Path(folder) / "example.png"
            path.write_bytes(b"fixture")
            with patch.object(a, "_build_audio_diagnostic_png", return_value=str(path)):
                result = a._gpt_spectrogram_review("unused", {}, review=review)
            self.assertEqual(result["gpt_audio_score"], 52)
            self.assertFalse(path.exists())
        self.client.post.assert_called_once()
        body = json.loads(self.client.post.call_args.kwargs["content"])
        self.assertEqual((body["temperature"], body["max_tokens"]), (0, 260))
        self.assertEqual(body["messages"][0]["content"][1]["image_url"]["detail"], "low")

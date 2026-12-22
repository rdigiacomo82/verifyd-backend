"""Network-free regressions for legacy social video routing."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch


def load_video_module():
    # Only these unrelated heavy dependencies are stubbed. The real production
    # module and the repository's real hostname matching helper are exercised.
    config = types.ModuleType("config")
    config.FFMPEG_BIN = "/usr/bin/ffmpeg"
    config.FFPROBE_BIN = "/usr/bin/ffprobe"
    config.TMP_DIR = "/tmp"
    dependencies = {"config": config, "requests": types.ModuleType("requests"),
                    "yt_dlp": types.ModuleType("yt_dlp")}
    spec = importlib.util.spec_from_file_location(
        "_video_source_regression", Path(__file__).resolve().parents[1] / "video.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


class VideoPlatformRoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video = load_video_module()

    def test_supported_sources(self):
        cases = {
            "https://www.youtube.com/watch?v=123": "youtube",
            "https://youtu.be/abc": "youtube",
            "https://m.youtube.com./watch?v=123": "youtube",
            "https://www.tiktok.com/@test/video/123": "tiktok",
            "https://vm.tiktok.com/abc": "tiktok",
            "https://www.instagram.com/reel/abc": "instagram",
            "https://fb.watch/abc": "facebook",
            "https://m.facebook.com/videos/123": "facebook",
            "https://mobile.twitter.com/test/status/123": "twitter",
            "https://x.com/test/status/123": "twitter",
            "https://t.co/abc": "twitter",
            "https://WWW.YOUTUBE.COM/watch?v=123": "youtube",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(self.video._social_video_source(url), expected)

    def test_non_platform_and_invalid_urls(self):
        for url in (
            "https://example.com/?next=https://youtube.com/",
            "https://youtube.com.example.com/video",
            "https://notyoutube.com/video",
            "https://example.com/tiktok.com",
            "https://example.com/#instagram.com",
            "https://youtube.com@example.com/",
            "https://example.com@youtube.com/",
            "https://youtube.com:1234/watch",
            "https://youtube.com../watch",
            "https://youtube.com.\u3002/watch",
            "https://youtube..com/watch",
            "https://bad%.youtube.com/watch",
            "https://bad_.youtube.com/watch",
            "https://bad!.youtube.com/watch",
            "https://-bad.youtube.com/watch",
            "https://bad-.youtube.com/watch",
            "https://youtube.com:/watch",
            "https://[v1.youtube.com]/",
            "https://[v1.youtube.com]:443/",
            "https://[v1.youtube.com]invalid/",
            "https://[2001:db8::1]/",
            "https://[invalid",
            "ftp://youtube.com/",
            "https://example.com/twitter.com",
            "https://example.com/x.com",
            "https://example.com/t.co",
            "",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.video._social_video_source(url), "unknown")
                self.assertFalse(self.video.matches_platform(
                    self.video._platform_hostname(url), self.video.SMVD_DOMAINS))

    def test_query_cannot_override_source(self):
        self.assertEqual(self.video._social_video_source(
            "https://www.youtube.com/watch?next=https://tiktok.com/"), "youtube")

    def test_real_smvd_dispatch(self):
        module = self.video
        with patch.object(module, "RAPIDAPI_KEY", "test-only"), \
             patch.object(module, "_try_smvd_youtube", return_value=True) as youtube, \
             patch.object(module, "_try_smvd_tiktok", return_value=True) as tiktok, \
             patch.object(module, "_try_smvd_instagram", return_value=True) as instagram:
            self.assertTrue(module._try_smvd("https://www.youtube.com/watch?v=123", "dummy"))
            youtube.assert_called_once()
            self.assertTrue(module._try_smvd("https://vm.tiktok.com/abc", "dummy"))
            tiktok.assert_called_once()
            self.assertTrue(module._try_smvd("https://www.instagram.com/reel/abc", "dummy"))
            instagram.assert_called_once()
            self.assertFalse(module._try_smvd("https://example.com/?q=youtube.com", "dummy"))
            self.assertEqual(youtube.call_count, 1)
            self.assertEqual(tiktok.call_count, 1)
            self.assertEqual(instagram.call_count, 1)


if __name__ == "__main__":
    unittest.main()

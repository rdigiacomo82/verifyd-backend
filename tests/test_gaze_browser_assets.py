"""Local assets only. Both client generations must pass their original integrity check."""
import base64
import hashlib
import unittest

from trust_voice_access_web import browser_access, browser_access_v2, router


class AccessBrowserAssetTests(unittest.TestCase):
    def test_versioned_assets(self):
        for path, handler, expected in (
            ("/v1/access.js", browser_access, "0dPjNzpRWOM4KRivqWi/jRcHobTB1bnjO/1299V94/aIAtRpXVYe1Nw8NfPKrcwI"),
            ("/v2/access.js", browser_access_v2, "KdviaqczKmOtwIr9JP803V96jTU9YRtKypzul/xmr/6UpQOUmd+Td/61SQ4l7YqG"),
        ):
            with self.subTest(path=path):
                match = [r for r in router.routes if r.path == router.prefix + path]
                self.assertEqual([r.endpoint for r in match], [handler])
                self.assertEqual(match[0].methods, {"GET"})
                result = handler()
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.media_type, "text/javascript")
                self.assertEqual(result.headers["X-Content-Type-Options"], "nosniff")
                self.assertEqual(base64.b64encode(hashlib.sha384(result.body).digest()).decode(), expected)

    def test_alignment_is_opt_in(self):
        text = browser_access_v2().body.decode()
        self.assertIn("Start eye scan", text)
        self.assertIn("Maybe later", text)
        self.assertIn("Eye scan complete", text)
        self.assertIn("Add another passkey", text)
        self.assertIn("Back to email sign-in", text)
        self.assertNotIn("Start eye scan", browser_access().body.decode())

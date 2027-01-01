"""Local assets only. All client generations must pass their original integrity check."""
import base64
import hashlib
import unittest

from trust_voice_access_web import browser_vera, browser_vera_v2, browser_vera_v3, router


class VeraBrowserHelpTests(unittest.TestCase):
    def test_versioned_assets(self):
        for path, handler, expected in (
            ("/v1/vera.js", browser_vera, "jo9ob+fu/cg6+urf8Pv58Vv0dR5PRfO1tljjhvuGUx7EpfJ9nFM8guRPyHRnxGKb"),
            ("/v2/vera.js", browser_vera_v2, "7EvSATVQnoKf1hdJqFr0V7Ft5zXoAtY8LImif04PwJUdLTDNIGj61NRRYxy5Pa8T"),
            ("/v3/vera.js", browser_vera_v3, "rMjjH3ACQK2GNJw9yxEnPZMenX1CCHRaEnSfEY7QD9OnRkmHxL1I9kTNKW7aWWKQ"),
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

    def test_updated_copy(self):
        text = browser_vera_v2().body.decode()
        self.assertIn("How do I start an activity?", text)
        self.assertNotIn("How do I start a practice activity?", text)
        self.assertIn("Never send a live alert", text)

    def test_v3_updates_safety_topics_only(self):
        def parts(handler):
            before, safety = handler().body.split(b"    safety: [", 1)
            topics, after = safety.split(b"    classroom: [", 1)
            return before, topics.decode(), after

        before, _, after = parts(browser_vera_v2)
        start, safety, end = parts(browser_vera_v3)
        self.assertEqual(start, before)
        self.assertEqual(end, after)
        for expected in (
            "Apply for Principal authorization", "Open Principal application form",
            "Parent / Guardian setup", "Open family tools", "My children",
            "Register a child or check earlier requests", "District representative / Superintendent",
            "Return to Safety", "Show staff awaiting acknowledgment", "Take responsibility",
            "Take over if lead is unavailable", "It sends no alert or All Clear",
            "Never send a live alert", "does not confirm lock-screen delivery",
        ):
            self.assertIn(expected, safety)
        for outdated in ("Choose Register a new school", "Family and school registration", "In My Family Safety"):
            self.assertNotIn(outdated, safety)

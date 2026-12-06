import unittest
from unittest.mock import patch
from fastapi import HTTPException
import trust_voice_safety_apple_review as review


class ReviewerSessionScopeTests(unittest.TestCase):
    def test_only_designated_school_read_and_logout(self):
        prefix = review.PREFIX
        self.assertTrue(review.allowed("GET", prefix + "/schools/demo/roster", "demo"))
        self.assertFalse(review.allowed("GET", prefix + "/schools/other/roster", "demo"))
        self.assertFalse(review.allowed("POST", prefix + "/schools/demo/roster", "demo"))
        self.assertFalse(review.allowed("GET", "/trust-voice/therapy/patients", "demo"))
        self.assertTrue(review.allowed("POST", prefix + "/reviewer-logout", "demo"))

    def test_revoked_session_denied(self):
        token = review.request_scope.set(("GET", review.PREFIX + "/enrollment"))
        try:
            with patch.object(review, "config", return_value=("review", "demo", "spec")), \
                 patch.object(review, "enabled", return_value=True), \
                 patch.object(review, "eligible", return_value=True), \
                 patch.object(review, "review_session_active", return_value=False):
                with self.assertRaises(HTTPException) as exc:
                    review.verify_scope({"identity_id": "review", "school_id": "demo", "session_id": "a"*64})
                self.assertEqual(exc.exception.status_code, 401)
        finally:
            review.request_scope.reset(token)

    def test_active_session_has_no_time_expiry(self):
        token = review.request_scope.set(("GET", review.PREFIX + "/enrollment"))
        try:
            with patch.object(review, "config", return_value=("review", "demo", "spec")), \
                 patch.object(review, "enabled", return_value=True), \
                 patch.object(review, "eligible", return_value=True), \
                 patch.object(review, "review_session_active", return_value=True):
                payload = {"identity_id": "review", "school_id": "demo", "session_id": "a"*64}
                self.assertEqual(review.verify_scope(payload), payload)
        finally:
            review.request_scope.reset(token)


if __name__ == "__main__":
    unittest.main()

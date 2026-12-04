import unittest
from unittest.mock import patch
from fastapi import HTTPException
from trust_voice_therapy_apple_review import _credential, _digest, _require_enabled, login
from trust_voice_safety_apple_review import Login


class TherapyReviewerTests(unittest.TestCase):
    def test_opaque_token(self):
        token = "tvtrv1_" + "a" * 64
        self.assertEqual(_credential("Bearer " + token), _digest(token))
        for invalid in ("", "Bearer normal.session", "Bearer tvtrv1_short"):
            with self.assertRaises(HTTPException):
                _credential(invalid)

    def test_disabled(self):
        with patch("trust_voice_therapy_apple_review.therapy_review_enabled", return_value=False):
            with self.assertRaises(HTTPException):
                _require_enabled()

    def test_bad_password_never_creates_session(self):
        with patch("trust_voice_therapy_apple_review._require_enabled"), \
             patch("trust_voice_therapy_apple_review.authenticated_principal", side_effect=HTTPException(401)), \
             patch("trust_voice_therapy_apple_review.get_db") as db:
            with self.assertRaises(HTTPException):
                login(Login(email="principal@vfvid.com", password="invalid"))
            db.assert_not_called()


if __name__ == "__main__":
    unittest.main()

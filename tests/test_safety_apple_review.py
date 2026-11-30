import unittest
from unittest.mock import patch
from fastapi import HTTPException
import trust_voice_safety_apple_review as review
import hashlib

class SafetyAppleReviewTests(unittest.TestCase):
    def test_exact_read_scope(self):
        p = review.PREFIX
        self.assertTrue(review.allowed("GET", p+"/enrollment", "demo"))
        self.assertTrue(review.allowed("GET", p+"/schools/demo/roster", "demo"))
        for method,path in [("POST",p+"/schools/demo/roster"),
            ("GET",p+"/schools/other/roster"),("GET",p+"/owner/applications"),
            ("GET","/trust-voice/session/me"),("GET",p+"/schools/demo/roster/extra")]:
            self.assertFalse(review.allowed(method,path,"demo"))
    def test_hash(self):
        salt = bytes(32)
        digest = hashlib.pbkdf2_hmac("sha256",b"test-password",salt,600000)
        spec = f"pbkdf2_sha256$600000${salt.hex()}${digest.hex()}"
        self.assertTrue(review.password_valid("test-password",spec))
        self.assertFalse(review.password_valid("incorrect",spec))
        self.assertFalse(review.password_valid("test-password","bad"))
    def test_disabled(self):
        with patch.object(review,"enabled",return_value=False):
            with self.assertRaises(HTTPException) as exc:
                review.login(review.Login(email=review.EMAIL,password="not-real"))
            self.assertEqual(exc.exception.status_code,404)
    def test_wrong_email(self):
        with patch.object(review,"enabled",return_value=True), patch.object(review,"config",return_value=("id","demo","hash")), patch.object(review,"reserve_attempt") as reserve:
            with self.assertRaises(HTTPException) as exc:
                review.login(review.Login(email="other@example.com",password="not-real"))
            self.assertEqual(exc.exception.status_code,401)
            reserve.assert_not_called()
    def test_default_scope_denied(self):
        with patch.object(review,"enabled",return_value=True), patch.object(review,"config",return_value=("id","demo","hash")):
            with self.assertRaises(HTTPException):
                review.verify_scope({"identity_id":"id","school_id":"demo"})

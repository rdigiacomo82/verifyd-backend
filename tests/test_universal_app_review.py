import unittest
from unittest.mock import patch
from fastapi import HTTPException
import universal_app_review as review


class UniversalReviewTests(unittest.TestCase):
    def test_all_supported_apps(self):
        for app in ("circle", "therapy", "classroom", "safety", "video", "detector", "docs", "handle"):
            review.require_app(app)
        with self.assertRaises(HTTPException):
            review.require_app("admin")

    def test_reject_production_tokens(self):
        for token in ("", "Bearer production.session", "Bearer vfrev1_short"):
            with self.assertRaises(HTTPException):
                review.token_digest(token)

    def test_wrong_password(self):
        with patch.object(review, "require_enabled"), patch.object(review, "reserve_attempt"), \
             patch.object(review, "_password_spec", return_value=(400000, b"x"*32, b"y"*32)), \
             patch.object(review, "get_db") as db:
            with self.assertRaises(HTTPException) as error:
                review.login(review.Login(email=review.EMAIL, password="wrong", app="therapy"))
            self.assertEqual(error.exception.status_code, 401)
            db.assert_not_called()

    def test_scope_is_checked_in_session_lookup(self):
        from unittest.mock import MagicMock
        db = MagicMock()
        cur = db.__enter__.return_value.cursor.return_value
        cur.fetchone.return_value = None
        with patch.object(review, "require_enabled"), patch.object(review, "get_db", return_value=db):
            with self.assertRaises(HTTPException) as error:
                review.session("safety", "Bearer vfrev1_" + "a"*64)
            self.assertEqual(error.exception.status_code, 401)
            self.assertIn("AND app=%s", cur.execute.call_args.args[0])
            self.assertEqual(cur.execute.call_args.args[1][1], "safety")

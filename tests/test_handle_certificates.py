import unittest
from unittest.mock import patch
from fastapi import HTTPException
from trust_voice_handle_certificates import render_pdf, schema, REF

class HandleCertificateTests(unittest.TestCase):
    def test_pdf(self):
        data=render_pdf({"handle":"@SyntheticExample","registered_at":"2026-12-05T00:00:00+00:00","reference":"a"*43})
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"%%EOF",data)
    def test_disabled(self):
        with patch.dict("os.environ",{"VERIFYD_HANDLE_CERTIFICATES_ENABLED":"false"}):
            with self.assertRaises(HTTPException) as error:
                schema()
            self.assertEqual(error.exception.status_code,404)
    def test_reference_format(self):
        self.assertIsNotNone(REF.fullmatch("a"*43))
        self.assertIsNone(REF.fullmatch("short"))

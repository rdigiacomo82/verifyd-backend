"""Offline, no-provider contract checks; run before sandbox integration tests."""
import ast, hashlib, hmac, os, unittest, uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if not (ROOT / "trust_voice_therapy_apple_iap.py").exists():
    ROOT = ROOT.parent

def namespace(filename, funcs):
    tree = ast.parse((ROOT / filename).read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in funcs]
    ns = dict(os=os, uuid=uuid, hmac=hmac, hashlib=hashlib, Path=Path)
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), ns)
    return ns

class TherapyBillingContract(unittest.TestCase):
    def setUp(self):
        self.apple = namespace("trust_voice_therapy_apple_iap.py", {"_flag","_enabled","_notifications_on","_roots","_configured","_account_token","_checkout_allowed","_sandbox_allowed"})
        self.google = namespace("trust_voice_therapy_google_iap.py", {"_flag","_service_file","_account_hmac_key","_notifications_configured","_configured","_checkout_allowed","_obfuscated_id"})
    def test_fail_closed_even_with_circle_flags(self):
        with patch.dict(os.environ, {"VERIFYD_CIRCLE_APPLE_IAP_ENABLED":"true","VERIFYD_CIRCLE_GOOGLE_IAP_ENABLED":"true","VERIFYD_CIRCLE_GOOGLE_IAP_PUBLIC_CHECKOUT":"true"}, clear=True):
            self.assertFalse(self.apple["_configured"]())
            self.assertFalse(self.google["_configured"]())
            self.assertFalse(self.apple["_checkout_allowed"]("a"))
            self.assertFalse(self.google["_checkout_allowed"]("a"))
    def test_separate_account_binding(self):
        with patch.dict(os.environ, {"VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET":"x"*32}, clear=True):
            therapy = self.google["_obfuscated_id"]("a")
            circle = hmac.new(b"x"*32,b"a",hashlib.sha256).hexdigest()
            self.assertNotEqual(therapy,circle)
            self.assertEqual(therapy,self.google["_obfuscated_id"]("a"))
        self.assertNotEqual(self.apple["_account_token"]("a"),self.apple["_account_token"]("b"))
        uuid.UUID(self.apple["_account_token"]("a"))
    def test_canonical_product_and_lock(self):
        apple=(ROOT/"trust_voice_therapy_apple_iap.py").read_text()
        google=(ROOT/"trust_voice_therapy_google_iap.py").read_text()
        self.assertIn('PRODUCT = "com.verifyd.therapy.monthly"',apple)
        self.assertIn('PRODUCT = "verifyd_therapy_monthly"',google)
        self.assertIn('apple_account_token_mismatch',apple)
        self.assertEqual(apple.count('"therapy-apple-iap:"'),2)
        self.assertNotIn("circle_apple_subscription",apple)
        self.assertNotIn("circle_google_iap_",google)

if __name__ == "__main__":
    unittest.main()

"""Pure transaction-contract tests, without credentials or network."""
import ast
import hmac
import re
import unittest
from pathlib import Path

source = Path(__file__).resolve().with_name("trust_voice_therapy_lifetime.py")
if not source.exists():
    source = Path(__file__).resolve().parents[1] / "trust_voice_therapy_lifetime.py"
tree = ast.parse(source.read_text())
scope = {"hmac": hmac, "PRODUCT": "verifyd_therapy_lifetime"}
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_validated_purchase")
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
validate = scope["_validated_purchase"]

class TestLifetime(unittest.TestCase):
    def test_only_verified_owned_nonconsumable(self):
        p = {"purchaseState":0, "consumptionState":0, "productId":scope["PRODUCT"],
             "quantity":1, "obfuscatedExternalAccountId":"a"*64, "acknowledgementState":1}
        self.assertTrue(validate(p,"a"*64,False))
        for key,value in [("purchaseState",1),("purchaseState",2),("consumptionState",1),
                          ("productId","verifyd_therapy_monthly"),("quantity",2),
                          ("obfuscatedExternalAccountId","b"*64),("acknowledgementState",None),
                          ("purchaseType",0)]:
            self.assertFalse(validate(dict(p,**{key:value}),"a"*64,False),key)
        self.assertTrue(validate(dict(p,purchaseType=0),"a"*64,True))
    def test_trial_is_durable(self):
        text = source.read_text()
        self.assertIn("ON CONFLICT DO NOTHING",text)
        self.assertIn("2160 hours",text)
        self.assertNotIn("DELETE FROM therapy_lifetime_trials",text)
        self.assertIn("VERIFYD_THERAPY_LIFETIME_LEGACY_MIGRATION_READY",text)

class HTTPException(Exception):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(detail)

scope.update(HTTPException=HTTPException, re=re)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_legacy_receipt_result")
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
legacy = scope["_legacy_receipt_result"]

class TestAppleLegacy(unittest.TestCase):
    def test_only_production_therapy_original_paid_build(self):
        receipt={"status":0,"environment":"Production","receipt":{"bundle_id":"com.verifyd.therapy","original_application_version":"12"}}
        self.assertEqual(legacy(receipt),{"legacy":True})
        self.assertEqual(legacy({**receipt,"receipt":{**receipt["receipt"],"original_application_version":"14"}}),{"legacy":False})
        self.assertEqual(legacy({"status":21007}),{"legacy":False})
        for bad in [{**receipt,"status":21010},{**receipt,"environment":"Sandbox"},
                    {**receipt,"receipt":{**receipt["receipt"],"bundle_id":"com.verifyd.circle"}},
                    {**receipt,"receipt":{**receipt["receipt"],"original_application_version":"unknown"}}]:
            with self.assertRaises(HTTPException): legacy(bad)

if __name__=="__main__": unittest.main()

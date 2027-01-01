"""Offline checks of the stricter submission lookup, separate from /check-npi."""
import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from fastapi import HTTPException
import therapy_screening as screening


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, {
            "database":SimpleNamespace(get_db=None),
            "trust_voice_messages":SimpleNamespace(_identity_from_bearer=None),
        }))
        for key in ("trust_voice_therapy_professionals","therapy_owner_review","trust_voice_admin"):
            sys.modules.pop(key,None)
        self.pro=importlib.import_module("trust_voice_therapy_professionals")
        self.form=self.pro.Application(display_name="Casey Sample", professional_role="Occupational Therapist",
            license_jurisdiction="NY", licensing_board="Example Board", license_number="001234", npi="1234567893")
        self.primary=dict(primary=True,state="NY",license="001234",code="225X00000X")
        self.record=dict(enumeration_type="NPI-1",number=self.form.npi,taxonomies=[self.primary],
                         basic=dict(first_name="Casey",last_name="Sample",status="A"))
        self.lookup=self.enterContext(patch.object(self.pro,"_registry_lookup",
             return_value={"result_count":1,"results":[self.record]}))

    def run_screen(self):
        return screening.screen("applicant",self.form)

    def test_match_is_bound_to_verified_fields(self):
        self.assertEqual(self.run_screen(),("match","225X00000X"))
        self.lookup.assert_called_once_with("1234567893")
        account=dict(id="a",email_lower="one@example.invalid",handle="Example")
        original=screening._fingerprint(account,self.form,"225X00000X")
        for key in account:
            other={**account,key:"other"}
            self.assertNotEqual(original,screening._fingerprint(other,self.form,"225X00000X"))
        self.assertNotEqual(original,screening._fingerprint(account,self.form,"225100000X"))
        for key in ("display_name","professional_role","licensing_board","license_jurisdiction","license_number","npi"):
            other=self.form.model_copy(update={key:"other"})
            self.assertNotEqual(original,screening._fingerprint(account,other,"225X00000X"))

    def test_missing_ambiguous_or_different_license_never_matches(self):
        for tax in ([],[None],[self.primary]*2,[dict(self.primary,state="CT")],
                    [dict(self.primary,license="1234")],[dict(self.primary,primary=False)],
                    [dict(self.primary,code=None)]):
            self.record["taxonomies"]=tax
            self.assertEqual(self.run_screen(),"license_unconfirmed")

    def test_registry_unavailable_or_limited(self):
        self.lookup.return_value=None
        self.assertEqual(self.run_screen(),"unavailable")
        with patch.object(self.pro,"_npi_limit",side_effect=HTTPException(429)):
            self.assertEqual(self.run_screen(),"unavailable")
        self.form.npi=None
        self.assertEqual(self.run_screen(),"missing_npi")
        self.lookup.assert_called_once()

    def test_nonindividual_inactive_and_different_name(self):
        self.record["enumeration_type"]="NPI-2"
        self.assertEqual(self.run_screen(),"organization")
        self.record.update(enumeration_type="NPI-1")
        self.record["basic"]["status"]="D"
        self.assertEqual(self.run_screen(),"inactive")
        self.record["basic"].update(status="A",first_name="Else")
        self.assertEqual(self.run_screen(),"different")

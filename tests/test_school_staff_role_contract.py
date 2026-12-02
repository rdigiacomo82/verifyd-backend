"""Static migration/enrollment contracts; no actual identities or email."""
import ast
import pathlib
import unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
class StaffRoleContract(unittest.TestCase):
    def test_sources_parse(self):
        for name in ("trust_voice_school_staff_invites.py","trust_voice_school_safety_registration.py","trust_voice_school_safety_training.py"):
            ast.parse((ROOT/name).read_text())
    def test_staff_claim_does_not_share_admin_grant_branch(self):
        tree=ast.parse((ROOT/"trust_voice_school_staff_invites.py").read_text())
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="staff_accept_invitation")
        conditional=next(x for x in ast.walk(fn) if isinstance(x,ast.If) and ast.unparse(x.test)=="invite['access_kind'] == 'administrator'")
        self.assertIn("INSERT INTO verifyd_safety_school_admin_delegations",ast.unparse(conditional.body))
        self.assertNotIn("INSERT INTO verifyd_safety_school_admin_delegations",ast.unparse(conditional.orelse))
        self.assertIn("staff_accepted_at=NOW()",ast.unparse(conditional.orelse))
    def test_roster_change_clears_staff_grant(self):
        self.assertIn("staff_accepted_at=NULL",(ROOT/"trust_voice_school_safety_registration.py").read_text())

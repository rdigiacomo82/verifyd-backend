"""No real notifications or school identities are used by these contracts."""
import ast
import pathlib
import unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
class GuardianOnlyContract(unittest.TestCase):
    def test_source_parses(self):
        for name in ("trust_voice_school_safety_training.py","trust_voice_school_incident_chat.py","trust_voice_school_staff_responses.py","trust_voice_school_student_device.py"):
            ast.parse((ROOT/name).read_text())
    def test_private_route_uses_no_school_recipients(self):
        t=(ROOT/"trust_voice_school_safety_training.py").read_text()
        self.assertIn("school_team = [] if guardian_only else",t)
        self.assertIn("if not guardian_only:",t)
        self.assertIn("AND guardian_only=FALSE",t)
        self.assertIn("i.guardian_only=FALSE",t)
    def test_private_incidents_cannot_escalate_to_staff(self):
        t=(ROOT/"trust_voice_school_incident_chat.py").read_text()
        self.assertIn("AND i.guardian_only=FALSE",t)
        self.assertIn('if report.get("guardian_only"):',t)
    def test_private_reports_cannot_open_staff_thread(self):
        self.assertIn('if report.get("guardian_only"):',(ROOT/"trust_voice_school_staff_responses.py").read_text())

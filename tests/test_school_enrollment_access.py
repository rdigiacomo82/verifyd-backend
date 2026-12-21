"""Regression checks for owner-selected enrollment on a new school only."""
import unittest
from unittest.mock import Mock
from pydantic import ValidationError

from trust_voice_school_enrollment_access import in_enrollment_scope
from trust_voice_school_safety_registration import (
    ReviewDecision, SchoolApplication, _activate_on_approval,
)


class EnrollmentAccessTests(unittest.TestCase):
    sid = "sschool_" + "a" * 32

    def decision(self, **kwargs):
        values = dict(decision="approve", verified_official_authority=True,
                      review_note="Independent school verification")
        return ReviewDecision(**{**values, **kwargs})

    def test_legacy_decisions_and_applicants_cannot_request_activation(self):
        self.assertNotIn("activate_enrollment", SchoolApplication.model_fields)
        self.assertFalse(_activate_on_approval(self.decision(), "Maple School"))
        self.assertFalse(_activate_on_approval(self.decision(activate_enrollment=False), "Maple School"))
        with self.assertRaises(ValidationError):
            self.decision(activate_enrollment="true")

    def test_only_independently_verified_approval_can_activate(self):
        for control in (dict(decision="reject"), dict(internal_test_school=True),
                        dict(verified_official_authority=False)):
            choice = self.decision(activate_enrollment=True, **control)
            self.assertFalse(_activate_on_approval(choice, "Maple School"))
        choice = self.decision(activate_enrollment=True)
        self.assertFalse(_activate_on_approval(choice, "Maple School Test Only "))
        self.assertTrue(_activate_on_approval(choice, "Maple School"))

    def test_existing_school_scope_needs_no_database_or_registration(self):
        cur = Mock()
        self.assertTrue(in_enrollment_scope(self.sid, {self.sid}, cur))
        self.assertFalse(in_enrollment_scope("unknown", {"*"}, cur))
        cur.execute.assert_not_called()

    def test_no_grant_before_schema_and_no_cached_access(self):
        cur = Mock()
        cur.fetchone.side_effect = [None, {"column": 1}, {"approved": 1}, {"column": 1}, None]
        self.assertFalse(in_enrollment_scope(self.sid, set(), cur))
        self.assertTrue(in_enrollment_scope(self.sid, set(), cur))
        self.assertFalse(in_enrollment_scope(self.sid, set(), cur))
        self.assertEqual(cur.execute.call_args.args[1], (self.sid,))

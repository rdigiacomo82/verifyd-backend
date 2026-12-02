"""Regression coverage for optional guardian review notes."""
import unittest

from pydantic import ValidationError

from trust_voice_school_family_invitations import FinalBatchApproval


class OptionalGuardianReviewNoteTests(unittest.TestCase):
    def payload(self, **changes):
        data = {
            "invite_ids": ["synthetic-invitation"],
            "independently_verified_family_relationships": True,
        }
        data.update(changes)
        return data

    def test_note_can_be_omitted_or_blank(self):
        self.assertEqual(FinalBatchApproval(**self.payload()).review_note, "")
        self.assertEqual(FinalBatchApproval(**self.payload(review_note="")).review_note, "")

    def test_short_note_is_accepted(self):
        self.assertEqual(FinalBatchApproval(**self.payload(review_note="Reviewed")).review_note, "Reviewed")

    def test_length_limit_remains(self):
        with self.assertRaises(ValidationError):
            FinalBatchApproval(**self.payload(review_note="a" * 701))

    def test_verification_still_required(self):
        with self.assertRaises(ValidationError):
            FinalBatchApproval(**self.payload(independently_verified_family_relationships=False))
        with self.assertRaises(ValidationError):
            FinalBatchApproval(invite_ids=["synthetic-invitation"])

    def test_at_least_one_invitation_required(self):
        with self.assertRaises(ValidationError):
            FinalBatchApproval(**self.payload(invite_ids=[]))


if __name__ == "__main__":
    unittest.main()

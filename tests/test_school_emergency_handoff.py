"""Exercise manual handoff checks with synthetic memberships and no external requests."""
import json
from unittest import TestCase
from unittest.mock import patch
from fastapi import HTTPException
import trust_voice_school_broadcasts as school


class HandoffTests(TestCase):
    def setUp(self):
        self.actor = self.enterContext(patch.object(school, "_actor", return_value={"id":"employee"}))
        self.enterContext(patch.object(school, "schema"))
        self.db = self.enterContext(patch.object(school, "get_db"))
        self.cur = self.db.return_value.__enter__.return_value.cursor.return_value
        self.check_role = self.enterContext(patch.object(school, "role", return_value=("admin", False)))
        self.state = {"approved":True, "suspended":False, "acknowledged":True,
                      "automatic_enabled":False, "push_configured":False, "accepted_backups":0}
        self.enterContext(patch.object(school, "_readiness", return_value=self.state))
        self.authorized = self.enterContext(patch.object(school, "acknowledged", return_value=True))
        self.live = self.enterContext(patch("trust_voice_school_incident_chat._live_allowed_in_cursor", return_value=False))

    def check(self, allowed):
        result = school.emergency_handoff_status("school", "signed-in")
        self.assertEqual(result.headers["Cache-Control"], "no-store")
        self.assertEqual(json.loads(result.body), {
            "ok":True, "school_id":"school", "role":self.check_role.return_value[0],
            "manual_handoff_allowed":allowed, "emergency_services_connected":False})
        self.actor.assert_called_with("signed-in")
        self.check_role.assert_called_with(self.cur, "school", "employee")

    def test_personnel_without_automated_delivery(self):
        for role in [("admin", True), ("admin", False), ("response", False), ("staff", False)]:
            self.check_role.return_value = role
            self.check(True)

    def test_not_personnel(self):
        for kind in ("student", "guardian", "responder", None):
            self.check_role.return_value = (kind, False)
            with self.assertRaises(HTTPException) as denied:
                self.check(False)
            self.assertEqual(denied.exception.status_code, 403)

    def test_missing_role_or_school_signoff(self):
        self.check_role.side_effect = HTTPException(403)
        with self.assertRaises(HTTPException) as denied:
            self.check(False)
        self.assertEqual(denied.exception.status_code, 403)
        self.live.assert_not_called()

    def test_approval_and_suspension_apply_even_with_live_rollout(self):
        self.live.return_value = True
        self.state.update(approved=False)
        self.check(False)
        self.state.update(approved=True, suspended=True)
        self.check(False)

    def test_revoked_acknowledgments(self):
        self.state.update(acknowledged=False)
        self.check(False)
        self.state.update(acknowledged=True)
        self.authorized.return_value = False
        self.check(False)

    def test_existing_explicit_activation(self):
        self.live.return_value = True
        self.state.update(acknowledged=False)
        self.authorized.return_value = False
        self.check(True)

    def test_no_actor(self):
        self.actor.side_effect = HTTPException(401)
        with self.assertRaises(HTTPException) as denied:
            self.check(False)
        self.assertEqual(denied.exception.status_code, 401)
        self.db.assert_not_called()

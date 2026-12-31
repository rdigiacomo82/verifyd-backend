"""Isolated preference contract tests; no production DB or notification calls."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch
from fastapi import HTTPException
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
def stub(**kw):
    return types.SimpleNamespace(**kw)

with patch.dict(sys.modules, {
    "database": stub(get_db=lambda: None),
    "trust_voice_school_safety_training": stub(_actor=lambda _: {"id": "principal-a"}, _audit=Mock()),
    "trust_voice_school_safety_consents": stub(_school_accepted=Mock(return_value=True), POLICY_VERSION="test"),
    "trust_voice_school_principal_alerts": stub(_schema=lambda: None, _auto_ready=lambda *a: False, _readiness=lambda *a: {}),
    "trust_voice_push": stub(notify_identity_push=Mock()),
    "safety_attention_policy": stub(attention_schools=lambda: [], attention_enabled=lambda *a: False),
    "safety_delivery_logging": stub(delivery_logger=lambda *a: Mock()),
}):
    spec = importlib.util.spec_from_file_location("broadcasts_under_test", ROOT / "trust_voice_school_broadcasts.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)


class DistressSoundTests(unittest.TestCase):
    def setUp(self):
        self.cur = Mock()
        self.cur.fetchone.return_value = None
        @contextmanager
        def db():
            yield stub(cursor=lambda: self.cur)
        for k, v in {"get_db": db, "schema": Mock(), "_distress_sound_schema": Mock(),
                     "_actor": Mock(return_value={"id": "principal-a"}),
                     "_audit": Mock(), "notify_identity_push": Mock(),
                     "_school_accepted": Mock(return_value=True)}.items():
            p = patch.object(m, k, v); p.start(); self.addCleanup(p.stop)

    def test_default_exactly_five(self):
        self.cur.fetchone.side_effect = [{"kind": "admin", "role": "principal"}, None]
        v = m.get_distress_sound("school-a", "Bearer fictional")
        self.assertEqual(v["sound_id"], "original")
        self.assertTrue(v["can_change"])
        self.assertEqual(len(v["choices"]), 5)
        self.assertEqual(len({x["id"] for x in v["choices"]}), 5)
        self.assertEqual(v["scope"], "foreground_web_only")

    def test_each_valid_choice_can_be_saved(self):
        for sound_id, _ in m._DISTRESS_SOUNDS:
            self.cur.reset_mock()
            self.cur.fetchone.side_effect = [{"kind": "admin", "role": "principal"}]
            result = m.set_distress_sound("school-a", m.DistressSoundPreference(sound_id=sound_id), "Bearer fictional")
            self.assertEqual(result["sound_id"], sound_id)
            self.assertEqual(self.cur.execute.call_args.args[1], ("school-a", sound_id, "principal-a"))
        m.notify_identity_push.assert_not_called()

    def test_read_selected_and_readonly(self):
        self.cur.fetchone.side_effect = [{"kind": "student", "role": "student"}, {"sound_id": "rising_sweep"}]
        v = m.get_distress_sound("school-b", "Bearer fictional")
        self.assertEqual(v["sound_id"], "rising_sweep")
        self.assertFalse(v["can_change"])
        self.assertEqual(self.cur.execute.call_args.args[1], ("school-b",))

    def test_invalid_sound_and_fields_denied(self):
        for invalid in ["", "default", "https://bad.example/a.mp3", "all_clear", None]:
            with self.assertRaises(ValidationError):
                m.DistressSoundPreference(sound_id=invalid)
        with self.assertRaises(ValidationError):
            m.DistressSoundPreference(sound_id="original", school_id="other", send=True)

    def test_nonprincipal_including_delegated_admin_denied(self):
        for role_kind, role in [("admin", "responder"), ("staff", "responder"), ("student", "student"), ("guardian", "guardian")]:
            self.cur.reset_mock()
            self.cur.fetchone.side_effect = [{"kind": role_kind, "role": role}]
            with self.assertRaises(HTTPException) as e:
                m.set_distress_sound("school-a", m.DistressSoundPreference(sound_id="double_pulse"), "Bearer fictional")
            self.assertEqual(e.exception.status_code, 403)
            self.assertFalse(any("INSERT" in c.args[0] for c in self.cur.execute.call_args_list))
        m._audit.assert_not_called()
        m.notify_identity_push.assert_not_called()

    def test_cross_school_and_unapproved_school_denied(self):
        self.cur.fetchone.side_effect = [None]
        with self.assertRaises(HTTPException) as e:
            m.get_distress_sound("unrelated-school", "Bearer fictional")
        self.assertEqual(e.exception.status_code, 403)
        self.cur.fetchone.side_effect = [{"kind":"admin","role":"principal"}]
        m._school_accepted.return_value = False
        with self.assertRaises(HTTPException) as e:
            m.set_distress_sound("unapproved-school", m.DistressSoundPreference(sound_id="triple_pulse"), "Bearer fictional")
        self.assertEqual(e.exception.status_code, 403)

    def test_unknown_saved_value_falls_back(self):
        self.cur.fetchone.side_effect = [{"kind": "admin", "role": "principal"}, {"sound_id": "future-unknown"}]
        self.assertEqual(m.get_distress_sound("school-a", "Bearer fictional")["sound_id"], "original")

    def test_write_only_preference_and_audit(self):
        self.cur.fetchone.side_effect = [{"kind": "admin", "role": "principal"}]
        m.set_distress_sound("school-a", m.DistressSoundPreference(sound_id="alternating_tone"), "Bearer fictional")
        writes = [c.args[0] for c in self.cur.execute.call_args_list if "INSERT INTO" in c.args[0]]
        self.assertEqual(len(writes), 1)
        self.assertIn("verifyd_safety_distress_sound_settings", writes[0])
        m._audit.assert_called_once()
        m.notify_identity_push.assert_not_called()

if __name__ == "__main__":
    unittest.main()

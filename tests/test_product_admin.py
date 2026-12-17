"""Product admin contract tests (no production database access)."""
import os
import unittest
import sys
import importlib.util
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch
from types import SimpleNamespace
from fastapi import HTTPException, Response

# The reporting code only receives a cursor; no real database is required here.
with patch.dict(sys.modules, {"database": SimpleNamespace(get_db=lambda: None)}):
    spec = importlib.util.spec_from_file_location("product_admin_isolated", Path(__file__).resolve().parents[1] / "trust_voice_admin.py")
    admin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(admin)

NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


class Cursor:
    def __init__(self, sources, identities=()):
        self.sources, self.identities = sources, identities
        self.rows = []
        self.queried = []
    def execute(self, sql, args=None):
        self.queried.append((sql, args))
        if "to_regclass" in sql:
            self.rows = [{"present": args[0].removeprefix("public.") in self.sources}]
        elif "FROM public.verifyd_identities" in sql:
            self.rows = [i for i in self.identities if i["id"] in args[0]]
        else:
            self.rows = next(rows for table, rows in self.sources.items()
                             if ("FROM public." + table + "\n") in sql)
    def fetchone(self):
        return self.rows[0]
    def fetchall(self):
        return self.rows


def record(account, count=1):
    return {"account": account, "total":count, "last_recorded_at":NOW}

def identity(id):
    return {"id":id,"email":id+"@example.test","handle":id,"display_name":id,"status":"active","created_at":"2026-01-01"}


class ProductReportTest(unittest.TestCase):
    def test_docs_unique_account_and_partial_coverage(self):
        c=Cursor({"verifyd_docs_sessions":[record("a@example.test",2)],
                   "verifyd_docs_bulk_access":[record("a@example.test",3),record("b@example.test")]})
        d=admin._product_report(c,"docs")
        self.assertEqual(d["summary"],{"accounts":2,"active_accounts":1,"sessions":2,"bulk_jobs":4})
        self.assertEqual({u["id"] for u in d["users"]},{"a@example.test","b@example.test"})
        self.assertTrue(all("token_digest" not in sql and "filename" not in sql for sql,_ in c.queried))
    def test_missing_table_is_not_zero(self):
        d=admin._product_report(Cursor({}),"handle")
        self.assertIsNone(d["summary"]["accounts"])
        self.assertIsNone(d["summary"]["allocations"])
        self.assertEqual(d["users"],[])
    def test_only_attributed_users_and_no_classroom_content(self):
        c=Cursor({"verifyd_circle_classes":[record("teacher",3)],
                  "verifyd_circle_class_members":[record("student",2)]},
                  [identity("teacher"),identity("student"),identity("circleonly")])
        d=admin._product_report(c,"classroom")
        self.assertEqual({u["id"] for u in d["users"]},{"teacher","student"})
        self.assertEqual(d["summary"]["classes"],3)
        self.assertIsNone(d["summary"]["submissions"])
        self.assertTrue(all("instructions" not in sql and "feedback" not in sql for sql,_ in c.queried))
    def test_therapy_excludes_clinical_tables(self):
        c=Cursor({"verifyd_therapy_professional_applications":[record("pro")],
                  "verifyd_therapy_members":[record("clinicalclient")]},
                 [identity("pro"),identity("clinicalclient")])
        d=admin._product_report(c,"therapy")
        self.assertEqual([u["id"] for u in d["users"]],["pro"])
        self.assertFalse(any("verifyd_therapy_members" in sql or "license_number" in sql for sql,_ in c.queried))
    def test_admin_auth_and_allowlist(self):
        with patch.dict(os.environ, {"ADMIN_KEY":"test-key"}):
            for invalid in ("","incorrect"):
                with self.assertRaises(HTTPException) as result:
                    admin.trust_voice_admin_product("docs",Response(),invalid)
                self.assertEqual(result.exception.status_code,401)
            with self.assertRaises(HTTPException) as result:
                admin.trust_voice_admin_product("unknown",Response(),"test-key")
            self.assertEqual(result.exception.status_code,404)
        with patch.dict(os.environ, {"ADMIN_KEY":""}):
            with self.assertRaises(HTTPException):
                admin.trust_voice_admin_product("docs",Response(),"test-key")

if __name__ == "__main__":
    unittest.main()

import os
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch
from fastapi import Response, HTTPException

database=types.ModuleType("database")
database.get_db=MagicMock()
with patch.dict(sys.modules,{"database":database}):
    import trust_voice_admin as report

class ProductOverviewTests(unittest.TestCase):
    def test_unauthorized_never_queries_database(self):
        with patch.dict(os.environ,{"ADMIN_KEY":"synthetic"},clear=True), patch.object(report,"get_db") as db:
            for key in ("","wrong"):
                with self.assertRaises(HTTPException) as exc:
                    report.product_overview(Response(),key)
                self.assertEqual(exc.exception.status_code,401)
            db.assert_not_called()

    def test_counts_and_missing_schema(self):
        conn=MagicMock()
        cur=conn.cursor.return_value
        results=[]
        for index,table in enumerate(report._PRODUCT_COUNTS.values()):
            results.append({"relation":table if index else None})
            if index:
                results.append({"n":0 if index==1 else 5})
        cur.fetchone.side_effect=results
        response=Response()
        with patch.dict(os.environ,{"ADMIN_KEY":"synthetic"},clear=True), patch.object(report,"get_db",return_value=nullcontext(conn)):
            result=report.product_overview(response,"synthetic")
        self.assertIsNone(result["counts"]["handle_allocations"])
        self.assertEqual(result["counts"]["handle_certificates"],0)
        self.assertEqual(result["counts"]["docs_session_records"],5)
        self.assertEqual(response.headers["cache-control"],"no-store, private")
        self.assertEqual(set(result),{"generated_at","counts","notes"})
        self.assertTrue(all("SELECT COUNT(*)" in a.args[0] or "to_regclass" in a.args[0] or "SET LOCAL" in a.args[0] for a in cur.execute.call_args_list))

if __name__=="__main__":
    unittest.main()

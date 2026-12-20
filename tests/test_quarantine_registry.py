import sqlite3
import unittest
import test_quarantine_mailbox as fixtures
from upload_scanner.quarantine_registry import Registry, SOURCES
from upload_scanner.quarantine_mailbox import Rejected

class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ProtocolTests("test_pending_then_exact_result")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.revoked=False
        self.registry=Registry(self.db,self.fixture.mail,
            lambda actor,owner,resource,source,action: actor == owner and not self.revoked)
    def test_all_source_types_preserve_owner_scope(self):
        for source in sorted(SOURCES):
            job=self.registry.submit(actor="A",owner="A",resource="synthetic-resource",source=source,
               file_path=self.fixture.path,authorized_limit=1024)
            self.assertEqual(self.registry.poll(actor="A",job_id=job),"pending")
            with self.assertRaises(Rejected): self.registry.poll(actor="B",job_id=job)
            self.fixture.mail.scan_one(job,lambda _:"no_detection",scanner_limit=1024)
            self.assertEqual(self.registry.poll(actor="A",job_id=job),"no_detection")
            with self.assertRaises(Rejected):
                with self.registry.inspected_bytes(actor="B",job_id=job): pass
            with self.registry.inspected_bytes(actor="A",job_id=job) as f:
                self.assertEqual(f.read(),self.fixture.path.read_bytes())
            self.revoked=True
            with self.assertRaises(Rejected):
                with self.registry.inspected_bytes(actor="A",job_id=job): pass
            self.revoked=False
    def test_unauthorized_submission(self):
        with self.assertRaises(Rejected):
            self.registry.submit(actor="B",owner="A",resource="synthetic-resource",
                source="external_hostinger",file_path=self.fixture.path,authorized_limit=1024)
        self.assertEqual(self.db.execute("select count(*) from staging_quarantine_jobs").fetchone()[0],0)

if __name__ == "__main__":
    unittest.main()

"""Real disposable PostgreSQL tests. No production database URL is accepted."""
import os
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import test_quarantine_mailbox as fixtures
from upload_scanner.quarantine_admission import Admission, Scope, APPS
from upload_scanner.quarantine_mailbox import Rejected
from upload_scanner.quarantine_registry import SOURCES

@unittest.skipUnless(os.getenv("VERIFYD_TEST_DISPOSABLE_PG") == "1", "CI disposable database only")
class AdmissionTests(unittest.TestCase):
    @contextmanager
    def transaction(self):
        import psycopg2
        conn = psycopg2.connect(host="127.0.0.1",port=5432,dbname="quarantine_candidate",
                                user="candidate",password="candidate-ci-only",connect_timeout=3)
        try:
            with conn:
                with conn.cursor() as cur:
                    yield cur
        finally:
            conn.close()

    def setUp(self):
        self.fixture = fixtures.ProtocolTests("test_pending_then_exact_result")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.revoked = False
        with self.transaction() as cur:
            cur.execute("DROP TABLE IF EXISTS verifyd_quarantine_admission_candidate")
            cur.execute(Path("upload_scanner/sql/quarantine_admission_candidate.sql").read_text())
            cur.execute("DROP TABLE IF EXISTS candidate_delivery")
            cur.execute("CREATE TABLE candidate_delivery (job_id text PRIMARY KEY, payload bytea NOT NULL)")
        self.admission = Admission(self.transaction,self.fixture.mail,
              lambda cur,actor,scope,action: actor == scope.owner and not self.revoked)
        self.scope = Scope("circle","owner-a","resource-a","direct_upload")

    def submit(self, scope=None):
        return self.admission.submit(actor="owner-a",scope=scope or self.scope,
                              file_path=self.fixture.path,authorized_limit=1024)

    def scan(self, job_id, status="no_detection"):
        return self.fixture.mail.scan_one(job_id,lambda _: status,scanner_limit=1024)

    def persist(self, cur, stream, job, scope):
        cur.execute("INSERT INTO candidate_delivery VALUES (%s,%s)",(job.job_id,stream.read()))
        return job.job_id

    def test_every_app_and_source_denies_cross_scope_and_replay(self):
        for app in sorted(APPS):
            for source in sorted(SOURCES):
                scope=Scope(app,"owner-a","resource-a",source)
                job=self.submit(scope)
                self.assertEqual(self.admission.poll(actor="owner-a",scope=scope,job_id=job),"pending")
                for other in (Scope(app,"owner-b","resource-a",source),
                              Scope(app,"owner-a","resource-b",source),
                              Scope(next(a for a in APPS if a != app),"owner-a","resource-a",source)):
                    with self.assertRaises(Rejected):
                        self.admission.poll(actor=other.owner,scope=other,job_id=job)
                self.scan(job)
                self.assertEqual(self.admission.poll(actor="owner-a",scope=scope,job_id=job),"no_detection")
                with self.assertRaises(Rejected):
                    self.admission.consume(actor="owner-b",scope=scope,job_id=job,persist=self.persist)
                self.assertEqual(self.admission.consume(actor="owner-a",scope=scope,job_id=job,persist=self.persist),job)
                with self.assertRaises(Rejected):
                    self.admission.consume(actor="owner-a",scope=scope,job_id=job,persist=self.persist)
        with self.transaction() as cur:
            cur.execute("SELECT count(*) FROM candidate_delivery")
            self.assertEqual(cur.fetchone()[0],len(APPS)*len(SOURCES))

    def test_pending_blocked_and_revoked(self):
        job=self.submit()
        with self.assertRaises(Rejected):
            self.admission.consume(actor="owner-a",scope=self.scope,job_id=job,persist=self.persist)
        self.scan(job,"blocked")
        self.assertEqual(self.admission.poll(actor="owner-a",scope=self.scope,job_id=job),"blocked")
        with self.assertRaises(Rejected):
            self.admission.consume(actor="owner-a",scope=self.scope,job_id=job,persist=self.persist)
        job=self.submit()
        self.scan(job)
        self.revoked=True
        with self.assertRaises(Rejected):
            self.admission.consume(actor="owner-a",scope=self.scope,job_id=job,persist=self.persist)

    def test_transaction_rolls_back_and_concurrent_consumption_is_once_only(self):
        job=self.submit()
        self.scan(job)
        def fail(cur,stream,job,scope):
            self.persist(cur,stream,job,scope)
            raise RuntimeError("synthetic failure")
        with self.assertRaises(RuntimeError):
            self.admission.consume(actor="owner-a",scope=self.scope,job_id=job,persist=fail)
        barrier=threading.Barrier(2)
        def worker():
            barrier.wait(timeout=5)
            try:
                self.admission.consume(actor="owner-a",scope=self.scope,job_id=job,persist=self.persist)
                return True
            except Rejected:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(lambda _:worker(),range(2))),[False,True])
        with self.transaction() as cur:
            cur.execute("SELECT count(*) FROM candidate_delivery")
            self.assertEqual(cur.fetchone()[0],1)


@unittest.skipUnless(os.getenv("VERIFYD_TEST_DISPOSABLE_PG") == "1", "CI disposable database only")
class GreetingLedgerPostgresTests(unittest.TestCase):
    def test_real_schema_exact_version_freshness_and_permanent_hold(self):
        import hashlib
        import uuid
        import psycopg2
        from psycopg2 import sql
        from psycopg2.extras import RealDictCursor
        from fastapi import HTTPException
        from upload_scanner.legacy_r2_audit import Ledger, GREETING_BUCKET, GREETING_PREFIX
        from upload_scanner.greeting_ledger import exact_greeting_verdict

        # Fixed local disposable CI database; never accept a deployment DSN.
        conn = psycopg2.connect(host="127.0.0.1", port=5432, dbname="quarantine_candidate",
                                user="candidate", password="candidate-ci-only",
                                connect_timeout=3, cursor_factory=RealDictCursor)
        try:
            schema = sql.Identifier("greeting_fixture_" + uuid.uuid4().hex)
            with conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
                cur.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))

            @contextmanager
            def connect():
                # All writes stay in one disposable transaction and roll back.
                yield conn

            ledger = Ledger(connect)
            ledger.initialize()
            bucket = GREETING_BUCKET
            key = GREETING_PREFIX + "synthetic/greeting.wav"
            payload = b"synthetic greeting bytes"
            version = '"synthetic-version"'
            digest = hashlib.sha256(payload).hexdigest()

            def check(data=payload, etag=version, path=key):
                return exact_greeting_verdict(bucket, path, etag, data, connect=connect)

            self.assertFalse(check())
            ledger.save(bucket, key, version, len(payload), digest, "no_detection")
            self.assertTrue(ledger.seen(bucket, key, version, len(payload)))
            self.assertTrue(check())
            self.assertFalse(check(data=b"x" * len(payload)))
            self.assertFalse(check(etag='"different-version"'))
            self.assertFalse(check(path=GREETING_PREFIX + "other/greeting.wav"))

            # Refresh candidates are stale for maintenance before playback expires.
            with conn.cursor() as cur:
                cur.execute("UPDATE verifyd_legacy_r2_scan_audit_v1 SET scanned_at=now()-interval '19 hours'")
            self.assertFalse(ledger.seen(bucket, key, version, len(payload)))
            self.assertTrue(check())
            with conn.cursor() as cur:
                cur.execute("UPDATE verifyd_legacy_r2_scan_audit_v1 SET scanned_at=now()-interval '25 hours'")
            self.assertFalse(ledger.seen(bucket, key, version, len(payload)))
            self.assertFalse(check())
            ledger.save(bucket, key, version, len(payload), digest, "no_detection")
            self.assertTrue(check())
            ledger.save(bucket, key, version, len(payload), digest, "blocked_by_policy")
            with conn.cursor() as cur:
                cur.execute("UPDATE verifyd_legacy_r2_scan_audit_v1 SET scanned_at=now()-interval '40 days'")
            # Neither age nor a later clean write can remove a held version.
            ledger.save(bucket, key, version, len(payload), digest, "no_detection")
            self.assertTrue(ledger.seen(bucket, key, version, len(payload)))
            with self.assertRaises(HTTPException) as err:
                check(data=b"x" * len(payload))
            self.assertEqual(err.exception.status_code, 422)
            self.assertFalse(check(etag='"different-version"'))
        finally:
            conn.rollback()
            conn.close()

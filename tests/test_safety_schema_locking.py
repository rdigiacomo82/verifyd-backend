"""Run against the disposable broadcast CI PostgreSQL service only."""
import importlib.util
import os
import sys
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def training_module(db):
    path = Path(__file__).resolve().parents[1] / "trust_voice_school_safety_training.py"
    spec = importlib.util.spec_from_file_location("isolated_training", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        spec.name: module,
        "database": SimpleNamespace(get_db=db),
        "trust_voice_messages": SimpleNamespace(_identity_from_bearer=None),
        "trust_voice_signaling": SimpleNamespace(_identity_by_handle=None, _normalize_handle=None),
        "trust_voice_permissions": SimpleNamespace(trust_circle_contains=None),
        "trust_voice_blocking": SimpleNamespace(identities_blocked=None),
    }):
        spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.getenv("VERIFYD_BROADCAST_SYNTHETIC_PG_TEST") == "1",
                     "Requires the disposable broadcast PostgreSQL service")
class TrainingSchema(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2 import sql
        from psycopg2.extras import RealDictCursor

        self.ddl = []

        class RecordingCursor(RealDictCursor):
            def execute(cur, query, vars=None):
                if isinstance(query, str) and query.lstrip().upper().startswith(("CREATE ", "ALTER ", "DROP ")):
                    self.ddl.append(query)
                return super().execute(query, vars)

        def connect():
            return psycopg2.connect(host="127.0.0.1", port=5432, user="broadcast_ci",
                                    password="broadcast_ci", dbname="broadcast_ci",
                                    cursor_factory=RecordingCursor, connect_timeout=3)

        schema = sql.Identifier("school_locks_" + uuid.uuid4().hex)
        with closing(connect()) as conn, conn, conn.cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(schema))

        def cleanup():
            with closing(connect()) as conn, conn, conn.cursor() as cur:
                cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
        self.addCleanup(cleanup)

        @contextmanager
        def db():
            with closing(connect()) as conn, conn:
                with conn.cursor() as cur:
                    cur.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
                    cur.execute("SET LOCAL lock_timeout='2s'")
                yield conn
        self.db = db
        with db() as conn, conn.cursor() as cur:
            cur.execute("CREATE TABLE verifyd_identities (id text PRIMARY KEY)")
        self.a, self.b = training_module(db), training_module(db)
        self.ddl.clear()

    def test_two_workers_share_bootstrap_and_keep_closure_reads_available(self):
        # Independent module instances model processes with separate _ready flags.
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(m._schema) for m in (self.a, self.b)]
            for task in tasks:
                task.result(timeout=10)
        self.assertEqual(sum("CREATE TABLE IF NOT EXISTS verifyd_safety_training_members" in s
                             for s in self.ddl), 1)
        self.ddl.clear()
        with self.db() as conn, conn.cursor() as cur:
            # Keep the same read locks an in-flight student closure lookup holds.
            cur.execute("SELECT * FROM verifyd_safety_training_reports LIMIT 0")
            cur.execute("SELECT * FROM verifyd_safety_training_incidents LIMIT 0")
            self.a._ready = False
            self.a._schema()
            cur.execute("SELECT role FROM verifyd_safety_training_members LIMIT 0")
        self.assertTrue(self.a._ready)
        self.assertEqual(self.ddl, [])

    def test_partial_migration_restores_only_missing_objects_and_preserves_audit(self):
        self.a._schema()
        with self.db() as conn, conn.cursor() as cur:
            cur.execute("""ALTER TABLE verifyd_safety_training_members DROP COLUMN response_accepted_at;
                ALTER TABLE verifyd_safety_training_contacts ALTER COLUMN backup_id SET NOT NULL;
                DROP INDEX safety_training_incident_lookup;
                INSERT INTO verifyd_identities VALUES ('staff'),('guardian'),('child');
                INSERT INTO verifyd_safety_training_schools (school_id,school_name,created_by)
                    VALUES ('a','School','staff');
                INSERT INTO verifyd_safety_training_members (school_id,identity_id,role,verified_by)
                    VALUES ('a','staff','principal','staff');
                INSERT INTO verifyd_safety_training_contacts (school_id,student_id,primary_id,backup_id)
                    VALUES ('a','child','guardian','staff')""")
        self.ddl.clear()
        self.b._schema()
        self.assertEqual(len(self.ddl), 3)
        self.ddl.clear()
        self.a._ready = False
        self.a._schema()
        self.assertEqual(self.ddl, [])
        with self.db() as conn, conn.cursor() as cur:
            cur.execute("SELECT primary_id,backup_id FROM verifyd_safety_training_contacts")
            self.assertEqual(cur.fetchall(), [{"primary_id": "guardian", "backup_id": None}])
            cur.execute("SELECT action FROM verifyd_safety_training_audit")
            self.assertEqual(cur.fetchall(), [{"action": "school_staff_removed_from_guardian_backup"}])

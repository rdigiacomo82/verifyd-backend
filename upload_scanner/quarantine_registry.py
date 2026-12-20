"""Staging prototype of owner-bound job registry across upload ingress sources.

Requires an application-owned authorization callback. No caller-controlled
database path, SQL, signed URLs or publication. SQLite is ONLY a test adapter;
production needs a reviewed PostgreSQL migration, transactional outbox, quotas
and per-route state transitions before any flag is activated.
"""
from dataclasses import asdict
from contextlib import contextmanager
import json
import sqlite3
from upload_scanner.quarantine_mailbox import Job, Rejected, Pending

SOURCES = frozenset({"direct_upload", "external_resend", "external_hostinger",
                     "legacy_private_object", "alternate_storage", "provider_recording",
                     "linked_media"})
def valid_scope(value):
    return isinstance(value, str) and 0 < len(value) <= 200 and all(ord(c) >= 32 for c in value)

class Registry:
    def __init__(self, connection, mailbox, authorize):
        self.db, self.mailbox, self.authorize = connection, mailbox, authorize
        self.db.execute("""CREATE TABLE IF NOT EXISTS staging_quarantine_jobs (
          job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, resource TEXT NOT NULL,
          source TEXT NOT NULL, descriptor TEXT NOT NULL,
          state TEXT NOT NULL CHECK(state IN ('pending','no_detection','blocked','inconclusive'))
        )""")
        self.db.commit()
    def _allowed(self, actor, owner, resource, source, action):
        if (not all(valid_scope(x) for x in (actor,owner,resource)) or source not in SOURCES
                or self.authorize(actor,owner,resource,source,action) is not True):
            raise Rejected("not authorized")
    def submit(self, *, actor, owner, resource, source, file_path, authorized_limit):
        self._allowed(actor,owner,resource,source,"submit")
        # The external fetch/authorization adapter has already established the
        # private origin and byte limits. It must never parse complex formats first.
        job=self.mailbox.submit(file_path,authorized_limit=authorized_limit)
        with self.db:
            self.db.execute("INSERT INTO staging_quarantine_jobs VALUES (?,?,?,?,?,?)",
                (job.job_id,owner,resource,source,json.dumps(asdict(job),sort_keys=True),"pending"))
        return job.job_id
    def _record(self, actor, job_id, action):
        row=self.db.execute("SELECT owner,resource,source,descriptor FROM staging_quarantine_jobs WHERE job_id=?",(job_id,)).fetchone()
        if row is None:
            raise Rejected("not authorized")
        owner, resource, source, descriptor=row
        self._allowed(actor,owner,resource,source,action)
        return Job(**json.loads(descriptor)),owner,resource,source
    def poll(self, *, actor, job_id):
        job, owner, resource, source=self._record(actor,job_id,"inspect")
        try:
            status=self.mailbox.verdict(job)
        except Pending:
            return "pending"
        # Never cache an authorization decision across the network read.
        self._allowed(actor,owner,resource,source,"inspect")
        with self.db:
            self.db.execute("UPDATE staging_quarantine_jobs SET state=? WHERE job_id=?",(status,job_id))
        return status
    @contextmanager
    def inspected_bytes(self, *, actor, job_id):
        job, owner, resource, source=self._record(actor,job_id,"consume")
        with self.mailbox.verified_snapshot(job) as snapshot:
            self._allowed(actor,owner,resource,source,"consume")
            yield snapshot

"""PostgreSQL admission candidate, not wired to any deployed app.

The caller owns an already authenticated actor, existing membership checks,
quota, idempotency and resource authorization. No caller-selected DB or
bucket. Authorization callbacks must query the same transaction cursor and
lock the relevant domain authorization rows against concurrent revocation.
Only DB-only downstream operations may be committed by consume(); external
effects require a separate reviewed transactional outbox. Never serve the
quarantine object or return a signed URL. Explicit schema migration, no DDL
from application runtime.
"""
from dataclasses import dataclass
from upload_scanner.quarantine_mailbox import Job, Pending, Rejected
from upload_scanner.quarantine_registry import SOURCES, valid_scope

APPS = frozenset({"circle", "safety", "docs", "handle", "video", "classroom", "therapy"})

@dataclass(frozen=True)
class Scope:
    app: str
    owner: str
    resource: str
    source: str

    def validate(self):
        if (self.app not in APPS or self.source not in SOURCES
                or not valid_scope(self.owner) or not valid_scope(self.resource)):
            raise Rejected("not authorized")

class Admission:
    """Connection factory supplies fresh transaction context per call.

    It must commit on successful exit, roll back on any exception and release
    the connection. The same callback rechecks authorization after network IO,
    and consume holds the locked job row and domain ACL locks through commit.
    """
    def __init__(self, transaction, mailbox, authorize):
        self.transaction, self.mailbox, self.authorize = transaction, mailbox, authorize

    def _allow(self, cur, actor, scope, action):
        scope.validate()
        if not valid_scope(actor) or self.authorize(cur, actor, scope, action) is not True:
            raise Rejected("not authorized")

    def _load(self, cur, actor, scope, job_id, action, lock=False):
        self._allow(cur, actor, scope, action)
        # Owner, application, resource and source are all part of the query.
        if not isinstance(job_id, str) or len(job_id) != 32:
            raise Rejected("not authorized")
        sql = """SELECT job_id,size_bytes,sha256,created_epoch,expires_epoch,state
                 FROM verifyd_quarantine_admission_candidate
                 WHERE job_id=%s AND app=%s AND owner_id=%s AND resource_id=%s AND source=%s"""
        if lock:
            sql += " FOR UPDATE"
        cur.execute(sql, (job_id,scope.app,scope.owner,scope.resource,scope.source))
        row = cur.fetchone()
        if not row:
            raise Rejected("not authorized")
        job, state = Job(*row[:5]), row[5]
        job.validate(int(self.mailbox.clock()))
        return job, state

    def submit(self, *, actor, scope, file_path, authorized_limit):
        with self.transaction() as cur:
            self._allow(cur, actor, scope, "submit")
        # Private snapshot, bounded upload, signed manifest. No DB lock held
        # during network I/O. If second authorization or DB write fails the
        # orphan is never associated with an app record; lifecycle must expire it.
        job = self.mailbox.submit(file_path, authorized_limit=authorized_limit)
        with self.transaction() as cur:
            self._allow(cur, actor, scope, "submit")
            job.validate(int(self.mailbox.clock()))
            cur.execute("""INSERT INTO verifyd_quarantine_admission_candidate
             (job_id,app,owner_id,resource_id,source,sha256,size_bytes,created_epoch,expires_epoch)
             VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
             (job.job_id,scope.app,scope.owner,scope.resource,scope.source,
              job.sha256,job.size,job.created,job.expires))
        return job.job_id

    def poll(self, *, actor, scope, job_id):
        with self.transaction() as cur:
            job, state = self._load(cur,actor,scope,job_id,"inspect")
            if state == "consumed":
                return state
        try:
            verdict = self.mailbox.verdict(job)
        except Pending:
            verdict = "pending"
        with self.transaction() as cur:
            current, state = self._load(cur,actor,scope,job_id,"inspect",lock=True)
            if current != job:
                raise Rejected("changed job")
            if state == "consumed":
                return state
            if state != "pending" and verdict != state:
                raise Rejected("changed or unavailable verdict")
            if state == "pending" and verdict != "pending":
                cur.execute("""UPDATE verifyd_quarantine_admission_candidate
                  SET state=%s WHERE job_id=%s AND state='pending'""",(verdict,job_id))
            return verdict

    def consume(self, *, actor, scope, job_id, persist):
        """Commit one DB-only operation on exact inspected bytes.

        persist(cur, snapshot, job, scope) must NOT publish bytes, do network
        IO, commit, or return the stream. It may atomically insert an existing
        application-owned DB record; only the authorized downstream worker may
        act on that record after separately validating the exact bytes and ACL.
        Exceptions roll back the consumption. A consumed job cannot be replayed.
        """
        with self.transaction() as cur:
            job, state = self._load(cur,actor,scope,job_id,"consume")
            if state not in ("pending","no_detection"):
                raise Rejected("not accepted by scanner")
        # Verify byte digest and authenticated fresh verdict before locking DB.
        with self.mailbox.verified_snapshot(job) as snapshot:
            with self.transaction() as cur:
                current,state = self._load(cur,actor,scope,job_id,"consume",lock=True)
                if current != job or state not in ("pending","no_detection"):
                    raise Rejected("not accepted by scanner")
                result = persist(cur,snapshot,job,scope)
                cur.execute("""UPDATE verifyd_quarantine_admission_candidate
                  SET state='consumed',consumed_at=now()
                  WHERE job_id=%s AND state IN ('pending','no_detection')""",(job_id,))
                if cur.rowcount != 1:
                    raise Rejected("not accepted by scanner")
                return result

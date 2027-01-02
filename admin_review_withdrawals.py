"""Owner-confirmed test cleanup. A withdrawal never grants access or sends a decision."""
import uuid

from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool, StrictStr


class Confirmation(BaseModel, extra="forbid"):
    confirmed_test: StrictBool
    confirm_handle: StrictStr = Field(min_length=2, max_length=101, pattern=r"^@[^@\s]+$")

    def require_test(self):
        if not self.confirmed_test:
            raise HTTPException(422, "Confirm that this is a test application.")


class TherapyWithdrawal(Confirmation):
    identity_id: StrictStr = Field(min_length=1, max_length=160)
    submitted_at: StrictStr = Field(min_length=1, max_length=64)


class HandleWithdrawal(Confirmation):
    target: StrictStr = Field(pattern=r"^[a-z0-9_]{3,32}$")


def result(target):
    return {"status": "withdrawn", "target": target,
            "message": "Withdrawn and archived. No email sent."}


def changed():
    return HTTPException(409, "Check the handle and refresh the pending list.")


def therapy(cur, actor, data):
    from admin_review_trials import THERAPY, withdraw
    data.require_test()
    if data.identity_id == THERAPY:
        return withdraw(cur, "therapy", actor, data.confirm_handle, data.submitted_at)

    # Match the exact submission, including its owner. A reapplication has the
    # same identity_id but a new submitted_at. Lock in the same order as apply.
    cur.execute("SELECT handle FROM verifyd_identities WHERE id=%s FOR SHARE",
                (data.identity_id,))
    person = cur.fetchone()
    if not person or data.confirm_handle != "@" + person["handle"]:
        raise changed()
    cur.execute("""SELECT submitted_at FROM verifyd_therapy_professional_applications
        WHERE identity_id=%s AND status='pending' AND reviewed_at IS NULL
          AND reviewed_by IS NULL FOR UPDATE""", (data.identity_id,))
    row = cur.fetchone()
    if not row or row["submitted_at"].isoformat() != data.submitted_at:
        raise changed()

    # Only archive the application. The identity, credentials and existing audit
    # records are untouched. A new application can use this identity again.
    cur.execute("SELECT pg_advisory_xact_lock(541821557)")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_withdrawals (
        identity_id TEXT REFERENCES verifyd_identities(id) ON DELETE CASCADE,
        submitted_at TIMESTAMPTZ, application JSONB NOT NULL, withdrawn_at TIMESTAMPTZ,
        PRIMARY KEY(identity_id,submitted_at)
    )""")
    cur.execute("""WITH archived AS (
        INSERT INTO verifyd_therapy_withdrawals(identity_id,submitted_at,application,withdrawn_at)
        SELECT a.identity_id,a.submitted_at,to_jsonb(a),NOW()
        FROM verifyd_therapy_professional_applications a
        WHERE a.identity_id=%s AND a.status='pending'
        ON CONFLICT (identity_id,submitted_at) DO NOTHING
        RETURNING identity_id,submitted_at,application
    )
    DELETE FROM verifyd_therapy_professional_applications a USING archived w
    WHERE a.identity_id=w.identity_id AND a.submitted_at=w.submitted_at
      AND to_jsonb(a)=w.application RETURNING a.identity_id""",
                (data.identity_id,))
    if not cur.fetchone():
        raise changed()
    cur.execute("""INSERT INTO verifyd_therapy_professional_decisions
        (event_id,applicant_id,reviewer_id,previous_status,next_status,reason,credential_check_attested)
        VALUES (%s,%s,%s,'pending','withdrawn','Owner confirmed a test application.',FALSE)""",
                (str(uuid.uuid4()), data.identity_id, actor))


def handle(cur, data):
    from admin_review_trials import HANDLE, withdraw
    data.require_test()
    if data.target == HANDLE:
        return withdraw(cur, "handle", "org-review:owner", data.confirm_handle)

    # Each Handle submission has its own immutable case ID. Retain the original
    # row and evidence, exactly as for other completed organization requests.
    cur.execute("""UPDATE vf_org_requests SET state='withdrawn',reviewed=NOW()
        WHERE id=%s AND name=%s AND state='pending' AND reviewed IS NULL AND identity_id IS NULL
        RETURNING id,name""", (data.target, data.confirm_handle[1:]))
    row = cur.fetchone()
    if not row:
        raise changed()
    cur.execute("""INSERT INTO vf_org_log(request_id,action,name)
        VALUES (%s,'withdraw',%s)""", (row["id"], row["name"]))

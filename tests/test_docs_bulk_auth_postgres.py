"""Synthetic mailbox, disposable PostgreSQL only."""
import os
import pytest
from fastapi import HTTPException
from database import get_db
import docs_bulk_auth as bulk

pytestmark = pytest.mark.skipif(os.environ.get("HANDLE_TEST_DATABASE") != "1",
                                reason="requires isolated PostgreSQL")

def test_fresh_docs_code_lifecycle(monkeypatch):
    mail = {}
    monkeypatch.setattr(bulk, "send_otp_email", lambda email, code: (mail.update({email: code}) or True))
    email = "docs-bulk-synthetic@example.test"
    def denied(fn, status):
        with pytest.raises(HTTPException) as exc:
            fn()
        assert exc.value.status_code == status

    monkeypatch.delenv("VERIFYD_DOCS_BULK_ENABLED", raising=False)
    denied(lambda: bulk.request_code(email), 404)
    monkeypatch.setenv("VERIFYD_DOCS_BULK_ENABLED", "true")
    assert bulk.request_code(email)["sent"] is True
    code = mail[email]
    denied(lambda: bulk.request_code(email), 429)
    denied(lambda: bulk.consume_code("wrong-owner@example.test", code), 403)
    wrong = "111111" if code != "111111" else "222222"
    denied(lambda: bulk.consume_code(email, wrong), 403)
    assert bulk.consume_code(email.upper(), code) == email
    denied(lambda: bulk.consume_code(email, code), 403)

    with get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_docs_bulk_challenges SET sent_at=NOW()-interval '2 minutes' WHERE email=%s",(email,))
    bulk.request_code(email)
    code=mail[email]
    with get_db() as conn:
        conn.cursor().execute("UPDATE verifyd_docs_bulk_challenges SET sent_at=NOW()-interval '11 minutes' WHERE email=%s",(email,))
    denied(lambda: bulk.consume_code(email, code),403)
    with get_db() as conn:
        conn.cursor().execute("DELETE FROM verifyd_docs_bulk_challenges WHERE email=%s",(email,))


def test_job_access_scope_and_expiry(monkeypatch):
    import uuid
    monkeypatch.setenv("VERIFYD_DOCS_BULK_ENABLED","true")
    a="docs-"+str(uuid.uuid4())
    b="docs-"+str(uuid.uuid4())
    token=bulk.create_access(a)
    assert bulk.is_docs_job(a)
    assert not bulk.is_docs_job(str(uuid.uuid4()))
    bulk.require_access(a,"Bearer "+token)
    for job,auth in [(a,""),(b,"Bearer "+token),(a,"Bearer "+"x"*43)]:
        with pytest.raises(HTTPException) as exc:
            bulk.require_access(job,auth)
        assert exc.value.status_code==404
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("UPDATE verifyd_docs_bulk_access SET expires_at=NOW()-interval '1 second' WHERE job_id=%s",(a,))
    with pytest.raises(HTTPException):
        bulk.require_access(a,"Bearer "+token)
    with get_db() as conn:
        conn.cursor().execute("DELETE FROM verifyd_docs_bulk_access WHERE job_id=%s",(a,))

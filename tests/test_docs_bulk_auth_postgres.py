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


def test_my_packages_owner_scope(monkeypatch):
    import uuid
    monkeypatch.setenv("VERIFYD_DOCS_BULK_ENABLED","true")
    owner="history-owner@example.test"
    other="history-other@example.test"
    a,b,c=["docs-"+str(uuid.uuid4()) for _ in range(3)]
    old=bulk.create_access(a,owner,"one.zip","Project A")
    bulk.create_access(b,other,"private.zip","Project B")
    bulk.create_access(c,owner,"expired.zip","")
    try:
        with get_db() as conn:
            conn.cursor().execute("UPDATE verifyd_docs_bulk_access SET recover_until=NOW()-interval '1 second' WHERE job_id=%s",(c,))
        sent={}
        monkeypatch.setattr(bulk,"send_otp_email",lambda email,code:(sent.update({email:code}) or True))
        bulk.request_code(owner)
        result=bulk.my_packages(owner,sent[owner])
        assert [p["job_id"] for p in result["packages"]]==[a]
        p=result["packages"][0]
        assert p["filename"]=="one.zip" and p["case_number"]=="Project A"
        bulk.require_access(a,"Bearer "+p["access_token"])
        with pytest.raises(HTTPException):
            bulk.require_access(a,"Bearer "+old)
        with pytest.raises(HTTPException):
            bulk.require_access(b,"Bearer "+p["access_token"])
        with pytest.raises(HTTPException):
            bulk.my_packages(owner,sent[owner])
    finally:
        with get_db() as conn:
            conn.cursor().execute("DELETE FROM verifyd_docs_bulk_access WHERE job_id IN (%s,%s,%s)",(a,b,c))
            conn.cursor().execute("DELETE FROM verifyd_docs_bulk_challenges WHERE email=%s",(owner,))


def test_restricted_pilot_mailboxes(monkeypatch):
    monkeypatch.setenv("VERIFYD_DOCS_BULK_ENABLED","true")
    monkeypatch.setenv("VERIFYD_DOCS_BULK_PILOT_ONLY","true")
    monkeypatch.setenv("VERIFYD_DOCS_BULK_PILOT_EMAILS","pilot@example.test")
    assert bulk.normalize("PILOT@example.test")=="pilot@example.test"
    with pytest.raises(HTTPException) as exc:
        bulk.request_code("other@example.test")
    assert exc.value.status_code==403
    with pytest.raises(HTTPException):
        bulk.consume_code("other@example.test","123456")
    monkeypatch.setenv("VERIFYD_DOCS_BULK_PILOT_EMAILS","")
    with pytest.raises(HTTPException):
        bulk.normalize("pilot@example.test")


def test_shared_session_reuse_owner_binding_and_revocation(monkeypatch):
    from database import init_db
    init_db()
    monkeypatch.setenv("VERIFYD_DOCS_BULK_ENABLED","true")
    monkeypatch.setenv("VERIFYD_DOCS_BULK_PILOT_ONLY","true")
    monkeypatch.setenv("VERIFYD_DOCS_BULK_PILOT_EMAILS","session-owner@example.test")
    sent={}
    monkeypatch.setattr(bulk,"send_otp_email",lambda email,code:(sent.update({email:code}) or True))
    owner="session-owner@example.test"
    other="session-other@example.test"
    bulk.request_code(owner,pilot=False)
    auth="Bearer "+bulk.session_login(owner,sent[owner])["session_token"]
    assert bulk.session_owner(auth)==owner
    assert bulk.authorize_submission(owner,"",auth)==owner
    assert bulk.authorize_submission(owner,"",auth)==owner
    assert bulk.my_packages(owner,"",auth)["packages"]==[]
    for fn in (lambda:bulk.authorize_submission(other,"",auth),
               lambda:bulk.session_login(owner,sent[owner]),
               lambda:bulk.session_owner("Bearer "+"z"*43)):
        with pytest.raises(HTTPException):
            fn()
    bulk.request_code(other,pilot=False)
    other_auth="Bearer "+bulk.session_login(other,sent[other])["session_token"]
    assert bulk.session_owner(other_auth)==other
    with pytest.raises(HTTPException):
        bulk.authorize_submission(other,"",other_auth)
    bulk.session_logout(auth)
    with pytest.raises(HTTPException):
        bulk.session_owner(auth)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("UPDATE verifyd_docs_sessions SET expires_at=NOW()-interval '1 second' WHERE owner_email=%s",(other,))
    with pytest.raises(HTTPException):
        bulk.session_owner(other_auth)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("DELETE FROM verifyd_docs_sessions WHERE owner_email IN (%s,%s)",(owner,other))
        cur.execute("DELETE FROM verifyd_docs_bulk_challenges WHERE email IN (%s,%s)",(owner,other))


def test_document_history_owner_scope_and_pagination(monkeypatch):
    import uuid
    from database import init_db, insert_certificate
    init_db()
    tag=uuid.uuid4().hex
    owner="history-"+tag+"@example.test"
    other="other-"+tag+"@example.test"
    sent={}
    monkeypatch.setattr(bulk,"send_otp_email",lambda email,code:(sent.update({email:code}) or True))
    bulk.request_code(owner,pilot=False)
    auth="Bearer "+bulk.session_login(owner,sent[owner])["session_token"]
    ids=[tag+"-a",tag+"-b",tag+"-other","docschild-"+tag,tag+"-mail"]
    for cid,email,name in zip(ids,[owner,owner,other,owner,owner],
                             ["first.pdf","second.docx","secret.pdf","child.pdf","TrustMail:message.eml"]):
        insert_certificate(cid,email,name,"REAL",100,0,certified_document_sha256="a"*64)
    try:
        first=bulk.document_history(auth,limit=1)
        assert [d["certificate_id"] for d in first["documents"]]==[ids[1]]
        second=bulk.document_history(auth,first["next_before_id"],limit=1)
        assert [d["certificate_id"] for d in second["documents"]]==[ids[0]]
        assert second["next_before_id"] is None
        with pytest.raises(HTTPException):
            bulk.document_history("")
    finally:
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("DELETE FROM certificates WHERE cert_id=ANY(%s)",(ids,))
            cur.execute("DELETE FROM verifyd_docs_sessions WHERE owner_email=%s",(owner,))
            cur.execute("DELETE FROM verifyd_docs_bulk_challenges WHERE email=%s",(owner,))
            cur.execute("DELETE FROM users WHERE email_lower=%s",(owner,))


def test_atomic_zip_usage_reservation(monkeypatch):
    import uuid
    from concurrent.futures import ThreadPoolExecutor
    from database import init_db,get_or_create_user
    init_db()
    owner="quota-"+uuid.uuid4().hex+"@example.test"
    get_or_create_user(owner)
    a,b="docs-"+str(uuid.uuid4()),"docs-"+str(uuid.uuid4())
    with get_db() as conn:
        conn.cursor().execute("UPDATE users SET total_uses=7,period_uses=7 WHERE email_lower=%s",(owner,))
    def reserve(job):
        try:
            bulk.reserve_zip_uses(job,owner,3)
            return job
        except HTTPException as exc:
            assert exc.status_code==402
            return None
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            winners=[job for job in pool.map(reserve,[a,b]) if job]
        assert len(winners)==1
        assert bulk.reserve_zip_uses(winners[0],owner,3)["reserved"]
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT total_uses,period_uses FROM users WHERE email_lower=%s",(owner,))
            row=cur.fetchone()
            assert row["total_uses"]==row["period_uses"]==10
    finally:
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("DELETE FROM verifyd_docs_usage_reservations WHERE owner_email=%s",(owner,))
            cur.execute("DELETE FROM users WHERE email_lower=%s",(owner,))

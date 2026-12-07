import os
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("HANDLE_TEST_DATABASE") != "1", reason="requires isolated PostgreSQL")
from fastapi import Response,HTTPException
from pydantic import ValidationError
import trust_voice_handle_registration as h
from trust_voice_identity import handle_availability,lookup_handle
def test_handle_reservation_lifecycle(monkeypatch):
    monkeypatch.setenv('VERIFYD_HANDLE_CERTIFICATES_ENABLED','true')
    from trust_voice_handle_certificates import verify_certificate
    sent={}
    def mail(email,code):
        sent[email]=code
        return True
    monkeypatch.setattr(h, "send_otp_email", mail)
    fields=dict(email="synthetic@example.test",age_band="13–17",terms="handle-13-v1",action="claim",handle="CedarTest")
    def form(**kw):return h.Intent(**(fields|kw))
    def verify(data,code=None):
        return h.verify(h.VerifiedIntent(**data.model_dump(),code=code or sent[data.email]),Response())
    def denied(fn,status):
        try:fn()
        except HTTPException as e:assert e.status_code==status,e
        else:raise AssertionError("expected "+str(status))
    for band in ["under 13","","12"]:
        try: form(age_band=band)
        except ValidationError:pass
        else:raise AssertionError("accepted underage")
    a=form();h.request_code(a)
    denied(lambda:h.request_code(a),429)
    denied(lambda:verify(form(action="delete",handle="")),400)
    wrong="111111" if sent[a.email]!="111111" else "222222"
    denied(lambda:verify(a,wrong),400)
    claimed=verify(a)
    assert claimed["message"]=="Registered @CedarTest."
    certificate=claimed["certificate"]
    ref=certificate["reference"]
    assert verify_certificate(ref,Response())==certificate
    assert "email" not in certificate and "identity_id" not in certificate
    denied(lambda:verify(a),400)
    assert not handle_availability("cedartest")["available"]
    denied(lambda:lookup_handle("cedartest"),404)
    b=form(email="second@example.test",handle="cedartest");h.request_code(b)
    assert "conflicted" in verify(b)["message"]
    for action in ["retrieve","delete"]:
        m=form(action=action,handle="");h.request_code(m)
        payload=verify(m)
        result=payload["message"]
        if action=="retrieve":
            assert payload["certificate"]==certificate
        else:
            denied(lambda:verify_certificate(ref,Response()),404)
        assert ("CedarTest" in result if action=="retrieve" else "no standalone" in result)
    assert not handle_availability("cedartest")["available"]
    assert not handle_availability("databydesign")["available"]
    c=form(email="third@example.test",handle="CedarTest");h.request_code(c)
    assert "reserved" in verify(c)["message"]
    from database import get_db
    from psycopg2 import IntegrityError
    with pytest.raises(IntegrityError):
        with get_db() as conn:
            conn.cursor().execute("""INSERT INTO verifyd_identities (id,email_lower,handle,handle_lower,display_name,created_at,updated_at) VALUES ('retirement-test','retirement@example.test','CedarTest','cedartest','Test','test','test')""")
    print("PASS: age rejection, consent schema, resend limit, purpose-bound codes, failed code, claim, replay denial, unique namespace, private lookup, retrieval, deletion and permanent retirement")


def test_active_handle_certificate_retrieval_without_full_registry(monkeypatch):
    import uuid
    import trust_voice_handle_app as app
    import trust_voice_signaling as signaling
    from trust_voice_identity import _ensure_identity_schema, _now_iso
    from trust_voice_handle_certificates import issue
    from database import get_db
    monkeypatch.delenv("VERIFYD_HANDLE_APP_ENABLED", raising=False)
    monkeypatch.setenv("VERIFYD_HANDLE_CERTIFICATES_ENABLED","true")
    _ensure_identity_schema()
    suffix=uuid.uuid4().hex[:12]
    identity_id="certificate-test-"+suffix
    handle="recover"+suffix
    email=handle+"@example.test"
    now=_now_iso()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""INSERT INTO verifyd_identities
            (id,email_lower,handle,handle_lower,display_name,status,can_receive_calls,email_verified,created_at,updated_at)
            VALUES (%s,%s,%s,%s,%s,'active',FALSE,TRUE,%s,%s)""",
            (identity_id,email,handle,handle,handle,now,now))
        original=issue(cur,identity_id)
    def claims(token):
        if token != "synthetic-owner-session":
            raise HTTPException(401,detail="invalid_session")
        return {"purpose":"trust_voice_session","identity_id":identity_id}
    monkeypatch.setattr(signaling,"_verify_token",claims)
    try:
        result=app.owner(Response(),authorization="Bearer synthetic-owner-session")
        assert result["record"]["certificate"]==original
        assert set(result["record"])=={"certificate","handle"}
        assert app.owner(Response(),authorization="Bearer synthetic-owner-session")==result
        with pytest.raises(HTTPException):
            app.owner(Response(),authorization="Bearer invalid")
        monkeypatch.setenv("VERIFYD_HANDLE_CERTIFICATES_ENABLED","false")
        with pytest.raises(HTTPException) as exc:
            app.owner(Response(),authorization="Bearer synthetic-owner-session")
        assert exc.value.status_code==404
    finally:
        with get_db() as conn:
            conn.cursor().execute("DELETE FROM verifyd_identities WHERE id=%s",(identity_id,))

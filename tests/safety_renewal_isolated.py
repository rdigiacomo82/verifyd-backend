"""Run only against a disposable empty local PostgreSQL database. No provider calls."""
import hashlib,os,json
from uuid import uuid4
from unittest.mock import patch
from urllib.parse import urlparse
from cryptography.fernet import Fernet
from fastapi import HTTPException
from database import get_db
import trust_voice_safety_native_push as n
import trust_voice_school_call_delivery as calls
import trust_voice_native_calls as native
import trust_voice_school_student_device as students

def main():
    assert os.getenv("VOICE_LOAD_TEST_ISOLATED")=="1"
    assert urlparse(os.environ["DATABASE_URL"]).hostname=="127.0.0.1"
    os.environ.update(VERIFYD_SAFETY_NATIVE_PUSH_ENABLED="true",VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY=Fernet.generate_key().decode(),
        VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED="true",VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS="demo")
    with get_db() as db:
        c=db.cursor()
        c.execute("CREATE TABLE verifyd_voice_sessions(session_id text,identity_id text,revoked_at timestamptz)")
        c.execute("CREATE TABLE verifyd_safety_student_device_sessions(session_hash text,school_id text,student_id text,revoked_at timestamptz,expires_at timestamptz)")
        c.execute("INSERT INTO verifyd_voice_sessions VALUES ('s','adult',null)")
        n.schema(c)
        calls.ensure_devices(c)
        calls.ensure_invalid_fcm(c)
    def sql(query,args=()):
        with get_db() as db:
            c=db.cursor()
            c.execute(query,args)
            if c.description:return c.fetchone()
    def denied(status,fn,*args):
        try:fn(*args)
        except HTTPException as e:
            assert e.status_code==status,(status,e.status_code)
        else:raise AssertionError("unauthorized renewal")
    for child in (False,True):
        i=uuid4()
        old,new,extra=[uuid4().hex*2 for _ in range(3)]
        who,session=('child','sh') if child else ('adult','s')
        ctx=dict(student_id='child',school_id='demo')
        with patch.object(native,'_auth',return_value=({'id':'adult'},{'session_id':'s'})),patch.object(n,'_student_context',return_value=(ctx,'sh')),patch.object(students,'_session_by_digest',return_value=ctx) as lookup:
            register=n.register_student if child else n.register
            unregister=n.unregister_student if child else n.unregister
            reg=n.Registration(installation=i,transport="fcm",token=old)
            assert register(reg,'fixture')=={'registered':True}
            reg.background_refresh=True
            first=json.loads(register(reg,'fixture').body)
            resp=register(reg,'fixture')
            assert resp.headers['cache-control']=='no-store'
            data=json.loads(resp.body)
            secret=data['refresh_device']
            oldhash=data['token_digest']
            credential=uuid4().hex
            sql("INSERT INTO verifyd_school_call_devices VALUES ('demo',%s,'fcm',%s,%s,%s,%s,'synthetic',%s)",(str(i),who,session,child,oldhash,credential))
            req=n.Renewal(token=new,previous_digest=oldhash)
            denied(401,n.renew,i,req,first['refresh_device'])
            denied(401,n.renew,uuid4(),req,secret)
            denied(401,n.renew,i,req,'bad')
            if child:
                lookup.return_value=dict(student_id='other',school_id='demo')
                denied(401,n.renew,i,req,secret)
                lookup.return_value=ctx
            else:
                sql("UPDATE verifyd_voice_sessions SET revoked_at=now()")
                denied(401,n.renew,i,req,secret)
                sql("UPDATE verifyd_voice_sessions SET revoked_at=null")
            h=hashlib.sha256(new.encode()).hexdigest()
            sql("INSERT INTO verifyd_safety_native_devices VALUES (%s,'fcm','other','other',%s,'cipher')",(str(uuid4()),h))
            denied(409,n.renew,i,req,secret)
            sql("DELETE FROM verifyd_safety_native_devices WHERE identity_id='other'")
            for _ in range(2):
                assert json.loads(n.renew(i,req,secret).body)==dict(registered=True,token_digest=h)
            row=sql("SELECT * FROM verifyd_school_call_devices WHERE installation=%s",(str(i),))
            assert row['credential_hash']==credential and row['digest']==h
            assert native._token_cipher().decrypt(row['ciphertext'].encode()).decode()==new
            denied(409,n.renew,i,n.Renewal(token=extra,previous_digest=oldhash),secret)
            sql("UPDATE verifyd_safety_push_renewals SET expires_at=now() WHERE installation=%s",(str(i),))
            denied(401,n.renew,i,req,secret)
            reg.token=new
            secret=json.loads(register(reg,'fixture').body)['refresh_device']
            reg.background_refresh=False
            assert register(reg,'fixture')=={'registered':True}
            denied(401,n.renew,i,req,secret)
            reg.background_refresh=True
            secret=json.loads(register(reg,'fixture').body)['refresh_device']
            unregister(i,'fixture')
            denied(401,n.renew,i,req,secret)
            print('PASS',who,'rotation, binding, revoked access, collision, idempotency, call credential, stale, expiry, unlink')
if __name__=="__main__":main()

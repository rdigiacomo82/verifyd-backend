"""Isolated CI smoke test. Fakes only mail, challenge generation and peripheral services."""
import os,sys,types,contextlib
from unittest.mock import Mock
from fastapi import FastAPI
from fastapi.testclient import TestClient
import psycopg2, psycopg2.extras
assert os.getenv('VF_ORG_ISOLATED_TEST')=='yes'
@contextlib.contextmanager
def db():
    conn=psycopg2.connect(host='127.0.0.1',dbname='vf_org_test',user='postgres',
        password='isolated',cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        with conn:
            yield conn
    finally:
        conn.close()
def fake(name,**values):
    m=types.ModuleType(name)
    m.__dict__.update(values)
    sys.modules[name]=m
mail=Mock(return_value=True)
fake('database',get_db=db,is_valid_email=lambda x:'@' in x,verify_otp=Mock(),create_otp=Mock(),get_email_typo_suggestion=Mock())
fake('emailer',BACKEND_URL='https://example.invalid',_send=mail,send_otp_email=Mock(return_value=True))
fake('legacy_security',encode_otp=lambda x:x,matches_otp=lambda a,b:a==b,generate_otp=lambda:'121212')
fake('trust_voice_handle_certificates',issue=Mock())
os.environ.update(VERIFYD_TRUST_VOICE_ENABLED='1',VERIFYD_HANDLE_REGISTRATION_13_PLUS_ENABLED='true',ADMIN_KEY='test-only')
import trust_voice_identity as ident
import trust_voice_handle_registration as reg
import protected_handles as org
app=FastAPI()
app.include_router(ident.router)
app.include_router(reg.router)
path='/trust-voice/organization'
auth={'X-VeriFYD-Admin-Key':'test-only'}
with TestClient(app) as client:
    ident._ensure_identity_schema()
    for name in ['@Verizon','IRS','Veriz0n','IRS_Support','Apple','NYCPS',
                 '@Verizon22','Verizon_22','Veriz0n12345','Verizon22Support','IRS_Support2026','Official22Verizon']:
        assert ident.handle_availability(name)['available'] is False
    with db() as conn:
        cur=conn.cursor()
        assert org.protected(cur,'22Verizon')
        cur.execute("INSERT INTO vf_org_names(name) VALUES ('SampleBrand') ON CONFLICT DO NOTHING")
        assert org.protected(cur,'SampleBrand_2027')
        assert not org.protected(cur,'SampleBrandy22')
    assert ident.handle_availability('RobertGolf82')['available']
    assert client.get(path).status_code==200
    assert client.get(path+'/cases').status_code==401
    assert client.post('/registration/code',json=dict(email='staff@example.org',terms='handle-13-v1',action='claim',handle='IRS',age_band='18+')).status_code==409
    try:
        with db() as conn:
            conn.cursor().execute("INSERT INTO verifyd_identities(id,email_lower,handle,handle_lower,display_name,created_at,updated_at) VALUES ('test','a@example.org','IRS','irs','test','x','x')")
    except psycopg2.errors.CheckViolation:pass
    else:raise AssertionError('unguarded identity')
    c=dict(handle='Verizon',email='tester@example.org',purpose='apply')
    body=dict(**c,code='121212',authorized=True,organization='Example',role='Agent',representative='Fictional',website='https://example.org',jurisdiction='Example',phone='555',evidence='fictional record')
    def post(route,data,headers=None):
        r=client.post(path+route,json=data,headers=headers or {})
        assert r.status_code==200,r.text
        return r.json()
    post('/code',c)
    assert client.post(path+'/submit',json={**body,'code':'000000'}).status_code==400
    mail.return_value=False
    post('/submit',body)
    assert mail.call_args.args[0]['to']==['support@vfvid.com']
    assert client.get(path+'/cases',headers=auth).status_code==401
    post('/review-code',{},auth)
    assert client.post(path+'/review-session',json={'code':'000000'},headers=auth).status_code==401
    auth['X-Review-Session']=post('/review-session',{'code':'121212'},auth)['token']
    assert client.post(path+'/review-session',json={'code':'121212'},headers=auth).status_code==401
    case=client.get(path+'/cases',headers=auth).json()['cases'][0]
    assert not case['notified']
    mail.return_value=True
    post('/decision',dict(target=case['id'],action='notify'),auth)
    decision=dict(target=case['id'],action='approve')
    assert client.post(path+'/decision',json=decision).status_code==401
    post('/decision',decision,auth)
    c.update(purpose='activate')
    assert client.post(path+'/code',json={**c,'email':'other@example.org'}).status_code==409
    post('/code',c)
    post('/submit',dict(**c,code='121212',authorized=True))
    assert client.post(path+'/submit',json=dict(**c,code='121212',authorized=True)).status_code==409
    post('/decision',dict(target=case['id'],action='revoke'),auth)
    post('/decision',dict(target='exampleinc',action='reserve'),auth)
    assert not ident.handle_availability('ExampleInc')['available']
    with db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT organization_verified FROM verifyd_identities WHERE handle_lower='verizon'")
        assert cur.fetchone()['organization_verified'] is False
    import org_sources, secrets
    assert not ident.handle_availability('JetBlue_2027')['available']
    assert not ident.handle_availability('NorthwellHealth22')['available']
    assert 'sampleholdings' in set(org_sources.aliases('Sample Holdings, Inc.'))
    assert not list(org_sources.aliases('123'))
    from unittest.mock import patch
    with patch.object(org_sources,'fetch',return_value=['samplebank']) as source:
        org_sources.refresh('FDIC')
        org_sources.refresh('FDIC')
        source.assert_called_once()
    assert not ident.handle_availability('SampleBank87')['available']
    assert client.get(path+'/cases',headers=auth).json()['total']>400
    pwd=secrets.token_urlsafe(32)
    change={'X-New-Review-Password':pwd}
    assert client.post(path+'/review-password',headers=change).status_code==401
    assert client.post(path+'/review-password',headers={**change,'X-Review-Session':auth['X-Review-Session']}).status_code==401
    post('/review-password',{},dict(auth,**change))
    assert client.get(path+'/cases',headers=auth).status_code==401
    login={'X-Review-Password':pwd}
    assert client.post(path+'/review-code',headers={'X-Review-Password':'wrong'}).status_code==401
    post('/review-code',{},login)
    assert client.get(path+'/cases',headers=login).status_code==401
    session={'X-Review-Session':post('/review-session',{'code':'121212'},login)['token']}
    assert client.get(path+'/cases',headers=session).status_code==200
    official=dict(handle='@VeriFYD',email=org.SUPPORT,purpose='apply')
    for invalid in [dict(email='other@vfvid.com'),dict(email='support@example.org'),dict(handle='verifydadmin')]:
        assert client.post(path+'/code',json={**official,**invalid}).status_code==400
    assert client.post('/registration/code',json=dict(email=org.SUPPORT,terms='handle-13-v1',action='claim',handle='VeriFYD',age_band='18+')).status_code==400
    post('/code',official)
    post('/submit',{**body,**official,'website':'https://vfvid.com'})
    activation=dict(official,purpose='activate')
    assert client.post(path+'/code',json=activation).status_code==409
    orgcase=next(x for x in client.get(path+'/cases',headers=session).json()['cases'] if x['name']=='verifyd')
    choice=dict(target=orgcase['id'],action='approve')
    assert client.post(path+'/decision',json=choice).status_code==401
    post('/decision',choice,session)
    post('/code',activation)
    post('/submit',dict(**activation,authorized=True,code='121212'))
    public=ident.lookup_handle('@verifyd')['identity']
    assert public['handle']=='@VeriFYD' and public['verification']['organization_verified']
    assert org.SUPPORT not in str(public)
    assert client.post(path+'/code',json=activation).status_code==409
    reg.issue.return_value={'reference':'mock-reference'}
    def retrieve(email):
        intent=dict(email=email,terms='handle-13-v1',action='retrieve',age_band='18+')
        assert client.post('/registration/code',json=intent).status_code==200
        assert client.post('/registration/verify',json=dict(intent,code='000000')).status_code==400
        response=client.post('/registration/verify',json=dict(intent,code='121212'))
        assert response.status_code==200,response.text
        assert client.post('/registration/verify',json=dict(intent,code='121212')).status_code==400
        return response.json()
    record=retrieve(org.SUPPORT)
    assert record['identity']['handle']=='@VeriFYD' and record['identity']['verification']['organization_verified']
    assert record['certificate']['reference']=='mock-reference'
    assert org.SUPPORT not in str(record) and 'token' not in record
    assert 'identity' not in retrieve('other@example.org')
    assert 'identity' not in retrieve('tester@example.org')  # revoked
    post('/review-lock',{},session)
    assert client.get(path+'/cases',headers=session).status_code==401
print('Organization checks passed')

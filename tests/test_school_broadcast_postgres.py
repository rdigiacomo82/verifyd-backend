"""Synthetic PostgreSQL integration only. Never connect to deployed services."""
import importlib.util
import os
import sys
import types
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock,patch

if os.getenv("VERIFYD_BROADCAST_SYNTHETIC_PG_TEST")!="1":
    raise unittest.SkipTest("Requires the isolated CI PostgreSQL service")
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2 import sql
from fastapi import BackgroundTasks,HTTPException

ROOT=Path(__file__).resolve().parents[1]
def stub(**kw):return types.SimpleNamespace(**kw)
with patch.dict(sys.modules,{
    'database':stub(get_db=Mock()),
    'trust_voice_school_safety_training':stub(_actor=lambda token:{"id":token},_audit=Mock()),
    'trust_voice_school_safety_consents':stub(_school_accepted=lambda *a:True,POLICY_VERSION='synthetic'),
    'trust_voice_school_principal_alerts':stub(_schema=Mock(),_auto_ready=lambda *a:True,_readiness=lambda *a:{'automatic_enabled':True,'approved':True,'suspended':False,'acknowledged':True,'accepted_backups':1,'push_configured':True}),
    'trust_voice_push':stub(notify_identity_push=Mock()),
}):
    spec=importlib.util.spec_from_file_location('school_broadcast_pg_under_test',ROOT/'trust_voice_school_broadcasts.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def connect():
    # Fixed loopback and disposable CI credentials; no DATABASE_URL consumed.
    return psycopg2.connect(host="127.0.0.1",port=5432,dbname="broadcast_ci",user="broadcast_ci",password="broadcast_ci",cursor_factory=RealDictCursor)

class Integration(unittest.TestCase):
    def setUp(self):
        self.name="t_"+uuid.uuid4().hex
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.name)))
        @contextmanager
        def db():
            conn=connect()
            try:
                with conn:
                    with conn.cursor() as c:
                        c.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.name)))
                    yield conn
            finally:conn.close()
        self.db=db
        self.addCleanup(self.cleanup_schema)
        for name,value in {"get_db":db,"_ready":False,"notify_identity_push":Mock(return_value={"sent":1})}.items():
            p=patch.object(m,name,value);p.start();self.addCleanup(p.stop)
        p=patch.dict(os.environ,{"VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED":"true"});p.start();self.addCleanup(p.stop)
        with db() as conn:
            c=conn.cursor()
            c.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,status TEXT NOT NULL,email_verified BOOLEAN NOT NULL,handle TEXT NOT NULL);
                CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY);
                CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT,staff_accepted_at TIMESTAMPTZ,PRIMARY KEY(school_id,identity_id));
                CREATE TABLE verifyd_safety_school_admin_delegations(school_id TEXT,identity_id TEXT,accepted_at TIMESTAMPTZ,revoked_at TIMESTAMPTZ);
                CREATE TABLE verifyd_safety_training_signoffs(school_id TEXT,actor_id TEXT,subject_id TEXT,kind TEXT,policy_version TEXT,revoked_at TIMESTAMPTZ);
                CREATE TABLE verifyd_safety_training_guardians(school_id TEXT,child_id TEXT,guardian_id TEXT);
                INSERT INTO verifyd_safety_training_schools VALUES('a'),('b');""")
            for ident,school,role,staff,status in [('p','a','principal',False,'active'),('a1','a','responder',False,'active'),('t','a','responder',True,'active'),('t2','a','responder',True,'active'),('pending','a','responder',False,'active'),('inactive','a','responder',True,'inactive'),('s','a','student',False,'active'),('su','a','student',False,'active'),('g','a','guardian',False,'active'),('gu','a','guardian',False,'active'),('pb','b','principal',False,'active'),('sb','b','student',False,'active')]:
                c.execute("INSERT INTO verifyd_identities VALUES(%s,%s,TRUE,%s)",(ident,status,ident))
                c.execute("INSERT INTO verifyd_safety_training_members VALUES(%s,%s,%s,CASE WHEN %s THEN NOW() ELSE NULL END)",(school,ident,role,staff))
            c.execute("""INSERT INTO verifyd_safety_school_admin_delegations VALUES('a','a1',NOW(),NULL),('a','pending',NULL,NULL);
                INSERT INTO verifyd_safety_training_signoffs VALUES('a','s','s','student','synthetic',NULL),('a','g','s','guardian','synthetic',NULL),('b','sb','sb','student','synthetic',NULL);
                INSERT INTO verifyd_safety_training_guardians VALUES('a','s','g'),('a','s','gu');""")
        m.schema()
    def cleanup_schema(self):
        with connect() as conn:
            with conn.cursor() as c:c.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.name)))
    def authorise(self):
        return m.authorize('a',m.Authorization(policy_version=m.VERSION,district_authorized=True,lawful_student_guardian_delivery=True,controlled_delivery_verified=True,emergency_procedures_reviewed=True),'p')
    def send(self,actor='t',audience='students',client=None):
        return m.send('a',m.Send(client_id=client or uuid.uuid4(),audience=audience,category='lockdown',hold_confirmed=True),BackgroundTasks(),actor)
    def rows(self,query,params=()):
        with self.db() as conn:
            c=conn.cursor();c.execute(query,params);return [dict(x) for x in c.fetchall()] if c.description else []
    def denied(self,status,fn,*a):
        with self.assertRaises(HTTPException) as e:fn(*a)
        self.assertEqual(e.exception.status_code,status)
    def test_school_approval_role_matrix_and_idempotency(self):
        self.denied(409,self.send)
        self.denied(403,m.authorize,'a',m.Authorization(policy_version=m.VERSION,district_authorized=True,lawful_student_guardian_delivery=True,controlled_delivery_verified=True,emergency_procedures_reviewed=True),'a1')
        self.authorise()
        for ident,audience in [('t','guardians'),('t','everyone'),('g','students'),('s','students'),('pending','students'),('inactive','students'),('pb','students')]:
            self.denied(403,self.send,ident,audience)
        key=uuid.uuid4();sent=self.send(client=key);alert=sent['alert_id']
        self.assertEqual(sent['recipient_count'],4)
        self.assertTrue(self.send(client=key)['duplicate'])
        self.assertEqual({x['recipient_id'] for x in self.rows('SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s',(alert,))},{'p','a1','t2','s'})
        self.assertEqual(m.read_for('a','g')['alerts'],[])
        self.assertEqual(m.read_for('b','sb')['alerts'],[])
        student=m.read_for('a','s')['alerts'][0];self.assertTrue(student['assigned_to_me']);self.assertNotIn('counts',student);self.assertNotIn('replies',student)
        self.assertEqual(m.read_for('a','t')['recipient_counts']['students'],4)
        self.assertEqual(m.read_for('a','t')['audiences'],['students','staff'])
        schoolwide=self.send('a1','everyone')['alert_id']
        self.assertEqual({x['recipient_id'] for x in self.rows('SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s',(schoolwide,))},{'p','t','t2','s','g'})
        self.denied(404,m.ack_for,'a','g',alert)
        self.assertTrue(m.reply_for('a','g',schoolwide,m.Reply(client_id=uuid.uuid4(),body='Received'))['saved'])
        self.assertNotIn('replies',m.read_for('a','g')['alerts'][0])
        self.denied(403,m.close,'a',alert,m.Confirm(confirmed=True),'t')
        self.denied(404,m.close,'a','missing',m.Confirm(confirmed=True),'a1')
        self.assertTrue(m.close('a',alert,m.Confirm(confirmed=True),'a1')['closed'])
    def test_dispatch_ack_repeat_revocation_and_withdrawal(self):
        self.authorise()
        alert=self.send()['alert_id']
        self.rows("UPDATE verifyd_safety_training_members SET staff_accepted_at=NULL WHERE identity_id='t2'")
        self.assertEqual(m.dispatch_pending(alert)['provider_accepted'],3)
        self.assertEqual({c.args[0] for c in m.notify_identity_push.call_args_list},{'p','a1','s'})
        self.assertTrue(self.rows("SELECT revoked_at FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s AND recipient_id='t2'",(alert,))[0]['revoked_at'])
        m.ack_for('a','a1',alert)
        self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second'")
        m.notify_identity_push.reset_mock()
        self.assertEqual(m.dispatch_pending(alert)['provider_accepted'],1)
        m.notify_identity_push.assert_called_once()
        self.assertEqual(m.notify_identity_push.call_args.args[0],'p')
        self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '6 minutes'")
        self.assertTrue(m.read_for('a','a1')['alerts'][0]['staff_response_warning'])
        m.withdraw('a',m.Confirm(confirmed=True),'p')
        self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second'")
        m.notify_identity_push.reset_mock()
        self.assertEqual(m.dispatch_pending(alert)['provider_accepted'],0)
        m.notify_identity_push.assert_not_called()
    def test_bulk_1000_recipient_snapshot(self):
        self.authorise()
        with self.db() as conn:
            c=conn.cursor();c.execute("""INSERT INTO verifyd_identities
                SELECT 'student-'||n,'active',TRUE,'student-'||n FROM generate_series(1,1000) n;
                INSERT INTO verifyd_safety_training_members
                SELECT 'a','student-'||n,'student',NULL FROM generate_series(1,1000) n;
                INSERT INTO verifyd_safety_training_signoffs
                SELECT 'a','student-'||n,'student-'||n,'student','synthetic',NULL FROM generate_series(1,1000) n;""")
        sent=self.send()
        self.assertEqual(sent['recipient_count'],1004)
        self.assertEqual(self.rows("SELECT count(*) AS n FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s",(sent['alert_id'],))[0]['n'],1004)
        self.assertEqual(m.read_for('a','t')['recipient_counts']['students'],1004)

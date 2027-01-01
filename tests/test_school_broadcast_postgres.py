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
            c.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,status TEXT NOT NULL,email_verified BOOLEAN NOT NULL,handle TEXT NOT NULL,display_name TEXT);
                CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY);
                CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT,staff_accepted_at TIMESTAMPTZ,PRIMARY KEY(school_id,identity_id));
                CREATE TABLE verifyd_safety_school_admin_delegations(school_id TEXT,identity_id TEXT,accepted_at TIMESTAMPTZ,revoked_at TIMESTAMPTZ);
                CREATE TABLE verifyd_safety_training_signoffs(school_id TEXT,actor_id TEXT,subject_id TEXT,kind TEXT,policy_version TEXT,revoked_at TIMESTAMPTZ);
                CREATE TABLE verifyd_safety_training_guardians(school_id TEXT,child_id TEXT,guardian_id TEXT);
                CREATE TABLE verifyd_safety_incident_escalation_policies(school_id TEXT PRIMARY KEY,enabled BOOLEAN,delay_seconds INTEGER,backup_responder_ids TEXT[]);
                CREATE TABLE verifyd_safety_school_response_team(school_id TEXT,responder_id TEXT);
                INSERT INTO verifyd_safety_training_schools VALUES('a'),('b');""")
            for ident,school,role,staff,status in [('p','a','principal',False,'active'),('a1','a','responder',False,'active'),('t','a','responder',True,'active'),('t2','a','responder',True,'active'),('pending','a','responder',False,'active'),('inactive','a','responder',True,'inactive'),('s','a','student',False,'supervised_child'),('su','a','student',False,'supervised_child'),('g','a','guardian',False,'active'),('gu','a','guardian',False,'active'),('pb','b','principal',False,'active'),('sb','b','student',False,'active')]:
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
    def test_persistent_attention_all_authorized_roles_bounded_and_acknowledgment(self):
        self.authorise()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED":"true",
                                    "VERIFYD_SAFETY_PERSISTENT_ALERT_SCHOOL_IDS":"a"}):
            alert=self.send('p','everyone')['alert_id']
            targets={x['recipient_id'] for x in self.rows("SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s",(alert,))}
            self.assertIn('s',targets);self.assertIn('g',targets)
            self.assertEqual(m.dispatch_pending(alert)['provider_accepted'],len(targets))
            self.assertTrue(self.rows("SELECT attention_repeat FROM verifyd_safety_broadcasts WHERE alert_id=%s",(alert,))[0]['attention_repeat'])
            self.assertEqual(m.dispatch_pending(alert)['jobs'],0)
            m.ack_for('a','s',alert);targets.remove('s')
            for _ in range(7):
                self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second' WHERE alert_id=%s",(alert,))
                m.notify_identity_push.reset_mock()
                self.assertEqual(m.dispatch_pending(alert)['provider_accepted'],len(targets))
                self.assertEqual({c.args[0] for c in m.notify_identity_push.call_args_list},targets)
                self.assertTrue(all(c.kwargs['ttl']==30 for c in m.notify_identity_push.call_args_list))
            self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second' WHERE alert_id=%s",(alert,))
            self.assertEqual(m.dispatch_pending(alert)['jobs'],0)
            self.assertEqual({x['attempts'] for x in self.rows("SELECT attempts FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s AND recipient_id<>'s'",(alert,))},{8})

    def test_persistent_attention_no_retroactive_activation_and_stop(self):
        self.authorise()
        old=self.send('p','everyone')['alert_id'];m.dispatch_pending(old)
        with patch.dict(os.environ,{"VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED":"true",
                                    "VERIFYD_SAFETY_PERSISTENT_ALERT_SCHOOL_IDS":"a"}):
            self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second' WHERE alert_id=%s",(old,))
            m.notify_identity_push.reset_mock();m.dispatch_pending(old)
            self.assertNotIn('g',{c.args[0] for c in m.notify_identity_push.call_args_list})
            for stop in ('close','expire','disable','all_clear'):
                alert=self.send('p','everyone')['alert_id'];m.dispatch_pending(alert)
                self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second' WHERE alert_id=%s",(alert,))
                if stop=='close':
                    m.close('a',alert,m.Confirm(confirmed=True),'p')
                elif stop=='expire':
                    self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '7 minutes' WHERE alert_id=%s",(alert,))
                elif stop=='all_clear':
                    with patch.dict(os.environ,{"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}):
                        clear=m.all_clear('a',alert,m.AllClear(client_id=uuid.uuid4(),hold_confirmed=True),BackgroundTasks(),'p')['alert_id']
                        self.assertFalse(self.rows("SELECT attention_repeat FROM verifyd_safety_broadcasts WHERE alert_id=%s",(clear,))[0]['attention_repeat'])
                        m.dispatch_pending(clear)
                        self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()-INTERVAL '1 second' WHERE alert_id=%s",(clear,))
                        self.assertEqual(m.dispatch_pending(clear)['jobs'],0)
                m.notify_identity_push.reset_mock()
                with patch.dict(os.environ,{"VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED":"false"} if stop=='disable' else {}):
                    self.assertEqual(m.dispatch_pending(alert)['jobs'],0)
                m.notify_identity_push.assert_not_called()

    def test_attention_policy_explicit_school_and_emergency_category(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED":"true",
                                    "VERIFYD_SAFETY_PERSISTENT_ALERT_SCHOOL_IDS":"a,*"}):
            self.assertTrue(m.attention_enabled('a','fire'))
            self.assertFalse(m.attention_enabled('b','fire'))
            self.assertFalse(m.attention_enabled('a','all_clear'))
            self.assertFalse(m.attention_enabled('a','assembly'))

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

    def test_classroom_all_clear_and_backup(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}):
            self.authorise()
            self.rows("INSERT INTO verifyd_safety_comms_student_groups VALUES('a','s','6','A'),('b','sb','6','A'),('a','su','7','A')")
            self.rows("INSERT INTO verifyd_safety_incident_escalation_policies VALUES('a',TRUE,120,ARRAY['a1','pending'])")
            self.rows("INSERT INTO verifyd_safety_school_response_team VALUES('a','a1'),('a','pending')")
            payload=m.Send(client_id=uuid.uuid4(),category='fire',hold_confirmed=True,classroom=m.Classroom(grade_label='6',class_label='A'))
            self.denied(403,m.send,'a',payload,BackgroundTasks(),'t')
            sent=m.send('a',payload,BackgroundTasks(),'p');alert=sent['alert_id']
            self.assertEqual(sent['recipient_count'],4)
            self.assertEqual(m.read_for('a','p')['classrooms'],[{'grade_label':'6','class_label':'A','student_count':1}])
            self.assertEqual(m.read_for('a','s')['classrooms'],[])
            self.denied(409,m.send,'a',m.Send(client_id=uuid.uuid4(),category='fire',hold_confirmed=True,classroom=m.Classroom(grade_label='7',class_label='A')),BackgroundTasks(),'p')
            self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '130 seconds' WHERE alert_id=%s",(alert,))
            m.dispatch_pending(alert)
            self.assertEqual([x['recipient_id'] for x in self.rows("SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE backup_provider_accepted_at IS NOT NULL")],['a1'])
            self.assertEqual(sum('backup response' in x.kwargs['title'] for x in m.notify_identity_push.call_args_list),1)
            self.rows("UPDATE verifyd_safety_broadcast_recipients SET next_attempt_at=NOW()+INTERVAL '10 minutes'")
            m.notify_identity_push.reset_mock()
            m.dispatch_pending(alert);m.notify_identity_push.assert_not_called()
            clear=m.AllClear(client_id=uuid.uuid4(),hold_confirmed=True,instructions='Resume as directed by staff.')
            self.denied(403,m.all_clear,'a',alert,clear,BackgroundTasks(),'t')
            result=m.all_clear('a',alert,clear,BackgroundTasks(),'a1')
            self.assertTrue(m.all_clear('a',alert,clear,BackgroundTasks(),'a1')['duplicate'])
            self.assertEqual({x['recipient_id'] for x in self.rows("SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s",(result['alert_id'],))},{'p','t','t2','s'})
            self.assertTrue(self.rows("SELECT closed_at FROM verifyd_safety_broadcasts WHERE alert_id=%s",(alert,))[0]['closed_at'])
            m.notify_identity_push.reset_mock();m.dispatch_pending(result['alert_id'])
            self.assertTrue(all('ALL-CLEAR' in x.kwargs['title'] for x in m.notify_identity_push.call_args_list))
    def test_staff_ack_prevents_backup_escalation(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}):
            self.authorise()
            self.rows("INSERT INTO verifyd_safety_incident_escalation_policies VALUES('a',TRUE,120,ARRAY['a1'])")
            self.rows("INSERT INTO verifyd_safety_school_response_team VALUES('a','a1')")
            alert=self.send()['alert_id'];m.ack_for('a','t2',alert)
            self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '130 seconds'")
            m.dispatch_pending(alert)
            self.assertEqual(self.rows("SELECT count(*) AS n FROM verifyd_safety_broadcast_recipients WHERE backup_queued_at IS NOT NULL")[0]['n'],0)

    def test_response_coordination_escalates_after_receipt_and_stops_when_claimed(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}):
            self.rows("UPDATE verifyd_safety_training_members SET response_accepted_at=NOW() WHERE school_id='a' AND identity_id='t2'")
            self.authorise()
            policy=m.BroadcastResponsePolicy(enabled=True,delay_seconds=60,responder_ids=['t2'],independently_verified=True)
            self.denied(403,m.save_response_team,'a',policy,'t2')
            self.assertTrue(m.save_response_team('a',policy,'p')['saved'])
            alert=self.send('p','everyone')['alert_id']
            m.ack_for('a','t',alert);m.ack_for('a','t2',alert)
            self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '130 seconds' WHERE alert_id=%s",(alert,))
            m.dispatch_pending(alert)
            pushes=[x for x in m.notify_identity_push.call_args_list if x.kwargs["data"]["safety_notice"]=="backup"]
            self.assertEqual([x.args[0] for x in pushes],['t2'])
            self.assertTrue(self.rows("SELECT backup_provider_accepted_at FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s AND recipient_id='t2'",(alert,))[0]['backup_provider_accepted_at'])
            next_alert=self.send('p','everyone')['alert_id']
            self.assertTrue(m.coordinate('a',next_alert,m.Confirm(confirmed=True),'t2')['coordination_accepted'])
            self.denied(403,m.coordinate,'a',next_alert,m.Confirm(confirmed=True),'t')
            self.denied(409,m.coordinate,'a',next_alert,m.Confirm(confirmed=True),'a1')
            self.denied(403,m.read_for,'b','t2')
            self.rows("UPDATE verifyd_safety_broadcasts SET created_at=NOW()-INTERVAL '130 seconds' WHERE alert_id=%s",(next_alert,))
            m.notify_identity_push.reset_mock();m.dispatch_pending(next_alert)
            self.assertFalse(any(x.kwargs["data"]["safety_notice"]=="backup" for x in m.notify_identity_push.call_args_list))
            self.assertTrue(m.release_coordination('a',next_alert,m.Confirm(confirmed=True),'t2')['coordination_released'])
            self.assertTrue(m.coordinate('a',next_alert,m.Confirm(confirmed=True),'p')['coordination_accepted'])

    def test_unavailable_lead_concurrent_backups_and_staff_follow_up(self):
        import json
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        spec = importlib.util.spec_from_file_location("reach_pg_under_test", ROOT / "trust_voice_safety_reach.py")
        reach = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reach)
        with patch.dict(os.environ, {"VERIFYD_SAFETY_BROADCAST_EXTENSIONS_ENABLED":"true"}), patch.dict(sys.modules, {
            "database": stub(get_db=self.db),
            "trust_voice_school_broadcasts": m,
            "trust_voice_school_safety_training": stub(_actor=m._actor, _audit=m._audit),
            "trust_voice_school_safety_consents": stub(POLICY_VERSION=m.POLICY_VERSION),
        }):
            self.rows("UPDATE verifyd_safety_training_members SET response_accepted_at=NOW() WHERE school_id='a' AND identity_id IN ('t','t2')")
            self.authorise()
            backups = ("t", "t2")
            policy = m.BroadcastResponsePolicy(enabled=True, delay_seconds=120,
                responder_ids=list(backups), independently_verified=True)
            m.save_response_team("a", policy, "p")
            first, second = [self.send("p", "staff")["alert_id"] for _ in range(2)]
            for incident in (first, second):
                m.coordinate("a", incident, m.Confirm(confirmed=True), "p")
            m.ack_for("a", "a1", first)

            def pending(who):
                response = reach.staff_follow_up("a", first, who)
                self.assertIn("no-store", response.headers["Cache-Control"])
                data = json.loads(response.body)
                self.assertEqual(data["count"], 2)
                self.assertEqual([x["handle"] for x in data["staff"]], list(backups))
                self.assertTrue(all(set(x) == {"display_name", "handle"} for x in data["staff"]))

            def request(who):
                alert = next(x for x in m.read_for("a", who)["alerts"] if x["alert_id"] == first)
                return m.BackupTakeover(confirmed=True, lead_unavailable=True,
                                         takeover_version=alert["takeover_version"])

            pending("p")
            for who in backups:
                self.denied(404, reach.staff_follow_up, "a", first, who)
            requests = {who:request(who) for who in backups}
            barrier = Barrier(2, timeout=10)

            def compete(who):
                barrier.wait()
                try:
                    result = m.take_over_coordination("a", first, requests[who], who)
                    self.assertFalse(result["notifications_sent"])
                    return 200
                except HTTPException as exc:
                    return exc.status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = dict(zip(backups, pool.map(compete, backups)))
            self.assertEqual(sorted(results.values()), [200,409])
            winner, other = sorted(backups, key=results.get)
            pending(winner)
            self.denied(404, reach.staff_follow_up, "a", first, other)
            self.denied(404, reach.staff_follow_up, "a", second, winner)
            self.denied(409, m.take_over_coordination, "a", first, requests[winner], winner)
            self.denied(409, m.take_over_coordination, "a", second, requests[other], other)
            # A separately reviewed handoff immediately removes the prior response lead's access.
            m.take_over_coordination("a", first, request(other), other)
            self.denied(404, reach.staff_follow_up, "a", first, winner)
            pending(other)
            m.all_clear("a", first, m.AllClear(client_id=uuid.uuid4(), hold_confirmed=True),
                        BackgroundTasks(), "p")
            self.denied(404, reach.staff_follow_up, "a", first, "p")
            untouched = self.rows("SELECT coordinator_id,closed_at FROM verifyd_safety_broadcasts WHERE alert_id=%s", (second,))
            self.assertEqual(untouched, [{"coordinator_id":"p","closed_at":None}])
            m.notify_identity_push.assert_not_called()

    def test_supervised_student_and_guardian_receive_without_adult_privileges(self):
        self.authorise()
        self.assertEqual(m.read_for('a','s')['role'],'student')
        self.assertEqual(m.read_for('a','g')['role'],'guardian')
        self.denied(403,m.read_for,'a','su')
        alert=self.send('p','everyone')['alert_id']
        targets={x['recipient_id'] for x in self.rows("SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=%s",(alert,))}
        self.assertIn('s',targets);self.assertIn('g',targets);self.assertNotIn('su',targets)
        self.denied(403,self.send,'s','students')
        self.denied(403,self.send,'g','everyone')
        self.assertTrue(m.ack_for('a','s',alert)['acknowledged'])
        self.rows("UPDATE verifyd_identities SET status='deleted' WHERE id='s'")
        self.denied(403,m.read_for,'a','s')
        self.denied(403,m.read_for,'a','g')

    def test_no_silent_audience_downgrade(self):
        self.authorise()
        self.rows("UPDATE verifyd_safety_training_signoffs SET revoked_at=NOW() WHERE actor_id='s'")
        self.denied(409,self.send,'p','students')
        self.denied(409,self.send,'p','everyone')
        self.assertGreater(self.send('p','staff')['recipient_count'],0)
        self.assertEqual(m.read_for('a','p')['recipient_role_counts'].get('student',0),0)
        self.rows("UPDATE verifyd_safety_training_signoffs SET revoked_at=NOW() WHERE actor_id='g'")
        self.denied(409,self.send,'p','guardians')

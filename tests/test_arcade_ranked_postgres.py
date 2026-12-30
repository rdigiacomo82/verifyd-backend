"""Disposable PostgreSQL only. Never use a production DSN."""
import importlib.util
import os
import pathlib
import sys
import types
import unittest
import uuid
from contextlib import contextmanager
from unittest.mock import patch

from fastapi import HTTPException

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
ROOT=pathlib.Path(__file__).resolve().parents[1]

@contextmanager
def db():
    conn=psycopg2.connect(os.environ['TEST_PG_DSN'],cursor_factory=RealDictCursor)
    try:
        yield conn;conn.commit()
    except BaseException:
        conn.rollback();raise
    finally:conn.close()

def auth(header):
    if not header or not header.startswith('Bearer test-'):
        raise HTTPException(401,detail={'error':'session_required'})
    return {'id':header[len('Bearer '):],'status':'active'}

def load(name,relative):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

@unittest.skipUnless(bool(os.getenv('TEST_PG_DSN')) and psycopg2,'Requires disposable PostgreSQL')
class ArcadePostgresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These scenarios exercise a weekday. Weekend and DST cases have
        # separate coverage in test_trust_point_credits.py.
        import trust_point_credits
        today = patch.object(trust_point_credits, 'TODAY', "DATE '2027-01-08'")
        today.start()
        cls.addClassCleanup(today.stop)
        cls.teacher='test-'+uuid.uuid4().hex
        cls.student='test-'+uuid.uuid4().hex
        cls.other='test-'+uuid.uuid4().hex
        cls.class_id='class-'+uuid.uuid4().hex
        with db() as conn:
            cur=conn.cursor()
            cur.execute("CREATE TABLE IF NOT EXISTS verifyd_identities(id TEXT PRIMARY KEY,status TEXT NOT NULL DEFAULT 'active',handle TEXT NOT NULL)")
            for user in (cls.teacher,cls.student,cls.other):
                cur.execute("INSERT INTO verifyd_identities (id,status,handle) VALUES(%s,'active',%s)",(user,user))
            cur.execute('''CREATE TABLE IF NOT EXISTS verifyd_circle_classes(
                class_id TEXT PRIMARY KEY, teacher_id TEXT REFERENCES verifyd_identities(id),
                title TEXT NOT NULL DEFAULT '',subject TEXT NOT NULL DEFAULT '',grade_band TEXT NOT NULL DEFAULT 'Adult')''')
            cur.execute('''CREATE TABLE IF NOT EXISTS verifyd_circle_class_members(
                class_id TEXT REFERENCES verifyd_circle_classes(class_id),
                student_id TEXT REFERENCES verifyd_identities(id),status TEXT NOT NULL,
                PRIMARY KEY(class_id,student_id))''')
            cur.execute('INSERT INTO verifyd_circle_classes(class_id,teacher_id) VALUES(%s,%s)',(cls.class_id,cls.teacher))
            for user in (cls.student,cls.other):
                cur.execute("INSERT INTO verifyd_circle_class_members VALUES (%s,%s,'approved')",(cls.class_id,user))
        database=types.ModuleType('database');database.get_db=db
        messages=types.ModuleType('trust_voice_messages');messages._identity_from_bearer=auth
        classes=types.ModuleType('trust_voice_classrooms')
        classes._schema=lambda:None
        def member(cur,class_id,user):
            cur.execute('''SELECT c.teacher_id,m.status FROM verifyd_circle_classes c
                LEFT JOIN verifyd_circle_class_members m ON m.class_id=c.class_id AND m.student_id=%s
                WHERE c.class_id=%s''',(user,class_id))
            row=cur.fetchone()
            if not row or (row['teacher_id']!=user and row['status']!='approved'):raise HTTPException(404)
            return row
        def teacher(cur,class_id,user):
            row=member(cur,class_id,user)
            if row['teacher_id']!=user:raise HTTPException(404)
            return row
        classes._member=member;classes._teacher=teacher
        cls.module_patch=patch.dict(sys.modules,{'database':database,'trust_voice_messages':messages,'trust_voice_classrooms':classes})
        cls.module_patch.start()
        cls.env_patch=patch.dict(os.environ,{
            'VERIFYD_CIRCLE_RANKING_ENABLED':'1','VERIFYD_CIRCLE_ARCADE_RANK_ENABLED':'1',
            'VERIFYD_CIRCLE_CLASSROOM_GAME_ASSIGNMENTS_ENABLED':'1','VERIFYD_CIRCLE_ARCADE_EDUCATION_ENABLED':'1'})
        cls.env_patch.start()
        cls.rank=load('trust_voice_ranks','trust_voice_ranks.py')
        cls.arcade=load('trust_voice_arcade_ranked','trust_voice_arcade_ranked.py')
        cls.arcade.schema()

    @classmethod
    def tearDownClass(cls):
        try:
            with db() as conn:
                cur=conn.cursor()
                cur.execute('DELETE FROM verifyd_circle_class_members WHERE class_id=%s',(cls.class_id,))
                cur.execute('DELETE FROM verifyd_circle_classes WHERE class_id=%s',(cls.class_id,))
                cur.execute('DELETE FROM verifyd_identities WHERE id=ANY(%s)',([cls.teacher,cls.student,cls.other],))
        finally:
            cls.env_patch.stop();cls.module_patch.stop()
            sys.modules.pop('trust_voice_ranks',None);sys.modules.pop('trust_voice_arcade_ranked',None)

    def bearer(self,user):return 'Bearer '+user
    def finish(self,game,level,user,assignment_id=None):
        m=self.arcade
        payload=m.Begin(game=game,level=level,assignment_id=assignment_id)
        s=m.begin(payload,authorization=self.bearer(user))
        for round_idx in range(m.ROUND_COUNTS[level]):
            answer=m.expected(game,level,round_idx,s['seed'])
            if game=='route':
                size,_=answer
                answer=list(range(size))+[(i+1)*size+size-1 for i in range(size-1)]
            result=m.round_complete(s['session_id'],m.RoundProof(round=round_idx,proof=answer),authorization=self.bearer(user))
            self.assertTrue(result['correct'])
        self.assertTrue(result['completed'])
        return s,result

    def test_00_flags_fail_closed(self):
        with patch.dict(os.environ,{'VERIFYD_CIRCLE_ARCADE_RANK_ENABLED':'0'}):
            with self.assertRaises(HTTPException) as err:
                self.arcade.begin(self.arcade.Begin(game='pattern',level=0),authorization=self.bearer(self.student))
            self.assertEqual(err.exception.status_code,404)

    def test_01_all_five_game_types_and_levels_one_time_only(self):
        for g in self.arcade.GAMES[:5]:
            for level,points in enumerate((10,25,50)):
                _,done=self.finish(g,level,self.student)
                self.assertEqual(done['points_added']+done['points_pending'],points)
                self.assertFalse(done['already_earned'])
                _,again=self.finish(g,level,self.student)
                self.assertEqual(again['points_added'],0)
                self.assertTrue(again['already_earned'])
        earned=self.arcade.catalog(authorization=self.bearer(self.student))['earned_challenges']
        self.assertEqual(len(earned),15)
        before = self.rank.my_rank(self.bearer(self.student))
        self.assertEqual(before['points'],20)
        self.assertEqual(before['pending_points'],(10+25+50)*5-20)
        self.assertEqual(before['unique_games'],2)
        self.assertEqual(before['pending_achievements'],13)
        self.assertEqual(self.arcade.catalog(self.bearer(self.student))['points'],20)

    def test_02_teacher_assignment_only_selected_student_and_recorded(self):
        m=self.arcade
        with self.assertRaises(HTTPException):
            m.assign_to_class(self.class_id,m.TeacherGameAssignment(title='Not allowed',game='logic',level=1,recipient_ids=[self.student]),self.bearer(self.student))
        assigned=m.assign_to_class(self.class_id,m.TeacherGameAssignment(title='Period A logic',game='logic',level=1,recipient_ids=[self.student]),self.bearer(self.teacher))
        aid=assigned['assignment_id']
        self.assertEqual(len(m.game_assignments(self.class_id,self.bearer(self.student))['assignments']),1)
        self.assertEqual(len(m.game_assignments(self.class_id,self.bearer(self.other))['assignments']),0)
        with self.assertRaises(HTTPException) as denied:
            m.begin(m.Begin(game='logic',level=1,assignment_id=aid),self.bearer(self.other))
        self.assertEqual(denied.exception.status_code,404)
        _,done=self.finish('logic',1,self.student,assignment_id=aid)
        self.assertEqual(done['points_added'],0) # Already received global unique reward in prior test
        self.assertTrue(m.game_assignments(self.class_id,self.bearer(self.student))['assignments'][0]['completed'])
        self.assertEqual(m.assignment_results(self.class_id,aid,self.bearer(self.teacher))['recipients'][0]['student_id'],self.student)
        with self.assertRaises(HTTPException):
            m.assignment_results(self.class_id,aid,self.bearer(self.other))

    def test_04_bonus_graphical_game_unlocks_and_classroom(self):
        m=self.arcade
        from trust_voice_arcade_bonus import BONUS_IDS,required_points,build_round
        def server_seed(session_id):
            with db() as conn:
                cur=conn.cursor()
                cur.execute('SELECT seed FROM verifyd_arcade_sessions WHERE session_id=%s',(session_id,))
                return cur.fetchone()['seed']
        # The other test account has not earned any points and cannot bypass a lock.
        with self.assertRaises(HTTPException) as locked:
            m.begin(m.Begin(game='budget-boss',level=0),self.bearer(self.other))
        self.assertEqual(locked.exception.status_code,403)
        self.assertEqual(locked.exception.detail['error'],'game_locked')
        with self.assertRaises(HTTPException) as cannot_assign:
            m.assign_to_class(self.class_id,m.TeacherGameAssignment(
                title='Advanced money game',game='budget-boss',level=2,recipient_ids=[self.other]),
                self.bearer(self.teacher))
        self.assertEqual(cannot_assign.exception.status_code,422)
        # Unreleased points cannot unlock a game for an individual or a class.
        with self.assertRaises(HTTPException):
            m.begin(m.Begin(game='budget-boss',level=0),self.bearer(self.student))
        with self.assertRaises(HTTPException):
            m.assign_to_class(self.class_id,m.TeacherGameAssignment(
                title='Advanced money game',game='budget-boss',level=2,recipient_ids=[self.student]),
                self.bearer(self.teacher))
        import trust_point_credits
        future = patch.object(trust_point_credits, 'TODAY', "DATE '2027-03-01'")
        future.start()
        self.addCleanup(future.stop)
        self.assertEqual(self.rank.my_rank(self.bearer(self.student))['points'],425)
        # Successful rounds require real server-side answers. A client-complete
        # claim or numeric points total can never create a Rank award.
        for game in BONUS_IDS:
            for level in (0,1,2):
                self.assertGreaterEqual(
                    self.rank.my_rank(self.bearer(self.student))['points'],required_points(game,level))
                session=m.begin(m.Begin(game=game,level=level),self.bearer(self.student))
                self.assertNotIn('seed',session)
                self.assertNotIn('correct',session['bonus_puzzle'])
                for index in range(m.ROUND_COUNTS[level]):
                    wrong=m.round_complete(session['session_id'],
                        m.RoundProof(round=index,proof='99'),self.bearer(self.student))
                    self.assertFalse(wrong['correct'])
                    answer=build_round(game,level,index,server_seed(session['session_id']))['correct']
                    passed=m.round_complete(session['session_id'],
                        m.RoundProof(round=index,proof=answer),self.bearer(self.student))
                    self.assertTrue(passed['correct'])
                    if index<m.ROUND_COUNTS[level]-1:
                        self.assertNotIn('correct',passed['bonus_puzzle'])
                self.assertEqual(passed['points_added']+passed['points_pending'],(10,25,50)[level])
        # A repeat cannot earn further global points.
        session=m.begin(m.Begin(game='math-orbit',level=0),self.bearer(self.student))
        for index in range(m.ROUND_COUNTS[0]):
            answer=build_round('math-orbit',0,index,server_seed(session['session_id']))['correct']
            result=m.round_complete(session['session_id'],m.RoundProof(round=index,proof=answer),self.bearer(self.student))
        self.assertEqual(result['points_added'],0)
        self.assertTrue(result['already_earned'])
        # Teacher-selected game works with the new games and keeps its own
        # classroom completion record even if global points were earned before.
        new=m.assign_to_class(self.class_id,m.TeacherGameAssignment(
            title='Budget challenge',game='budget-boss',level=2,
            recipient_ids=[self.student]),self.bearer(self.teacher))
        student_assignment=new['assignment_id']
        self.assertFalse(any(a['assignment_id']==student_assignment for a
            in m.game_assignments(self.class_id,self.bearer(self.other))['assignments']))
        linked=m.begin(m.Begin(game='budget-boss',level=2,assignment_id=student_assignment),
            self.bearer(self.student))
        for index in range(m.ROUND_COUNTS[2]):
            answer=build_round('budget-boss',2,index,server_seed(linked['session_id']))['correct']
            completed=m.round_complete(linked['session_id'],m.RoundProof(round=index,proof=answer),
                self.bearer(self.student))
        self.assertTrue(completed['completed'])
        self.assertEqual(completed['points_added'],0)
        self.assertEqual(len(m.assignment_results(self.class_id,student_assignment,
            self.bearer(self.teacher))['recipients']),1)

    def test_03_wrong_round_and_other_account_cannot_finish(self):
        m=self.arcade
        s=m.begin(m.Begin(game='word',level=0),self.bearer(self.other))
        with self.assertRaises(HTTPException) as denied:
            m.round_complete(s['session_id'],m.RoundProof(round=0,proof=0),self.bearer(self.student))
        self.assertEqual(denied.exception.status_code,404)
        result=m.round_complete(s['session_id'],m.RoundProof(round=0,proof=-1),self.bearer(self.other))
        self.assertFalse(result['correct'])
        with self.assertRaises(HTTPException) as outofsequence:
            m.round_complete(s['session_id'],m.RoundProof(round=1,proof=0),self.bearer(self.other))
        self.assertEqual(outofsequence.exception.status_code,409)
        with db() as conn:
            cur=conn.cursor();cur.execute('SELECT COUNT(*) AS n FROM verifyd_circle_rank_awards WHERE identity_id=%s',(self.other,));self.assertEqual(cur.fetchone()['n'],0)

    def test_05_physical_coin(self):
        import nova_coins as coins
        with db() as conn:
            cur=conn.cursor()
            rid=str(uuid.uuid4())
            serial='NV-'+uuid.uuid4().hex
            cur.execute("INSERT INTO verifyd_circle_rank_card_requests(request_id,identity_id,level) VALUES (%s,%s,6)",(rid,self.student))
            coins.issue(cur,rid,serial)
            with self.assertRaises(ValueError):
                coins.issue(cur,rid,serial.lower())
            self.assertEqual(coins.owned(cur,self.student)[0]['serial'],serial)
            with self.assertRaises(ValueError):
                coins.transfer(cur,serial,self.other,self.student,'fake')
            coins.transfer(cur,serial,self.student,self.other,uuid.uuid4().hex)
            self.assertFalse(coins.owned(cur,self.student))
            self.assertEqual(coins.owned(cur,self.other)[0]['serial'],serial)
            cur.execute('SELECT action FROM verifyd_nova_coin_history WHERE serial_key=%s ORDER BY event_id',(coins.serial_key(serial),))
            self.assertEqual([x['action'] for x in cur.fetchall()],['issued','transferred'])
            conn.rollback()

if __name__=='__main__':unittest.main()

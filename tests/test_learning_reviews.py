"""Exercise both private review flows against synthetic records, no network."""
import importlib
import json
import os
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


class PrivateReviews(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY);
            INSERT INTO verifyd_identities VALUES ('owner');
            CREATE TABLE verifyd_circle_class_assignments(
                class_id,assignment_id TEXT PRIMARY KEY,author_id,status,instructions,points_possible);
            CREATE TABLE verifyd_therapy_tasks(program_id,task_id TEXT PRIMARY KEY,author_id,status,instructions);
            INSERT INTO verifyd_circle_class_assignments VALUES ('g','x','owner','published','Two plus two? Then sky color?',15);
            INSERT INTO verifyd_therapy_tasks VALUES ('g','x','owner','published','Name a shape then a color');
            CREATE TABLE verifyd_circle_class_members(class_id,student_id,status);
            CREATE TABLE verifyd_therapy_members(program_id,client_id,status);
            CREATE TABLE verifyd_circle_class_submissions(assignment_id,student_id,status,response,submitted_at);
            CREATE TABLE verifyd_therapy_responses(task_id,client_id,status,response,submitted_at);
            CREATE TABLE verifyd_therapy_task_recipients(task_id,client_id);
            CREATE TABLE verifyd_circle_assignment_audiences(assignment_id,mode);
            INSERT INTO verifyd_circle_assignment_audiences VALUES ('x','selected');
            CREATE TABLE verifyd_circle_assignment_audience_students(assignment_id,student_id);
            CREATE TABLE verifyd_voice_blocks(blocker_identity_id,blocked_identity_id);
            INSERT INTO verifyd_voice_blocks VALUES ('blocked','owner');
        """)
        for i,who in enumerate(['first','second','removed','blocked','draft','returned','excluded']):
            state = who if who in ('draft','returned') else 'submitted'
            db.execute("INSERT INTO verifyd_circle_class_members VALUES ('g',?,?)",
                       (who,'removed' if who=='removed' else 'approved'))
            db.execute("INSERT INTO verifyd_therapy_members VALUES ('g',?,?)",
                       (who,'removed' if who=='removed' else 'active'))
            if who!='excluded':
                db.execute("INSERT INTO verifyd_therapy_task_recipients VALUES ('x',?)",(who,))
                db.execute("INSERT INTO verifyd_circle_assignment_audience_students VALUES ('x',?)",(who,))
            for table,answer in [('verifyd_circle_class_submissions','4'),('verifyd_therapy_responses','circle')]:
                response = answer+('\nNavY' if who=='first' else '\nPRIVATE_RESPONSE')
                db.execute(f"INSERT INTO {table} VALUES ('x',?,?,?,?)",(who,state,response,i))
        db.commit()

        class Cursor:
            def execute(self,sql,args=()):
                self.res=db.execute(sql.replace('%s','?').replace('NOW()','CURRENT_TIMESTAMP'),args)

            def fetchone(self):
                row=self.res.fetchone()
                return dict(row) if row else None

            def fetchall(self):
                return [dict(x) for x in self.res.fetchall()]

        @contextmanager
        def get_db():
            with db:
                yield NS(cursor=Cursor)

        def owner(cur,group,user):
            if group!='g' or user!='owner':
                raise HTTPException(403)
            return {"organizer_role":None}
        staff = NS(_schema=lambda:None,_identity=lambda value:value,_teacher=owner,_owner=owner,
                   _prepare_classroom_audience=lambda:None,_classroom_audience_active=lambda:True)
        self.enterContext(patch.dict(sys.modules, {
            'database':NS(get_db=get_db),'trust_voice_therapy_practice':staff,'trust_voice_classrooms':staff,
            'trust_voice_blocking':NS(blocking_enabled=lambda:True,ensure_block_schema=lambda:None)}))
        for mod in ('learning_reviews','trust_voice_assignment_drafts'):
            sys.modules.pop(mod,None)
        self.mod=importlib.import_module('learning_reviews')
        self.ai=importlib.import_module('trust_voice_assignment_drafts')
        self.enterContext(patch.dict(os.environ,VERIFYD_AI_ASSIGNMENT_DRAFTS_ENABLED='1',OPENAI_API_KEY='fixture'))
        self.post=self.enterContext(patch.object(self.mod.httpx,'post'))
        app=FastAPI()
        app.include_router(self.ai.router)
        self.c=self.enterContext(TestClient(app,headers={"Authorization":"owner"}))
        self.paths=['/trust-voice/grading/'+area+'/g/x' for area in ('classroom','therapy')]

    def test_access_and_scoping(self):
        for path in self.paths:
            for suffix, body in [('',None),('/key',dict(version=0,key='x')),
                                 ('/suggest',dict(version=0,questions='q',consent=True)),
                                 ('/preview',dict(version=0))]:
                r=self.c.request('POST' if suffix else 'GET',path+suffix,json=body,headers={'Authorization':'learner'})
                self.assertEqual(r.status_code,403)
            self.assertEqual(self.c.get(path[:-1]+'other').status_code,404)
            self.assertEqual(self.c.get(path.replace('/g/','/other/')).status_code,403)
            self.assertIn('no-store',self.c.get(path).headers['cache-control'])
        self.db.execute("UPDATE verifyd_therapy_tasks SET status='draft'")
        self.assertEqual(self.c.get(self.paths[1]).status_code,404)
        self.post.assert_not_called()

    def test_bulk_single_scores_and_versioned_key(self):
        for path,first,max_score in zip(self.paths,['4','circle'],[15,100]):
            self.assertFalse(self.c.get(path).json()['key'])
            data=dict(version=0,key=first+'\nblue | navy')
            self.assertEqual(self.c.post(path+'/key',json=data).json()['version'],1)
            self.assertEqual(self.c.post(path+'/key',json=data).status_code,409)
            self.assertEqual(self.c.get(path).json()['key'],data['key'])
            def preview(id=None,v=1):
                return self.c.post(path+'/preview',json=dict(version=v,participant_id=id))
            self.assertEqual(preview(v=0).status_code,409)
            results=preview().json()['results']
            self.assertEqual({x['id']:x['points'] for x in results},{'first':max_score,'second':(max_score+1)//2})
            self.assertEqual(len(preview('first').json()['results']),1)
            for who in ['removed','blocked','draft','returned','excluded']:
                self.assertEqual(preview(who).status_code,404)
            self.assertNotIn('PRIVATE_RESPONSE',preview().text)
            self.c.post(path+'/key',json=dict(version=1,key=first+'\n?')).raise_for_status()
            self.assertTrue(all(r['manual'] and r['points'] is None for r in preview(v=2).json()['results']))
        self.post.assert_not_called()

    def test_answer_mapping(self):
        def check(text):
            return self.mod.compare('id',text,'blue\n4',20,'1. Color? A) blue B) red\n2. Add',True)
        self.assertEqual(check('VFBOOK1{"c":{"0":0},"a":{"1":"4"}}')['points'],20)
        annotated = check('VFBOOK1{"c":{"0":0},"a":{"0":"I chose it","1":"4"}}')
        self.assertEqual(annotated['matched'],2)
        self.assertTrue(annotated['manual'])
        self.assertEqual(check('2. 4\n1. BLUE')['points'],20)
        self.assertEqual(check('blue\n0')['points'],10)
        for raw in ['', 'VFBOOK1bad','VFBOOK1{"c":{"0":true}}','VFBOOK1{"a":{"2":"x"}}',
                    '1. blue\n1. 4','one paragraph','blue\n4\nextra']:
            self.assertTrue(check(raw)['manual'])

    def test_external_boundary(self):
        for path in self.paths:
            questions=self.c.get(path).json()['questions']
            data=dict(version=0,consent=True,questions=questions)
            for change in [dict(consent=False),dict(questions='private'),dict(response='answer'),dict(consent=1)]:
                self.assertIn(self.c.post(path+'/suggest',json={**data,**change}).status_code,[409,422])
            self.assertFalse(self.post.called)
            self.post.return_value.json.return_value={'choices':[{'finish_reason':'stop',
                'message':{'content':json.dumps({'answers':['one','?']})}}]}
            self.assertEqual(self.c.post(path+'/suggest',json=data).json(),{'key':'one\n?'})
            outbound=self.post.call_args.kwargs['json']
            self.assertFalse(outbound['store'])
            self.assertEqual(outbound['messages'][1]['content'],questions)
            for private in ('PRIVATE_RESPONSE','owner','blocked','first','second'):
                self.assertNotIn(private,json.dumps(outbound))
            self.assertFalse(self.c.get(path).json()['key'])
            self.post.reset_mock()

    def test_ai_draft_private_key_exact_scope(self):
        payload={k:'Example teaching text' for k in self.ai.SECTIONS}
        payload['items']=[dict(question=f'Question {i}?',hint='Think.',private_answer='secret'+str(i)) for i in range(3)]
        self.post.return_value.json.return_value={'choices':[{'finish_reason':'stop',
            'message':{'content':json.dumps(payload)}}]}
        result=self.c.post('/trust-voice/classroom/classes/g/ai-draft',json=dict(subject='Math',topic='Fractions',
            level='Grades 3-5',format='Short answer',support='Plain language',count=3,difficulty='Standard'))
        self.assertEqual(result.status_code,200)
        self.assertNotIn('secret',result.text)
        text=result.json()['instructions']
        self.db.execute('UPDATE verifyd_circle_class_assignments SET instructions=?',(text,))
        self.db.execute('UPDATE verifyd_therapy_tasks SET instructions=?',(text,))
        private=self.c.get(self.paths[0]).json()
        self.assertEqual(private['suggested_key'],'secret0\nsecret1\nsecret2')
        self.assertFalse(private['key'])
        self.assertNotIn('secret',self.c.get(self.paths[1]).text)
        self.assertEqual(self.c.post(self.paths[0]+'/key',json=dict(version=0,key='oops')).status_code,422)
        self.db.execute('UPDATE verifyd_circle_class_assignments SET instructions=?',(text+' changed',))
        self.assertNotIn('secret',self.c.get(self.paths[0]).text)

"""Synthetic tests only. No provider calls, real account data or database credentials."""
import importlib
import json
import os
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import ANY, MagicMock, patch

from fastapi import HTTPException, Response
from pydantic import ValidationError


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.db=db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory=sqlite3.Row
        class Cursor:
            def execute(self,query,args=()):
                self.cursor=db.execute(query.replace("%s","?").replace("NOW()","CURRENT_TIMESTAMP"),args)
            def fetchone(self):
                row=self.cursor.fetchone()
                return dict(row) if row else None
        @contextmanager
        def connect():
            with db:
                yield NS(cursor=Cursor)
        def check(cur,group,user):
            if group!="private" or user!="owner":
                raise HTTPException(404)
        self.schedule = MagicMock(return_value=(5,0))
        self.enterContext(patch.dict(sys.modules,{
            "database":NS(get_db=connect),
            "trust_voice_messages":NS(_identity_from_bearer=lambda user:dict(id=user,status="active")),
            "trust_voice_permissions":NS(ensure_trust_circle_schema=lambda:None),
            "trust_voice_blocking":NS(identities_blocked=lambda *_:False),
            "trust_voice_therapy_professionals":NS(professional_status=lambda u:"approved"),
            "trust_voice_therapy_achievements":NS(enabled=lambda:True),
            "trust_voice_ranks":NS(_schema=lambda:None),
            "trust_point_credits":NS(schedule=self.schedule),
            "trust_voice_classrooms":NS(_identity=lambda u:u,_schema=lambda:None,_teacher=check),
        }))
        for mod in ("trust_voice_assignment_drafts","trust_voice_therapy_practice"):
            sys.modules.pop(mod,None)
        self.enterContext(patch.dict(os.environ,VERIFYD_AI_ASSIGNMENT_DRAFTS_ENABLED="1",
            VERIFYD_CIRCLE_THERAPY_PRACTICE_ENABLED="1",OPENAI_API_KEY="unused"))
        self.ai=importlib.import_module("trust_voice_assignment_drafts")
        self.p=importlib.import_module("trust_voice_therapy_practice")
        self.p._READY=True
        self.data=dict(subject="Math",topic="Fractions",level="Grades 3-5",format="Short answer",
                       support="Plain language",count=3,difficulty="Standard")
        self.result=dict(title="Sharing fruit", discover="Imagine a picnic.", big_idea="Equal pieces.",
                         figure_title="Sharing", step_a="Whole", step_b="Two equal pieces", step_c="Half",
                         caption="Share equally.", worked_example="Half of 6 is 3.", directions="Try it.",
                         remember="Equal parts.", items=[dict(question=q,hint="Draw a strip.") for q in
                         ["What is half of 8?", "What is a quarter of 12?", "What is a third of 9?"]])
        self.post=self.enterContext(patch.object(self.ai.httpx,"post"))
        self.post.return_value.json.return_value={"choices":[{"finish_reason":"stop",
            "message":{"content":json.dumps(self.result)}}]}

    def test_criteria_privacy(self):
        for change in ({"count":True},{"count":"3"},{"student":"Sam"},{"name":"private"}):
            self.assertRaises(ValidationError,self.ai.Criteria,**{**self.data,**change})
        for change in ({"count":7},{"topic":"Private name"},{"subject":"Unknown"}):
            self.assertRaises(HTTPException,self.ai.lesson,"private",self.ai.Criteria(**{**self.data,**change}),Response(),"owner")
        self.post.assert_not_called()

    def test_authorization_and_draft_only(self):
        data=self.ai.Criteria(**self.data)
        self.assertRaises(HTTPException,self.ai.lesson,"private",data,Response(),"learner")
        self.post.assert_not_called()
        result=self.ai.lesson("private",data,Response(),"owner")
        self.assertEqual(set(result),{"title","instructions"})
        self.assertIn("3. What",result["instructions"])
        body=self.post.call_args.kwargs["json"]
        self.assertFalse(body["store"])
        self.assertEqual(json.loads(body["messages"][1]["content"]),self.data)
        self.assertNotIn("owner",json.dumps(body))
        with patch.object(self.ai,"authorize",side_effect=["owner",HTTPException(403)]):
            self.assertRaises(HTTPException,self.ai.lesson,"private",data,Response(),"owner")

    def test_bad_outputs_and_off_switch(self):
        for change in ({"items":["same"]*3},{"items":[]},{"title":"www.example.org"},
                       {"directions":"<script>"},{"points":5}):
            self.assertRaises(ValueError,self.ai.render,{**self.result,**change},self.ai.Criteria(**self.data))
        os.environ["VERIFYD_AI_ASSIGNMENT_DRAFTS_ENABLED"]="0"
        self.assertRaises(HTTPException,self.ai.lesson,"private",self.ai.Criteria(**self.data),Response(),"owner")
        self.post.assert_not_called()

    def test_book(self):
        for area, subjects in self.ai.SUBJECTS.items():
            for subject, topics in subjects.items():
                for topic in topics:
                    criteria=self.ai.Criteria(**{**self.data,"subject":subject,"topic":topic,
                        "level":self.ai.LEVELS[area][0],"count":20})
                    self.ai.validate(area,criteria)
                    items=[dict(question=f"Choose {i}",hint="Look carefully") for i in range(20)]
                    text=self.ai.render({**self.result,"items":items},criteria)["instructions"]
                    self.assertEqual(len(text.split("\n\n")),28)
                    self.assertIn("20. Choose 19",text)
                    self.assertEqual(text.count("Hint · "),20)
                    self.assertIn("Further reading",text)
                    self.assertIn("Figure 1 · ",text)
        for n in (1,21,99):
            self.assertRaises(HTTPException,self.ai.validate,"classroom",self.ai.Criteria(**{**self.data,"count":n}))
        for bad in ({"hint":"<iframe>","question":"q"},{"question":"q","hint":"www.example.net"},self.result["items"][1]):
            obj={**self.result,"items":[bad,*self.result["items"][1:]]}
            self.assertRaises(ValueError,self.ai.render,obj,self.ai.Criteria(**self.data))

    def test_limits(self):
        for user in range(5):
            for _ in range(10):
                self.ai.reserve(str(user))
            self.assertRaises(HTTPException,self.ai.reserve,str(user))
        self.assertRaises(HTTPException,self.ai.reserve,"new")
        self.assertEqual(self.db.execute("SELECT used FROM verifyd_assignment_draft_usage WHERE bucket='global'").fetchone()[0],50)

    def fixture(self):
        self.db.executescript("""
            CREATE TABLE verifyd_therapy_programs(program_id,professional_id,title,focus);
            INSERT INTO verifyd_therapy_programs VALUES ('private','owner','group','focus');
            CREATE TABLE verifyd_therapy_educational_groups(program_id,organizer_role,suspended);
            CREATE TABLE verifyd_identities(id,email_verified,status);
            INSERT INTO verifyd_identities VALUES ('owner',1,'active');
            CREATE TABLE verifyd_therapy_members(program_id,client_id,status);
            INSERT INTO verifyd_therapy_members VALUES ('private','learner','active');
            CREATE TABLE verifyd_therapy_tasks(task_id,program_id,author_id,status,rank_points,title,instructions,mode,activities,due_at,created_at);
            INSERT INTO verifyd_therapy_tasks VALUES ('a','private','owner','published',5,'title','text','reflection',NULL,NULL,NULL);
            CREATE TABLE verifyd_therapy_task_recipients(task_id,client_id);
            INSERT INTO verifyd_therapy_task_recipients VALUES ('a','learner');
            CREATE TABLE verifyd_therapy_responses(task_id,client_id,status,feedback,reviewed_at,updated_at);
            INSERT INTO verifyd_therapy_responses VALUES ('a','learner','submitted','',NULL,NULL);
            CREATE TABLE verifyd_circle_rank_awards(award_id,identity_id,challenge_id,kind,points,evidence_ref,UNIQUE(identity_id,challenge_id));
        """)

    def test_caregiver_generation_and_reward(self):
        self.fixture()
        self.db.execute("INSERT INTO verifyd_therapy_educational_groups VALUES ('private','Caregiver',0)")
        self.db.commit()
        params=self.ai.Criteria(**{**self.data,"subject":"Communication","topic":"Making choices","level":"Extra support"})
        self.assertRaises(HTTPException,self.ai.practice,"private",params,Response(),"learner")
        self.ai.practice("private",params,Response(),"owner")
        self.post.assert_called_once()
        args=("private","a","learner",self.p.PracticeReview(feedback="Well done"),"owner")
        self.assertRaises(HTTPException,self.p.review,*args)
        self.assertEqual(self.p.educational_feedback(*args)["trust_rank_points_added"],5)
        self.assertRaises(HTTPException,self.p.educational_feedback,*args)
        self.db.execute("UPDATE verifyd_therapy_responses SET status='submitted'")
        self.assertEqual(self.p.educational_feedback(*args)["trust_rank_points_added"],0)
        self.assertEqual(self.db.execute("SELECT SUM(points) FROM verifyd_circle_rank_awards").fetchone()[0],5)
        self.schedule.assert_called_once_with(ANY,"learner","rank","therapy:practice:a",5)

    def test_pending_review_is_earned_once(self):
        self.fixture()
        self.schedule.return_value=(0,5)
        args=("private","a","learner",self.p.PracticeReview(feedback="Great effort"),"owner")
        first=self.p.review(*args)
        self.assertTrue(first["trust_rank_awarded"])
        self.assertEqual(first["trust_rank_points_added"],0)
        self.assertEqual(first["trust_rank_points_pending"],5)
        self.db.execute("UPDATE verifyd_therapy_responses SET status='submitted'")
        again=self.p.review(*args)
        self.assertFalse(again["trust_rank_awarded"])
        self.assertEqual(again["trust_rank_points_pending"],0)
        self.schedule.assert_called_once_with(ANY,"learner","rank","therapy:practice:a",5)

    def test_schedule_failure_rolls_back_review_and_award(self):
        self.fixture()
        self.schedule.side_effect=RuntimeError("schedule unavailable")
        args=("private","a","learner",self.p.PracticeReview(feedback="Great effort"),"owner")
        self.assertRaises(RuntimeError,self.p.review,*args)
        self.assertEqual(self.db.execute("SELECT status FROM verifyd_therapy_responses").fetchone()[0],"submitted")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM verifyd_circle_rank_awards").fetchone()[0],0)

    def test_professional_awards(self):
        self.fixture()
        args=("private","a","learner",self.p.PracticeReview(feedback="Great effort"),"owner")
        self.db.execute("UPDATE verifyd_therapy_members SET status='removed'")
        self.db.commit()
        self.assertRaises(HTTPException,self.p.review,*args)
        self.db.execute("UPDATE verifyd_therapy_members SET status='active'")
        self.db.commit()
        self.assertEqual(self.p.review(*args)["trust_rank_points_added"],5)
        for v in [-1,6,True]:
            self.assertRaises(ValidationError,self.p.PracticeTaskCreate,title="abc",instructions="try",
                              recipient_ids=["learner"],rank_points=v)
        self.assertEqual(self.p.PracticeTaskCreate(title="abc",instructions="try",recipient_ids=["learner"]).rank_points,0)

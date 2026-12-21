"""Isolated API contract and access tests for the shared worksheet studio."""
import importlib
import io
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch, AsyncMock
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


class StudioTests(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:", check_same_thread=False)
        db.row_factory=sqlite3.Row
        self.addCleanup(db.close)
        class Cursor:
            def execute(self,q,params=()):
                q=q.replace("NOW()+INTERVAL '15 minutes'", "datetime('now','+15 minutes')").replace("NOW()","CURRENT_TIMESTAMP")
                self.cursor=db.execute(q.replace("%s","?").replace(" FOR UPDATE",""),params)
            def fetchone(self):
                row=self.cursor.fetchone()
                return dict(row) if row else None
            def fetchall(self):
                return [dict(row) for row in self.cursor.fetchall()]
        @contextmanager
        def connect():
            with db:
                yield NS(cursor=Cursor)
        db.executescript("""
        CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle, status);
        INSERT INTO verifyd_identities VALUES ('student','sample','active'),('owner','teacher','active'),('peer','peer','active');
        CREATE TABLE verifyd_circle_class_assignments(assignment_id TEXT PRIMARY KEY);
        CREATE TABLE verifyd_therapy_tasks(task_id TEXT PRIMARY KEY,program_id,author_id);
        INSERT INTO verifyd_therapy_tasks VALUES ('lesson','group','owner');
        CREATE TABLE verifyd_circle_class_submissions(assignment_id,student_id,status DEFAULT 'draft',PRIMARY KEY(assignment_id,student_id));
        CREATE TABLE verifyd_therapy_responses(task_id,client_id,status DEFAULT 'draft',PRIMARY KEY(task_id,client_id));
        """)
        self.members={"owner","student","peer"}
        def identity(a):
            if a not in self.members: raise HTTPException(401)
            return a
        def member(c,g,u):
            if u not in self.members or g!="group": raise HTTPException(404)
            return dict(teacher_id="owner",professional_id="owner")
        def visible(c,g,k,u):
            if k!="lesson" or u=="peer": raise HTTPException(404)
        classes=NS(_identity=identity,_schema=lambda:None,_prepare_classroom_audience=lambda:None,
            _member=member,_assignment=lambda c,g,k:dict(status="published",publish_at=None),
            _approved_teacher=lambda u,c:None,_classroom_assignment_visible=lambda c,k,u:k=="lesson" and u!="peer")
        therapy=NS(_identity=identity,_schema=lambda:None,_membership=member,_visible_task=visible)
        self.bucket=bucket={}
        store=NS(put_object=lambda **kw:bucket.update({kw["Key"]:kw["Body"]}),
                 delete_object=lambda **kw:bucket.pop(kw["Key"]),
                 get_object=lambda **kw:dict(Body=io.BytesIO(bucket[kw["Key"]])))
        files=NS(_get_attachment_client=lambda:store,available=lambda:True,TRUST_VOICE_BUCKET="fake",
                 FLOW="CLASSROOM_QUARANTINE",validate=lambda name,data:None)
        self.scan=AsyncMock(return_value=True)
        self.enterContext(patch.dict(sys.modules,{"database":NS(get_db=connect),
            "trust_voice_classrooms":classes,"trust_voice_therapy_practice":therapy,"trust_voice_classroom_files":files,
            "upload_scan_gate":NS(require_bytes_scan=self.scan)}))
        sys.modules.pop("trust_voice_study_studio",None)
        self.s=importlib.import_module("trust_voice_study_studio")
        app=FastAPI()
        app.include_router(self.s.router)
        self.client=TestClient(app)
        self.sheet=dict(page=1,version="",note="check",marks=[dict(page=1,tool="pen",points=[[0,0],[0.5,1]])])
        self.area="classroom"

    def req(self,method="GET",path="",user="student",status=200,**kw):
        res=self.client.request(method,f"/trust-voice/study-studio/{self.area}/group/lesson"+path,
                                headers={"Authorization":user},**kw)
        self.assertEqual(res.status_code,status,res.content[:120])
        if res.headers.get("content-type")=="application/json":
            return res.json()
        return res.content

    def test_drafts_and_live(self):
        for self.area in ("classroom","therapy"):
            self.req(user="stranger",status=401)
            self.req(user="peer",status=404)
            self.req("PUT","/notes",json=dict(self.sheet,page=0),status=422)
            self.req("PUT","/notes",json=self.sheet)
            self.req("PUT","/notes",json=self.sheet,status=409)
            self.req(path="?participant=student",user="owner",status=404)
            self.req("PUT","/live?participant=student","owner",404,json=self.sheet)
            v=self.req("PUT","/live",json=dict(self.sheet,note="shared"))["version"]
            self.assertEqual(self.req(path="/sessions",user="owner")["sessions"][0]["actor"],"student")
            self.req(path="/sessions",status=404)
            self.assertEqual(self.req(path="/live?participant=student",user="owner")["board"]["note"],"shared")
            v2=self.req("PUT","/live?participant=student","owner",json=dict(self.sheet,version=v,note="reply"))["version"]
            self.assertEqual(self.req(path="/live")["board"]["note"],"reply")
            self.req("PUT","/live",json=dict(self.sheet,version=v),status=409)
            self.req("DELETE","/live?version="+v2)
            self.assertIsNone(self.req(path="/live")["board"])
            self.assertEqual(self.req()["notes"]["note"],"check")
            self.db.execute("UPDATE "+self.s.SCHEMAS[self.area][1]+" SET status='submitted'")
            self.db.commit()
            self.req("PUT","/notes",json=self.sheet,status=409)
            self.assertEqual(self.req(path="?participant=student",user="owner")["notes"]["note"],"check")

    def test_attachments(self):
        for self.area in ("classroom","therapy"):
            pdf={"file":("work.pdf",b"%PDF-1.4 stuff %%EOF","application/pdf")}
            self.req("POST","/assets/pdf",status=404,files=pdf)
            self.scan.return_value=False
            self.req("POST","/assets/pdf","owner",503,files=pdf)
            self.scan.return_value=True
            v=self.req("POST","/assets/pdf","owner",files=pdf)["version"]
            self.assertEqual(self.req(path="/assets/pdf?version="+v),pdf["file"][1])
            self.req("POST","/assets/pdf","owner",409,files=pdf)
            self.req("POST","/assets/video",files={"file":("bad",b"bad","video/mp4")},status=415)
            for kind in ("audio","video"):
                body=b"\x1aE\xdf\xa3webm-synthetic"
                asset="/assets/"+kind
                version=self.req("POST",asset,files={"file":("a.webm",body,kind+"/webm")})["version"]
                link=asset+"?version="+version
                self.req(path=link+"&participant=student",user="owner",status=404)
                self.req(path=link,user="peer",status=404)
                self.assertEqual(self.req(path=link),body)
                if kind=="audio":
                    self.req("DELETE",link)
                    self.req(path=link,status=404)
            self.db.execute("UPDATE "+self.s.SCHEMAS[self.area][1]+" SET status='submitted'")
            self.db.commit()
            self.assertEqual(self.req(path=link+"&participant=student",user="owner"),body)
            self.req("DELETE",link,status=409)
            self.assertFalse(any(body in v for v in self.bucket.values()))

"""Synthetic DB and object store. No production accounts or mail."""
import asyncio
import importlib
import io
import os
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

from cryptography.fernet import Fernet
from fastapi import HTTPException, UploadFile


class ClassroomFiles(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VERIFYD_CLASSROOM_SECURE_FILES_ENABLED="1",
            VERIFYD_CIRCLE_CLASSROOM_ENABLED="1", VERIFYD_UPLOAD_SCAN_CLASSROOM_QUARANTINE="1",
            VERIFYD_UPLOAD_SCANNER_TRANSPORT="r2_production"))
        db = self.db = sqlite3.connect(":memory:",check_same_thread=False)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle TEXT);
            INSERT INTO verifyd_identities VALUES ('t','teacher'),('a','student1'),('b','student2');
            CREATE TABLE verifyd_circle_class_assignments(assignment_id TEXT PRIMARY KEY,class_id TEXT);
            INSERT INTO verifyd_circle_class_assignments VALUES ('task','class');
            CREATE TABLE verifyd_circle_class_submissions(assignment_id TEXT, student_id TEXT,
                status TEXT DEFAULT 'draft',PRIMARY KEY(assignment_id,student_id));
        """)
        class Cursor:
            def execute(self,sql,args=()):
                self.c = db.execute(sql.replace("%s","?").replace(" FOR UPDATE","").replace("NOW()","CURRENT_TIMESTAMP"),args)
            def fetchone(self):
                return self.c.fetchone()
            def fetchall(self):
                return self.c.fetchall()
        @contextmanager
        def connect():
            with db:
                yield NS(cursor=Cursor)
        self.people = {"t","a","b"}
        def member(cur,cid,user):
            if user not in self.people or cid != "class":
                raise HTTPException(404)
            return {"teacher_id":"t"}
        self.task = {"status":"draft","publish_at":None}
        self.blobs = {}
        client = MagicMock()
        client.put_object.side_effect = lambda **k:self.blobs.update({k["Key"]:k["Body"]})
        client.get_object.side_effect = lambda **k:{"Body":io.BytesIO(self.blobs[k["Key"]])}
        client.delete_object.side_effect = lambda **k:self.blobs.pop(k["Key"])
        with patch.dict(sys.modules,{
            "database":NS(get_db=connect),"boto3":MagicMock(),"botocore.client":MagicMock(),
            "trust_voice_classrooms":NS(_schema=lambda:None,_member=member,_teacher=None,
                _identity=lambda token:token,_assignment=lambda *args:self.task),
            "trust_voice_attachments":NS(TRUST_VOICE_BUCKET="verifyd-trust-voice-private",
                _storage_configured=lambda:True,_get_attachment_client=lambda:client)
        }), patch("fastapi.APIRouter.add_api_route"):
            for name in ("trust_voice_classroom_files","trust_voice_classroom_quarantine","upload_scan_gate"):
                sys.modules.pop(name,None)
            self.api = importlib.import_module("trust_voice_classroom_files")
        self.api._prepare_classroom_audience = lambda:None
        self.api._classroom_assignment_visible = lambda *args:True
        self.api.require_bytes_scan = AsyncMock(return_value=True)

    def send(self,user,data=b"synthetic",name="../lesson.txt"):
        file = UploadFile(filename=name,file=io.BytesIO(data))
        return asyncio.run(self.api.upload("class","task",file,user))["file_id"]

    def read(self,user,fid):
        return self.api.download("class","task",fid,user)

    def test_roles_and_submission(self):
        lesson = self.send("t")
        self.assertRaises(HTTPException,self.read,"a",lesson)
        self.task["status"]="published"
        self.assertRaises(HTTPException,self.send,"t")
        self.assertEqual(self.read("b",lesson).body,b"synthetic")
        fid = self.send("a")
        self.assertNotIn(b"synthetic",self.blobs[self.api.PREFIX+fid])
        self.assertRaises(HTTPException,self.read,"t",fid)
        self.assertRaises(HTTPException,self.read,"b",fid)
        self.assertEqual(len(self.api.lookup("class","task","b")["files"]),1)
        self.db.execute("UPDATE verifyd_circle_class_submissions SET status='submitted'")
        self.db.commit()
        self.assertRaises(HTTPException,self.send,"a")
        self.assertRaises(HTTPException,self.read,"b",fid)
        response = self.read("t",fid)
        self.assertEqual(response.body,b"synthetic")
        self.assertIn("no-store",response.headers["cache-control"])
        self.assertIn('filename="lesson.txt"',response.headers["content-disposition"])
        self.db.execute("DELETE FROM verifyd_circle_class_submissions")
        self.assertRaises(HTTPException,self.read,"a",fid)

    def test_scan_gate_and_limits(self):
        self.assertRaises(HTTPException,self.send,"t",b"")
        self.assertRaises(HTTPException,self.send,"t",b"x"*8388609)
        self.assertRaises(HTTPException,self.send,"t",b"data","fake.pdf")
        self.assertRaises(HTTPException,self.send,"t",b"PK\x03\x04","fake.docx")
        self.api.require_bytes_scan.assert_not_called()
        self.api.require_bytes_scan.return_value=False
        self.assertRaises(HTTPException,self.send,"t")
        self.api.require_bytes_scan.side_effect=HTTPException(422)
        self.assertRaises(HTTPException,self.send,"t")
        self.assertFalse(self.blobs)
        self.api.require_bytes_scan=AsyncMock(return_value=True)
        for _ in range(12):
            self.send("t")
        self.assertRaises(HTTPException,self.send,"t")

    def test_recheck(self):
        self.task["status"]="published"
        def revoke(*args):
            self.people.remove("a")
            return True
        self.api.require_bytes_scan.side_effect=revoke
        self.assertRaises(HTTPException,self.send,"a")
        self.assertFalse(self.blobs)

    def test_integrity_and_membership(self):
        fid=self.send("t")
        self.task["status"]="published"
        self.api._classroom_assignment_visible=lambda *args:False
        self.assertRaises(HTTPException,self.read,"b",fid)
        self.people.remove("t")
        self.assertRaises(HTTPException,self.read,"t",fid)
        self.people.add("t")
        self.blobs[self.api.PREFIX+fid]=b"changed"
        self.assertRaises(HTTPException,self.read,"t",fid)
        os.environ["VERIFYD_UPLOAD_SCAN_CLASSROOM_QUARANTINE"]="0"
        self.assertFalse(self.api.available())

